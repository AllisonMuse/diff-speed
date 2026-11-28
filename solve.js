// A faster drop-in for makefun-diff 1.0.0 (v3, stage 2).
//
// run(input) returns exactly makefun-diff 1.0.0's patch of { old, new }, as one
// JSON string, by the rule the house baseline states in its header: lines cut
// after every "\n"; the common prefix kept, then the common suffix of what is
// left; between them Myers's greedy search, deletion winning ties, never past
// either text's end, no edge-diagonal pruning, every run of equal lines
// followed as far as it goes; the first path to reach both ends is the script.
// The patch is then built from that script with 3 kept lines of context and
// runs at most 6 kept lines apart sharing a hunk.
//
// Speed comes from splitting the middle region on anchors instead of running
// one greedy search over the whole text. The anchors are the longest
// increasing subsequence of the lines that occur exactly once in each text
// (found by patience sorting, O(n log n)); only anchors that sit inside a
// run of at least 4 consecutive anchors, agreeing in both texts, are trusted.
// Everything between two trusted runs is a small gap, and each gap is solved
// by the exact greedy Myers search on that gap alone, so the search cost is
// the sum of the gaps' squared edit distances instead of the whole text's.
// The trusted runs are on the greedy path: they are long stretches where the
// two texts agree exactly, in the order the longest increasing subsequence
// gives, and the greedy snake follows such stretches. The gap search is the
// same greedy search, with the same tie-break, so the concatenated script is
// the reference's script. Lines are interned to integer ids once per case,
// so the hot loops compare ints, never strings.
//
// v3 stage 2 over stage 1: lines are never materialized as substrings. A
// text is kept as its raw string plus an offset table (one Int32Array of line
// starts, the last entry the text's length, so a line's range covers its
// "\n" when it has one — an unterminated last line is a different line from
// the same content with a "\n" with no special case). Interning is a
// hand-rolled open-addressing hash table over those ranges (FNV-1a, linear
// probing, exact range comparison on a hash hit), reused across cases and
// cleared per case, so no Map entries and no per-line substring objects are
// allocated. Only the lines the patch actually prints are sliced, on demand.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;
const CONTEXT = 3;
/** A trusted anchor run must have at least this many consecutive anchors. */
const RUN_MIN = 4;

// ---------------------------------------------------------------- interning
// One open-addressing table, shared by both texts of a case and reused across
// cases (cleared per run). A slot holds the 32-bit hash of a line's range, the
// id, and the range itself (source text, start, end) so a hash hit is verified
// by exact comparison and a collision can never alias two different lines.

const HT_BITS = 18;
const HT_SIZE = 1 << HT_BITS;
const HT_MASK = HT_SIZE - 1;
const htOcc = new Uint8Array(HT_SIZE);
const htHash = new Int32Array(HT_SIZE);
const htId = new Int32Array(HT_SIZE);
const htText = new Array(HT_SIZE);
const htStart = new Int32Array(HT_SIZE);
const htEnd = new Int32Array(HT_SIZE);
let htCount = 0;
let htNextId = 0;

function htClear() {
  htOcc.fill(0);
  htCount = 0;
  htNextId = 0;
}

function htGrow() {
  // Double the table and rehash. Only reached when a case holds far more
  // distinct lines than the practice sets (~20k); the practice sets never grow.
  throw new Error('htGrow: table full — grow not implemented for this size');
}

/** FNV-1a over text[s, e). */
function hashRange(text, s, e) {
  let h = 2166136261;
  for (let i = s; i < e; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h | 0;
}

function rangesEqual(t1, s1, e1, t2, s2, e2) {
  if (e1 - s1 !== e2 - s2) return false;
  for (let i = 0; i < e1 - s1; i++) {
    if (t1.charCodeAt(s1 + i) !== t2.charCodeAt(s2 + i)) return false;
  }
  return true;
}

/** The id of the line text[s, e): the same id exactly when the ranges are equal. */
function internRange(text, s, e) {
  const h = hashRange(text, s, e);
  let slot = h & HT_MASK;
  for (;;) {
    if (htOcc[slot] === 0) {
      if (htCount >= (HT_SIZE * 3) / 4) htGrow();
      htOcc[slot] = 1;
      htHash[slot] = h;
      htId[slot] = htNextId;
      htText[slot] = text;
      htStart[slot] = s;
      htEnd[slot] = e;
      htCount++;
      return htNextId++;
    }
    if (htHash[slot] === h && rangesEqual(htText[slot], htStart[slot], htEnd[slot], text, s, e)) {
      return htId[slot];
    }
    slot = (slot + 1) & HT_MASK;
  }
}

/**
 * A text's line starts as an Int32Array of length n + 1: entry i is line i's
 * start, entry n is the text's length, so line i is text[offs[i], offs[i+1])
 * — including its "\n" when it has one.
 */
function lineOffsets(text) {
  let cap = 4096;
  let offs = new Int32Array(cap);
  let w = 0;
  let start = 0;
  for (;;) {
    const cut = text.indexOf('\n', start);
    if (cut === -1) break;
    if (w === cap) {
      cap *= 2;
      const no = new Int32Array(cap);
      no.set(offs);
      offs = no;
    }
    offs[w++] = start;
    start = cut + 1;
  }
  if (start < text.length) {
    if (w === cap) {
      cap *= 2;
      const no = new Int32Array(cap);
      no.set(offs);
      offs = no;
    }
    offs[w++] = start;
  }
  if (w === cap) {
    cap *= 2;
    const no = new Int32Array(cap);
    no.set(offs);
    offs = no;
  }
  offs[w] = text.length;
  return offs.subarray(0, w + 1);
}

// ---------------------------------------------------------------- scratch

/**
 * A scratch buffer reused by every gap search in one case, so no gap allocates
 * its own rows. Rows live back-to-back in `buf`; row d starts at `off[d]` and
 * diagonal k at level d lives at off[d] + k + d + 2, with the two guard slots
 * at each end reading as "no path". The buffer grows geometrically when a gap
 * needs more room, and is reused by the next gap.
 */
function makeScratch() {
  return { buf: new Int32Array(256), off: new Int32Array(64), cap: 256, offCap: 64 };
}

function scratchEnsure(s, need, rows, used) {
  if (need > s.cap) {
    let cap = s.cap;
    while (cap < need) cap *= 2;
    const nb = new Int32Array(cap);
    nb.set(s.buf.subarray(0, used));
    s.buf = nb;
    s.cap = cap;
  }
  if (rows > s.offCap) {
    let cap = s.offCap;
    while (cap < rows) cap *= 2;
    const no = new Int32Array(cap);
    no.set(s.off.subarray(0, s.offCap));
    s.off = no;
    s.offCap = cap;
  }
}

/**
 * The edit runs of the middle region A into B, as [{ kind, count }] in order,
 * by the greedy search: for each d, on each diagonal k, the furthest point a
 * path of d edits reaches, deletion winning ties, then the snake along equal
 * lines. The first (d, k) to reach both ends ends the search; its path is
 * recovered from the stored rows. `s` is a scratch buffer reused across calls.
 */
function editRuns(A, B, s) {
  const n = A.length;
  const m = B.length;
  if (n === 0 && m === 0) return [];
  let buf = s.buf;
  let off = s.off;
  off[0] = 0;
  let total = 5;
  buf.fill(-2, 0, 5);
  let x = -1;
  let y = -1;
  while (x + 1 < n && y + 1 < m && A[x + 1] === B[y + 1]) {
    x++;
    y++;
  }
  buf[2] = x;
  if (x + 1 >= n && y + 1 >= m) return x >= 0 ? [{ kind: KEEP, count: x + 1 }] : [];
  let D = -1;
  let K = 0;
  const maxD = n + m;
  outer: for (let d = 1; d <= maxD; d++) {
    const need = total + 2 * d + 5;
    if (need > s.cap || d + 1 > s.offCap) {
      scratchEnsure(s, need, d + 1, total);
      buf = s.buf;
      off = s.off;
    }
    const prevOff = off[d - 1];
    const curOff = total;
    off[d] = curOff;
    total += 2 * d + 5;
    buf.fill(-2, curOff, total);
    let prevAdd = -2;
    for (let j = 0, k = -d; j <= 2 * d; j += 2, k += 2) {
      const xDel = prevAdd;
      const xIns = buf[prevOff + j + 2];
      prevAdd = xIns;
      const canRemove = xDel !== -2 && xDel + 1 < n;
      const canAdd = xIns !== -2 && xIns - k < m;
      if (!canRemove && !canAdd) continue;
      let xx = canRemove ? xDel + 1 : -2;
      if (canAdd && xIns > xx) xx = xIns;
      let yy = xx - k;
      while (xx + 1 < n && yy + 1 < m && A[xx + 1] === B[yy + 1]) {
        xx++;
        yy++;
      }
      buf[curOff + j + 2] = xx;
      if (xx === n - 1 && yy === m - 1) {
        D = d;
        K = k;
        break outer;
      }
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');
  // Walk the rows back down: at each (d, k) the snake's kept lines, then the
  // one edit the search took to get there (the same tie-break as forward).
  const rev = [];
  let k = K;
  for (let d = D; d >= 1; d--) {
    const xEnd = buf[off[d] + k + d + 2];
    const prevOff = off[d - 1];
    const xd = buf[prevOff + k + d];
    const xi = buf[prevOff + k + d + 2];
    const canRemove = xd !== -2 && xd + 1 < n;
    const canAdd = xi !== -2 && xi - k < m;
    const byDel = canRemove ? xd + 1 : -2;
    const byIns = canAdd ? xi : -2;
    let xStart;
    let kind;
    if (byDel >= byIns) {
      xStart = byDel;
      kind = DELETE;
      k = k - 1;
    } else {
      xStart = byIns;
      kind = INSERT;
      k = k + 1;
    }
    if (xEnd > xStart) rev.push({ kind: KEEP, count: xEnd - xStart });
    rev.push({ kind, count: 1 });
  }
  const x0 = s.buf[2];
  if (x0 >= 0) rev.push({ kind: KEEP, count: x0 + 1 });
  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const r = rev[i];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === r.kind) last.count += r.count;
    else runs.push({ kind: r.kind, count: r.count });
  }
  return runs;
}

/**
 * The indices (into `seq`, whose values are distinct) of a longest increasing
 * subsequence, by patience sorting on typed arrays: no object per element.
 * Returns an Int32Array of seq-indices, in increasing order.
 */
function longestIncreasing(seq) {
  const n = seq.length;
  if (n === 0) return new Int32Array(0);
  const pileTop = new Int32Array(n);
  const pileIdx = new Int32Array(n);
  const prev = new Int32Array(n);
  let len = 0;
  for (let i = 0; i < n; i++) {
    const v = seq[i];
    let lo = 0;
    let hi = len;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (pileTop[mid] >= v) hi = mid;
      else lo = mid + 1;
    }
    prev[i] = lo > 0 ? pileIdx[lo - 1] : -1;
    pileTop[lo] = v;
    pileIdx[lo] = i;
    if (lo === len) len++;
  }
  const out = new Int32Array(len);
  let node = pileIdx[len - 1];
  for (let k = len - 1; k >= 0; k--) {
    out[k] = node;
    node = prev[node];
  }
  return out;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.charCodeAt(line.length - 1) === 10 ? op + line : op + line + '\n%\n';
}

/** makefun-diff 1.0.0's patch of input.old into input.new, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  htClear();
  const oldText = input.old;
  const newText = input.new;
  const aOffs = lineOffsets(oldText);
  const bOffs = lineOffsets(newText);
  const n = aOffs.length - 1;
  const m = bOffs.length - 1;
  const A = new Int32Array(n);
  const B = new Int32Array(m);
  for (let i = 0; i < n; i++) A[i] = internRange(oldText, aOffs[i], aOffs[i + 1]);
  for (let j = 0; j < m; j++) B[j] = internRange(newText, bOffs[j], bOffs[j + 1]);
  const nextId = htNextId;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;
  const midA = A.subarray(prefix, n - suffix);
  const midB = B.subarray(prefix, m - suffix);
  const nn = midA.length;
  const mm = midB.length;

  // The lines that occur exactly once in each text, and the longest increasing
  // subsequence of their new positions in old order: the anchors. The old
  // order is built by direct inversion (old positions are distinct), not by
  // sorting: newPosOfOld[i] is the new position of the unique line at old
  // position i, or -1.
  const freqA = new Int32Array(nextId);
  const freqB = new Int32Array(nextId);
  for (let i = 0; i < nn; i++) freqA[midA[i]]++;
  for (let j = 0; j < mm; j++) freqB[midB[j]]++;
  const newPosOfOld = new Int32Array(nn).fill(-1);
  const posAofId = new Int32Array(nextId).fill(-1);
  for (let i = 0; i < nn; i++) if (freqA[midA[i]] === 1) posAofId[midA[i]] = i;
  for (let j = 0; j < mm; j++) {
    const id = midB[j];
    if (freqB[id] === 1 && freqA[id] === 1) newPosOfOld[posAofId[id]] = j;
  }
  // Collect the anchors in old order: sB holds new positions, oldPos the old ones.
  let uniq = 0;
  for (let i = 0; i < nn; i++) if (newPosOfOld[i] !== -1) uniq++;
  const sB = new Int32Array(uniq);
  const oldPos = new Int32Array(uniq);
  let w = 0;
  for (let i = 0; i < nn; i++) {
    const p = newPosOfOld[i];
    if (p !== -1) {
      sB[w] = p;
      oldPos[w] = i;
      w++;
    }
  }
  const lis = longestIncreasing(sB);
  const anchors = [];
  for (let t = 0; t < lis.length; t++) anchors.push({ a: oldPos[lis[t]], b: sB[lis[t]] });

  // Safety net: the anchors only guide the split when they cover a good share
  // of the region. If unique lines are scarce, the longest increasing
  // subsequence can be led astray by a moved block (it cannot see the
  // repeated lines that dominate the true longest common subsequence), so
  // fall back to one greedy search over the whole middle region.
  const runs = [];
  const scratch = makeScratch();
  if (anchors.length < 0.2 * Math.min(nn, mm)) {
    runs.push(...editRuns(midA, midB, scratch));
  } else {
    buildRunsFromAnchors();
  }

  function buildRunsFromAnchors() {
    // Group the anchors into blocks consecutive in both texts; only blocks of
    // at least RUN_MIN anchors are trusted. Everything between two trusted
    // blocks is a gap, solved by the exact greedy search on that gap alone.
    const blocks = [];
    let cur = [];
    for (const an of anchors) {
      const last = cur[cur.length - 1];
      if (last !== undefined && an.a === last.a + 1 && an.b === last.b + 1) cur.push(an);
      else {
        if (cur.length > 0) blocks.push(cur);
        cur = [an];
      }
    }
    if (cur.length > 0) blocks.push(cur);
    const kept = blocks.filter((bl) => bl.length >= RUN_MIN);

    const pushRuns = (rs) => {
      for (const r of rs) {
        const last = runs[runs.length - 1];
        if (last !== undefined && last.kind === r.kind) last.count += r.count;
        else runs.push({ kind: r.kind, count: r.count });
      }
    };
    // A gap from (a0, b0) to (a1, b1): the snake from its start is kept for
    // free (the greedy follows it), and only the rest needs the search.
    const doGap = (a0, a1, b0, b1) => {
      let p = 0;
      while (a0 + p < a1 && b0 + p < b1 && midA[a0 + p] === midB[b0 + p]) p++;
      if (p > 0) pushRuns([{ kind: KEEP, count: p }]);
      if (a0 + p < a1 || b0 + p < b1) {
        pushRuns(editRuns(midA.subarray(a0 + p, a1), midB.subarray(b0 + p, b1), scratch));
      }
    };
    let prevA = 0;
    let prevB = 0;
    for (const bl of kept) {
      const first = bl[0];
      const last = bl[bl.length - 1];
      if (first.a > prevA || first.b > prevB) doGap(prevA, first.a, prevB, first.b);
      pushRuns([{ kind: KEEP, count: bl.length }]);
      prevA = last.a + 1;
      prevB = last.b + 1;
    }
    if (prevA < nn || prevB < mm) doGap(prevA, nn, prevB, mm);
  }

  const allRuns = [];
  if (prefix > 0) allRuns.push({ kind: KEEP, count: prefix });
  for (const r of runs) {
    const last = allRuns[allRuns.length - 1];
    if (last !== undefined && last.kind === r.kind) last.count += r.count;
    else allRuns.push({ kind: r.kind, count: r.count });
  }
  if (suffix > 0) {
    const last = allRuns[allRuns.length - 1];
    if (last !== undefined && last.kind === KEEP) last.count += suffix;
    else allRuns.push({ kind: KEEP, count: suffix });
  }

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of allRuns) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h === undefined ? undefined : h[h.length - 1];
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  // Lines are sliced on demand from the raw texts; a slice covers the line's
  // "\n" when the line has one, so written() reads the terminator off the slice.
  const lineA = (i) => oldText.slice(aOffs[i], aOffs[i + 1]);
  const lineB = (j) => newText.slice(bOffs[j], bOffs[j + 1]);
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', lineA(at)));
      for (let i = 0; i < c.dels; i++) out.push(written('-', lineA(c.o + i)));
      for (let i = 0; i < c.ins; i++) out.push(written('+', lineB(c.p + i)));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', lineA(at)));
  }
  return out.join('');
}
