// A faster drop-in for makefun-diff 1.0.0.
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
// Speed comes from never storing edit histories: the search keeps, per edit
// count d, only the furthest x reached on each diagonal (typed arrays), and
// the script is recovered by walking those rows back down. Lines are interned
// to integer ids once per case, so the hot loop compares ints, never strings.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;
const CONTEXT = 3;

/** Cut a text into lines (each with its "\n", the last without when the text does not end in one) and intern them. */
function tokenize(text, intern) {
  const lines = [];
  const ids = [];
  let start = 0;
  for (;;) {
    const cut = text.indexOf('\n', start);
    if (cut === -1) {
      if (start < text.length) {
        const line = text.slice(start);
        lines.push(line);
        ids.push(intern(line));
      }
      break;
    }
    const line = text.slice(start, cut + 1);
    lines.push(line);
    ids.push(intern(line));
    start = cut + 1;
  }
  return { lines, ids: Int32Array.from(ids) };
}

/**
 * The edit runs of the middle region A into B, as [{ kind, count }] in order,
 * by the greedy search: for each d, on each diagonal k, the furthest point a
 * path of d edits reaches, deletion winning ties, then the snake along equal
 * lines. The first (d, k) to reach both ends ends the search; its path is
 * recovered from the stored rows.
 */
function editRuns(A, B) {
  const n = A.length;
  const m = B.length;
  if (n === 0 && m === 0) return [];
  // Rows are stored shifted by 2 (logical diagonal index j lives at j + 2),
  // so the two guard slots at each end read as "no path" and no bounds check
  // is needed for the neighbours a diagonal reads.
  const rows = [];
  // d = 0: the snake from before both texts' first lines.
  const row0 = new Int32Array(5).fill(-2);
  let x = -1;
  let y = -1;
  while (x + 1 < n && y + 1 < m && A[x + 1] === B[y + 1]) {
    x++;
    y++;
  }
  row0[2] = x;
  rows.push(row0);
  if (x + 1 >= n && y + 1 >= m) return x >= 0 ? [{ kind: KEEP, count: x + 1 }] : [];
  let D = -1;
  let K = 0;
  const maxD = n + m;
  outer: for (let d = 1; d <= maxD; d++) {
    const prev = rows[d - 1];
    const cur = new Int32Array(2 * d + 5).fill(-2);
    // prev[j] of the last diagonal is this diagonal's deletion candidate, so
    // it rides in a register instead of being read twice.
    let prevAdd = -2;
    for (let j = 0; j <= 2 * d; j += 2) {
      const k = j - d;
      const xDel = prevAdd;
      const xIns = prev[j + 2];
      const canRemove = xDel !== -2 && xDel + 1 < n;
      const canAdd = xIns !== -2 && xIns - k < m;
      prevAdd = xIns;
      if (!canRemove && !canAdd) continue;
      const byDel = canRemove ? xDel + 1 : -2;
      const byIns = canAdd ? xIns : -2;
      let xx = byDel >= byIns ? byDel : byIns;
      let yy = xx - k;
      while (xx + 1 < n && yy + 1 < m && A[xx + 1] === B[yy + 1]) {
        xx++;
        yy++;
      }
      cur[j + 2] = xx;
      if (xx === n - 1 && yy === m - 1) {
        D = d;
        K = k;
        rows.push(cur);
        break outer;
      }
    }
    rows.push(cur);
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');
  // Walk the rows back down: at each (d, k) the snake's kept lines, then the
  // one edit the search took to get there (the same tie-break as forward).
  const rev = [];
  let k = K;
  for (let d = D; d >= 1; d--) {
    const row = rows[d];
    const xEnd = row[k + d + 2];
    const prev = rows[d - 1];
    const xDel = prev[k + d];
    const xIns = prev[k + d + 2];
    const canRemove = xDel !== -2 && xDel + 1 < n;
    const canAdd = xIns !== -2 && xIns - k < m;
    const byDel = canRemove ? xDel + 1 : -2;
    const byIns = canAdd ? xIns : -2;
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
  const x0 = rows[0][2];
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

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.charCodeAt(line.length - 1) === 10 ? op + line : op + line + '\n%\n';
}

/** makefun-diff 1.0.0's patch of input.old into input.new, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  // One intern table per case: a line's id is the same in both texts exactly when the lines are equal.
  const table = new Map();
  let nextId = 0;
  const intern = (line) => {
    let id = table.get(line);
    if (id === undefined) {
      id = nextId++;
      table.set(line, id);
    }
    return id;
  };
  const a = tokenize(input.old, intern);
  const b = tokenize(input.new, intern);
  const A = a.ids;
  const B = b.ids;
  const n = A.length;
  const m = B.length;
  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...editRuns(A.subarray(prefix, n - suffix), B.subarray(prefix, m - suffix)));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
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
  const aLines = a.lines;
  const bLines = b.lines;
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
      for (; at < c.o; at++) out.push(written('=', aLines[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', aLines[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bLines[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aLines[at]));
  }
  return out.join('');
}
