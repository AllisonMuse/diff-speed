// diff.ts — AssemblyScript port of v3 solve.js (byte-oriented, ASCII fast path).
//
// The entrypoint main.ts passes each case's { old, new } as raw bytes (UTF-16
// code units for ASCII text are the bytes themselves) and reads the patch back
// as bytes. The algorithm is v3's block-LIS hybrid, ported line for line:
// lines cut after every "\n"; common prefix, then common suffix; the middle
// split on trusted anchor runs (LIS of lines occurring exactly once in each
// text, runs of >= 4); each gap solved by the exact greedy Myers search with
// the reference's tie-break (deletion wins ties, no edge pruning, full
// snake); patch built with 3 kept lines of context, hunks at most 6 kept
// lines apart. The only deliberate difference from v3: the interning hash
// mixes the line's first/last 8 bytes and its length instead of FNV-1a
// over 4-byte words (a hash only buckets lines; equality is always the
// exact range comparison, so any hash is correct), and the Myers "no path"
// sentinel is 0xFEFEFEFE so rows can be filled with memory.fill.
//
// Memory: everything lives in the module's linear memory. allocBuf(n) hands
// JS a fresh n-byte buffer (an ArrayBuffer) to write a text into. Internal
// buffers are module-level and reused across cases, growing as needed.
// No closures, no strings, no GC-managed objects in the hot code (runtime
// stub); hot loops use raw load/store.
//
// Build: asc diff.ts --outFile diff.wasm --optimize --runtime stub

// ---------------------------------------------------------------- constants
const KEEP: i32 = 0;
const DELETE: i32 = 1;
const INSERT: i32 = 2;
const CONTEXT: i32 = 3;
const RUN_MIN: i32 = 4;
/** Myers "no path" sentinel: every byte 0xFE, so a row fills with memory.fill. */
const NO: i32 = -16843010; // 0xFEFEFEFE

function minI(a: i32, b: i32): i32 {
  return a < b ? a : b;
}

// ---------------------------------------------------------------- allocation
/** A fresh n-byte buffer for JS to write a text into; returns its pointer. */
export function allocBuf(nBytes: i32): i32 {
  return changetype<i32>(new ArrayBuffer(nBytes));
}

function newI32Array(n: i32): i32 {
  // dataStart: the backing buffer's data pointer (changetype on a typed
  // array would give the view object's address, not its data).
  return <i32>new Int32Array(n).dataStart;
}
function newU8Array(n: i32): i32 {
  return <i32>new Uint8Array(n).dataStart;
}

// ---------------------------------------------------------------- output
let outBuf: i32 = 0;
let outLen: i32 = 0;
let outCap: i32 = 0;

function outEnsure(extra: i32): void {
  if (outLen + extra > outCap) {
    let cap: i32 = outCap === 0 ? 1 << 20 : outCap;
    while (cap < outLen + extra) cap *= 2;
    const nb: i32 = newU8Array(cap);
    if (outLen > 0) memory.copy(nb, outBuf, outLen);
    outBuf = nb;
    outCap = cap;
  }
}

function outByte(b: i32): void {
  outEnsure(1);
  store<u8>(outBuf + outLen, b);
  outLen++;
}

function outBytes(src: i32, n: i32): void {
  if (n === 0) return;
  outEnsure(n);
  memory.copy(outBuf + outLen, src, n);
  outLen += n;
}

/** The ASCII bytes of a short literal (written as a string literal in code). */
function outLit(s: string): void {
  for (let i: i32 = 0; i < s.length; i++) outByte(s.charCodeAt(i));
}

function outInt(n: i32): void {
  // Decimal, non-negative; digits via a 16-byte scratch area.
  const tmp: i32 = outTmp;
  let i: i32 = 16;
  if (n === 0) {
    outByte(48);
    return;
  }
  let v: i32 = n;
  while (v > 0) {
    i--;
    store<u8>(tmp + i, 48 + (v % 10));
    v = v / 10;
  }
  outBytes(tmp + i, 16 - i);
}

const outTmp: i32 = changetype<i32>(new ArrayBuffer(16));

// ---------------------------------------------------------------- interning
// A hash table of line ranges, built over the two texts of one case.
// One packed 24-byte slot: i32 start, i32 end, i32 hash, i32 id,
// i32 text pointer; id = -1 marks an empty slot. A probe touches one
// cache line (a 64 B line holds ~2.7 slots) instead of five separate
// 1 MB arrays. NOTE: (start,end) is a position inside ONE text buffer,
// never a content identity — two texts hold the same line at different
// offsets, so a hit is decided by the hash plus an exact byte comparison
// through the stored text pointer, never by comparing (start,end).
const HT_BITS: i32 = 17;
const HT_SIZE: i32 = 1 << HT_BITS;
const HT_MASK: i32 = HT_SIZE - 1;
const HT_SLOT: i32 = 24;
let htTab: i32 = 0;
let htCount: i32 = 0;
let htNextId: i32 = 0;

function htInit(): void {
  if (htTab !== 0) return;
  htTab = newU8Array(HT_SIZE * HT_SLOT);
  // Fill the whole table with 0xFF: every slot's id becomes -1 (empty).
  memory.fill(htTab, 0xff, HT_SIZE * HT_SLOT);
}

function htClear(): void {
  // Reset ids to -1: the id field is at slot offset 12.
  for (let i: i32 = 0; i < HT_SIZE; i++) {
    store<i32>(htTab + i * HT_SLOT + 12, -1);
  }
  htCount = 0;
  htNextId = 0;
}

/** Fast line hash: first/last 8 bytes + length, mixed. */
function hashRange(text: i32, s: i32, e: i32): u32 {
  const len: i32 = e - s;
  let h: u64 = <u64>len * 0x9e3779b97f4a7c15;
  if (len >= 8) {
    h ^= load<u64>(text + s);
    h ^= load<u64>(text + e - 8);
  } else if (len > 0) {
    let v: u64 = 0;
    for (let i: i32 = 0; i < len; i++) {
      v = (v << 8) | <u64>load<u8>(text + s + i);
    }
    h ^= v;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccd;
  h ^= h >> 33;
  return <u32>h;
}

function rangesEqual(t1: i32, s1: i32, e1: i32, t2: i32, s2: i32, e2: i32): bool {
  if (e1 - s1 !== e2 - s2) return false;
  const len: i32 = e1 - s1;
  let i: i32 = 0;
  while (i + 4 <= len) {
    if (load<u32>(t1 + s1 + i) !== load<u32>(t2 + s2 + i)) return false;
    i += 4;
  }
  while (i < len) {
    if (load<u8>(t1 + s1 + i) !== load<u8>(t2 + s2 + i)) return false;
    i++;
  }
  return true;
}

function internRange(text: i32, s: i32, e: i32): i32 {
  const h: u32 = hashRange(text, s, e);
  let slot: i32 = <i32>(h & <u32>HT_MASK);
  for (;;) {
    const base: i32 = htTab + slot * HT_SLOT;
    const id: i32 = load<i32>(base + 12);
    if (id === -1) {
      if (htCount >= (HT_SIZE * 3) / 4) throw new Error("htGrow: table full");
      store<i32>(base, s);
      store<i32>(base + 4, e);
      store<i32>(base + 8, <i32>h);
      store<i32>(base + 12, htNextId);
      store<i32>(base + 16, text);
      htCount++;
      return htNextId++;
    }
    if (
      load<i32>(base + 8) === <i32>h &&
      rangesEqual(
        load<i32>(base + 16),
        load<i32>(base),
        load<i32>(base + 4),
        text,
        s,
        e
      )
    ) {
      return id;
    }
    slot = (slot + 1) & HT_MASK;
  }
  return -1; // unreachable: the loop only exits via return
}

// ---------------------------------------------------------------- line offsets
// Two reusable offset buffers (one per text): offs[i] is line i's start,
// offs[n] is the text length. Grown by doubling, like v3.
let offsACap: i32 = 0;
let offsBCap: i32 = 0;
let offsA: i32 = 0;
let offsB: i32 = 0;

function offsEnsure(which: i32, need: i32): i32 {
  if (which === 0) {
    if (need > offsACap) {
      let cap: i32 = offsACap === 0 ? 4096 : offsACap;
      while (cap < need) cap *= 2;
      const nb: i32 = newI32Array(cap);
      if (offsACap > 0) memory.copy(nb, offsA, offsACap * 4);
      offsA = nb;
      offsACap = cap;
    }
    return offsA;
  } else {
    if (need > offsBCap) {
      let cap: i32 = offsBCap === 0 ? 4096 : offsBCap;
      while (cap < need) cap *= 2;
      const nb: i32 = newI32Array(cap);
      if (offsBCap > 0) memory.copy(nb, offsB, offsBCap * 4);
      offsB = nb;
      offsBCap = cap;
    }
    return offsB;
  }
}

/** Line starts of text[0, len) into the offsets buffer `which`; returns the line count. */
function lineOffsets(text: i32, len: i32, which: i32): i32 {
  let buf: i32 = offsEnsure(which, 4096);
  let cap: i32 = which === 0 ? offsACap : offsBCap;
  let w: i32 = 0;
  let start: i32 = 0;
  for (;;) {
    // Find the next '\n' at or after start.
    let cut: i32 = -1;
    for (let i: i32 = start; i < len; i++) {
      if (load<u8>(text + i) === 10) {
        cut = i;
        break;
      }
    }
    if (cut === -1) break;
    if (w === cap) {
      buf = offsEnsure(which, cap * 2 + 1);
      cap = which === 0 ? offsACap : offsBCap;
    }
    store<i32>(buf + w * 4, start);
    w++;
    start = cut + 1;
  }
  if (start < len) {
    if (w === cap) {
      buf = offsEnsure(which, cap * 2 + 1);
      cap = which === 0 ? offsACap : offsBCap;
    }
    store<i32>(buf + w * 4, start);
    w++;
  }
  if (w === cap) {
    buf = offsEnsure(which, cap * 2 + 1);
  }
  store<i32>(buf + w * 4, len);
  return w;
}

// ---------------------------------------------------------------- Myers scratch
let scrBuf: i32 = 0;
let scrCap: i32 = 0;
let scrOff: i32 = 0;
let scrOffCap: i32 = 0;

function scratchEnsure(need: i32, rows: i32, used: i32): void {
  if (need > scrCap) {
    let cap: i32 = scrCap === 0 ? 256 : scrCap;
    while (cap < need) cap *= 2;
    const nb: i32 = newI32Array(cap);
    if (used > 0) memory.copy(nb, scrBuf, used * 4);
    scrBuf = nb;
    scrCap = cap;
  }
  if (rows > scrOffCap) {
    let cap: i32 = scrOffCap === 0 ? 64 : scrOffCap;
    while (cap < rows) cap *= 2;
    const nb: i32 = newI32Array(cap);
    if (scrOffCap > 0) memory.copy(nb, scrOff, scrOffCap * 4);
    scrOff = nb;
    scrOffCap = cap;
  }
}

// ---------------------------------------------------------------- runs
// The middle region's edit runs, as parallel (kind, count) arrays.
let runsKind: i32 = 0;
let runsCnt: i32 = 0;
let runsLen: i32 = 0;
let runsCap: i32 = 0;

function runsEnsure(): void {
  if (runsLen === runsCap) {
    const cap: i32 = runsCap === 0 ? 64 : runsCap * 2;
    const nk: i32 = newI32Array(cap);
    const nc: i32 = newI32Array(cap);
    if (runsLen > 0) {
      memory.copy(nk, runsKind, runsLen * 4);
      memory.copy(nc, runsCnt, runsLen * 4);
    }
    runsKind = nk;
    runsCnt = nc;
    runsCap = cap;
  }
}

function pushRun(kind: i32, count: i32): void {
  if (count === 0) return;
  if (runsLen > 0 && load<i32>(runsKind + (runsLen - 1) * 4) === kind) {
    store<i32>(
      runsCnt + (runsLen - 1) * 4,
      load<i32>(runsCnt + (runsLen - 1) * 4) + count
    );
    return;
  }
  runsEnsure();
  store<i32>(runsKind + runsLen * 4, kind);
  store<i32>(runsCnt + runsLen * 4, count);
  runsLen++;
}

// Temporary reverse-run buffer for the Myers backtrack.
let revKind: i32 = 0;
let revCnt: i32 = 0;
let revCap: i32 = 0;

function revEnsure(n: i32): void {
  if (n > revCap) {
    let cap: i32 = revCap === 0 ? 64 : revCap;
    while (cap < n) cap *= 2;
    revKind = newI32Array(cap);
    revCnt = newI32Array(cap);
    revCap = cap;
  }
}

/**
 * The edit runs of id-array A[0, n) into B[0, m), appended to the global
 * runs (merged). Faithful port of v3's editRuns: greedy search, deletion
 * winning ties, no edge pruning, full snake; backtrack with the same
 * tie-break. A/B are pointers to i32 id arrays.
 */
function editRuns(aPtr: i32, n: i32, bPtr: i32, m: i32): void {
  if (n === 0 && m === 0) return;
  if (scrBuf === 0) {
    scrBuf = newI32Array(256);
    scrCap = 256;
    scrOff = newI32Array(64);
    scrOffCap = 64;
  }
  const buf0: i32 = scrBuf;
  const off0: i32 = scrOff;
  let buf: i32 = buf0;
  let off: i32 = off0;
  store<i32>(off, 0);
  let total: i32 = 5;
  memory.fill(buf, 0xfe, 5 * 4);
  let x: i32 = -1;
  let y: i32 = -1;
  while (
    x + 1 < n &&
    y + 1 < m &&
    load<i32>(aPtr + (x + 1) * 4) === load<i32>(bPtr + (y + 1) * 4)
  ) {
    x++;
    y++;
  }
  store<i32>(buf + 2 * 4, x);
  if (x + 1 >= n && y + 1 >= m) {
    if (x >= 0) pushRun(KEEP, x + 1);
    return;
  }
  let D: i32 = -1;
  let K: i32 = 0;
  const maxD: i32 = n + m;
  let d: i32 = 1;
  let found: bool = false;
  while (d <= maxD && !found) {
    const need: i32 = total + 2 * d + 5;
    if (need > scrCap || d + 1 > scrOffCap) {
      scratchEnsure(need, d + 1, total);
      buf = scrBuf;
      off = scrOff;
    }
    const prevOff: i32 = load<i32>(off + (d - 1) * 4);
    const curOff: i32 = total;
    store<i32>(off + d * 4, curOff);
    total += 2 * d + 5;
    memory.fill(buf + curOff * 4, 0xfe, (2 * d + 5) * 4);
    let prevAdd: i32 = NO;
    let j: i32 = 0;
    let k: i32 = -d;
    while (j <= 2 * d) {
      const xDel: i32 = prevAdd;
      const xIns: i32 = load<i32>(buf + (prevOff + j + 2) * 4);
      prevAdd = xIns;
      const canRemove: bool = xDel !== NO && xDel + 1 < n;
      const canAdd: bool = xIns !== NO && xIns - k < m;
      if (canRemove || canAdd) {
        let xx: i32 = canRemove ? xDel + 1 : NO;
        if (canAdd && xIns > xx) xx = xIns;
        let yy: i32 = xx - k;
        while (
          xx + 1 < n &&
          yy + 1 < m &&
          load<i32>(aPtr + (xx + 1) * 4) === load<i32>(bPtr + (yy + 1) * 4)
        ) {
          xx++;
          yy++;
        }
        store<i32>(buf + (curOff + j + 2) * 4, xx);
        if (xx === n - 1 && yy === m - 1) {
          D = d;
          K = k;
          found = true;
          break;
        }
      }
      j += 2;
      k += 2;
    }
    d++;
  }
  if (D < 0) throw new Error("makefun-diff: the search ended without reaching both ends");
  buf = scrBuf;
  off = scrOff;
  // Backtrack: rev runs in reverse order, then merge forward into the runs.
  revEnsure(D * 2 + 2);
  let revLen: i32 = 0;
  let kk: i32 = K;
  for (let dd: i32 = D; dd >= 1; dd--) {
    const xEnd: i32 = load<i32>(buf + (load<i32>(off + dd * 4) + kk + dd + 2) * 4);
    const prevOff: i32 = load<i32>(off + (dd - 1) * 4);
    const xd: i32 = load<i32>(buf + (prevOff + kk + dd) * 4);
    const xi: i32 = load<i32>(buf + (prevOff + kk + dd + 2) * 4);
    const canRemove: bool = xd !== NO && xd + 1 < n;
    const canAdd: bool = xi !== NO && xi - kk < m;
    const byDel: i32 = canRemove ? xd + 1 : NO;
    const byIns: i32 = canAdd ? xi : NO;
    let xStart: i32;
    let kind: i32;
    if (byDel >= byIns) {
      xStart = byDel;
      kind = DELETE;
      kk = kk - 1;
    } else {
      xStart = byIns;
      kind = INSERT;
      kk = kk + 1;
    }
    if (xEnd > xStart) {
      store<i32>(revKind + revLen * 4, KEEP);
      store<i32>(revCnt + revLen * 4, xEnd - xStart);
      revLen++;
    }
    store<i32>(revKind + revLen * 4, kind);
    store<i32>(revCnt + revLen * 4, 1);
    revLen++;
  }
  const x0: i32 = load<i32>(buf + 2 * 4);
  if (x0 >= 0) {
    store<i32>(revKind + revLen * 4, KEEP);
    store<i32>(revCnt + revLen * 4, x0 + 1);
    revLen++;
  }
  for (let i: i32 = revLen - 1; i >= 0; i--) {
    pushRun(load<i32>(revKind + i * 4), load<i32>(revCnt + i * 4));
  }
}

// ---------------------------------------------------------------- LIS
let lisOut: i32 = 0;
let lisCap: i32 = 0;

/** LIS of seq[0, n) (distinct values); writes seq-indices into lisOut, returns its length. */
function longestIncreasing(seq: i32, n: i32): i32 {
  if (n === 0) return 0;
  if (n > lisCap) {
    let cap: i32 = lisCap === 0 ? 64 : lisCap;
    while (cap < n) cap *= 2;
    lisOut = newI32Array(cap);
    lisCap = cap;
  }
  const pileTop: i32 = newI32Array(n);
  const pileIdx: i32 = newI32Array(n);
  const prev: i32 = newI32Array(n);
  let len: i32 = 0;
  for (let i: i32 = 0; i < n; i++) {
    const v: i32 = load<i32>(seq + i * 4);
    let lo: i32 = 0;
    let hi: i32 = len;
    while (lo < hi) {
      const mid: i32 = (lo + hi) >> 1;
      if (load<i32>(pileTop + mid * 4) >= v) hi = mid;
      else lo = mid + 1;
    }
    store<i32>(prev + i * 4, lo > 0 ? load<i32>(pileIdx + (lo - 1) * 4) : -1);
    store<i32>(pileTop + lo * 4, v);
    store<i32>(pileIdx + lo * 4, i);
    if (lo === len) len++;
  }
  let node: i32 = load<i32>(pileIdx + (len - 1) * 4);
  for (let k: i32 = len - 1; k >= 0; k--) {
    store<i32>(lisOut + k * 4, node);
    node = load<i32>(prev + node * 4);
  }
  return len;
}

// ---------------------------------------------------------------- run state
let gOld: i32 = 0;
let gOldLen: i32 = 0;
let gNew: i32 = 0;
let gNewLen: i32 = 0;
let gA: i32 = 0;
let gB: i32 = 0;
let gN: i32 = 0;
let gM: i32 = 0;
let gPrefix: i32 = 0;
let gSuffix: i32 = 0;
let gMidA: i32 = 0;
let gMidALen: i32 = 0;
let gMidB: i32 = 0;
let gMidBLen: i32 = 0;

// Anchors as parallel arrays (old pos, new pos).
let ancA: i32 = 0;
let ancB: i32 = 0;
let ancLen: i32 = 0;

// Kept blocks as (startA, startB, len) triples.
let blkA: i32 = 0;
let blkB: i32 = 0;
let blkLen: i32 = 0;
let blkCount: i32 = 0;

let gPrevA: i32 = 0;
let gPrevB: i32 = 0;

// All-runs arrays (prefix + middle + suffix).
let allKind: i32 = 0;
let allCnt: i32 = 0;
let allLen: i32 = 0;
let allCap: i32 = 0;

function allEnsure(): void {
  if (allLen === allCap) {
    const cap: i32 = allCap === 0 ? 64 : allCap * 2;
    const nk: i32 = newI32Array(cap);
    const nc: i32 = newI32Array(cap);
    if (allLen > 0) {
      memory.copy(nk, allKind, allLen * 4);
      memory.copy(nc, allCnt, allLen * 4);
    }
    allKind = nk;
    allCnt = nc;
    allCap = cap;
  }
}

function allPush(kind: i32, count: i32): void {
  if (count === 0) return;
  if (allLen > 0 && load<i32>(allKind + (allLen - 1) * 4) === kind) {
    store<i32>(
      allCnt + (allLen - 1) * 4,
      load<i32>(allCnt + (allLen - 1) * 4) + count
    );
    return;
  }
  allEnsure();
  store<i32>(allKind + allLen * 4, kind);
  store<i32>(allCnt + allLen * 4, count);
  allLen++;
}

function doGap(a0: i32, a1: i32, b0: i32, b1: i32): void {
  let p: i32 = 0;
  while (
    a0 + p < a1 &&
    b0 + p < b1 &&
    load<i32>(gMidA + (a0 + p) * 4) === load<i32>(gMidB + (b0 + p) * 4)
  ) {
    p++;
  }
  if (p > 0) pushRun(KEEP, p);
  if (a0 + p < a1 || b0 + p < b1) {
    editRuns(gMidA + (a0 + p) * 4, a1 - (a0 + p), gMidB + (b0 + p) * 4, b1 - (b0 + p));
  }
}

function buildRunsFromAnchors(): void {
  // Group anchors into blocks consecutive in both texts.
  blkCount = 0;
  let curA: i32 = 0;
  let curB: i32 = 0;
  let curLen: i32 = 0;
  for (let t: i32 = 0; t < ancLen; t++) {
    const a: i32 = load<i32>(ancA + t * 4);
    const b: i32 = load<i32>(ancB + t * 4);
    if (curLen > 0 && a === curA + curLen && b === curB + curLen) {
      curLen++;
    } else {
      if (curLen > 0) {
        store<i32>(blkA + blkCount * 4, curA);
        store<i32>(blkB + blkCount * 4, curB);
        store<i32>(blkLen + blkCount * 4, curLen);
        blkCount++;
      }
      curA = a;
      curB = b;
      curLen = 1;
    }
  }
  if (curLen > 0) {
    store<i32>(blkA + blkCount * 4, curA);
    store<i32>(blkB + blkCount * 4, curB);
    store<i32>(blkLen + blkCount * 4, curLen);
    blkCount++;
  }
  gPrevA = 0;
  gPrevB = 0;
  for (let bi: i32 = 0; bi < blkCount; bi++) {
    if (load<i32>(blkLen + bi * 4) < RUN_MIN) continue;
    const firstA: i32 = load<i32>(blkA + bi * 4);
    const firstB: i32 = load<i32>(blkB + bi * 4);
    const bl: i32 = load<i32>(blkLen + bi * 4);
    const lastA: i32 = firstA + bl - 1;
    const lastB: i32 = firstB + bl - 1;
    if (firstA > gPrevA || firstB > gPrevB) doGap(gPrevA, firstA, gPrevB, firstB);
    pushRun(KEEP, bl);
    gPrevA = lastA + 1;
    gPrevB = lastB + 1;
  }
  if (gPrevA < gMidALen || gPrevB < gMidBLen) doGap(gPrevA, gMidALen, gPrevB, gMidBLen);
}

// One patch line: op + the line's bytes; a line with no trailing '\n'
// is written with one and followed by a '%' line.
function written(op: i32, linePtr: i32, lineLen: i32): void {
  outByte(op);
  outBytes(linePtr, lineLen);
  if (lineLen === 0 || load<u8>(linePtr + lineLen - 1) !== 10) {
    outByte(10);
    outByte(37); // '%'
    outByte(10);
  }
}

/** The patch of old[0, oldLen) into new[0, newLen); returns the output pointer. */
export function runCase(oldPtr: i32, oldLen: i32, newPtr: i32, newLen: i32): i32 {
  htInit();
  htClear();
  gOld = oldPtr;
  gOldLen = oldLen;
  gNew = newPtr;
  gNewLen = newLen;
  outLen = 0;
  runsLen = 0;
  allLen = 0;

  const n: i32 = lineOffsets(gOld, gOldLen, 0);
  const m: i32 = lineOffsets(gNew, gNewLen, 1);
  gN = n;
  gM = m;
  const aOffs: i32 = offsA;
  const bOffs: i32 = offsB;
  gA = newI32Array(n > 0 ? n : 1);
  gB = newI32Array(m > 0 ? m : 1);
  for (let i: i32 = 0; i < n; i++) {
    store<i32>(
      gA + i * 4,
      internRange(gOld, load<i32>(aOffs + i * 4), load<i32>(aOffs + (i + 1) * 4))
    );
  }
  for (let j: i32 = 0; j < m; j++) {
    store<i32>(
      gB + j * 4,
      internRange(gNew, load<i32>(bOffs + j * 4), load<i32>(bOffs + (j + 1) * 4))
    );
  }
  const nextId: i32 = htNextId;

  let prefix: i32 = 0;
  while (
    prefix < n &&
    prefix < m &&
    load<i32>(gA + prefix * 4) === load<i32>(gB + prefix * 4)
  ) {
    prefix++;
  }
  let suffix: i32 = 0;
  while (
    suffix < n - prefix &&
    suffix < m - prefix &&
    load<i32>(gA + (n - 1 - suffix) * 4) === load<i32>(gB + (m - 1 - suffix) * 4)
  ) {
    suffix++;
  }
  gPrefix = prefix;
  gSuffix = suffix;
  gMidA = gA + prefix * 4;
  gMidALen = n - prefix - suffix;
  gMidB = gB + prefix * 4;
  gMidBLen = m - prefix - suffix;
  const nn: i32 = gMidALen;
  const mm: i32 = gMidBLen;

  // Unique lines and their LIS: the anchors.
  const freqA: i32 = newI32Array(nextId > 0 ? nextId : 1);
  const freqB: i32 = newI32Array(nextId > 0 ? nextId : 1);
  for (let i: i32 = 0; i < nn; i++) {
    const id: i32 = load<i32>(gMidA + i * 4);
    store<i32>(freqA + id * 4, load<i32>(freqA + id * 4) + 1);
  }
  for (let j: i32 = 0; j < mm; j++) {
    const id: i32 = load<i32>(gMidB + j * 4);
    store<i32>(freqB + id * 4, load<i32>(freqB + id * 4) + 1);
  }
  const newPosOfOld: i32 = newI32Array(nn > 0 ? nn : 1);
  const posAofId: i32 = newI32Array(nextId > 0 ? nextId : 1);
  for (let i: i32 = 0; i < nn; i++) store<i32>(newPosOfOld + i * 4, -1);
  for (let i: i32 = 0; i < nextId; i++) store<i32>(posAofId + i * 4, -1);
  for (let i: i32 = 0; i < nn; i++) {
    const id: i32 = load<i32>(gMidA + i * 4);
    if (load<i32>(freqA + id * 4) === 1) store<i32>(posAofId + id * 4, i);
  }
  for (let j: i32 = 0; j < mm; j++) {
    const id: i32 = load<i32>(gMidB + j * 4);
    if (load<i32>(freqB + id * 4) === 1 && load<i32>(freqA + id * 4) === 1) {
      store<i32>(newPosOfOld + load<i32>(posAofId + id * 4) * 4, j);
    }
  }
  let uniq: i32 = 0;
  for (let i: i32 = 0; i < nn; i++) {
    if (load<i32>(newPosOfOld + i * 4) !== -1) uniq++;
  }
  const sB: i32 = newI32Array(uniq > 0 ? uniq : 1);
  const oldPos: i32 = newI32Array(uniq > 0 ? uniq : 1);
  let w: i32 = 0;
  for (let i: i32 = 0; i < nn; i++) {
    const p: i32 = load<i32>(newPosOfOld + i * 4);
    if (p !== -1) {
      store<i32>(sB + w * 4, p);
      store<i32>(oldPos + w * 4, i);
      w++;
    }
  }
  const lisLen: i32 = longestIncreasing(sB, uniq);
  ancA = newI32Array(lisLen > 0 ? lisLen : 1);
  ancB = newI32Array(lisLen > 0 ? lisLen : 1);
  ancLen = lisLen;
  for (let t: i32 = 0; t < lisLen; t++) {
    const idx: i32 = load<i32>(lisOut + t * 4);
    store<i32>(ancA + t * 4, load<i32>(oldPos + idx * 4));
    store<i32>(ancB + t * 4, load<i32>(sB + idx * 4));
  }
  blkA = newI32Array(ancLen > 0 ? ancLen : 1);
  blkB = newI32Array(ancLen > 0 ? ancLen : 1);
  blkLen = newI32Array(ancLen > 0 ? ancLen : 1);

  // Safety net: anchors guide the split only when they cover a good share.
  if (ancLen * 5 < minI(nn, mm)) {
    editRuns(gMidA, nn, gMidB, mm);
  } else {
    buildRunsFromAnchors();
  }

  // All runs: prefix + middle + suffix.
  if (prefix > 0) allPush(KEEP, prefix);
  for (let i: i32 = 0; i < runsLen; i++) {
    allPush(load<i32>(runsKind + i * 4), load<i32>(runsCnt + i * 4));
  }
  if (suffix > 0) allPush(KEEP, suffix);

  // Change runs: stretches of deletions/insertions between kept lines.
  const chO: i32 = newI32Array(allLen > 0 ? allLen : 1);
  const chP: i32 = newI32Array(allLen > 0 ? allLen : 1);
  const chDels: i32 = newI32Array(allLen > 0 ? allLen : 1);
  const chIns: i32 = newI32Array(allLen > 0 ? allLen : 1);
  let chLen: i32 = 0;
  let o: i32 = 0;
  let p: i32 = 0;
  let deleted: i32 = 0;
  let inserted: i32 = 0;
  for (let i: i32 = 0; i < allLen; i++) {
    const kind: i32 = load<i32>(allKind + i * 4);
    const count: i32 = load<i32>(allCnt + i * 4);
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    if (
      chLen === 0 ||
      load<i32>(chO + (chLen - 1) * 4) + load<i32>(chDels + (chLen - 1) * 4) !== o ||
      load<i32>(chP + (chLen - 1) * 4) + load<i32>(chIns + (chLen - 1) * 4) !== p
    ) {
      store<i32>(chO + chLen * 4, o);
      store<i32>(chP + chLen * 4, p);
      store<i32>(chDels + chLen * 4, 0);
      store<i32>(chIns + chLen * 4, 0);
      chLen++;
    }
    if (kind === DELETE) {
      store<i32>(chDels + (chLen - 1) * 4, load<i32>(chDels + (chLen - 1) * 4) + count);
      o += count;
      deleted += count;
    } else {
      store<i32>(chIns + (chLen - 1) * 4, load<i32>(chIns + (chLen - 1) * 4) + count);
      p += count;
      inserted += count;
    }
  }

  // Hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hkStart: i32 = newI32Array(chLen > 0 ? chLen : 1);
  const hkEnd: i32 = newI32Array(chLen > 0 ? chLen : 1);
  let hkLen: i32 = 0;
  for (let ci: i32 = 0; ci < chLen; ci++) {
    if (hkLen > 0) {
      const prev: i32 = load<i32>(hkEnd + (hkLen - 1) * 4);
      if (
        load<i32>(chO + ci * 4) -
          (load<i32>(chO + prev * 4) + load<i32>(chDels + prev * 4)) <=
        2 * CONTEXT
      ) {
        store<i32>(hkEnd + (hkLen - 1) * 4, ci);
        continue;
      }
    }
    store<i32>(hkStart + hkLen * 4, ci);
    store<i32>(hkEnd + hkLen * 4, ci);
    hkLen++;
  }

  // The patch.
  outLen = 0;
  outLit("makefun-diff/1 old=");
  outInt(n);
  outLit(" new=");
  outInt(m);
  outLit(" hunks=");
  outInt(hkLen);
  outLit(" deleted=");
  outInt(deleted);
  outLit(" inserted=");
  outInt(inserted);
  outByte(10);
  for (let hi: i32 = 0; hi < hkLen; hi++) {
    const first: i32 = load<i32>(hkStart + hi * 4);
    const last: i32 = load<i32>(hkEnd + hi * 4);
    const oldStart: i32 = load<i32>(chO + first * 4) - CONTEXT;
    const os: i32 = oldStart < 0 ? 0 : oldStart;
    const newStart: i32 =
      load<i32>(chP + first * 4) - (load<i32>(chO + first * 4) - os);
    let after: i32 = CONTEXT;
    const rem: i32 = n - (load<i32>(chO + last * 4) + load<i32>(chDels + last * 4));
    if (rem < after) after = rem;
    const oldEnd: i32 = load<i32>(chO + last * 4) + load<i32>(chDels + last * 4) + after;
    const newEnd: i32 = load<i32>(chP + last * 4) + load<i32>(chIns + last * 4) + after;
    outByte(64); // '@'
    outByte(32);
    outInt(os + 1);
    outByte(32);
    outInt(oldEnd - os);
    outByte(32);
    outInt(newStart + 1);
    outByte(32);
    outInt(newEnd - newStart);
    outByte(10);
    let at: i32 = os;
    for (let ci: i32 = first; ci <= last; ci++) {
      const co: i32 = load<i32>(chO + ci * 4);
      const cp: i32 = load<i32>(chP + ci * 4);
      const cd: i32 = load<i32>(chDels + ci * 4);
      const cn: i32 = load<i32>(chIns + ci * 4);
      for (; at < co; at++) {
        written(61, gOld + load<i32>(aOffs + at * 4), load<i32>(aOffs + (at + 1) * 4) - load<i32>(aOffs + at * 4));
      }
      for (let i: i32 = 0; i < cd; i++) {
        const li: i32 = co + i;
        written(45, gOld + load<i32>(aOffs + li * 4), load<i32>(aOffs + (li + 1) * 4) - load<i32>(aOffs + li * 4));
      }
      for (let i: i32 = 0; i < cn; i++) {
        const lj: i32 = cp + i;
        written(43, gNew + load<i32>(bOffs + lj * 4), load<i32>(bOffs + (lj + 1) * 4) - load<i32>(bOffs + lj * 4));
      }
      at = co + cd;
    }
    for (; at < oldEnd; at++) {
      written(61, gOld + load<i32>(aOffs + at * 4), load<i32>(aOffs + (at + 1) * 4) - load<i32>(aOffs + at * 4));
    }
  }
  return outBuf;
}

export function getOutLen(): i32 {
  return outLen;
}
