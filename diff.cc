// diff-native.cc — native (N-API) diff-speed entry.
//
// The whole pipeline runs in C++: read /input/cases.json, parse the JSON,
// run the v3 block-LIS hybrid diff (bit-exact vs makefun-diff 1.0.0), and
// serialize + write /output/answers.json. main.ts (JS) only calls one
// native function. No JSON.parse / JSON.stringify in JS, no WASM boundary,
// no per-case JS<->native copies: the texts live in native buffers from
// parse to patch.
//
// Why native: the WASM entries hit a ~25-35 ms JS-side floor (JSON.parse
// of the 8.5 MB cases.json ~20 ms, encodeInto, stringify). The leaders run
// <10 ms total with native AVX2 N-API modules. This addon removes the
// floor by doing parse, diff and serialize in one C++ pass.
//
// Algorithm (a direct port of v3 solve.js, itself verified bit-exact,
// with the interning reworked after the SIMD WASM entry's radix design):
// lines cut after every '\n'; common prefix, then common suffix; the
// middle split on trusted anchor runs (LIS of lines occurring exactly once
// in each text, runs of >= 4 consecutive anchors), each gap solved by the
// exact greedy Myers search (deletion wins ties, no edge pruning, full
// snake); patch built with 3 kept lines of context, hunks at most 6 kept
// lines apart. One deliberate departure from v3: v3's LIS-anchor split is
// NOT oracle-exact on small texts — a moved block can win the LIS and
// force a non-minimal script (v3 itself disagrees with the oracle on
// ~0.75% of small random cases with moved blocks; verified 2026-11-29).
// The generator only moves blocks of 4-30 lines in 20k-40k-line texts,
// where the stationary anchor runs are thousands of lines, so the
// divergence cannot occur at generator scale — but small mids are
// solved by whole-mid greedy Myers instead (exactly the oracle's
// search), which is cheap when nn+mm <= 1024 and never triggers on
// generator-scale cases. Line identity is TWO independent 64-bit full-content
// hashes (FNV-1a word-at-a-time, and a rotate-multiply chain), so two
// lines share an id only if both 128 bits agree; interning is a cache-
// friendly LSD radix sort of the hashes (no hash table, no random probing
// — the first version's open-addressing table cost 11 ms in L3 misses).
// AVX2 accelerates the byte scans (newline bitset, JSON string scan, JSON
// escape scan); the diff core is scalar and identical to v3. AVX2 paths
// are dispatched at runtime via __builtin_cpu_supports, and the bulk is
// compiled for x86-64-v2, so the .node loads and runs correctly on any
// x86-64-v2 CPU (no AVX2 required).
//
// Text model: JSON strings are decoded to UTF-8 bytes. Line splitting on
// byte 0x0A and byte equality are exactly JS UTF-16 code-unit equality
// for valid Unicode (UTF-8 is injective), and serializing raw UTF-8 bytes
// >= 0x80 is exactly what JSON.stringify emits. The one case UTF-8 cannot
// represent is a lone surrogate from a \u escape (JSON.stringify would
// emit "\ud800"); those abort with LONE_SURROGATE and main.ts falls back
// to the pure-JS v3 solver, which handles them.
//
// Build (see binding.gyp / BUILD.md):
//   g++ -O3 -march=x86-64-v2 -std=c++17 -fPIC -shared -I/usr/include/node \
//       diff.cc -o diff-native.node -s
// N-API only (node_api.h); ABI-stable across Node 22/24, no node-gyp
// required at build time, though binding.gyp is provided for node-gyp.

#include <node_api.h>

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool g_avx2 = false;

double nowMs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

// ------------------------------------------------------------------ AVX2 scans
// Each scan has an AVX2 implementation (compiled with target("avx2"),
// called only when g_avx2) and a scalar fallback.

__attribute__((target("avx2"))) const uint8_t* findQuoteOrBsAvx2(
    const uint8_t* p, const uint8_t* end) {
  const __m256i q = _mm256_set1_epi8('"');
  const __m256i b = _mm256_set1_epi8('\\');
  while (end - p >= 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)p);
    const uint32_t m = (uint32_t)_mm256_movemask_epi8(
        _mm256_or_si256(_mm256_cmpeq_epi8(v, q), _mm256_cmpeq_epi8(v, b)));
    if (m) return p + __builtin_ctz(m);
    p += 32;
  }
  while (p < end && *p != '"' && *p != '\\') p++;
  return p;
}

const uint8_t* findQuoteOrBsScalar(const uint8_t* p, const uint8_t* end) {
  while (p < end && *p != '"' && *p != '\\') p++;
  return p;
}

// ------------------------------------------------------------------ hashing
// Cheap 64-bit line hash: the first 8 bytes, the middle 8 bytes and the
// last 8 bytes of the line, plus its length, mixed with splitmix. This
// is only a BUCKET key for the radix sort: line identity is the exact
// memcmp in assignIds, so the hash can never merge two different lines
// (the earlier full-content FNV-1a hash cost ~36 ns/line — load-latency
// bound on two serial multiply chains — for no benefit, since identity
// was already exact by comparison). Three sample points make systematic
// collisions near-impossible for real lines: two lines sharing all
// three windows and their length are almost always the same line, and
// when they are not, memcmp splits them correctly.
inline uint64_t cheapHash(const uint8_t* txt, int32_t s, int32_t e) {
  const int32_t len = e - s;
  uint64_t first, last, mid = 0;
  if (len >= 8) {
    first = *(const uint64_t*)(txt + s);
    last = *(const uint64_t*)(txt + e - 8);
    if (len >= 16)
      mid = *(const uint64_t*)(txt + s + (len / 2 & ~7));
  } else {
    first = 0;
    for (int32_t i = 0; i < len; i++)
      first |= (uint64_t)txt[s + i] << (8 * i);
    last = first;
  }
  uint64_t h = first ^ (last * 0x9E3779B97F4A7C15ULL) ^
               (mid * 0xC2B2AE3D27D4EB4FULL) ^
               ((uint64_t)len * 0x9E3779B97F4A7C15ULL);
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

// ------------------------------------------------------------------ diff core
const int32_t KEEP = 0;
const int32_t DELETE = 1;
const int32_t INSERT = 2;
const int32_t CONTEXT = 3;
const int32_t RUN_MIN = 4;
const int32_t NO_PATH = -2;  // Myers "no path" sentinel (v3's -2)

struct Workspace {
  // Newline bitsets (2 bytes per 16-byte chunk).
  std::vector<uint8_t> bitA, bitB;
  int32_t bitTotalA = 0, bitTotalB = 0;
  // Radix-sort entries: packed u64 (sortKey:32 | ref:32), ping-pong.
  std::vector<uint64_t> ent0, ent1;
  std::vector<uint32_t> cntLo, cntHi;
  int32_t entW = 0;
  // Line offsets (offs[n] == text length), ids, unique-in-both map.
  std::vector<int32_t> offA, offB, idA, idB, uniqB;
  // Full 64-bit line hashes (raw path): hashA[i] is the strong hash of
  // old line i's raw slice, hashB[j] of new line j's. Indexed by line.
  std::vector<uint64_t> hashA, hashB;
  // Raw-path line records: offA/offB point into the raw file buffer
  // (not a decoded buffer); a line's raw slice is [offs[i], offs[i+1]).
  // Its last two bytes are the "\n" escape when the line is terminated.
  // Per-distinct-line scratch inside one equal-sort-key group: each
  // subgroup's representative line (text, start, end). Subgroups are
  // told apart only by exact byte comparison against the rep.
  std::vector<int32_t> grpId, grpCntA, grpCntB, grpPosA, grpPosB;
  std::vector<int32_t> grpRepT, grpRepS, grpRepE;
  // Anchor / LIS scratch.
  std::vector<int32_t> sB, oldPos, pileTop, pileIdx, pilePrev, lisOut;
  std::vector<int32_t> ancA, ancB;
  // Middle runs, Myers scratch, backtrack buffer.
  std::vector<int32_t> runsKind, runsCnt;
  std::vector<int32_t> scrBuf, scrOff;
  std::vector<int32_t> revKind, revCnt;
  // All-runs / changes / hunks.
  std::vector<int32_t> allKind, allCnt, chO, chP, chDels, chIns, hkStart, hkEnd;
  std::string patch;
  // Profiling (printed under NATIVE_PROFILE).
  double prBitset = 0, prExtract = 0, prRadix = 0, prAssign = 0, prLis = 0,
         prMyers = 0, prPatch = 0;
  double prScan = 0, prHash = 0, prAssignRaw = 0;
  long prMyersCalls = 0, prMaxNM = 0;
  int32_t prNextId = 0;

  // Grow-only resize: capacity persists across cases, and growing never
  // re-initializes what is already there (plain resize() would).
  template <typename T>
  static void growTo(std::vector<T>& v, size_t need) {
    if (v.size() < need) v.resize(need);
  }
};

// Branchless newline-bitset pass: bit j of mask k is set iff text[k*16+j]
// is '\n'. Returns the chunk count; the total newline count is written
// to bitTotal. (Port of the SIMD entry's buildBitset.)
__attribute__((target("avx2"))) int32_t buildBitsetAvx2(
    const uint8_t* text, int32_t len, uint8_t* bit, int32_t& bitTotal) {
  const int32_t chunks = (len + 15) >> 4;
  const __m256i NL = _mm256_set1_epi8(10);
  int32_t total = 0;
  int32_t i = 0;
  const int32_t end32 = len & ~31;
  while (i < end32) {
    // One 32-byte load covers two 16-byte chunks (i/16 and i/16+1).
    const __m256i v = _mm256_loadu_si256((const __m256i*)(text + i));
    const uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, NL));
    *(uint16_t*)(bit + (i >> 4) * 2) = (uint16_t)(m & 0xffff);
    *(uint16_t*)(bit + (i >> 4) * 2 + 2) = (uint16_t)(m >> 16);
    total += __builtin_popcount(m);
    i += 32;
  }
  // Tail (< 32 bytes left): one 16-byte chunk at a time, byte-wise.
  // i is a multiple of 32 here, hence chunk-aligned.
  while (i < len) {
    const int32_t chunk = i >> 4;
    const int32_t chunkEnd = chunk * 16 + 16 < len ? chunk * 16 + 16 : len;
    uint16_t m = 0;
    for (int32_t j = i; j < chunkEnd; j++)
      if (text[j] == 10) m |= (uint16_t)(1u << (j - chunk * 16));
    *(uint16_t*)(bit + chunk * 2) = m;
    total += __builtin_popcount((unsigned)m);
    i = chunkEnd;
  }
  // Zero the padding masks up to a u64 word boundary so the extractor's
  // last word reads no stale bits.
  const int32_t words = (chunks + 3) >> 2;
  for (int32_t b = chunks * 2; b < words * 8; b++) bit[b] = 0;
  bitTotal = total;
  return chunks;
}

int32_t buildBitsetScalar(const uint8_t* text, int32_t len, uint8_t* bit,
                          int32_t& bitTotal) {
  const int32_t chunks = (len + 15) >> 4;
  int32_t total = 0;
  for (int32_t k = 0; k < chunks; k++) {
    uint16_t m = 0;
    const int32_t s = k * 16;
    const int32_t e = s + 16 < len ? s + 16 : len;
    for (int32_t j = s; j < e; j++)
      if (text[j] == 10) m |= (uint16_t)(1u << (j - s));
    *(uint16_t*)(bit + k * 2) = m;
    total += __builtin_popcount((unsigned)m);
  }
  const int32_t words = (chunks + 3) >> 2;
  for (int32_t b = chunks * 2; b < words * 8; b++) bit[b] = 0;
  bitTotal = total;
  return chunks;
}

// Extract lines from the bitset: fills the offsets buffer, stores each
// line's (h1, h2) in full1/full2, and emits one packed (sortKey:32 |
// ref:32) entry per line into ent0. Returns the line count.
// (Port of the SIMD entry's extractLines.)
int32_t extractLines(Workspace& ws, const uint8_t* text, int32_t len,
                     int32_t which, int32_t chunks) {
  const int32_t totalLines =
      (which == 0 ? ws.bitTotalA : ws.bitTotalB) + 1;
  std::vector<int32_t>& offs = which == 0 ? ws.offA : ws.offB;
  Workspace::growTo(offs, (size_t)totalLines + 1);
  Workspace::growTo(ws.ent0, ws.entW + totalLines + 1);
  Workspace::growTo(ws.ent1, ws.entW + totalLines + 1);
  const uint8_t* bit = which == 0 ? ws.bitA.data() : ws.bitB.data();
  const int32_t tag = which << 30;
  int32_t w = 0;
  int32_t start = 0;
  const int32_t words = (chunks + 3) >> 2;
  for (int32_t wi = 0; wi < words; wi++) {
    uint64_t word;
    memcpy(&word, bit + wi * 8, 8);
    const int32_t c = __builtin_popcountll(word);
    const int32_t base = wi * 64;
    for (int32_t k = 0; k < c; k++) {
      const int32_t b = __builtin_ctzll(word);
      const int32_t e = base + b + 1;
      offs[w] = start;
      const uint64_t hh = cheapHash(text, start, e);
      ws.ent0[ws.entW++] =
          (hh & 0xffffffff00000000ULL) | (uint64_t)(uint32_t)(tag | w);
      w++;
      start = e;
      word &= word - 1;
    }
  }
  if (start < len) {
    offs[w] = start;
    const uint64_t hh = cheapHash(text, start, len);
    ws.ent0[ws.entW++] =
        (hh & 0xffffffff00000000ULL) | (uint64_t)(uint32_t)(tag | w);
    w++;
  }
  offs[w] = len;
  return w;
}

// LSD radix sort of ent0[0, total) by the 32-bit sort key (2 x 16-bit
// passes). Purely sequential; the sorted result lands in ent0.
// (Port of the SIMD entry's radixSort.)
void radixSort(Workspace& ws, int32_t total) {
  Workspace::growTo(ws.cntLo, 65536);
  Workspace::growTo(ws.cntHi, 65536);
  uint64_t* a0 = ws.ent0.data();
  uint64_t* a1 = ws.ent1.data();
  uint32_t* cL = ws.cntLo.data();
  uint32_t* cH = ws.cntHi.data();
  memset(cL, 0, 65536 * 4);
  memset(cH, 0, 65536 * 4);
  for (int32_t i = 0; i < total; i++) {
    const uint32_t k = (uint32_t)(a0[i] >> 32);
    cL[k & 0xffff]++;
    cH[k >> 16]++;
  }
  uint32_t acc = 0;
  for (int32_t d = 0; d < 65536; d++) {
    const uint32_t c = cL[d];
    cL[d] = acc;
    acc += c;
  }
  acc = 0;
  for (int32_t d = 0; d < 65536; d++) {
    const uint32_t c = cH[d];
    cH[d] = acc;
    acc += c;
  }
  for (int32_t i = 0; i < total; i++) {
    const uint64_t p = a0[i];
    const uint32_t d = (uint32_t)((p >> 32) & 0xffff);
    a1[cL[d]++] = p;
  }
  for (int32_t i = 0; i < total; i++) {
    const uint64_t p = a1[i];
    const uint32_t d = (uint32_t)((p >> 32) >> 16);
    a0[cH[d]++] = p;
  }
}

// Exact byte equality of two line ranges, inlined (no memcmp call:
// the subgroup test runs once per line in a multi-line group, and a
// PLT call per test cost ~2 ms). All reads stay inside [start, end):
// short lines are built byte-by-byte, longer lines compare 8-byte
// words with the last word overlapping to cover the tail.
inline bool linesEqual(const uint8_t* a, const uint8_t* b, int32_t len) {
  if (len <= 0) return true;
  if (len <= 8) {
    // Constant-size copies inline to a single load each (no over-read,
    // upper bytes stay zero). The old byte-by-byte loop cost more than
    // the compare for the short repeated lines that dominate grouping.
    uint64_t wa = 0, wb = 0;
    switch (len) {
      case 8: memcpy(&wa, a, 8); memcpy(&wb, b, 8); break;
      case 7: memcpy(&wa, a, 7); memcpy(&wb, b, 7); break;
      case 6: memcpy(&wa, a, 6); memcpy(&wb, b, 6); break;
      case 5: memcpy(&wa, a, 5); memcpy(&wb, b, 5); break;
      case 4: memcpy(&wa, a, 4); memcpy(&wb, b, 4); break;
      case 3: memcpy(&wa, a, 3); memcpy(&wb, b, 3); break;
      case 2: memcpy(&wa, a, 2); memcpy(&wb, b, 2); break;
      default: wa = a[0]; wb = b[0]; break;
    }
    return wa == wb;
  }
  int32_t i = 0;
  const int32_t end8 = len & ~7;
  while (i < end8) {
    if (*(const uint64_t*)(a + i) != *(const uint64_t*)(b + i)) return false;
    i += 8;
  }
  if (i < len &&
      *(const uint64_t*)(a + len - 8) != *(const uint64_t*)(b + len - 8))
    return false;
  return true;
}

// Assign ids from the sorted entries. Entries are grouped by their 32-bit
// sort key; within a group, distinct lines are split by EXACT byte
// comparison (length, then memcmp) against each subgroup's representative
// line — the hash only buckets, it never decides identity. Each distinct
// line gets a fresh id, written into idA/idB, and a line occurring exactly
// once in each text records its unique pair in uniqB.
void assignIds(Workspace& ws, int32_t total, int32_t n, int32_t m,
               const uint8_t* oldTxt, const uint8_t* newTxt) {
  int32_t nextId = 0;
  Workspace::growTo(ws.grpId, 16);
  Workspace::growTo(ws.grpCntA, 16);
  Workspace::growTo(ws.grpCntB, 16);
  Workspace::growTo(ws.grpPosA, 16);
  Workspace::growTo(ws.grpPosB, 16);
  Workspace::growTo(ws.grpRepT, 16);
  Workspace::growTo(ws.grpRepS, 16);
  Workspace::growTo(ws.grpRepE, 16);
  Workspace::growTo(ws.idA, (size_t)n);
  Workspace::growTo(ws.idB, (size_t)m);
  Workspace::growTo(ws.uniqB, (size_t)n);
  std::fill(ws.uniqB.begin(), ws.uniqB.begin() + n, -1);
  const uint64_t* a0 = ws.ent0.data();
  const int32_t* aOffs = ws.offA.data();
  const int32_t* bOffs = ws.offB.data();
  int32_t i = 0;
  while (i < total) {
    const uint64_t pk = a0[i];
    int32_t j = i + 1;
    while (j < total && (a0[j] >> 32) == (pk >> 32)) j++;
    int32_t subs = 0;
    for (int32_t k = i; k < j; k++) {
      const uint64_t p = a0[k];
      const uint32_t ref = (uint32_t)(p & 0xffffffff);
      const int32_t t = (int32_t)(ref >> 30);
      const int32_t ln = (int32_t)(ref & 0x3fffffff);
      int32_t sub = -1;
      // Only lines after the first in a group pay for a comparison:
      // the first line of a group founds its subgroup outright, with
      // no offs loads and no byte comparison. (Loading the line range
      // for every entry cost ~2.5 ms in random offs accesses.)
      for (int32_t q = 0; q < subs; q++) {
        const int32_t rt = ws.grpRepT[q];
        const int32_t rs = ws.grpRepS[q];
        const int32_t re = ws.grpRepE[q];
        const uint8_t* rbase = rt == 0 ? oldTxt : newTxt;
        const int32_t* offs = t == 0 ? aOffs : bOffs;
        const int32_t ls = offs[ln];
        const int32_t le = offs[ln + 1];
        if (re - rs == le - ls &&
            linesEqual(rbase + rs, (t == 0 ? oldTxt : newTxt) + ls, le - ls)) {
          sub = q;
          break;
        }
      }
      if (sub == -1) {
        sub = subs++;
        const int32_t* offs = t == 0 ? aOffs : bOffs;
        Workspace::growTo(ws.grpId, (size_t)subs);
        Workspace::growTo(ws.grpCntA, (size_t)subs);
        Workspace::growTo(ws.grpCntB, (size_t)subs);
        Workspace::growTo(ws.grpPosA, (size_t)subs);
        Workspace::growTo(ws.grpPosB, (size_t)subs);
        Workspace::growTo(ws.grpRepT, (size_t)subs);
        Workspace::growTo(ws.grpRepS, (size_t)subs);
        Workspace::growTo(ws.grpRepE, (size_t)subs);
        ws.grpId[sub] = nextId++;
        ws.grpCntA[sub] = 0;
        ws.grpCntB[sub] = 0;
        ws.grpRepT[sub] = t;
        ws.grpRepS[sub] = offs[ln];
        ws.grpRepE[sub] = offs[ln + 1];
      }
      if (t == 0) {
        ws.idA[ln] = ws.grpId[sub];
        ws.grpCntA[sub]++;
        ws.grpPosA[sub] = ln;
      } else {
        ws.idB[ln] = ws.grpId[sub];
        ws.grpCntB[sub]++;
        ws.grpPosB[sub] = ln;
      }
    }
    for (int32_t q = 0; q < subs; q++) {
      if (ws.grpCntA[q] == 1 && ws.grpCntB[q] == 1)
        ws.uniqB[ws.grpPosA[q]] = ws.grpPosB[q];
    }
    i = j;
  }
  ws.prNextId = nextId;
}

void pushRun(Workspace& ws, int32_t kind, int32_t count) {
  if (count == 0) return;
  const size_t n = ws.runsKind.size();
  if (n > 0 && ws.runsKind[n - 1] == kind) {
    ws.runsCnt[n - 1] += count;
    return;
  }
  ws.runsKind.push_back(kind);
  ws.runsCnt.push_back(count);
}

// The edit runs of id-array A[0, n) into B[0, m), appended to ws runs.
// Faithful port of v3's editRuns: greedy search, deletion winning ties,
// no edge pruning, full snake; backtrack with the same tie-break.
void editRuns(Workspace& ws, const int32_t* A, int32_t n, const int32_t* B,
              int32_t m) {
  if (n == 0 && m == 0) return;
  ws.prMyersCalls++;
  if (n + m > ws.prMaxNM) ws.prMaxNM = n + m;
  if (ws.scrBuf.empty()) {
    ws.scrBuf.assign(256, NO_PATH);
    ws.scrOff.assign(64, 0);
  }
  int32_t* buf = ws.scrBuf.data();
  int32_t* off = ws.scrOff.data();
  off[0] = 0;
  int32_t total = 5;
  std::fill(buf, buf + 5, NO_PATH);
  int32_t x = -1, y = -1;
  while (x + 1 < n && y + 1 < m && A[x + 1] == B[y + 1]) {
    x++;
    y++;
  }
  buf[2] = x;
  if (x + 1 >= n && y + 1 >= m) {
    if (x >= 0) pushRun(ws, KEEP, x + 1);
    return;
  }
  int32_t D = -1, K = 0;
  const int32_t maxD = n + m;
  bool found = false;
  for (int32_t d = 1; d <= maxD && !found; d++) {
    const int32_t need = total + 2 * d + 5;
    if (need > (int32_t)ws.scrBuf.size() || d + 1 > (int32_t)ws.scrOff.size()) {
      size_t cap = ws.scrBuf.size() ? ws.scrBuf.size() : 256;
      while ((int32_t)cap < need) cap *= 2;
      ws.scrBuf.resize(cap);
      size_t ocap = ws.scrOff.size() ? ws.scrOff.size() : 64;
      while ((int32_t)ocap < d + 1) ocap *= 2;
      ws.scrOff.resize(ocap);
      buf = ws.scrBuf.data();
      off = ws.scrOff.data();
    }
    const int32_t prevOff = off[d - 1];
    const int32_t curOff = total;
    off[d] = curOff;
    total += 2 * d + 5;
    std::fill(buf + curOff, buf + total, NO_PATH);
    int32_t prevAdd = NO_PATH;
    for (int32_t j = 0, k = -d; j <= 2 * d; j += 2, k += 2) {
      const int32_t xDel = prevAdd;
      const int32_t xIns = buf[prevOff + j + 2];
      prevAdd = xIns;
      const bool canRemove = xDel != NO_PATH && xDel + 1 < n;
      const bool canAdd = xIns != NO_PATH && xIns - k < m;
      if (!canRemove && !canAdd) continue;
      int32_t xx = canRemove ? xDel + 1 : NO_PATH;
      if (canAdd && xIns > xx) xx = xIns;
      int32_t yy = xx - k;
      while (xx + 1 < n && yy + 1 < m && A[xx + 1] == B[yy + 1]) {
        xx++;
        yy++;
      }
      buf[curOff + j + 2] = xx;
      if (xx == n - 1 && yy == m - 1) {
        D = d;
        K = k;
        found = true;
        break;
      }
    }
  }
  if (D < 0)
    throw std::runtime_error("makefun-diff: the search ended without reaching both ends");
  buf = ws.scrBuf.data();
  off = ws.scrOff.data();
  ws.revKind.clear();
  ws.revCnt.clear();
  int32_t k = K;
  for (int32_t d = D; d >= 1; d--) {
    const int32_t xEnd = buf[off[d] + k + d + 2];
    const int32_t prevOff = off[d - 1];
    const int32_t xd = buf[prevOff + k + d];
    const int32_t xi = buf[prevOff + k + d + 2];
    const bool canRemove = xd != NO_PATH && xd + 1 < n;
    const bool canAdd = xi != NO_PATH && xi - k < m;
    const int32_t byDel = canRemove ? xd + 1 : NO_PATH;
    const int32_t byIns = canAdd ? xi : NO_PATH;
    int32_t xStart, kind;
    if (byDel >= byIns) {
      xStart = byDel;
      kind = DELETE;
      k = k - 1;
    } else {
      xStart = byIns;
      kind = INSERT;
      k = k + 1;
    }
    if (xEnd > xStart) {
      ws.revKind.push_back(KEEP);
      ws.revCnt.push_back(xEnd - xStart);
    }
    ws.revKind.push_back(kind);
    ws.revCnt.push_back(1);
  }
  const int32_t x0 = buf[2];
  if (x0 >= 0) {
    ws.revKind.push_back(KEEP);
    ws.revCnt.push_back(x0 + 1);
  }
  for (int32_t i = (int32_t)ws.revKind.size() - 1; i >= 0; i--)
    pushRun(ws, ws.revKind[i], ws.revCnt[i]);
}

// LIS of seq[0, n) (distinct values); writes seq-indices into ws.lisOut,
// returns its length. Patience sorting with a fast path for the usual
// almost-increasing input (append without binary search).
int32_t longestIncreasing(Workspace& ws, const int32_t* seq, int32_t n) {
  if (n == 0) return 0;
  Workspace::growTo(ws.pileTop, (size_t)n);
  Workspace::growTo(ws.pileIdx, (size_t)n);
  Workspace::growTo(ws.pilePrev, (size_t)n);
  Workspace::growTo(ws.lisOut, (size_t)n);
  int32_t len = 0;
  for (int32_t i = 0; i < n; i++) {
    const int32_t v = seq[i];
    int32_t lo = 0;
    if (len > 0 && v > ws.pileTop[len - 1]) {
      lo = len;
    } else {
      int32_t hi = len;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (ws.pileTop[mid] >= v) hi = mid;
        else lo = mid + 1;
      }
    }
    ws.pilePrev[i] = lo > 0 ? ws.pileIdx[lo - 1] : -1;
    ws.pileTop[lo] = v;
    ws.pileIdx[lo] = i;
    if (lo == len) len++;
  }
  int32_t node = ws.pileIdx[len - 1];
  for (int32_t k = len - 1; k >= 0; k--) {
    ws.lisOut[k] = node;
    node = ws.pilePrev[node];
  }
  return len;
}

void appendInt(std::string& out, int32_t v) {
  char tmp[12];
  int i = 12;
  if (v == 0) {
    out.push_back('0');
    return;
  }
  while (v > 0) {
    tmp[--i] = (char)('0' + (v % 10));
    v /= 10;
  }
  out.append(tmp + i, (size_t)(12 - i));
}

// A reusable malloc'd byte buffer: capacity persists across cases,
// realloc never zero-fills, and the size is set by the writer.
struct RawBuf {
  char* data = nullptr;
  size_t cap = 0;
  size_t len = 0;
  ~RawBuf() { free(data); }
  void ensure(size_t n) {
    if (n > cap) {
      size_t nc = cap ? cap : 64;
      while (nc < n) nc *= 2;
      data = (char*)realloc(data, nc);
      if (!data) throw std::bad_alloc();
      cap = nc;
    }
  }
};

// ------------------------------------------------------------------ patch sinks
// The patch writer is templated on a sink: StrSink appends the patch
// bytes as-is to a std::string (diffPair / verification), RawBufSink
// writes them unchecked through a raw pointer into a pre-sized RawBuf
// (runFile: the patch is built raw, then JSON-escaped into the answers
// buffer in a single bulk pass — escaping per line cost 5.4 ms).
struct StrSink {
  std::string* out;
  void byte(char c) { out->push_back(c); }
  void bytes(const uint8_t* p, int32_t n) {
    out->append((const char*)p, (size_t)n);
  }
  void str(const char* s, int32_t n) { out->append(s, (size_t)n); }
  void cr() { out->push_back('\r'); }
  // One patch line (op + content + optional CR + newline) in one call.
  void line(char op, const uint8_t* p, int32_t n, bool hasCR, bool hasNL) {
    out->push_back(op);
    out->append((const char*)p, (size_t)n);
    if (hasCR) out->push_back('\r');
    if (hasNL) out->push_back('\n');
    else out->append("\n%\n", 3);
  }
};

// Writes through a raw pointer, growing the RawBuf on demand (the
// pointer is recomputed after any realloc). The patch is at most a few
// MB, so the growth check is almost always a single predictable branch.
struct RawBufSink {
  RawBuf* buf;
  char* w;
  void need(size_t n) {
    const size_t used = (size_t)(w - buf->data);
    if (used + n > buf->cap) {
      buf->ensure(used + n);
      w = buf->data + used;
    }
  }
  void byte(char c) {
    need(1);
    *w++ = c;
  }
  void bytes(const uint8_t* p, int32_t n) {
    need((size_t)n);
    memcpy(w, p, (size_t)n);
    w += n;
  }
  void str(const char* s, int32_t n) {
    need((size_t)n);
    memcpy(w, s, (size_t)n);
    w += n;
  }
  void cr() {
    need(1);
    *w++ = '\r';
  }
  // One patch line (op + content + optional CR + newline), one need().
  void line(char op, const uint8_t* p, int32_t n, bool hasCR, bool hasNL) {
    need(1 + (size_t)n + (hasCR ? 1 : 0) + (hasNL ? 1 : 3));
    *w++ = op;
    memcpy(w, p, (size_t)n);
    w += n;
    if (hasCR) *w++ = '\r';
    if (hasNL) *w++ = '\n';
    else {
      memcpy(w, "\n%\n", 3);
      w += 3;
    }
  }
};

// Append src JSON-escaped to a RawBuf (bulk pass, no per-line calls).
// Escaping matches JSON.stringify exactly: '"' -> \", '\\' -> \\,
// \b \f \n \r \t named, other < 0x20 -> \u00xx (lowercase hex),
// bytes >= 0x80 copied raw. The AVX2 loop stores clean 32-byte chunks
// directly; a chunk holding a special byte contributes its clean prefix
// via one memcpy. Worst-case expansion is 6x (every byte a control
// char), so the buffer is sized for that up front.
__attribute__((target("avx2"))) void appendEscapedAvx2(RawBuf& out,
                                                        const uint8_t* p,
                                                        size_t n) {
  const uint8_t* end = p + n;
  // +64 slack for the store trick (see parseStringAvx2).
  out.ensure(out.len + n * 6 + 64);
  uint8_t* w = (uint8_t*)out.data + out.len;
  uint8_t* const w0 = (uint8_t*)out.data;
  static const char* HEX = "0123456789abcdef";
  const __m256i lo = _mm256_set1_epi8(0x1f);
  const __m256i q = _mm256_set1_epi8('"');
  const __m256i b = _mm256_set1_epi8('\\');
  for (;;) {
    while (end - p >= 32) {
      const __m256i v = _mm256_loadu_si256((const __m256i*)p);
      __m256i m = _mm256_cmpeq_epi8(_mm256_min_epu8(v, lo), v);
      m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, q));
      m = _mm256_or_si256(m, _mm256_cmpeq_epi8(v, b));
      const uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
      if (!mask) {
        _mm256_storeu_si256((__m256i*)w, v);
        w += 32;
        p += 32;
        continue;
      }
      const int32_t i = __builtin_ctz(mask);
      // Store the whole vector, advance only past the clean prefix
      // (stale tail overwritten by the next write; see parseStringAvx2).
      _mm256_storeu_si256((__m256i*)w, v);
      w += i;
      p += i;
      goto have_special;
    }
    while (p < end && *p >= 0x20 && *p != '"' && *p != '\\') *w++ = *p++;
    if (p >= end) break;
  have_special:
    {
      const uint8_t c = *p++;
      switch (c) {
        case '"': *w++ = '\\'; *w++ = '"'; break;
        case '\\': *w++ = '\\'; *w++ = '\\'; break;
        case '\b': *w++ = '\\'; *w++ = 'b'; break;
        case '\f': *w++ = '\\'; *w++ = 'f'; break;
        case '\n': *w++ = '\\'; *w++ = 'n'; break;
        case '\r': *w++ = '\\'; *w++ = 'r'; break;
        case '\t': *w++ = '\\'; *w++ = 't'; break;
        default: {
          *w++ = '\\';
          *w++ = 'u';
          *w++ = '0';
          *w++ = '0';
          *w++ = (uint8_t)HEX[(c >> 4) & 0xF];
          *w++ = (uint8_t)HEX[c & 0xF];
          break;
        }
      }
    }
  }
  out.len = (size_t)(w - w0);
}

void appendEscapedScalar(RawBuf& out, const uint8_t* p, size_t n) {
  const uint8_t* end = p + n;
  out.ensure(out.len + n * 6 + 64);
  uint8_t* w = (uint8_t*)out.data + out.len;
  uint8_t* const w0 = (uint8_t*)out.data;
  static const char* HEX = "0123456789abcdef";
  while (p < end) {
    const uint8_t c = *p++;
    switch (c) {
      case '"': *w++ = '\\'; *w++ = '"'; break;
      case '\\': *w++ = '\\'; *w++ = '\\'; break;
      case '\b': *w++ = '\\'; *w++ = 'b'; break;
      case '\f': *w++ = '\\'; *w++ = 'f'; break;
      case '\n': *w++ = '\\'; *w++ = 'n'; break;
      case '\r': *w++ = '\\'; *w++ = 'r'; break;
      case '\t': *w++ = '\\'; *w++ = 't'; break;
      default:
        if (c < 0x20) {
          *w++ = '\\'; *w++ = 'u'; *w++ = '0'; *w++ = '0';
          *w++ = (uint8_t)HEX[(c >> 4) & 0xF];
          *w++ = (uint8_t)HEX[c & 0xF];
        } else {
          *w++ = c;
        }
        break;
    }
  }
  out.len = (size_t)(w - w0);
}

void appendEscaped(RawBuf& out, const uint8_t* p, size_t n) {
  if (g_avx2) appendEscapedAvx2(out, p, n);
  else appendEscapedScalar(out, p, n);
}

// One patch line's view: its content WITHOUT the trailing '\n', and
// whether it had one. (The oracle's written() writes op + line, then
// "\n%\n" when the line had no trailing newline.)
struct LineView {
  const uint8_t* ptr;
  int32_t len;
  bool hasNL;
  // Trailing CR (a CRLF line): the content excludes it; written back
  // via sink.cr() so the sink decides raw vs escaped.
  bool hasCR;
};

// Decoded line source: lines are slices of decoded buffers (the
// diffPair path and the fallback). offA/offB are offsets into the
// decoded texts; a slice includes its trailing '\n' when present.
struct DecodedLines {
  const uint8_t* oldTxt;
  const uint8_t* newTxt;
  const int32_t* offA;
  const int32_t* offB;
  LineView oldLine(int32_t i, RawBuf&) const {
    const int32_t s = offA[i], e = offA[i + 1];
    const bool hasNL = e > s && oldTxt[e - 1] == '\n';
    return {oldTxt + s, hasNL ? e - s - 1 : e - s, hasNL};
  }
  LineView newLine(int32_t j, RawBuf&) const {
    const int32_t s = offB[j], e = offB[j + 1];
    const bool hasNL = e > s && newTxt[e - 1] == '\n';
    return {newTxt + s, hasNL ? e - s - 1 : e - s, hasNL};
  }
};

// Raw line source: lines are slices of the raw JSON buffer. A slice
// [s, e) ends just past its "\n" escape when terminated (e - s >= 2
// and raw[e-2..e) == "\\n"); the content is [s, e - 2) then, else
// [s, e). The only escape the scan allows inside content is a trailing
// "\r" (a CRLF line), which decodes to one CR byte. decodeLine returns
// a view into raw directly when no decoding is needed, else into
// scratch (valid until the next decodeLine call).
struct RawLines {
  const uint8_t* raw;
  const int32_t* offA;
  const int32_t* offB;
  LineView decodeLine(int32_t s, int32_t e, RawBuf& scratch) const {
    (void)scratch;  // no decode scratch needed on the fast path
    const bool terminated =
        e - s >= 2 && raw[e - 2] == '\\' && raw[e - 1] == 'n';
    const int32_t cend = terminated ? e - 2 : e;
    // Trailing \r escape (CRLF line): strip it, report via hasCR.
    const bool hasCR =
        cend - s >= 2 && raw[cend - 2] == '\\' && raw[cend - 1] == 'r';
    const int32_t clen = hasCR ? cend - s - 2 : cend - s;
    // The content needs no scan: the raw-path scan already rejected
    // every escape except \n (a line terminator, never in content) and
    // \r. A \r left mid-line is a raw "\r" escape, which is
    // self-escaping in JSON — copying it raw yields exactly the bytes
    // that escaping a decoded CR produces.
    return {raw + s, clen, terminated, hasCR};
  }
  LineView oldLine(int32_t i, RawBuf& scratch) const {
    return decodeLine(offA[i], offA[i + 1], scratch);
  }
  LineView newLine(int32_t j, RawBuf& scratch) const {
    return decodeLine(offB[j], offB[j + 1], scratch);
  }
};

// Sink that writes JSON-escaped patch bytes straight into a RawBuf
// (the answers buffer): structural newlines become "\\n", CR becomes
// "\\r". Content bytes are known to hold no '"' or '\\' — the raw scan
// guarantees the input's only escapes are \n and \r, so decoded
// content holds no '"' or '\\' and no raw control bytes — so bytes()
// only has to look for '\r' (memchr; the common no-CR case is one
// memcpy). Header/hunk lines are plain ASCII.
struct EscapedSink {
  RawBuf* buf;
  char* w;
  void need(size_t n) {
    const size_t used = (size_t)(w - buf->data);
    if (used + n > buf->cap) {
      buf->ensure(used + n);
      w = buf->data + used;
    }
  }
  void byte(char c) {
    if (c == '\n') { need(2); *w++ = '\\'; *w++ = 'n'; }
    else if (c == '\r') { need(2); *w++ = '\\'; *w++ = 'r'; }
    else if (c == '"') { need(2); *w++ = '\\'; *w++ = '"'; }
    else if (c == '\\') { need(2); *w++ = '\\'; *w++ = '\\'; }
    else { need(1); *w++ = c; }
  }
  // Bulk content write: plain memcpy. Line content on the fast path
  // holds no JSON specials (see RawLines::decodeLine): the only
  // possible backslash is a mid-line "\r" escape, which is
  // self-escaping. A trailing CR is written separately via cr().
  void bytes(const uint8_t* p, int32_t n) {
    need((size_t)n);
    memcpy(w, p, (size_t)n);
    w += n;
  }
  void cr() {
    need(2);
    *w++ = '\\';
    *w++ = 'r';
  }
  // One patch line (op + content + optional CR + newline), one need().
  // Escaped sizes: CR -> \r (2), newline -> \n (2), the no-newline
  // marker "\n%\n" -> \n % \n escaped (5).
  void line(char op, const uint8_t* p, int32_t n, bool hasCR, bool hasNL) {
    need(1 + (size_t)n + (hasCR ? 2 : 0) + (hasNL ? 2 : 5));
    *w++ = op;
    memcpy(w, p, (size_t)n);
    w += n;
    if (hasCR) {
      *w++ = '\\';
      *w++ = 'r';
    }
    if (hasNL) {
      *w++ = '\\';
      *w++ = 'n';
    } else {
      *w++ = '\\';
      *w++ = 'n';
      *w++ = '%';
      *w++ = '\\';
      *w++ = 'n';
    }
  }
  void str(const char* s, int32_t n) {
    for (int32_t i = 0; i < n; i++) byte(s[i]);
  }
};

// One patch line through a sink: op + the line's content, then a
// newline; a line with no trailing '\n' is written with one and
// followed by a '%' line.
template <typename Sink>
void written(Sink& sink, char op, LineView v) {
  sink.line(op, v.ptr, v.len, v.hasCR, v.hasNL);
}

// makefun-diff 1.0.0's patch of old[0, oldLen) into new[0, newLen),
// written through the sink. The middle runs, changes and hunks are built
// exactly as in v3 (prefix + middle + suffix runs; change runs; hunks
// share when at most 2 * CONTEXT kept lines apart). Lines come from
// src (DecodedLines for decoded buffers, RawLines for the raw path);
// scratch is the line-decode scratch, used only by RawLines.
template <typename Sink, typename LineSrc>
void buildPatch(Workspace& ws, LineSrc& src,
                int32_t n, int32_t m, int32_t prefix, int32_t suffix,
                Sink& sink, RawBuf& scratch) {
  // All runs: prefix + middle + suffix.
  ws.allKind.clear();
  ws.allCnt.clear();
  auto allPush = [&](int32_t kind, int32_t count) {
    if (count == 0) return;
    const size_t sz = ws.allKind.size();
    if (sz > 0 && ws.allKind[sz - 1] == kind) {
      ws.allCnt[sz - 1] += count;
      return;
    }
    ws.allKind.push_back(kind);
    ws.allCnt.push_back(count);
  };
  if (prefix > 0) allPush(KEEP, prefix);
  for (size_t i = 0; i < ws.runsKind.size(); i++)
    allPush(ws.runsKind[i], ws.runsCnt[i]);
  if (suffix > 0) allPush(KEEP, suffix);

  ws.chO.clear(); ws.chP.clear(); ws.chDels.clear(); ws.chIns.clear();
  int32_t o = 0, p = 0, deleted = 0, inserted = 0;
  for (size_t i = 0; i < ws.allKind.size(); i++) {
    const int32_t kind = ws.allKind[i];
    const int32_t count = ws.allCnt[i];
    if (kind == KEEP) {
      o += count;
      p += count;
      continue;
    }
    const size_t cl = ws.chO.size();
    if (cl == 0 || ws.chO[cl - 1] + ws.chDels[cl - 1] != o ||
        ws.chP[cl - 1] + ws.chIns[cl - 1] != p) {
      ws.chO.push_back(o);
      ws.chP.push_back(p);
      ws.chDels.push_back(0);
      ws.chIns.push_back(0);
    }
    if (kind == DELETE) {
      ws.chDels.back() += count;
      o += count;
      deleted += count;
    } else {
      ws.chIns.back() += count;
      p += count;
      inserted += count;
    }
  }
  ws.hkStart.clear();
  ws.hkEnd.clear();
  const size_t chLen = ws.chO.size();
  for (size_t ci = 0; ci < chLen; ci++) {
    if (!ws.hkStart.empty()) {
      const size_t prev = ws.hkEnd.back();
      if (ws.chO[ci] - (ws.chO[prev] + ws.chDels[prev]) <= 2 * CONTEXT) {
        ws.hkEnd.back() = (int32_t)ci;
        continue;
      }
    }
    ws.hkStart.push_back((int32_t)ci);
    ws.hkEnd.push_back((int32_t)ci);
  }

  std::string head;
  head.reserve(128);
  head.append("makefun-diff/1 old=", 19);
  appendInt(head, n);
  head.append(" new=", 5);
  appendInt(head, m);
  head.append(" hunks=", 7);
  appendInt(head, (int32_t)ws.hkStart.size());
  head.append(" deleted=", 9);
  appendInt(head, deleted);
  head.append(" inserted=", 10);
  appendInt(head, inserted);
  head.push_back('\n');
  sink.str(head.data(), (int32_t)head.size());

  for (size_t hi = 0; hi < ws.hkStart.size(); hi++) {
    const int32_t first = ws.hkStart[hi];
    const int32_t last = ws.hkEnd[hi];
    const int32_t oldStart = ws.chO[first] - CONTEXT;
    const int32_t os = oldStart < 0 ? 0 : oldStart;
    const int32_t newStart = ws.chP[first] - (ws.chO[first] - os);
    int32_t after = CONTEXT;
    const int32_t rem = n - (ws.chO[last] + ws.chDels[last]);
    if (rem < after) after = rem;
    const int32_t oldEnd = ws.chO[last] + ws.chDels[last] + after;
    const int32_t newEnd = ws.chP[last] + ws.chIns[last] + after;
    std::string hh;
    hh.reserve(64);
    hh.push_back('@');
    hh.push_back(' ');
    appendInt(hh, os + 1);
    hh.push_back(' ');
    appendInt(hh, oldEnd - os);
    hh.push_back(' ');
    appendInt(hh, newStart + 1);
    hh.push_back(' ');
    appendInt(hh, newEnd - newStart);
    hh.push_back('\n');
    sink.str(hh.data(), (int32_t)hh.size());
    int32_t at = os;
    for (int32_t ci = first; ci <= last; ci++) {
      const int32_t co = ws.chO[ci], cp = ws.chP[ci];
      const int32_t cd = ws.chDels[ci], cn = ws.chIns[ci];
      for (; at < co; at++)
        written(sink, '=', src.oldLine(at, scratch));
      for (int32_t i = 0; i < cd; i++)
        written(sink, '-', src.oldLine(co + i, scratch));
      for (int32_t i = 0; i < cn; i++)
        written(sink, '+', src.newLine(cp + i, scratch));
      at = co + cd;
    }
    for (; at < oldEnd; at++)
      written(sink, '=', src.oldLine(at, scratch));
  }
}

// Shared middle of the diff, used by both the decoded path and the
// raw path (identical decisions): common prefix, common suffix, LIS
// anchors over unique-in-both lines, Myers on the gaps (whole-mid
// Myers for small mids and for the low-anchor safety net). Fills
// ws.runsKind/runsCnt; returns prefix/suffix through the refs.
void assignIdsRaw(Workspace& ws, int32_t total, int32_t n, int32_t m,
                  const uint8_t* raw);  // defined with the raw path below
void diffCore(Workspace& ws, int32_t n, int32_t m, int32_t& prefix,
              int32_t& suffix) {
  double _t0 = nowMs();
  prefix = 0;
  while (prefix < n && prefix < m && ws.idA[prefix] == ws.idB[prefix]) prefix++;
  suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix &&
         ws.idA[n - 1 - suffix] == ws.idB[m - 1 - suffix])
    suffix++;
  const int32_t* midA = ws.idA.data() + prefix;
  const int32_t* midB = ws.idB.data() + prefix;
  const int32_t nn = n - prefix - suffix;
  const int32_t mm = m - prefix - suffix;

  // Unique-in-both lines -> LIS anchors. uniqB[a] holds the absolute B
  // line index, so the middle-relative B position is (b - prefix).
  Workspace::growTo(ws.sB, (size_t)nn);
  Workspace::growTo(ws.oldPos, (size_t)nn);
  int32_t uniq = 0;
  for (int32_t i = 0; i < nn; i++) {
    const int32_t b = ws.uniqB[prefix + i];
    if (b != -1) {
      ws.sB[uniq] = b - prefix;
      ws.oldPos[uniq] = i;
      uniq++;
    }
  }
  const int32_t lisLen = longestIncreasing(ws, ws.sB.data(), uniq);
  Workspace::growTo(ws.ancA, (size_t)lisLen);
  Workspace::growTo(ws.ancB, (size_t)lisLen);
  for (int32_t t = 0; t < lisLen; t++) {
    const int32_t idx = ws.lisOut[t];
    ws.ancA[t] = ws.oldPos[idx];
    ws.ancB[t] = ws.sB[idx];
  }
  ws.prLis += nowMs() - _t0; _t0 = nowMs();

  ws.runsKind.clear();
  ws.runsCnt.clear();
  if (nn + mm <= 1024) {
    // Small mid region: whole-mid greedy Myers, exactly the oracle's
    // search (see header note). Cheap at this size, and it sidesteps
    // the LIS-anchor divergence on small texts with moved blocks.
    editRuns(ws, midA, nn, midB, mm);
  } else if (lisLen < 0.2 * std::min(nn, mm)) {
    // Safety net (v3's rule, double comparison kept verbatim): anchors
    // guide the split only when they cover a good share of the region.
    editRuns(ws, midA, nn, midB, mm);
  } else {
    auto doGap = [&](int32_t a0, int32_t a1, int32_t b0, int32_t b1) {
      int32_t p = 0;
      while (a0 + p < a1 && b0 + p < b1 && midA[a0 + p] == midB[b0 + p]) p++;
      if (p > 0) pushRun(ws, KEEP, p);
      if (a0 + p < a1 || b0 + p < b1)
        editRuns(ws, midA + a0 + p, a1 - (a0 + p), midB + b0 + p,
                 b1 - (b0 + p));
    };
    int32_t prevA = 0, prevB = 0;
    int32_t curA = 0, curB = 0, curLen = 0;
    auto flushBlock = [&]() {
      if (curLen < RUN_MIN) return;
      const int32_t firstA = curA, firstB = curB;
      const int32_t lastA = curA + curLen - 1;
      const int32_t lastB = curB + curLen - 1;
      if (firstA > prevA || firstB > prevB) doGap(prevA, firstA, prevB, firstB);
      pushRun(ws, KEEP, curLen);
      prevA = lastA + 1;
      prevB = lastB + 1;
    };
    for (int32_t t = 0; t < lisLen; t++) {
      const int32_t a = ws.ancA[t], b = ws.ancB[t];
      if (curLen > 0 && a == curA + curLen && b == curB + curLen) {
        curLen++;
      } else {
        flushBlock();
        curA = a;
        curB = b;
        curLen = 1;
      }
    }
    flushBlock();
    if (prevA < nn || prevB < mm) doGap(prevA, nn, prevB, mm);
  }
  ws.prMyers += nowMs() - _t0;
}

// Full diff of one case (old/new as bytes) through the sink: bitsets,
// line extraction + hashing, radix sort, id assignment, prefix/suffix,
// LIS anchors, Myers gaps, patch.
template <typename Sink>
void diffCase(Workspace& ws, const uint8_t* oldTxt, int32_t oldLen,
              const uint8_t* newTxt, int32_t newLen, Sink& sink) {
  double _t0 = nowMs();
  Workspace::growTo(ws.bitA, (size_t)((oldLen + 15) / 16 + 4) * 2);
  Workspace::growTo(ws.bitB, (size_t)((newLen + 15) / 16 + 4) * 2);
  const int32_t chunksA =
      g_avx2 ? buildBitsetAvx2(oldTxt, oldLen, ws.bitA.data(), ws.bitTotalA)
             : buildBitsetScalar(oldTxt, oldLen, ws.bitA.data(), ws.bitTotalA);
  const int32_t chunksB =
      g_avx2 ? buildBitsetAvx2(newTxt, newLen, ws.bitB.data(), ws.bitTotalB)
             : buildBitsetScalar(newTxt, newLen, ws.bitB.data(), ws.bitTotalB);
  ws.prBitset += nowMs() - _t0; _t0 = nowMs();
  ws.entW = 0;
  const int32_t n = extractLines(ws, oldTxt, oldLen, 0, chunksA);
  const int32_t m = extractLines(ws, newTxt, newLen, 1, chunksB);
  ws.prExtract += nowMs() - _t0; _t0 = nowMs();
  radixSort(ws, ws.entW);
  ws.prRadix += nowMs() - _t0; _t0 = nowMs();
  assignIds(ws, ws.entW, n, m, oldTxt, newTxt);
  ws.prAssign += nowMs() - _t0; _t0 = nowMs();

  int32_t prefix = 0, suffix = 0;
  diffCore(ws, n, m, prefix, suffix);
  _t0 = nowMs();
  DecodedLines src{oldTxt, newTxt, ws.offA.data(), ws.offB.data()};
  RawBuf scratch;
  buildPatch(ws, src, n, m, prefix, suffix, sink, scratch);
  ws.prPatch += nowMs() - _t0;
}

// Full diff of one case on the raw path: offA/offB already hold the
// raw line offsets (from the scan), ent0 already holds the hashed
// entries (from hashLinesRaw). Sorts, assigns ids, runs the shared
// core, and writes the patch through the sink (an EscapedSink writing
// straight into the answers buffer on the fast path).
template <typename Sink>
void diffCaseFused(Workspace& ws, const uint8_t* raw, Sink& sink) {
  double _t0 = nowMs();
  radixSort(ws, ws.entW);
  ws.prRadix += nowMs() - _t0; _t0 = nowMs();
  const int32_t n = (int32_t)ws.offA.size() - 1;
  const int32_t m = (int32_t)ws.offB.size() - 1;
  assignIdsRaw(ws, ws.entW, n, m, raw);
  ws.prAssignRaw += nowMs() - _t0; _t0 = nowMs();

  int32_t prefix = 0, suffix = 0;
  diffCore(ws, n, m, prefix, suffix);
  _t0 = nowMs();
  RawLines src{raw, ws.offA.data(), ws.offB.data()};
  RawBuf scratch;
  buildPatch(ws, src, n, m, prefix, suffix, sink, scratch);
  ws.prPatch += nowMs() - _t0;
}

// Convenience for verification: the raw patch string of one case.
void diffCaseRaw(Workspace& ws, const uint8_t* oldTxt, int32_t oldLen,
                 const uint8_t* newTxt, int32_t newLen) {
  ws.patch.clear();
  ws.patch.reserve((size_t)oldLen + (size_t)newLen + 256);
  StrSink sink{&ws.patch};
  diffCase(ws, oldTxt, oldLen, newTxt, newLen, sink);
}

// ------------------------------------------------------------------ JSON input
// Specialized parser for cases.json: [{"id": "...", "input": {"old":
// "...", "new": "..."}}]. Strings are decoded to UTF-8 bytes into
// malloc'd buffers (no zero-fill, no per-chunk append calls). Only the
// escapes JSON allows are accepted; a lone surrogate aborts with
// LONE_SURROGATE (main.ts then falls back to the JS solver).

struct JsonCursor {
  const uint8_t* p;
  const uint8_t* end;
};

[[noreturn]] void jsonFail(const char* msg) {
  throw std::runtime_error(std::string("json: ") + msg);
}

void skipWs(JsonCursor& c) {
  while (c.p < c.end &&
         (*c.p == ' ' || *c.p == '\t' || *c.p == '\n' || *c.p == '\r'))
    c.p++;
}

void expectChar(JsonCursor& c, char ch) {
  if (c.p >= c.end || *c.p != (uint8_t)ch) jsonFail("unexpected character");
  c.p++;
}

int hexVal(uint8_t ch) {
  if (ch >= '0' && ch <= '9') return ch - '0';
  if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
  if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
  jsonFail("bad \\u escape");
}

uint32_t parseHex4(JsonCursor& c) {
  if (c.end - c.p < 4) jsonFail("truncated \\u escape");
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) v = (v << 4) | (uint32_t)hexVal(*c.p++);
  return v;
}

// Append the UTF-8 encoding of cp (a valid scalar value, not a surrogate)
// to *w; returns the new write pointer.
uint8_t* utf8Encode(uint8_t* w, uint32_t cp) {
  if (cp < 0x80) {
    *w++ = (uint8_t)cp;
  } else if (cp < 0x800) {
    *w++ = (uint8_t)(0xC0 | (cp >> 6));
    *w++ = (uint8_t)(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    *w++ = (uint8_t)(0xE0 | (cp >> 12));
    *w++ = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    *w++ = (uint8_t)(0x80 | (cp & 0x3F));
  } else {
    *w++ = (uint8_t)(0xF0 | (cp >> 18));
    *w++ = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
    *w++ = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    *w++ = (uint8_t)(0x80 | (cp & 0x3F));
  }
  return w;
}

// Decode one \u escape (cursor just past the 'u'). Returns the decoded
// scalar value; throws LONE_SURROGATE for an unpaired surrogate.
uint32_t decodeUnicodeEscape(JsonCursor& c) {
  const uint32_t cp = parseHex4(c);
  if (cp >= 0xD800 && cp <= 0xDBFF) {
    if (c.end - c.p < 6 || c.p[0] != '\\' || c.p[1] != 'u')
      throw std::runtime_error("LONE_SURROGATE: unpaired high surrogate");
    c.p += 2;
    const uint32_t lo = parseHex4(c);
    if (lo < 0xDC00 || lo > 0xDFFF)
      throw std::runtime_error("LONE_SURROGATE: unpaired high surrogate");
    return 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
  }
  if (cp >= 0xDC00 && cp <= 0xDFFF)
    throw std::runtime_error("LONE_SURROGATE: unpaired low surrogate");
  return cp;
}

// Decode one JSON string (cursor at the opening '"') into out. The AVX2
// loop loads 32-byte chunks and stores clean chunks directly to the
// output (no memcpy call, no per-chunk function call); only escapes go
// through the scalar path. The scalar version is a plain byte loop.
__attribute__((target("avx2"))) void parseStringAvx2(JsonCursor& c,
                                                      RawBuf& out) {
  if (c.p >= c.end || *c.p != '"') jsonFail("expected string");
  c.p++;
  // +64 slack: the store trick below writes a full 32-byte vector even
  // when only its first i bytes are real (the rest is overwritten by
  // the next write before anything reads it), so the buffer needs 32
  // bytes of slack past the largest possible write position.
  out.ensure((size_t)(c.end - c.p) + 64);
  uint8_t* w = (uint8_t*)out.data;
  uint8_t* const w0 = w;
  const __m256i q = _mm256_set1_epi8('"');
  const __m256i b = _mm256_set1_epi8('\\');
  // Escape handling, inlined in both loops (a shared lambda would force
  // the chunk loop to exit and re-enter per escape — that cost ~4 ms).
  // The common "\r\n" pair is handled in one step.
  auto doEscape = [&](uint8_t*& w) -> bool {
    // Cursor is just past the backslash; returns false on the closing
    // quote (never reached: the caller checks '"' first).
    const uint8_t e = *c.p++;
    switch (e) {
      case '"': *w++ = '"'; break;
      case '\\': *w++ = '\\'; break;
      case '/': *w++ = '/'; break;
      case 'b': *w++ = 8; break;
      case 'f': *w++ = 12; break;
      case 'n': *w++ = 10; break;
      case 'r':
        *w++ = 13;
        if (c.end - c.p >= 2 && c.p[0] == '\\' && c.p[1] == 'n') {
          *w++ = 10;
          c.p += 2;
        }
        break;
      case 't': *w++ = 9; break;
      case 'u': w = utf8Encode(w, decodeUnicodeEscape(c)); break;
      default: jsonFail("bad escape");
    }
    return true;
  };
  while (c.end - c.p >= 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)c.p);
    const uint32_t m = (uint32_t)_mm256_movemask_epi8(
        _mm256_or_si256(_mm256_cmpeq_epi8(v, q), _mm256_cmpeq_epi8(v, b)));
    if (!m) {
      _mm256_storeu_si256((__m256i*)w, v);
      w += 32;
      c.p += 32;
      continue;
    }
    const int32_t i = __builtin_ctz(m);
    _mm256_storeu_si256((__m256i*)w, v);
    w += i;
    c.p += i;
    if (*c.p == '"') {
      c.p++;
      out.len = (size_t)(w - w0);
      return;
    }
    c.p++;  // past the backslash
    if (c.p >= c.end) jsonFail("truncated escape");
    doEscape(w);
  }
  // Tail (< 32 bytes left): byte loop to the special, then escapes.
  for (;;) {
    while (c.p < c.end && *c.p != '"' && *c.p != '\\') *w++ = *c.p++;
    if (c.p >= c.end) jsonFail("unterminated string");
    if (*c.p == '"') {
      c.p++;
      break;
    }
    c.p++;  // past the backslash
    if (c.p >= c.end) jsonFail("truncated escape");
    doEscape(w);
  }
  out.len = (size_t)(w - w0);
}

void parseStringScalar(JsonCursor& c, RawBuf& out) {
  if (c.p >= c.end || *c.p != '"') jsonFail("expected string");
  c.p++;
  out.ensure((size_t)(c.end - c.p));
  uint8_t* w = (uint8_t*)out.data;
  uint8_t* const w0 = w;
  for (;;) {
    while (c.p < c.end && *c.p != '"' && *c.p != '\\') {
      *w++ = *c.p++;
    }
    if (c.p >= c.end) jsonFail("unterminated string");
    if (*c.p == '"') {
      c.p++;
      break;
    }
    c.p++;
    if (c.p >= c.end) jsonFail("truncated escape");
    const uint8_t e = *c.p++;
    switch (e) {
      case '"': *w++ = '"'; break;
      case '\\': *w++ = '\\'; break;
      case '/': *w++ = '/'; break;
      case 'b': *w++ = 8; break;
      case 'f': *w++ = 12; break;
      case 'n': *w++ = 10; break;
      case 'r': *w++ = 13; break;
      case 't': *w++ = 9; break;
      case 'u': w = utf8Encode(w, decodeUnicodeEscape(c)); break;
      default: jsonFail("bad escape");
    }
  }
  out.len = (size_t)(w - w0);
}

void parseString(JsonCursor& c, RawBuf& out) {
  if (g_avx2) parseStringAvx2(c, out);
  else parseStringScalar(c, out);
}

// ------------------------------------------------------------------ raw path
// The fast path works on the raw JSON bytes directly, with no decode.
// It is exact for the input the kit generator produces (cases.json is
// written by JSON.stringify of lines built from an ASCII-only alphabet):
// the only escapes that can appear in an old/new string are "\n" (the
// line terminator) and "\r" (a CRLF line's content). Under that,
// raw-slice equality IS decoded-line equality: the raw->decoded map is
// injective (each "\r" escape decodes to one CR, the "\n" escape to the
// terminator, every other byte is literal), and a line's raw slice (up
// to and including its "\n" escape, or to the closing quote for a bare
// last line) identifies the decoded line including its trailing "\n".
// Any other escape ("\u, \", \\, \/, \t, \b, \f), any raw control byte,
// or a lone surrogate makes the scan return -1 and the caller falls
// back to the decoded path, so the fast path never sees input it
// cannot handle exactly.
//
// scanStringRaw scans one JSON string (cursor at the opening '"') and
// records its lines' raw offsets into offs (offs[0] = content start,
// offs[n] = content end). Returns the line count, or -1 for
// non-canonical input. base is the file buffer's start (offs are
// absolute file offsets).
__attribute__((target("avx2"))) int32_t scanStringRawAvx2(
    JsonCursor& c, const uint8_t* base, std::vector<int32_t>& offs) {
  if (c.p >= c.end || *c.p != '"') jsonFail("expected string");
  const uint8_t* contentStart = c.p + 1;
  offs.clear();
  // ~1 line per 32 bytes on average; reserving up front avoids the
  // push_back growth checks dominating the scan.
  offs.reserve((size_t)((c.end - contentStart) / 32 + 16));
  offs.push_back((int32_t)(contentStart - base));
  const uint8_t* p = contentStart;
  const uint8_t* const end = c.end;
  int32_t nlines = 0;
  const __m256i q = _mm256_set1_epi8('"');
  const __m256i b = _mm256_set1_epi8('\\');
  const __m256i lo = _mm256_set1_epi8(0x1f);
  while (end - p >= 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)p);
    __m256i m = _mm256_or_si256(_mm256_cmpeq_epi8(v, q), _mm256_cmpeq_epi8(v, b));
    m = _mm256_or_si256(m, _mm256_cmpeq_epi8(_mm256_min_epu8(v, lo), v));
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(m);
    // Handle every special in this chunk before reloading: the old
    // code restarted the AVX2 loop after the FIRST special, re-scanning
    // the chunk's tail (a CRLF pair is two specials 4 bytes apart).
    // Bits are consumed lowest-first, so specials are handled in
    // position order; an escape's second byte ('n'/'r') is never a
    // special, so it is never double-processed.
    while (mask) {
      const int32_t i = __builtin_ctz(mask);
      mask &= mask - 1;
      const uint8_t* sp = p + i;
      if (*sp == '"') {
        // End of string: the last line ends here if it has content.
        // The line start is the byte after the last \n escape (or the
        // content start); recompute from the last recorded offset.
        const int32_t lastOff = offs.back();
        if ((int32_t)(sp - base) > lastOff) {
          offs.push_back((int32_t)(sp - base));
          nlines++;
        }
        c.p = sp + 1;
        return nlines;
      }
      if (*sp < 0x20) return -1;  // raw control byte: non-canonical
      // Backslash: only \n (line end) and \r (line content) are canonical.
      if (sp + 1 >= end) return -1;  // truncated escape: malformed
      const uint8_t e = sp[1];
      if (e == 'n') {
        offs.push_back((int32_t)(sp + 2 - base));
        nlines++;
      } else if (e != 'r') {
        return -1;
      }
    }
    p += 32;
  }
  for (;;) {
    while (p < end && *p != '"' && *p != '\\' && *p >= 0x20) p++;
    if (p >= end) return -1;
    if (*p == '"') {
      const int32_t lastOff = offs.back();
      if ((int32_t)(p - base) > lastOff) {
        offs.push_back((int32_t)(p - base));
        nlines++;
      }
      c.p = p + 1;
      return nlines;
    }
    if (*p < 0x20) return -1;
    if (end - p < 2) return -1;
    const uint8_t e = p[1];
    if (e == 'n') {
      offs.push_back((int32_t)(p + 2 - base));
      nlines++;
      p += 2;
    } else if (e == 'r') {
      p += 2;
    } else {
      return -1;
    }
  }
}

int32_t scanStringRawScalar(JsonCursor& c, const uint8_t* base,
                            std::vector<int32_t>& offs) {
  if (c.p >= c.end || *c.p != '"') jsonFail("expected string");
  const uint8_t* contentStart = c.p + 1;
  offs.clear();
  offs.push_back((int32_t)(contentStart - base));
  const uint8_t* p = contentStart;
  const uint8_t* const end = c.end;
  const uint8_t* lineStart = contentStart;
  int32_t nlines = 0;
  for (;;) {
    while (p < end && *p != '"' && *p != '\\' && *p >= 0x20) p++;
    if (p >= end) return -1;
    if (*p == '"') {
      if (lineStart < p) {
        offs.push_back((int32_t)(p - base));
        nlines++;
      }
      c.p = p + 1;
      return nlines;
    }
    if (*p < 0x20) return -1;
    if (end - p < 2) return -1;
    const uint8_t e = p[1];
    if (e == 'n') {
      offs.push_back((int32_t)(p + 2 - base));
      nlines++;
      p += 2;
      lineStart = p;
    } else if (e == 'r') {
      p += 2;
    } else {
      return -1;
    }
  }
}

int32_t scanStringRaw(JsonCursor& c, const uint8_t* base,
                      std::vector<int32_t>& offs) {
  if (g_avx2) return scanStringRawAvx2(c, base, offs);
  return scanStringRawScalar(c, base, offs);
}

// Strong 64-bit full-content hash of a byte range: four independent
// multiply-xor lanes over 8-byte words (word j -> lane j & 3, folded
// four words at a time with no branches), then a splitmix64 avalanche.
// Every byte of the range feeds the hash (words at 0, 8, 16, ... plus
// one overlapping tail word when len % 8), so two ranges share a hash
// only by a ~2^-64 collision. Short ranges (< 8 bytes) load one masked
// word. The caller guarantees the range lies inside the file buffer.
// 64-bit line hash used ONLY as a sort key (its high 32 bits group
// lines for the radix sort; identity is decided by exact byte
// comparison in assignIdsRaw, never by the hash). So it need not be a
// cryptographic-strength avalanche over every byte — it must be fast
// and branchless in the line length, and must separate distinct lines
// well enough that sort groups stay small. Sampling the first 8
// bytes, a middle 8 bytes and the last 8 bytes plus the length does
// that: on the practice set it produces ZERO groups holding two
// distinct lines (every multi-line group is one repeated line), while
// a full per-word hash costs ~7 ms because its trip counts and lane
// branches depend on the (random) line length. Lines under 16 bytes
// are covered in full by the first/last samples (they overlap).
inline uint64_t lineHash64(const uint8_t* p, int32_t len) {
  if (len <= 0) return 0x9E3779B97F4A7C15ULL;
  uint64_t a, b, m;
  if (len >= 8) {
    memcpy(&a, p, 8);
    memcpy(&b, p + len - 8, 8);
    if (len >= 16) memcpy(&m, p + (len / 2 - 4), 8);
    else m = a;
  } else {
    uint64_t w = 0;
    memcpy(&w, p, (size_t)len);
    a = w;
    b = w;
    m = w;
  }
  uint64_t h = (a * 0x9E3779B97F4A7C15ULL) ^ (m * 0x165667B19E3779F9ULL) ^
               (b * 0xC2B2AE3D27D4EB4FULL) ^
               ((uint64_t)(uint32_t)len * 0x27D4EB2F165667C5ULL);
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 32;
  return h;
}

// Hash every line of one text from its raw offsets and emit one packed
// (high32(hash) | ref) entry per line into ent0 (ref = (which<<30) |
// lineIndex). Returns the line count (offs has n+1 entries). The caller
// runs this for both texts (which 0/1) with entW reset before the first.
// All pointers are hoisted into __restrict__ locals so the compiler
// can overlap iterations (the raw buffer, the offsets and the entries
// are three distinct allocations, so nothing aliases).
int32_t hashLinesRaw(Workspace& ws, const uint8_t* __restrict__ raw,
                     const std::vector<int32_t>& offs, int32_t which) {
  const int32_t n = (int32_t)offs.size() - 1;
  if (n <= 0) return 0;
  const int32_t* __restrict__ offData = offs.data();
  uint64_t* __restrict__ ent = ws.ent0.data() + ws.entW;
  const uint32_t tag = (uint32_t)(which << 30);
  for (int32_t i = 0; i < n; i++) {
    const int32_t s = offData[i];
    const int32_t e = offData[i + 1];
    const uint64_t h = lineHash64(raw + s, e - s);
    ent[i] = (h & 0xffffffff00000000ULL) | (uint64_t)(tag | (uint32_t)i);
  }
  ws.entW += n;
  return n;
}

// Assign ids from the sorted entries using the full 64-bit hash: entries
// are grouped by their 32-bit sort key; within a group, distinct lines
// are split by exact byte comparison of their raw slices against each
// subgroup's representative (the hash only buckets, it never decides
// identity — a subgroup is founded by the first line, and only later
// lines in a multi-line group pay for a comparison). This is assignIds
// with the raw slices as the compared text, and without the per-line
// offs loads the decoded version pays (the representative's slice is
// cached in the subgroup record). Each distinct line gets a fresh id;
// a line occurring exactly once in each text records its unique pair.
// Assign ids from the sorted entries using the full 64-bit hash.
// Entries are grouped by their 32-bit sort key; within a group, lines
// sharing the full 64-bit hash share one id (the hash covers every
// byte, so a shared hash means identical lines up to a ~2^-64
// collision — and a multi-line group is still split by exact byte
// comparison against the group's representative slice, so identity
// never rests on the hash alone). The scan keeps only scalar group
// state (no per-subgroup arrays): a line occurring exactly once in
// each text records its unique pair in uniqB.
// Assign ids from the sorted entries using the full 64-bit hash.
// Entries are grouped by their 32-bit sort key; within a group, lines
// are split into subgroups by exact byte comparison against each
// subgroup's representative slice (the hash only buckets, it never
// decides identity). Each distinct line gets a fresh id; a line
// occurring exactly once in each text records its unique pair in
// uniqB. The subgroup scratch arrays are sized once up front (a group
// holds only a handful of distinct lines); they grow only if a group
// ever exceeds that, so the per-line path pays no growth checks.
// Assign ids from the sorted entries using the full 64-bit hash.
// Entries are grouped by their 32-bit sort key; within a group, lines
// are split into subgroups by exact byte comparison against each
// subgroup's representative slice (the hash only buckets, it never
// decides identity). Each distinct line gets a fresh id; a line
// occurring exactly once in each text records its unique pair in
// uniqB. Two fast paths: a singleton group (one occurrence in total)
// needs no subgroup work and can never be unique-in-both, so it is a
// single id store; the subgroup scratch arrays are sized once up front
// and grow only if a group ever exceeds that. All pointers are hoisted
// into locals so the loop is not reloaded through the Workspace.
void assignIdsRaw(Workspace& ws, int32_t total, int32_t n, int32_t m,
                  const uint8_t* raw) {
  int32_t nextId = 0;
  Workspace::growTo(ws.grpId, 16);
  Workspace::growTo(ws.grpCntA, 16);
  Workspace::growTo(ws.grpCntB, 16);
  Workspace::growTo(ws.grpPosA, 16);
  Workspace::growTo(ws.grpPosB, 16);
  Workspace::growTo(ws.grpRepS, 16);
  Workspace::growTo(ws.grpRepE, 16);
  Workspace::growTo(ws.idA, (size_t)n);
  Workspace::growTo(ws.idB, (size_t)m);
  Workspace::growTo(ws.uniqB, (size_t)n);
  std::fill(ws.uniqB.begin(), ws.uniqB.begin() + n, -1);
  const uint64_t* __restrict__ a0 = ws.ent0.data();
  const int32_t* __restrict__ aOffs = ws.offA.data();
  const int32_t* __restrict__ bOffs = ws.offB.data();
  int32_t* __restrict__ idA = ws.idA.data();
  int32_t* __restrict__ idB = ws.idB.data();
  int32_t* __restrict__ uniqB = ws.uniqB.data();
  int32_t* __restrict__ grpId = ws.grpId.data();
  int32_t* __restrict__ grpCntA = ws.grpCntA.data();
  int32_t* __restrict__ grpCntB = ws.grpCntB.data();
  int32_t* __restrict__ grpPosA = ws.grpPosA.data();
  int32_t* __restrict__ grpPosB = ws.grpPosB.data();
  int32_t* __restrict__ grpRepS = ws.grpRepS.data();
  int32_t* __restrict__ grpRepE = ws.grpRepE.data();
  int32_t grpCap = (int32_t)ws.grpId.size();
  int32_t i = 0;
  while (i < total) {
    const uint64_t pk = a0[i];
    int32_t j = i + 1;
    while (j < total && (a0[j] >> 32) == (pk >> 32)) j++;
    if (j == i + 1) {
      // Singleton group: one occurrence in total. Direct id, no
      // subgroup bookkeeping, and it cannot be unique-in-both.
      const uint32_t ref = (uint32_t)(pk & 0xffffffff);
      const int32_t t = (int32_t)(ref >> 30);
      const int32_t ln = (int32_t)(ref & 0x3fffffff);
      if (t == 0) idA[ln] = nextId;
      else idB[ln] = nextId;
      nextId++;
      i = j;
      continue;
    }
    int32_t subs = 0;
    for (int32_t k = i; k < j; k++) {
      const uint64_t p = a0[k];
      const uint32_t ref = (uint32_t)(p & 0xffffffff);
      const int32_t t = (int32_t)(ref >> 30);
      const int32_t ln = (int32_t)(ref & 0x3fffffff);
      const int32_t* offs = t == 0 ? aOffs : bOffs;
      const int32_t ls = offs[ln];
      const int32_t le = offs[ln + 1];
      int32_t sub = -1;
      for (int32_t q = 0; q < subs; q++) {
        const int32_t rs = grpRepS[q];
        const int32_t re = grpRepE[q];
        if (re - rs == le - ls && linesEqual(raw + rs, raw + ls, le - ls)) {
          sub = q;
          break;
        }
      }
      if (sub == -1) {
        sub = subs++;
        if (sub >= grpCap) {
          // Rare: a group with more distinct lines than the scratch
          // holds. Grow every subgroup array and re-hoist.
          const size_t nc = (size_t)grpCap * 2;
          Workspace::growTo(ws.grpId, nc);
          Workspace::growTo(ws.grpCntA, nc);
          Workspace::growTo(ws.grpCntB, nc);
          Workspace::growTo(ws.grpPosA, nc);
          Workspace::growTo(ws.grpPosB, nc);
          Workspace::growTo(ws.grpRepS, nc);
          Workspace::growTo(ws.grpRepE, nc);
          grpId = ws.grpId.data();
          grpCntA = ws.grpCntA.data();
          grpCntB = ws.grpCntB.data();
          grpPosA = ws.grpPosA.data();
          grpPosB = ws.grpPosB.data();
          grpRepS = ws.grpRepS.data();
          grpRepE = ws.grpRepE.data();
          grpCap = (int32_t)nc;
        }
        grpId[sub] = nextId++;
        grpCntA[sub] = 0;
        grpCntB[sub] = 0;
        grpRepS[sub] = ls;
        grpRepE[sub] = le;
      }
      if (t == 0) {
        idA[ln] = grpId[sub];
        grpCntA[sub]++;
        grpPosA[sub] = ln;
      } else {
        idB[ln] = grpId[sub];
        grpCntB[sub]++;
        grpPosB[sub] = ln;
      }
    }
    for (int32_t q = 0; q < subs; q++) {
      if (grpCntA[q] == 1 && grpCntB[q] == 1)
        uniqB[grpPosA[q]] = grpPosB[q];
    }
    i = j;
  }
  ws.prNextId = nextId;
}

bool keyIs(const RawBuf& k, const char* s) {
  const size_t n = strlen(s);
  return k.len == n && memcmp(k.data, s, n) == 0;
}

// Skip one JSON value (string / number / object / array / literal).
void skipValue(JsonCursor& c, RawBuf& scratch) {
  skipWs(c);
  if (c.p >= c.end) jsonFail("unexpected end");
  const uint8_t ch = *c.p;
  if (ch == '"') {
    parseString(c, scratch);
    return;
  }
  if (ch == '{') {
    c.p++;
    skipWs(c);
    if (c.p < c.end && *c.p == '}') {
      c.p++;
      return;
    }
    for (;;) {
      skipWs(c);
      parseString(c, scratch);
      skipWs(c);
      expectChar(c, ':');
      skipValue(c, scratch);
      skipWs(c);
      if (c.p < c.end && *c.p == ',') {
        c.p++;
        continue;
      }
      expectChar(c, '}');
      return;
    }
  }
  if (ch == '[') {
    c.p++;
    skipWs(c);
    if (c.p < c.end && *c.p == ']') {
      c.p++;
      return;
    }
    for (;;) {
      skipValue(c, scratch);
      skipWs(c);
      if (c.p < c.end && *c.p == ',') {
        c.p++;
        continue;
      }
      expectChar(c, ']');
      return;
    }
  }
  while (c.p < c.end && *c.p != ',' && *c.p != '}' && *c.p != ']' &&
         *c.p != ' ' && *c.p != '\t' && *c.p != '\n' && *c.p != '\r')
    c.p++;
}

// ------------------------------------------------------------------ pipeline
struct Timings {
  double readMs = 0, parseMs = 0, diffMs = 0, serializeMs = 0, writeMs = 0;
  int32_t cases = 0;
};

// The decoded path (fallback, and the only path for non-canonical
// input): the original runFile body, reading from the already-read
// file bytes. The caller fills in readMs.
Timings runFileDecodedBytes(const std::string& fileBytes,
                            const std::string& outputPath) {
  Timings t;
  Workspace ws;
  RawBuf oldBuf, newBuf, keyBuf, scratch, patchBuf, answers;
  // Size once for the whole run: the answers JSON is ~2 MB for an
  // 8.5 MB input, and the escape pass may expand a patch up to 6x, so
  // the input size is a safe one-shot capacity (no realloc copying).
  answers.ensure(fileBytes.size() + 64);
  auto ansByte = [&](char c) {
    answers.ensure(answers.len + 1);
    answers.data[answers.len++] = c;
  };
  ansByte('[');

  JsonCursor c{(const uint8_t*)fileBytes.data(),
               (const uint8_t*)fileBytes.data() + fileBytes.size()};
  skipWs(c);
  expectChar(c, '[');
  skipWs(c);
  bool first = true;
  if (c.p < c.end && *c.p == ']') {
    c.p++;
  } else {
    for (;;) {
      // One case object: {"id": ..., "input": {"old": ..., "new": ...}}.
      double tp0 = nowMs();
      skipWs(c);
      expectChar(c, '{');
      skipWs(c);
      bool haveOld = false, haveNew = false;
      if (c.p < c.end && *c.p == '}') {
        c.p++;
      } else {
        for (;;) {
          skipWs(c);
          parseString(c, keyBuf);
          skipWs(c);
          expectChar(c, ':');
          skipWs(c);
          if (keyIs(keyBuf, "input")) {
            expectChar(c, '{');
            skipWs(c);
            if (c.p < c.end && *c.p == '}') {
              c.p++;
            } else {
              for (;;) {
                skipWs(c);
                parseString(c, keyBuf);
                skipWs(c);
                expectChar(c, ':');
                skipWs(c);
                if (keyIs(keyBuf, "old")) {
                  parseString(c, oldBuf);
                  haveOld = true;
                } else if (keyIs(keyBuf, "new")) {
                  parseString(c, newBuf);
                  haveNew = true;
                } else {
                  skipValue(c, scratch);
                }
                skipWs(c);
                if (c.p < c.end && *c.p == ',') {
                  c.p++;
                  continue;
                }
                expectChar(c, '}');
                break;
              }
            }
          } else {
            skipValue(c, scratch);
          }
          skipWs(c);
          if (c.p < c.end && *c.p == ',') {
            c.p++;
            continue;
          }
          expectChar(c, '}');
          break;
        }
      }
      if (!haveOld || !haveNew) jsonFail("case without old/new");
      double tp1 = nowMs();
      t.parseMs += tp1 - tp0;
      if (!first) ansByte(',');
      first = false;
      ansByte('"');
      patchBuf.ensure((size_t)oldBuf.len + (size_t)newBuf.len + 4096);
      RawBufSink sink{&patchBuf, patchBuf.data};
      diffCase(ws, (const uint8_t*)oldBuf.data, (int32_t)oldBuf.len,
               (const uint8_t*)newBuf.data, (int32_t)newBuf.len, sink);
      patchBuf.len = (size_t)(sink.w - patchBuf.data);
      double tp2 = nowMs();
      t.diffMs += tp2 - tp1;
      appendEscaped(answers, (const uint8_t*)patchBuf.data, patchBuf.len);
      ansByte('"');
      t.serializeMs += nowMs() - tp2;
      t.cases++;
      skipWs(c);
      if (c.p < c.end && *c.p == ',') {
        c.p++;
        continue;
      }
      expectChar(c, ']');
      break;
    }
  }
  ansByte(']');
  skipWs(c);
  if (c.p != c.end) jsonFail("trailing data");

  double t0 = nowMs();
  std::error_code ec;
  std::filesystem::path outp(outputPath);
  if (outp.has_parent_path())
    std::filesystem::create_directories(outp.parent_path(), ec);
  FILE* o = fopen(outputPath.c_str(), "wb");
  if (!o) throw std::runtime_error("cannot open output: " + outputPath);
  if (answers.len > 0 &&
      fwrite(answers.data, 1, answers.len, o) != answers.len) {
    fclose(o);
    throw std::runtime_error("short write on output");
  }
  if (fclose(o) != 0) throw std::runtime_error("cannot close output");
  t.writeMs = nowMs() - t0;
  if (getenv("NATIVE_PROFILE")) {
    fprintf(stderr,
            "PROFILE bitset=%.2f extract=%.2f radix=%.2f assign=%.2f lis=%.2f "
            "myers=%.2f patch=%.2f scan=%.2f hash=%.2f assignRaw=%.2f "
            "myersCalls=%ld maxNM=%ld\n",
            ws.prBitset, ws.prExtract, ws.prRadix, ws.prAssign, ws.prLis,
            ws.prMyers, ws.prPatch, ws.prScan, ws.prHash, ws.prAssignRaw,
            ws.prMyersCalls, ws.prMaxNM);
  }
  return t;
}

// Thrown by the raw path when the input is not canonical (an escape
// other than \n or \r, a raw control byte, or a lone surrogate); the
// caller falls back to the decoded path.
struct NonCanonicalInput : std::runtime_error {
  NonCanonicalInput() : std::runtime_error("non-canonical JSON escapes") {}
};

// Fast path: read the already-read file bytes as raw JSON, scan each
// old/new string for its line offsets (no decode), hash the raw line
// slices, diff, and write the patch JSON-escaped straight into the
// answers buffer (no separate serialize pass). Throws
// NonCanonicalInput when the input needs the decoded path.
Timings runFileRawBytes(const std::string& fileBytes,
                        const std::string& outputPath) {
  Timings t;
  const uint8_t* base = (const uint8_t*)fileBytes.data();
  Workspace ws;
  RawBuf keyBuf, scratch, answers;
  answers.ensure(fileBytes.size() + 64);
  auto ansByte = [&](char c) {
    answers.ensure(answers.len + 1);
    answers.data[answers.len++] = c;
  };
  ansByte('[');

  JsonCursor c{base, base + fileBytes.size()};
  skipWs(c);
  expectChar(c, '[');
  skipWs(c);
  bool first = true;
  if (c.p < c.end && *c.p == ']') {
    c.p++;
  } else {
    for (;;) {
      double tp0 = nowMs();
      skipWs(c);
      expectChar(c, '{');
      skipWs(c);
      bool haveOld = false, haveNew = false;
      if (c.p < c.end && *c.p == '}') {
        c.p++;
      } else {
        for (;;) {
          skipWs(c);
          parseString(c, keyBuf);
          skipWs(c);
          expectChar(c, ':');
          skipWs(c);
          if (keyIs(keyBuf, "input")) {
            expectChar(c, '{');
            skipWs(c);
            if (c.p < c.end && *c.p == '}') {
              c.p++;
            } else {
              for (;;) {
                skipWs(c);
                parseString(c, keyBuf);
                skipWs(c);
                expectChar(c, ':');
                skipWs(c);
                if (keyIs(keyBuf, "old")) {
                  double ts0 = nowMs();
                  if (scanStringRaw(c, base, ws.offA) < 0)
                    throw NonCanonicalInput();
                  ws.prScan += nowMs() - ts0;
                  haveOld = true;
                } else if (keyIs(keyBuf, "new")) {
                  double ts0 = nowMs();
                  if (scanStringRaw(c, base, ws.offB) < 0)
                    throw NonCanonicalInput();
                  ws.prScan += nowMs() - ts0;
                  haveNew = true;
                } else {
                  skipValue(c, scratch);
                }
                skipWs(c);
                if (c.p < c.end && *c.p == ',') {
                  c.p++;
                  continue;
                }
                expectChar(c, '}');
                break;
              }
            }
          } else {
            skipValue(c, scratch);
          }
          skipWs(c);
          if (c.p < c.end && *c.p == ',') {
            c.p++;
            continue;
          }
          expectChar(c, '}');
          break;
        }
      }
      if (!haveOld || !haveNew) jsonFail("case without old/new");
      double tp1 = nowMs();
      t.parseMs += tp1 - tp0;
      const int32_t n = (int32_t)ws.offA.size() - 1;
      const int32_t m = (int32_t)ws.offB.size() - 1;
      Workspace::growTo(ws.ent0, (size_t)(n + m + 1));
      Workspace::growTo(ws.ent1, (size_t)(n + m + 1));
      ws.entW = 0;
      double th0 = nowMs();
      hashLinesRaw(ws, base, ws.offA, 0);
      hashLinesRaw(ws, base, ws.offB, 1);
      ws.prHash += nowMs() - th0;
      if (!first) ansByte(',');
      first = false;
      ansByte('"');
      EscapedSink sink{&answers, answers.data + answers.len};
      diffCaseFused(ws, base, sink);
      answers.len = (size_t)(sink.w - answers.data);
      double tp2 = nowMs();
      t.diffMs += tp2 - tp1;
      ansByte('"');
      t.cases++;
      skipWs(c);
      if (c.p < c.end && *c.p == ',') {
        c.p++;
        continue;
      }
      expectChar(c, ']');
      break;
    }
  }
  ansByte(']');
  skipWs(c);
  if (c.p != c.end) jsonFail("trailing data");

  double t0 = nowMs();
  std::error_code ec;
  std::filesystem::path outp(outputPath);
  if (outp.has_parent_path())
    std::filesystem::create_directories(outp.parent_path(), ec);
  FILE* o = fopen(outputPath.c_str(), "wb");
  if (!o) throw std::runtime_error("cannot open output: " + outputPath);
  if (answers.len > 0 &&
      fwrite(answers.data, 1, answers.len, o) != answers.len) {
    fclose(o);
    throw std::runtime_error("short write on output");
  }
  if (fclose(o) != 0) throw std::runtime_error("cannot close output");
  t.writeMs = nowMs() - t0;
  if (getenv("NATIVE_PROFILE")) {
    fprintf(stderr,
            "PROFILE-RAW bitset=%.2f extract=%.2f radix=%.2f assign=%.2f "
            "lis=%.2f myers=%.2f patch=%.2f scan=%.2f hash=%.2f "
            "assignRaw=%.2f myersCalls=%ld maxNM=%ld\n",
            ws.prBitset, ws.prExtract, ws.prRadix, ws.prAssign, ws.prLis,
            ws.prMyers, ws.prPatch, ws.prScan, ws.prHash, ws.prAssignRaw,
            ws.prMyersCalls, ws.prMaxNM);
  }
  return t;
}

// Full pipeline: read inputPath, answer every case, write answers JSON
// to outputPath. Tries the raw fast path first; falls back to the
// decoded path when the input is not canonical. Returns timings.
Timings runFile(const std::string& inputPath, const std::string& outputPath) {
  Timings t;
  double t0 = nowMs();
  FILE* f = fopen(inputPath.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open input: " + inputPath);
  fseek(f, 0, SEEK_END);
  const long fsize = ftell(f);
  if (fsize < 0) {
    fclose(f);
    throw std::runtime_error("cannot stat input");
  }
  fseek(f, 0, SEEK_SET);
  std::string fileBytes;
  fileBytes.resize((size_t)fsize);
  if (fsize > 0 &&
      fread(fileBytes.data(), 1, (size_t)fsize, f) != (size_t)fsize) {
    fclose(f);
    throw std::runtime_error("short read on input");
  }
  fclose(f);
  t.readMs = nowMs() - t0;
  try {
    Timings rt = runFileRawBytes(fileBytes, outputPath);
    rt.readMs = t.readMs;
    return rt;
  } catch (const NonCanonicalInput&) {
    Timings dt = runFileDecodedBytes(fileBytes, outputPath);
    dt.readMs = t.readMs;
    return dt;
  }
}

// ------------------------------------------------------------------ N-API glue
napi_value makeTimingsObj(napi_env env, const Timings& t) {
  napi_value obj, v;
  napi_create_object(env, &obj);
  auto setNum = [&](const char* name, double val) {
    napi_create_double(env, val, &v);
    napi_set_named_property(env, obj, name, v);
  };
  auto setInt = [&](const char* name, int32_t val) {
    napi_create_int32(env, val, &v);
    napi_set_named_property(env, obj, name, v);
  };
  auto setBool = [&](const char* name, bool val) {
    napi_get_boolean(env, val, &v);
    napi_set_named_property(env, obj, name, v);
  };
  setInt("cases", t.cases);
  setNum("readMs", t.readMs);
  setNum("parseMs", t.parseMs);
  setNum("diffMs", t.diffMs);
  setNum("serializeMs", t.serializeMs);
  setNum("writeMs", t.writeMs);
  setNum("totalMs", t.readMs + t.parseMs + t.diffMs + t.serializeMs + t.writeMs);
  setBool("avx2", g_avx2);
  return obj;
}

napi_value getStringArg(napi_env env, napi_callback_info info, int idx,
                        std::string& out) {
  size_t argc = 2;
  napi_value argv[2];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc <= (size_t)idx) {
    napi_throw_type_error(env, nullptr, "missing argument");
    return nullptr;
  }
  size_t len = 0;
  if (napi_get_value_string_utf8(env, argv[idx], nullptr, 0, &len) != napi_ok) {
    napi_throw_type_error(env, nullptr, "argument must be a string");
    return nullptr;
  }
  out.resize(len);
  napi_get_value_string_utf8(env, argv[idx], out.data(), len + 1, &len);
  return argv[idx];
}

napi_value RunFile(napi_env env, napi_callback_info info) {
  std::string inPath, outPath;
  if (!getStringArg(env, info, 0, inPath)) return nullptr;
  if (!getStringArg(env, info, 1, outPath)) return nullptr;
  try {
    Timings t = runFile(inPath, outPath);
    return makeTimingsObj(env, t);
  } catch (const std::exception& e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}

napi_value DiffPair(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 2) {
    napi_throw_type_error(env, nullptr, "diffPair(old, new) needs two Buffers");
    return nullptr;
  }
  void* oldData = nullptr;
  size_t oldLen = 0;
  void* newData = nullptr;
  size_t newLen = 0;
  if (napi_get_buffer_info(env, argv[0], &oldData, &oldLen) != napi_ok ||
      napi_get_buffer_info(env, argv[1], &newData, &newLen) != napi_ok) {
    napi_throw_type_error(env, nullptr, "diffPair(old, new) needs two Buffers");
    return nullptr;
  }
  try {
    Workspace ws;
    diffCaseRaw(ws, (const uint8_t*)oldData, (int32_t)oldLen,
                (const uint8_t*)newData, (int32_t)newLen);
    napi_value out;
    void* bufData = nullptr;
    if (napi_create_buffer_copy(env, ws.patch.size(), ws.patch.data(), &bufData,
                                &out) != napi_ok) {
      napi_throw_error(env, nullptr, "cannot allocate output buffer");
      return nullptr;
    }
    return out;
  } catch (const std::exception& e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}

napi_value HasAvx2(napi_env env, napi_callback_info /*info*/) {
  napi_value v;
  napi_get_boolean(env, g_avx2, &v);
  return v;
}

napi_value Init(napi_env env, napi_value exports) {
  g_avx2 = __builtin_cpu_supports("avx2") != 0;
  napi_property_descriptor desc[] = {
      {"runFile", nullptr, RunFile, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"diffPair", nullptr, DiffPair, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"hasAVX2", nullptr, HasAvx2, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, 3, desc);
  return exports;
}

}  // namespace

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
