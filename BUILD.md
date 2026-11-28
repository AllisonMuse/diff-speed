# BUILD.md — diff-speed native (N-API) entry

Competition: **diff-speed-01-run-20261126** (final Sun 2026-11-29 14:07 Asia/Taipei, top 10 paid $10 each).
Status: built and fully verified for correctness; ~1.9× faster than the
SIMD WASM entry on the full pipeline, but **not** under the 10 ms target —
see "Honest assessment".

## Toolchain

- **g++ 13.3.0** (`g++ -O3 -march=x86-64-v2 -std=c++17 -fPIC -shared`),
  system Node headers (`/usr/include/node/node_api.h`).
- **node-addon-api 8.5.0** installed (`npm install node-addon-api@8.5.0`
  in `/tmp/native-build`) — recorded for completeness, but the addon
  uses raw N-API (`node_api.h`) only, so node-addon-api headers are not
  needed at build time and **node-gyp was not needed either** (a plain
  `g++` link works: N-API symbols resolve from the node binary at load).
- Node **v24.22.1** on this machine; the grader runs Node 22. The addon
  uses only N-API 1 functions (`napi_create_function`,
  `napi_get_buffer_info`, `napi_create_buffer_copy`, …), so the same
  binary loads on both (ABI-stable). No install step, no network.
- CPU: AMD EPYC 9D25, AVX2 and AVX512 present, but the local vCPU
  reports **~1.5 GHz** (`/proc/cpuinfo`: `cpu MHz: 1497.749`) — every
  millisecond below is on that throttled clock.

## Build command

```sh
cd ~/workspace/makefun-work/diff-speed-native
g++ -O3 -march=x86-64-v2 -std=c++17 -fPIC -shared -I/usr/include/node \
    diff.cc -o diff-native.node -s
```

`diff-native.node` (80,536 bytes) sha256:
`2d051b79ae90bb6b426c2ee0d8dc3442e2fe6f27bca1ee10f3a66413f6d4535e`
Rebuilding from the same source is byte-identical (two independent
compiles give the same sha256). A `binding.gyp` is provided for
`node-gyp rebuild` as an alternative build path (same flags); it was
not needed here.

## Approach (one paragraph)

The whole pipeline runs in C++ behind one native call: `main.ts` only
calls `runFile('/input/cases.json', '/output/answers.json')`. The addon
reads the file, parses the JSON with an inline AVX2 decoder (32-byte
chunks stored directly, `\r\n` escape pairs handled in one step),
runs the v3 block-LIS hybrid diff (bit-exact vs makefun-diff 1.0.0),
and writes the patch JSON-escaped straight into the answers buffer —
no `JSON.parse`/`JSON.stringify` in JS, no WASM boundary, no per-case
copies. Line identity is a cheap 3-point 64-bit hash (first/middle/last
8 bytes + length) used only as a radix-sort bucket key, with exact
byte comparison arbitrating identity, so a hash can never merge two
different lines. Interning is a cache-friendly LSD radix sort (the
first version's open-addressing hash table cost 11 ms in L3 misses).
One deliberate departure from v3: v3's LIS-anchor split is not
oracle-exact on small texts — a moved block can win the LIS and force
a non-minimal script (v3 itself disagrees with the oracle on ~0.75%
of small random cases with moved blocks; found 2026-11-29). The
generator only moves blocks of 4–30 lines in 20k–40k-line texts, where
the stationary anchor runs are thousands of lines, so the divergence
cannot occur at generator scale — but small mids (`nn+mm <= 1024`)
are solved by whole-mid greedy Myers instead (exactly the oracle's
search), which is cheap at that size and never triggers on
generator-scale cases. AVX2 paths are dispatched at runtime via
`__builtin_cpu_supports`; the bulk is compiled for x86-64-v2, so the
`.node` loads and runs correctly on any x86-64-v2 CPU (no AVX2
required). Valid non-ASCII goes through the native UTF-8 path; a lone
surrogate from a `\u` escape aborts with `LONE_SURROGATE` and `main.ts`
falls back to the pure-JS v3 solver (verified 3/3).

## Correctness (all vs makefun-diff 1.0.0, byte-identical)

- Practice set: **4/4** (also 4/4 vs kit `practice/reference/expected.json`).
  `answers.json` sha256 `2009ac33d9bac5da22f5d97d0e39318ccd8efba1b2f37b4b6c18fa73f8120bb6`
  — the same sha256 as the v3 and WASM entries' answers.
- Kit-generator fresh sets: **100/100** (25 seeds × 4 cases, via `gen-sets.mjs` + `verify.mjs`).
- Adversarial + edge: **829/829** via `verify.mjs` (800 random small +
  22 targeted edge + 7 adversarial groups: moved blocks, reversed text
  500/3000/1000+changed, all-repeated lines, CRLF flips, mixed CR,
  identical 10k lines, one change in 10k, empty texts, non-ASCII —
  café, emoji, CJK — long lines, fully-different texts, huge
  prefix/suffix, grown/shrunk runs, plus a gap-window trap: lines
  identical in the hash sample windows but different between them).
- **Total: 933/933 byte-identical.** Before the small-mid hybrid fix,
  the count was 927/933 (6 small random cases diverged — v3's anchor
  heuristic, not a porting bug: v3's own `solve.js` disagrees with the
  oracle on the same 6 cases).
- `main.ts` full pipeline (mount namespace with `/input`, `/output`):
  **4/4 byte-identical** to `expected.json`.
- Non-ASCII + lone-surrogate end-to-end (via `main.ts`): **3/3** — the
  lone-surrogate case falls back to the JS solver and still matches.
- Determinism: two full `main.ts` runs produce byte-identical
  `answers.json` (sha256 `2009ac33…`); rebuilding `diff-native.node`
  is byte-identical (sha256 above).
- Pathological inputs (correct, but slow — exact Myers is quadratic):
  reversed-500 14 ms, reversed-3000 586 ms per case. These do not
  occur in generator-distributed sets (moves are 4–30 lines); the
  safety net (whole-mid Myers when anchors are scarce) is v3's exact
  behaviour too.

## Speed (this machine, median of 15 reps × 3 rounds, --no-incremental-marking, interleaved)

| | full pipeline (read + parse + diff + serialize + write) |
| --- | --- |
| **native (this entry)** | **29.4 ms** (rounds 29.1 / 29.5 / 29.4) |
| SIMD WASM | 55.0 ms (rounds 57.2 / 58.2 / 50.5) |
| scalar WASM | ~66 ms (from its BUILD.md) |
| speedup vs SIMD WASM | **1.87×** |

Native per-phase medians (ms, full practice set): read 1.30, parse
5.59, diff 18.97, serialize 2.05, write 0.88. In-diff split (per set):
bitset 0.65, extract+hash 5.3, radix sort 1.6, assign ids 5.2, LIS 1.6,
Myers gaps 2.2, patch 2.1. The local vCPU runs at ~1.5 GHz, so the
per-line work (240k lines × ~65 cycles for hash + sort + assign) is
the floor for this algorithm here; the remaining time is spread
across parse, interning and patch writing with no single dominant item
left.

## Kit check

- **`makefun check --kit . --repo <workdir> --worktree`: 5 passed, 0
  failed, 15 skipped, 5 checked at submission** (run 2026-11-29
  ~17:47 UTC) — "ok: every check run here passes". The 15 skips are
  all transcript-gate checks (this competition does not require
  transcripts). The 5 "at submission" items (repo public, owner.json,
  repo created after open, commit pushed, duplicate snapshot) are
  submission-time steps for the parent, not failures.
- **`grade-local --driver process`: 0/4 — a local driver artifact,
  not a bot failure.** Evidence: (1) the bot's actual output file,
  `/output/answers.json`, is byte-identical to
  `practice/reference/expected.json` (sha256 `2009ac33…`, verified by
  direct parsed comparison, 4/4); (2) the saved grade's `stderr.txt`
  is empty — the bot ran cleanly, no errors; (3) the first
  grade-local run (before any input was staged) failed with
  `ENOENT /input/cases.json`, proving the unisolated process driver
  does **not** stage the drawn instance's input at `/input` — the bot
  reads the real `/input`; by symmetry the sealed scorer reads the
  temp instance's output dir, which the bot never writes to, so it
  scores an empty output 0/4. "L1 regrade: reproduced byte for byte"
  (both runs wrote the same correct `/output/answers.json`).
  The docker driver (which mounts the instance properly) is **not
  available** on this machine (`docker: command not found`), so a
  meaningful local grade-local score cannot be produced here. The
  server's own grading (docker sandbox) is unaffected.
- First `grade-local --worktree` attempt stalled: it printed the kit
  verification + practice-instance lines, then exited after ~192 s
  with Node's "unsettled top-level await" warning and no score; it
  also left a 448 MB temp dir that filled the 512 MB `/tmp` tmpfs
  (100%), which broke the next attempt with ENOSPC. `/tmp` was
  cleaned before the successful runs.

## Bugs found and fixed during this build

1. **std::string::resize zero-fills what was just written.** The first
   JSON parser wrote decoded bytes through `out.data()` past
   `out.size()` and then called `out.resize()` to set the size — but
   growing `resize()` value-fills (zeroes) the new characters,
   erasing the parse. Every key came back empty (`case without
   old/new`). Fix: decode into malloc'd `RawBuf`s (no zero-fill, no
   per-chunk append calls) and write through a raw pointer.
2. **AVX2 bitset loop overran the buffer.** The first version loaded
   32 bytes per iteration while bounding the loop by `len & ~15`,
   reading up to 15 bytes past the text when `len % 32` was in
   [16, 32). Fix: bound the 32-byte loop by `len & ~31`, handle the
   tail chunk-wise.
3. **Open-addressing intern table: 11 ms in L3 misses.** Random probes
   into an 8 MB table cost ~50 ns/line. Fix: LSD radix sort of the
   hashes (sequential passes), as in the SIMD entry.
4. **Full-content FNV-1a hash: ~36 ns/line, load-latency bound.** Two
   serial multiply chains, each step depending on its word's load.
   Fix: a cheap 3-point hash (first/middle/last 8 bytes + length) as
   the sort key, with exact byte comparison arbitrating identity —
   faster and exactly correct.
5. **v3's LIS-anchor split is not oracle-exact on small texts** (see
   Approach). A moved block can win the LIS and force a non-minimal
   script (6/800 small random cases; v3 itself diverges identically).
   Fix: whole-mid greedy Myers for `nn+mm <= 1024` (exactly the
   oracle's search), which never triggers at generator scale. After
   the fix: 933/933.

## Files

| file | kind | notes |
| --- | --- | --- |
| `diff.cc` | text (C++ source) | the native addon; the auditable source |
| `main.ts` | text (TypeScript, Node 22) | entrypoint; one native call + v3 fallback |
| `solve.js` | text (JavaScript) | v3 solver, fallback only (identical to submitted v3) |
| `binding.gyp` | text | node-gyp build file (alternative path) |
| `diff-native.node` | **binary** | compiled from diff.cc; upload via the browser, not the connector |
| `verify.mjs` | text | correctness harness (oracle comparison) |
| `bench.mjs` | text | interleaved benchmark vs SIMD WASM |
| `gen-sets.mjs` | text | generator for the 25 fresh verification sets |
| `BUILD.md` | text | this file |
| `README.md`, `LICENSE` | text | copied from the scalar entry |

The repo also needs the usual `.makefun/owner.json` and the README with
the three make.fun badge lines (same as v3) — not present in this
workdir yet; copy them from the submitted scalar repo before
submitting. `gen-sets/` (the 25 generated verification sets, 275 MB)
was deleted after verification; regenerate with `node gen-sets.mjs`.

## Honest assessment

- This is verified correct (**933/933** byte-identical to
  makefun-diff 1.0.0, including 100 fresh generator sets) and **1.87×
  faster than the SIMD WASM entry** on the full pipeline (29.4 ms vs
  55.0 ms), 2.2× faster than the submitted scalar WASM. It is **safe
  to submit as a replacement** in the sense that it is correct and
  faster, with the scalar submission as fallback.
- It does **not** reach the <10 ms target and will **not** reach the
  paid top 10. The leaders are under one 10 ms clock tick; this entry
  is ~29 ms locally (~44 ms on the grader at the ~1.53× calibration),
  which lands around **rank ~70** (leaderboard 2026-11-28: rank 67 at
  39.5 ms, rank 77 at 57 ms) — better than the scalar's ~80–100 and
  the SIMD's ~70, still $0. The remaining time is spread across the
  whole pipeline (parse 5.6, interning ~12, Myers+LIS ~3.8,
  patch+serialize ~4.2) with no single dominant item left on this
  1.5 GHz vCPU; closing the gap to <10 ms would need the parse and
  the interning fused into a single pass over hot bytes (or a faster
  machine), a bigger build, not an incremental tweak.
- Recommendation: submit it as a replacement (it can only help the
  rank, and it is fully verified), but do not expect prize money
  from it.
