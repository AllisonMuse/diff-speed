# BUILD.md — diff-speed FUSED native (N-API) entry

Competition: **diff-speed-01-run-20261126** (final Sun 2026-11-29 14:07 Asia/Taipei, top 10 paid $10 each).
Status: built and fully verified for correctness; **22.4 ms** end-to-end on the
full practice pipeline — faster than the submitted native entry (29.4 ms) but
**not** under the 10 ms target — see "Honest assessment". This is the fused
attempt J ordered ("再拚一次原生融合版"): parse + interning fused into a single
pass over the raw JSON bytes (no separate JSON.parse, no decoded buffers).

## Toolchain

- **g++ 13.3.0** (`g++ -O3 -march=x86-64-v2 -std=c++17 -fPIC -shared`),
  system Node headers (`/usr/include/node/node_api.h`).
- Raw N-API only (`node_api.h`); **no node-gyp, no install step, no network**.
  The addon uses only N-API 1 functions, so the same binary loads on Node 22
  (grader) and Node 24 (here) — ABI-stable.
- Node **v24.22.1** on this machine; the grader runs Node 22.
- CPU: AMD EPYC 9D25, AVX2 and AVX512 present, but the local vCPU reports
  **~1.5 GHz** (`/proc/cpuinfo`: `cpu MHz: 1497.749`) — every millisecond
  below is on that throttled clock.

## Build command

```sh
cd ~/workspace/makefun-work/diff-speed-native-fused
g++ -O3 -march=x86-64-v2 -std=c++17 -fPIC -shared -I/usr/include/node \
    diff.cc -o diff-native.node -s
```

`diff-native.node` (101,152 bytes) sha256:
`d6853c7e9b56cc2067d0a9169fd78778dad335b6c32e930d4747034acb4a3323`
Rebuilding from the same source is byte-identical (two independent compiles
give the same sha256). A `binding.gyp` is provided for `node-gyp rebuild` as
an alternative build path (same flags); it was not needed here.

## Approach (one paragraph)

The whole pipeline runs in C++ behind one native call: `main.ts` only calls
`runFile('/input/cases.json', '/output/answers.json')`. The addon reads the
file once, then for each case scans the raw JSON bytes with an AVX2 scanner
(`scanStringRaw`, 32-byte chunks, all specials in a chunk handled from one
movemask — no re-scan) that records each line's raw slice (offsets into the
file buffer, no decoding, no copies) and rejects any escape other than `\n`
/ `\r` (anything else falls back to the decoded path). Each line is hashed
with a cheap branchless 3-point hash (first 8 bytes + middle 8 bytes + last 8
bytes + length) used only as a radix-sort bucket key; lines are interned by
an LSD radix sort plus exact byte comparison (`assignIdsRaw`), so a hash can
never merge two different lines. The diff itself is the v3 block-LIS hybrid
(common prefix/suffix, LIS anchors over unique-in-both lines, exact greedy
Myers on the gaps, whole-mid Myers for `nn+mm <= 1024` — see the native
BUILD.md for why the small-mid fix exists), and the patch is written
JSON-escaped straight into the answers buffer through an `EscapedSink`
(content via plain memcpy, a trailing CR via `cr()`, one batched `line()`
call per patch line). No `JSON.parse`/`JSON.stringify` in JS, no WASM
boundary, no per-case copies, no decoded buffers on the fast path.

## Correctness (all vs makefun-diff 1.0.0, byte-identical)

- Practice set: **4/4** (also 4/4 vs kit `practice/reference/expected.json`).
  `answers.json` sha256 `2009ac33d9bac5da22f5d97d0e39318ccd8efba1b2f37b4b6c18fa73f8120bb6`
  — the same sha256 as the v3, WASM and native entries' answers.
- Kit-generator fresh sets: **100/100** (25 seeds × 4 cases, via `gen-sets.mjs` + `verify.mjs`).
- Adversarial + edge: **829/829** via `verify.mjs` (800 random small +
  22 targeted edge + 7 adversarial groups: moved blocks, reversed text
  500/3000/1000+changed, all-repeated lines, CRLF flips, mixed CR,
  identical 10k lines, one change in 10k, empty texts, non-ASCII —
  café, emoji, CJK — long lines, fully-different texts, huge
  prefix/suffix, grown/shrunk runs, plus a gap-window trap: lines
  identical in the hash sample windows but different between them).
- **Total: 933/933 byte-identical.**
- Determinism: two full `runFile` runs produce byte-identical
  `answers.json` (sha256 `2009ac33…`); rebuilding `diff-native.node`
  is byte-identical (sha256 above).
- Non-ASCII / lone-surrogate input: the raw-path scan rejects any escape
  other than `\n` / `\r`, so such input falls back to the decoded path
  (which handles it via the v3 JS fallback in `main.ts`, as in the native
  entry). The fast path is only taken for canonical generator output.

## Speed (this machine, median of 15 reps × 3 rounds, --no-incremental-marking, interleaved)

| | full pipeline (read + parse + diff + serialize + write) |
| --- | --- |
| **fused native (this entry)** | **22.4 ms** (rounds 23.97 / 23.93 / 23.14 in the last bench; overall median 22.36 ms) |
| native (submitted, 01a22349) | 28.1–29.7 ms (same bench) |
| SIMD WASM | 55.0 ms |
| speedup vs submitted native | **1.25×** (22.4 vs 28.1 ms) |

Fused per-phase medians (ms, full practice set): read 1.20, parse 3.66
(scan 3.95), diff 16.32, serialize 0.00, write 0.75. In-diff split (per set,
from `NATIVE_PROFILE`): hash 2.20, radix sort 1.75, assign ids 5.05, LIS 1.76,
Myers gaps 2.15, patch 3.28. The local vCPU runs at ~1.5 GHz; the remaining
time is spread across interning (radix + assign ≈ 6.8 ms, dominated by
random L2/L3 accesses for the id writes and the subgroup memcmps), the raw
scan (≈ 4 ms, one AVX2 pass over 8.5 MB plus a push per line end), the patch
(≈ 3.3 ms, one batched sink call per patch line), and the hash (≈ 2.2 ms).

## Kit check

- **`makefun check --kit . --repo <workdir> --worktree`: 5 passed, 0
  failed, 15 skipped, 5 checked at submission** (run 2026-11-29
  ~02:36 Asia/Taipei) — "ok: every check run here passes". The 15 skips are
  all transcript-gate checks (this competition does not require
  transcripts). The 5 "at submission" items (repo public, owner.json,
  repo created after open, commit pushed, duplicate snapshot) are
  submission-time steps for the parent, not failures. The check does
  **not** object to the `.node` binary: `entry_size` passes with
  14 files / 238,490 bytes total, "the largest diff-native.node at
  101152 bytes", within the 1 MiB repository cap.
- Note: the first two check attempts stalled (exit 13, "unsettled
  top-level await", no summary) because the workdir then contained
  `gen-sets/` (275 MB of generated verification data), which blew the
  1 MiB repo cap and filled the 512 MB `/tmp` tmpfs (the check copies
  the repo to `/tmp`). `gen-sets/` was deleted (regenerable with
  `node gen-sets.mjs`) and the check then passed in ~4 s. The same
  stall hit the native entry's first attempt for the same reason.

## Bugs found and fixed during this build

1. **EscapedSink wrote the patch header's `\n` raw into the JSON string.**
   `EscapedSink::bytes()` only escaped `\r`, but `buildPatch` writes the
   header (`makefun-diff/1 old=…\n`) and hunk headers (`@@ …\n`) through
   it — the trailing `\n` went in as a raw control character and the
   whole `answers.json` was invalid JSON. Fix (restructure, not a
   band-aid): `LineView` gained `hasCR` (content excludes a trailing
   `\r`, written back via `sink.cr()`); `RawLines::decodeLine` checks
   only the last 2 content bytes for a `\r` escape (no memchr); a
   mid-line `\r` escape left in the content is self-escaping in JSON
   (the raw bytes `\r` are exactly what escaping a decoded CR
   produces); `EscapedSink::bytes()` is now a plain memcpy; headers
   go through `str()` (per-byte escaping). Verified: answers sha256
   matches the reference exactly.
2. **Full-content hash cost ~7 ms (variable line lengths).** The first
   fused hash folded every 8-byte word through 4 lanes with a
   per-word `switch` and a splitmix finish; with runtime-variable
   lengths the compiler could not specialise the branches (a
   fixed-length-41 microbenchmark ran the same hash in 0.91 ms).
   Fix: a branchless 3-point hash (first/middle/last 8 bytes + length).
   On the practice set it produces **zero** groups holding two distinct
   lines (every multi-line group is one repeated line); identity is
   still decided by exact memcmp, so the hash can never merge lines.
   Hash cost 7.0 → 2.2 ms (microbenchmark 1.40 ms for the 3-point form).
3. **AVX2 scan re-scanned each chunk's tail.** After the first special
   in a 32-byte chunk it restarted the AVX2 loop, re-loading the tail
   (a CRLF pair is two specials 4 bytes apart). Fix: consume every set
   bit in the movemask before reloading; pre-reserve `offs`
   (`contentLen/32`). Scan 5.3 → 3.9 ms.
4. **`assignIdsRaw` paid per-subgroup `growTo` calls and 8 grp-array
   writes per line.** Fix: subgroup scratch arrays sized once up front
   (grow only if a group exceeds 16 distinct lines); a singleton group
   (one occurrence in total, ~73% of lines) is a single id store with
   no subgroup bookkeeping and can never be unique-in-both; all
   pointers hoisted into `__restrict__` locals. A first attempt at a
   single-current-subgroup scan was **wrong** (distinct hashes can
   interleave inside one 32-bit-key group) and was reverted to the
   multi-subgroup form before verification.
5. **`linesEqual` did a byte-by-byte loop for short lines.** The
   repeated lines that dominate grouping are almost all ≤ 8 bytes.
   Fix: constant-size `memcpy` (single load) selected by a `switch`
   on length. (Measured effect small — the cost is dominated by random
   memory access, not the compare.)
6. **Patch wrote each line in 4 sink calls** (`byte(op)`, `bytes`,
   `cr()`, `byte('\n')`), each with its own `need()` check. Fix: one
   batched `line()` call per patch line (single `need()`), on all
   three sink types. Patch 3.3 ms and total 23.8 → 22.4 ms.

## Files

| file | kind | notes |
| --- | --- | --- |
| `diff.cc` | text (C++ source) | the fused native addon; the auditable source |
| `main.ts` | text (TypeScript, Node 22) | entrypoint; one native call + v3 fallback (copied from the native entry) |
| `solve.js` | text (JavaScript) | v3 solver, fallback only (identical to submitted v3) |
| `binding.gyp` | text | node-gyp build file (alternative path) |
| `diff-native.node` | **binary** | compiled from diff.cc (101,152 bytes); upload via the browser, not the connector |
| `verify.mjs` | text | correctness harness (oracle comparison) |
| `bench.mjs` | text | interleaved benchmark vs SIMD WASM (from the native entry) |
| `bench-fused.mjs` | text | interleaved benchmark: fused vs submitted native |
| `gen-sets.mjs` | text | generator for the 25 fresh verification sets |
| `profile.mjs` | text | run runFile with NATIVE_PROFILE, print timings |
| `BUILD.md` | text | this file |
| `README.md`, `LICENSE` | text | copied from the scalar entry |

The repo also needs the usual `.makefun/owner.json` and the README with
the three make.fun badge lines (same as v3) — not present in this
workdir yet; copy them from the submitted native repo before
submitting. `gen-sets/` (the 25 generated verification sets) can be
regenerated with `node gen-sets.mjs`; it is not part of the submission.

## Honest assessment

- This is verified correct (**933/933** byte-identical to
  makefun-diff 1.0.0, including 100 fresh generator sets) and **1.25×
  faster than the submitted native entry** on the full pipeline
  (22.4 ms vs 28.1–29.7 ms), 2.5× faster than the SIMD WASM entry.
  It is **safe to submit as a replacement** in the sense that it is
  correct and faster, with the submitted native submission as fallback.
- It does **not** reach the <10 ms target and will **not** reach the
  paid top 10. The leaders are under one 10 ms clock tick; this entry
  is ~22 ms locally (~34 ms on the grader at the ~1.53× calibration),
  which lands around **rank ~60–70** (leaderboard 2026-11-28: rank 67
  at 39.5 ms, rank 77 at 57 ms) — better than the native's ~70, still
  $0. The remaining time is spread across the whole pipeline
  (interning ≈ 6.8, scan ≈ 4.0, patch ≈ 3.3, hash ≈ 2.2, LIS+Myers
  ≈ 3.9, read+write ≈ 2.0) with no single dominant item left on this
  1.5 GHz vCPU; closing the gap to <10 ms would need the core diff
  itself (radix + assign + LIS + Myers ≈ 10.7 ms) to roughly halve,
  a bigger build, not an incremental tweak.
- Recommendation: submit it as a replacement (it can only help the
  rank, and it is fully verified), but do not expect prize money
  from it.
