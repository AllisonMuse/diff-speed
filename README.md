# Diff two texts faster (native)

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

An entry for [make.fun's "Diff two texts faster, 27 November 2026" bounty](https://make.fun/bounty/diff-speed-01-run-20261126) ($100, 10 places paid). A fused native (N-API) port of the v3 block-LIS hybrid diff: the whole pipeline — read, parse, diff, serialize, write — runs in C++ behind one native call, with parse and interning fused into a single pass over the raw JSON bytes. It answers exactly as makefun-diff 1.0.0 does on every case (verified 933/933, including 100 cases drawn from the kit's own generator), at about 22 ms end-to-end on the practice set on this machine.

## How it works

- `main.ts` reads `/input/cases.json`, calls one native function (`runFile`), and writes `/output/answers.json`. No `JSON.parse`/`JSON.stringify` in JS, no WASM boundary, no per-case copies.
- The addon scans the raw JSON bytes with AVX2 (32-byte chunks), records each line's raw slice (offsets into the file buffer — no decoding, no copies), and rejects any escape other than `\n` / `\r` (anything else falls back to the decoded path and the pure-JS v3 `solve.js`).
- Lines are hashed with a branchless 3-point hash (first/middle/last 8 bytes + length) used only as a radix-sort bucket key, then interned by an LSD radix sort plus exact byte comparison, so a hash can never merge two different lines.
- The diff is the v3 block-LIS hybrid: common prefix then suffix, anchors from the LIS of lines occurring exactly once in each text (runs of at least 4 trusted), each gap solved by the exact Myers greedy search with the reference's tie-break (deletion wins ties, no edge pruning, full snake), whole-mid Myers for small mids (`nn+mm <= 1024`), and the patch builder following the reference exactly (header, hunk grouping, 3 kept lines of context, `%` line after a line with no trailing newline).
- See `BUILD.md` for the toolchain and the exact build command. The `.node` rebuilds deterministically (same bytes, same sha256).

## Files

- `diff.cc` — the native addon source (C++); the auditable source of `diff-native.node`.
- `diff-native.node` — compiled from `diff.cc`; loaded from beside `main.ts` (no install, no network; raw N-API, loads on Node 22 and 24).
- `main.ts` — the driver the harness runs: reads `/input/cases.json`, writes `/output/answers.json`.
- `solve.js` — the v3 solver, used only as the fallback.
- `binding.gyp` — node-gyp build file (alternative build path).
- `BUILD.md` — toolchain, build command, correctness counts, and speed numbers.
