# Diff two texts faster (WASM)

[![make.fun · diff-speed-01-run-20261126](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/AllisonMuse/diff-speed/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126?utm_source=github&utm_medium=readme&utm_campaign=diff-speed-01-run-20261126)

An entry for [make.fun's "Diff two texts faster, 27 November 2026" bounty](https://make.fun/bounty/diff-speed-01-run-20261126) ($100, 10 places paid). A WebAssembly port of the v3 block-LIS hybrid diff: `diff.wasm` (built from `diff.ts` with AssemblyScript) answers exactly as makefun-diff 1.0.0 does on every case (verified on 240 cases, including cases drawn from the kit's own generator), at about 1.6x less CPU time than the pure-JS v3 on the practice set.

## How it works

- `main.ts` reads `/input/cases.json`, instantiates `diff.wasm` (no network), and calls it per case. ASCII texts are copied in with `TextEncoder.encodeInto` (check + copy in one native pass); a non-ASCII case falls back to the pure-JS v3 `solve.js`, which is already verified bit-exact.
- The WASM module is a byte-oriented port of v3: lines interned to integer ids in one packed hash table, common prefix then suffix trimmed on ids, anchors from the LIS of lines occurring exactly once in each text (runs of at least 4 trusted), each gap solved by the exact Myers greedy search with the reference's tie-break (deletion wins ties, no edge pruning, full snake), and the patch builder following the reference exactly (header, hunk grouping, 3 kept lines of context, `%` line after a line with no trailing newline).
- See `BUILD.md` for the toolchain and the exact build command. The `.wasm` rebuilds deterministically (same bytes, same sha256).

## Files

- `diff.ts` — the WASM source (AssemblyScript); the auditable source of `diff.wasm`.
- `diff.wasm` — compiled from `diff.ts`; loaded from beside `main.ts`.
- `main.ts` — the driver the harness runs: reads `/input/cases.json`, writes `/output/answers.json`.
- `solve.js` — the v3 solver, used only as the non-ASCII fallback.
- `BUILD.md` — toolchain, build command, correctness counts, and speed numbers.
