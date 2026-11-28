# diff-speed WASM entry — build notes

## What this is

A WebAssembly port of the pure-JS v3 diff-speed entry (block-LIS hybrid,
bit-exact vs makefun-diff 1.0.0). `main.ts` (JavaScript) reads
`/input/cases.json`, calls `diff.wasm` for each ASCII case, falls back to
the pure-JS `solve.js` (v3) for non-ASCII cases, and writes
`/output/answers.json`.

## Toolchain

- **AssemblyScript 0.27.35** (TypeScript → WebAssembly), installed with npm
  into `/tmp/wasm-build` (no rustc/cargo/clang/emcc existed on the machine;
  node v24.22.1, npm 10.9.4, gcc 13.3.0 were present).
- Install (reproducible):
  ```sh
  mkdir -p /tmp/wasm-build && cd /tmp/wasm-build
  npm install assemblyscript@0.27.35
  ```
  The compiler is `/tmp/wasm-build/node_modules/.bin/asc`.

## Build command

```sh
cd /tmp/wasm-build
cp ~/workspace/makefun-work/diff-speed-wasm/diff.ts .
./node_modules/.bin/asc diff.ts --outFile diff.wasm --optimize --runtime stub
cp diff.wasm ~/workspace/makefun-work/diff-speed-wasm/diff.wasm
```

- `--runtime stub`: no GC, no strings in the hot code; all buffers are raw
  linear-memory pointers. The module imports only `env.abort` (provided by
  `main.ts`) and exports `allocBuf`, `runCase`, `getOutLen`, `memory`.
- Deterministic: rebuilding produces byte-identical output.
  Verified sha256: `4e95d20c89d6d723e09e1d77dd3c359d758dc09d14de6ecaa077ad3afc84b2c7`
  (7,976 bytes).

## Files

| file | kind | notes |
| --- | --- | --- |
| `diff.ts` | text (TypeScript source) | the WASM port; the auditable source |
| `main.ts` | text (TypeScript, Node 22) | entrypoint; instantiates diff.wasm, ASCII fast path + v3 fallback |
| `solve.js` | text (JavaScript) | v3 solver, non-ASCII fallback only (identical to the submitted v3) |
| `diff.wasm` | **binary** | compiled from diff.ts; upload via the browser, not the connector |
| `BUILD.md` | text | this file |

The repo also needs the usual `.makefun/owner.json` and the README with the
three make.fun badge lines (same as v3).

## Correctness (all vs makefun-diff 1.0.0, byte-identical)

- Practice set: 4/4 (also 4/4 vs the kit's `expected.json`).
- Kit-generator fresh sets: 100/100 (25 seeds × 4 cases).
- Adversarial + edge: 136/136 — moved blocks, reversed text,
  all-repeated lines, CRLF flips, mixed CR, identical 10k lines,
  one change in 10k, empty texts, no trailing newline, single line,
  non-ASCII (café, emoji — via the v3 fallback), 100 random small
  cases, 20 random large cases.
- `main.ts` full pipeline (in a mount namespace with /input, /output):
  4/4 byte-identical to `expected.json`.
- Determinism: 7 full `main.ts` runs produce byte-identical
  `answers.json` (sha256 `2009ac33d9bac5da22f5d97d0e39318ccd8efba1b2f37b4b6c18fa73f8120bb6`),
  identical to v3's answers.

## Speed (this machine, median of 15 reps × 3 rounds, --no-incremental-marking)

| | run-only CPU (4 cases) | full pipeline CPU (parse + run + stringify) |
| --- | --- | --- |
| WASM | **42–61 ms** (typical ~48 ms) | **65–92 ms** (typical ~66 ms) |
| v3 (pure JS) | 76–86 ms | 107–110 ms |
| speedup | ~1.4–1.9× | ~1.2–1.7× |

In-WASM phase split (per set): line offsets 9.2 ms, interning 12.3 ms,
anchors/LIS 10.4 ms, Myers gaps 3.1 ms, patch writing 2.9 ms.

## Honest assessment

- This beats v3 (~1.6×) but does **not** reach the <10 ms target and will
  **not** reach the paid top 10. The live leaderboard (2026-11-28 15:22 UTC)
  has the top 10 all under 10 ms (cpu_us 0 after the shift; clock tick
  10 ms), rank 67 at 39.5 ms, rank 77 at 57 ms. A ~48 ms local run-only
  scales to roughly ~70–80 ms on the grader (v1 calibrated at ~1.53×),
  which lands around **rank ~80–100** — better than v3's ~150, still
  outside the paid top 10.
- The leaders' advantage is not just WASM: they use native AVX2 N-API
  modules or heavily tuned WASM SIMD128 with cache-friendly structures
  (interleaved hash tables, pre-slid arenas, zero-cold-page BSS). A scalar
  port of the same algorithm caps out around 40–50 ms on this workload.
  Reaching <10 ms would need a SIMD128 bit-parallel Myers (or equivalent)
  plus the same cache-level tuning — a substantially bigger build, not an
  incremental tweak of this port.
- Recommendation: submit this as a strict improvement over v3 (faster,
  fully verified) and keep v3's submission as the fallback only if this
  one fails its checks; do not expect a payout from it.
