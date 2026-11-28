// bench.mjs — interleaved benchmark: native runFile (full pipeline) vs
// SIMD WASM full pipeline (parse + run + stringify, same shape as its
// main.ts), median of 15 reps x 3 rounds, --no-incremental-marking.
// Usage: node --no-incremental-marking bench.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const native = require('./diff-native.node');

const KIT = '../diff-speed-01-run-20261126-kit/practice';
const casesJson = readFileSync(`${KIT}/input/cases.json`, 'utf8');
const cases = JSON.parse(casesJson);

// ---- SIMD WASM setup (mirrors diff-speed-simd/main.ts) ----
const wasmBuf = readFileSync('../diff-speed-simd/diff.wasm');
const { instance } = await WebAssembly.instantiate(wasmBuf, {
  env: { abort() { throw new Error('diff.wasm aborted'); }, now() { return performance.now(); } },
});
const { memory, allocBuf, runCase, getOutLen } = instance.exports;
const enc = new TextEncoder();
const { run: runJs } = await import('../diff-speed-wasm/solve.js');
function runWasm(input) {
  const oldLen = input.old.length, newLen = input.new.length;
  const oldPtr = allocBuf(oldLen), newPtr = allocBuf(newLen);
  const r1 = enc.encodeInto(input.old, new Uint8Array(memory.buffer, oldPtr, oldLen));
  const r2 = enc.encodeInto(input.new, new Uint8Array(memory.buffer, newPtr, newLen));
  if (r1.read !== oldLen || r2.read !== newLen) return null;
  const outPtr = runCase(oldPtr, oldLen, newPtr, newLen);
  return Buffer.from(memory.buffer, outPtr, getOutLen()).toString('utf8');
}
function wasmFullPipeline() {
  // Exactly what the WASM main.ts does per run: JSON.parse, per-case
  // encodeInto + runCase, JSON.stringify.
  const cs = JSON.parse(casesJson);
  const answers = [];
  for (const c of cs) answers.push(runWasm(c.input) ?? runJs(c.input));
  return JSON.stringify(answers);
}
function nativeFullPipeline() {
  return native.runFile(`${KIT}/input/cases.json`, '/tmp/native-bench-answers.json');
}

function median(a) {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}

// Warmup.
nativeFullPipeline();
wasmFullPipeline();

const natTimes = [], wasmTimes = [];
for (let round = 0; round < 3; round++) {
  const nR = [], wR = [];
  for (let rep = 0; rep < 15; rep++) {
    if ((round + rep) % 2 === 0) {
      let t0 = performance.now(); nativeFullPipeline(); nR.push(performance.now() - t0);
      t0 = performance.now(); wasmFullPipeline(); wR.push(performance.now() - t0);
    } else {
      let t0 = performance.now(); wasmFullPipeline(); wR.push(performance.now() - t0);
      t0 = performance.now(); nativeFullPipeline(); nR.push(performance.now() - t0);
    }
  }
  natTimes.push(...nR); wasmTimes.push(...wR);
  console.log(`round ${round + 1}: native median ${median(nR).toFixed(2)} ms, wasm median ${median(wR).toFixed(2)} ms`);
}
console.log(`OVERALL median (45 reps): native ${median(natTimes).toFixed(2)} ms, SIMD WASM ${median(wasmTimes).toFixed(2)} ms`);
console.log(`native/wasm ratio: ${(median(natTimes) / median(wasmTimes)).toFixed(2)}x`);

// Per-phase medians from the native timings object (last round's runs).
const phases = { read: [], parse: [], diff: [], ser: [], write: [] };
for (let i = 0; i < 15; i++) {
  const r = nativeFullPipeline();
  phases.read.push(r.readMs); phases.parse.push(r.parseMs);
  phases.diff.push(r.diffMs); phases.ser.push(r.serializeMs); phases.write.push(r.writeMs);
}
console.log(`native per-phase medians (ms): read ${median(phases.read).toFixed(2)}, parse ${median(phases.parse).toFixed(2)}, diff ${median(phases.diff).toFixed(2)}, serialize ${median(phases.ser).toFixed(2)}, write ${median(phases.write).toFixed(2)}`);
