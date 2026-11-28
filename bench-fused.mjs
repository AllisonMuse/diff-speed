// bench-fused.mjs — interleaved benchmark: fused native runFile vs the
// submitted native runFile (29.4 ms), median of 15 reps x 3 rounds.
// Usage: node --no-incremental-marking bench-fused.mjs
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const fused = require('./diff-native.node');
const native = require('../diff-speed-native/diff-native.node');

const KIT = '../diff-speed-01-run-20261126-kit/practice';
function fusedRun() {
  return fused.runFile(`${KIT}/input/cases.json`, '/tmp/fused-bench-answers.json');
}
function nativeRun() {
  return native.runFile(`${KIT}/input/cases.json`, '/tmp/native-bench-answers.json');
}
function median(a) {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}

fusedRun();
nativeRun();

const fTimes = [], nTimes = [];
for (let round = 0; round < 3; round++) {
  const fR = [], nR = [];
  for (let rep = 0; rep < 15; rep++) {
    if ((round + rep) % 2 === 0) {
      let t0 = performance.now(); fusedRun(); fR.push(performance.now() - t0);
      t0 = performance.now(); nativeRun(); nR.push(performance.now() - t0);
    } else {
      let t0 = performance.now(); nativeRun(); nR.push(performance.now() - t0);
      t0 = performance.now(); fusedRun(); fR.push(performance.now() - t0);
    }
  }
  fTimes.push(...fR); nTimes.push(...nR);
  console.log(`round ${round + 1}: fused median ${median(fR).toFixed(2)} ms, native median ${median(nR).toFixed(2)} ms`);
}
console.log(`OVERALL median (45 reps): fused ${median(fTimes).toFixed(2)} ms, native ${median(nTimes).toFixed(2)} ms`);
console.log(`fused/native ratio: ${(median(fTimes) / median(nTimes)).toFixed(2)}x`);

const phases = { read: [], parse: [], diff: [], ser: [], write: [] };
for (let i = 0; i < 15; i++) {
  const r = fusedRun();
  phases.read.push(r.readMs); phases.parse.push(r.parseMs);
  phases.diff.push(r.diffMs); phases.ser.push(r.serializeMs); phases.write.push(r.writeMs);
}
console.log(`fused per-phase medians (ms): read ${median(phases.read).toFixed(2)}, parse ${median(phases.parse).toFixed(2)}, diff ${median(phases.diff).toFixed(2)}, serialize ${median(phases.ser).toFixed(2)}, write ${median(phases.write).toFixed(2)}`);
