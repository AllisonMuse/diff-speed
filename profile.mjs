// profile.mjs — run runFile with NATIVE_PROFILE, print timings object.
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const native = require('./diff-native.node');
const input = process.argv[2] || '../diff-speed-01-run-20261126-kit/practice/input/cases.json';
const out = process.argv[3] || '/tmp/fused-prof-answers.json';
for (let i = 0; i < 3; i++) {
  const r = native.runFile(input, out);
  console.log(JSON.stringify(r));
}
