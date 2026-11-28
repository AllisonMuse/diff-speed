// main.ts — entrypoint for the diff-speed native (N-API) entry.
//
// The native addon does the whole pipeline in C++: read /input/cases.json,
// parse the JSON, run the diff, serialize and write /output/answers.json.
// This file only calls one native function. Interface identical to the
// WASM entries (reads /input/cases.json, writes /output/answers.json).
//
// The pure-JS v3 solver (solve.js) is the fallback, used only if the
// native call throws — e.g. a lone-surrogate \u escape, which UTF-8
// cannot represent. It is already verified bit-exact vs makefun-diff
// 1.0.0, so correctness is airtight either way.
//
// The .node is loaded from beside this file (no network, no install).
// N-API is ABI-stable, so the same binary loads on the grader's Node 22
// and on this machine's Node 24. Node 22 runs this file as TypeScript
// (type stripping); there are no imports beyond node:fs and node:module.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const native = require('./diff-native.node') as {
  runFile: (input: string, output: string) => unknown;
};

mkdirSync('/output', { recursive: true });

try {
  native.runFile('/input/cases.json', '/output/answers.json');
} catch {
  // Fallback: the pure-JS v3 solver (bit-exact vs makefun-diff 1.0.0).
  const { run: runJs } = (await import('./solve.js')) as {
    run: (input: { old: string; new: string }) => string;
  };
  const cases = JSON.parse(readFileSync('/input/cases.json', 'utf8')) as {
    id: string;
    input: { old: string; new: string };
  }[];
  const answers: string[] = [];
  for (const c of cases) answers.push(runJs(c.input));
  writeFileSync('/output/answers.json', JSON.stringify(answers));
}
