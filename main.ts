// main.ts — entrypoint for the diff-speed WASM entry.
//
// Reads /input/cases.json, answers each case with the WASM port of the v3
// block-LIS hybrid diff (diff.wasm, built from diff.ts with AssemblyScript),
// and writes /output/answers.json. Interface identical to v3's main.ts.
//
// ASCII fast path: a case's texts are copied into the module with
// TextEncoder.encodeInto, which checks for non-ASCII and copies in one
// native pass. A non-ASCII case falls back to the pure-JS v3 solve.js,
// which is already verified bit-exact, so correctness is airtight.
//
// The .wasm is loaded from beside this file (no network, no install).
// Node 22 runs this file as TypeScript (type stripping); there are no
// imports beyond node:fs.

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const wasmBuf = readFileSync(join(here, 'diff.wasm'));
const { instance } = await WebAssembly.instantiate(wasmBuf, {
  env: {
    abort() {
      throw new Error('diff.wasm aborted');
    },
  },
});
const { memory, allocBuf, runCase, getOutLen } = instance.exports as {
  memory: WebAssembly.Memory;
  allocBuf: (n: number) => number;
  runCase: (oldPtr: number, oldLen: number, newPtr: number, newLen: number) => number;
  getOutLen: () => number;
};

const enc = new TextEncoder();

// The pure-JS v3 solver, used only for non-ASCII cases. It is the same
// code as the submitted v3 entry (bit-exact vs makefun-diff 1.0.0).
const { run: runJs } = (await import('./solve.js')) as {
  run: (input: { old: string; new: string }) => string;
};

function runWasm(input: { old: string; new: string }): string | null {
  const oldLen = input.old.length;
  const newLen = input.new.length;
  const oldPtr = allocBuf(oldLen);
  const newPtr = allocBuf(newLen);
  const r1 = enc.encodeInto(
    input.old,
    new Uint8Array(memory.buffer, oldPtr, oldLen),
  );
  const r2 = enc.encodeInto(
    input.new,
    new Uint8Array(memory.buffer, newPtr, newLen),
  );
  // encodeInto stops at the first non-ASCII code unit; read < length
  // means the text is not pure ASCII, so fall back to the JS solver.
  if (r1.read !== oldLen || r2.read !== newLen) return null;
  const outPtr = runCase(oldPtr, oldLen, newPtr, newLen);
  const outLen = getOutLen();
  return Buffer.from(memory.buffer, outPtr, outLen).toString('utf8');
}

const cases = JSON.parse(
  readFileSync('/input/cases.json', 'utf8'),
) as { id: string; input: { old: string; new: string } }[];

const answers: string[] = [];
for (const c of cases) {
  const wasm = runWasm(c.input);
  answers.push(wasm ?? runJs(c.input));
}

mkdirSync('/output', { recursive: true });
writeFileSync('/output/answers.json', JSON.stringify(answers));
