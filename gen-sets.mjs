// gen-sets.mjs — generate 25 fresh kit sets (seeds 0..24) with the kit
// generator (draw.ts), each into ./gen-sets/<seed>/.
// Usage: node gen-sets.mjs
import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const KIT = '../diff-speed-01-run-20261126-kit/program/generator';
for (let s = 0; s < 25; s++) {
  const seed = createHash('sha256').update(`diff-speed-native-seed-${s}`).digest('hex');
  const inDir = `./gen-sets/${s}/seed-in`;
  const outDir = `./gen-sets/${s}`;
  mkdirSync(inDir, { recursive: true });
  writeFileSync(`${inDir}/seed.json`, JSON.stringify({ schema: 'agent-fun/instance-seed/v1', seed }));
  execFileSync('node', [`${KIT}/draw.ts`], {
    env: { ...process.env, MAKEFUN_INPUT_DIR: inDir, MAKEFUN_OUTPUT_DIR: outDir },
    stdio: 'pipe',
  });
  console.log(`seed ${s} done`);
}
console.log('all 25 sets generated');
