// Run one compression method on a saved model from the command line.
//
//   node scripts/compress.js --model exports/baseline-hard.json --method magnitudePrune --fraction 0.9
//
//   --method      distill | layerReduction | magnitudePrune | neuronPrune | inputElimination | share | quantize
//   --cap         episode cap in pipes (default: the model's training cap, else 200)
//   --episodes    test episodes for the before/after report (default 100)
//   --arch        student architecture for distill, e.g. 5-8-1
//   --fraction    pruning fraction (magnitudePrune, neuronPrune)
//   --clusters    shared values (share);  --scope global|layer;  --biases (share biases too)
//   --scheme      float32 | float16 | int8 | int4 | int2 (quantize)
//   --epochs, --dagger, --temperature, --lr          distillation settings
//   --finetune-epochs, --no-finetune                 fine-tuning after pruning / sharing
//   --tolerance, --validation                        input elimination
//   --out         write the compressed model (JSON)

import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { runCompressionJob, METHODS } from '../src/compress/jobs.js';

const args = {};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (!a.startsWith('--')) continue;
  const key = a.slice(2);
  const next = argv[i + 1];
  if (next === undefined || next.startsWith('--')) args[key] = true;
  else {
    args[key] = next;
    i++;
  }
}

if (!args.model || !args.method || !METHODS[args.method]) {
  console.error(`Usage: node scripts/compress.js --model <file.json> --method <${Object.keys(METHODS).join('|')}> [options]`);
  process.exit(1);
}

const model = JSON.parse(await readFile(args.model, 'utf8'));
const num = (k) => (args[k] === undefined ? undefined : Number(args[k]));
const options = Object.fromEntries(Object.entries({
  evalEpisodes: num('episodes'),
  architecture: args.arch,
  fraction: num('fraction'),
  clusters: num('clusters'),
  scope: args.scope,
  includeBiases: args.biases ? true : undefined,
  scheme: args.scheme,
  epochs: num('epochs'),
  daggerRounds: num('dagger'),
  temperature: num('temperature'),
  learningRate: num('lr'),
  finetuneEpochs: num('finetune-epochs'),
  finetune: args['no-finetune'] ? false : undefined,
  tolerance: num('tolerance'),
  validationEpisodes: num('validation'),
}).filter(([, v]) => v !== undefined));

const cap = num('cap') ?? model.metadata?.trainerConfig?.maxScorePerEpisode ?? 200;
let lastLine = '';
const result = runCompressionJob({ model, method: args.method, options, cap, parentName: path.basename(args.model) }, (p) => {
  if (p.stage === 'log' || (p.message && p.message !== lastLine)) {
    lastLine = p.message;
    console.log(`  ${p.message}`);
  }
});

const { before: b, after: a, comparison: c } = result;
const row = (label, f) => console.log(`${label.padEnd(26)} ${String(f(b)).padStart(16)} ${String(f(a)).padStart(16)}`);
console.log(`\n${result.method} — ${a.score.n} test episodes, cap ${a.episodeCap} pipes (bootstrap 95% CI)\n`);
console.log(`${''.padEnd(26)} ${'before'.padStart(16)} ${'after'.padStart(16)}`);
row('architecture', (m) => m.architecture);
row('parameters: total', (m) => m.counts.total);
row('parameters: trainable', (m) => m.counts.trainable);
row('parameters: nonzero', (m) => m.counts.nonzero);
row('storage scheme', (m) => m.scheme);
row('bytes: binary', (m) => m.bytes.binary);
row('bytes: JSON', (m) => m.bytes.json);
row('operations / decision', (m) => m.ops.total);
row('latency (µs / decision)', (m) => m.latencyUs?.toFixed(3) ?? '—');
row('mean score (pipes)', (m) => m.score.mean.toFixed(2));
row('95% CI', (m) => `[${m.score.ci95[0].toFixed(1)}, ${m.score.ci95[1].toFixed(1)}]`);
row('median / max', (m) => `${m.score.median} / ${m.score.max}`);
row('success rate', (m) => `${(m.successRate * 100).toFixed(0)}%`);
const x = (v) => (v === null ? '—' : `${v.toFixed(2)}×`);
console.log(`\nretention ${c.retention === null ? '—' : `${(c.retention * 100).toFixed(1)}%`} (passes 95% rule: ${c.passes95 ?? '—'}) | ` +
  `trainable ${x(c.trainableRatio)} fewer | binary ${x(c.binaryRatio)} smaller | ops ${x(c.opsRatio)} fewer | ${(result.elapsedMs / 1000).toFixed(1)} s`);

if (args.out) {
  await mkdir(path.dirname(args.out), { recursive: true });
  await writeFile(args.out, JSON.stringify(result.model));
  console.log(`Saved ${args.out}`);
}
