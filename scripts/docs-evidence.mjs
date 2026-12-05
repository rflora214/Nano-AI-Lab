// Rebuild the real models and measurements used in the documentation.
// Output is ignored by Git unless copied deliberately into docs/evidence/.
// Run: node scripts/docs-evidence.mjs [output-directory]
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { createConfig } from '../src/core/config.js';
import { Network, parseArchitecture } from '../src/nn/network.js';
import { serializeModel, deserializeModel } from '../src/nn/serialize.js';
import { NeuroevolutionTrainer } from '../src/evolution/trainer.js';
import { encodeBinary } from '../src/compress/binary.js';
import { runCompressionJob } from '../src/compress/jobs.js';
import { defaultBenchmarkOptions, runBenchmark } from '../src/bench/benchmark.js';
import { runDiscovery, resolveOptions } from '../src/discovery/pipeline.js';
import { createNodePool } from './lib/node-pool.js';

const output = resolve(process.argv[2] ?? 'exports/documentation');
await mkdir(output, { recursive: true });
const writeJSON = (name, data) => writeFile(resolve(output, name), JSON.stringify(data, null, 2) + '\n');
const createdAt = Date.now();
const gameConfig = createConfig();
const models = [];
for (const [id, name, spec, mask, bias] of [
  ['baseline', 'Baseline · 2,497 parameters', '5-64-32-1', [true,true,true,true,true], true],
  ['micro', 'Micro · 57 parameters', '5-8-1', [true,true,true,true,true], true],
  ['tiny', 'Tiny · 2 parameters', '2-1', [false,true,false,false,true], false],
]) {
  const trainer = new NeuroevolutionTrainer({
    template: new Network(parseArchitecture(spec, { bias }), { featureMask: mask }),
    gameConfig,
    trainerConfig: { populationSize: 200, maxGenerations: 60, maxScorePerEpisode: 200, seed: 1 },
  });
  console.log(`Training ${name}`);
  trainer.train({ onGeneration: s => {
    if (s.generation % 10 === 0 || s.championValidation >= 200) console.log(`  generation ${s.generation}: validation ${s.championValidation}`);
  }});
  const net = trainer.championNetwork();
  const model = serializeModel(net, { source: 'training', gameConfig, trainerConfig: trainer.config,
    championGeneration: trainer.champion.generation, championValidation: trainer.champion.validation, history: trainer.history });
  models.push({ id: `docs-${id}`, name, version: 1, createdAt, architecture: model.architectureString, counts: model.counts, source: 'training', model });
  await writeJSON(`${id}.json`, model);
  await writeFile(resolve(output, `${id}.bin`), encodeBinary(net, 'float32'));
}
console.log('Measuring INT8 compression');
const compression = runCompressionJob({ model: models[0].model, method: 'quantize', cap: 200,
  options: { scheme: 'int8', evalEpisodes: 100 } });
models.push({ id: 'docs-int8', name: 'Baseline · INT8', version: 1, createdAt,
  architecture: compression.model.architectureString, counts: compression.model.counts, source: 'compression', model: compression.model });
await writeJSON('int8.json', compression.model);
await writeFile(resolve(output, 'int8.bin'), encodeBinary(deserializeModel(compression.model).net, 'int8'));

const pool = createNodePool(4);
let benchmark, discovery;
try {
  console.log('Benchmarking on 100 test episodes per environment');
  const entries = [
    ...models.map(m => ({ id: m.id, kind: 'model', label: m.name, modelId: m.id, model: m.model })),
    { id: 'rule', kind: 'rule', label: 'Programmed rule' },
    { id: 'random', kind: 'random', label: 'Random flaps' },
  ];
  const options = { ...defaultBenchmarkOptions(), referenceId: 'docs-baseline' };
  const results = await runBenchmark({ entries, options, pool,
    onEvent: e => { if (e.type === 'result') console.log(`  ${e.key}: ${e.result.score.mean.toFixed(2)} pipes`); } });
  benchmark = { id: 'docs-benchmark', kind: 'benchmark', title: 'Documentation · 100 episodes, cap 200',
    createdAt, updatedAt: Date.now(), finishedAt: Date.now(), status: 'finished', options, entries, results };
  await writeJSON('benchmark.json', benchmark);
  console.log('Discovery walkthrough: independent training, 30 generations, one run per candidate');
  const discoveryOptions = resolveOptions({ baseline: { model: models[0].model }, cap: 200,
    approaches: ['independent'], independentRuns: 1,
    trainer: { maxGenerations: 30, populationSize: 100, seed: 1 },
    ladder: { presets: ['micro','nano','ultraNano','minimal'], perceptronMaxParams: 2, perceptronMinParams: 1 } });
  const d = await runDiscovery({ options: discoveryOptions, pool,
    onEvent: e => { if (e.type === 'level') console.log(`  ${e.level.params} parameters: ${e.level.viable ? 'viable' : 'not viable'}`); } });
  discovery = { id: 'docs-discovery', kind: 'discovery', title: 'Documentation · independent search, 57 down to 1',
    createdAt, updatedAt: Date.now(), ...d, options: discoveryOptions };
  await writeJSON('discovery.json', discovery);
} finally { pool.terminate(); }
const experiments = [benchmark, discovery, { id: 'docs-compression', kind: 'compression',
  title: 'Documentation · baseline to INT8', status: 'finished', createdAt, updatedAt: Date.now(), results: compression }];
await writeJSON('lab-backup.json', { format: 'nano-ai-lab/backup', version: 1, dbVersion: 1,
  exportedAt: new Date().toISOString(), stores: { models, experiments, checkpoints: [] } });
const summary = { capturedAt: new Date().toISOString(), runtime: process.version,
  protocol: { difficulty: 'normal', episodes: 100, cap: 200, testSeeds: [20000,20099], trainingSeed: 1 },
  models: models.map(m => {
    const net = deserializeModel(m.model).net;
    return { id: m.id, name: m.name, params: net.trainableCount,
      binaryBytes: encodeBinary(net, m.model.metadata.quantization?.scheme ?? 'float32').length,
      jsonArtifactBytes: Buffer.byteLength(JSON.stringify(m.model,null,2)+'\n'),
      sha256: createHash('sha256').update(JSON.stringify(m.model.params)).digest('hex'),
      controlled: benchmark.results[`${m.id}@controlled`].score,
      dynamic: benchmark.results[`${m.id}@dynamic`].score };
  }), discovery: discovery.summary };
await writeJSON('summary.json', summary);
console.log(JSON.stringify(summary.models, null, 2));
console.log(`Evidence and importable backup saved to ${output}`);
