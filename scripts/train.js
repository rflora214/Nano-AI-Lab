// Headless neuroevolution from the command line.
//
//   node scripts/train.js [--arch baseline|small|micro|nano|ultraNano|minimal|5-8-1]
//                         [--hidden tanh] [--output sigmoid] [--no-bias]
//                         [--features 11111] [--env controlled|dynamic] [--difficulty normal]
//                         [--generations 100] [--population 200] [--episodes 3] [--cap 200]
//                         [--seed 1] [--test 100] [--out exports/model.json]
//
// After training, the validation-selected champion is evaluated on unseen TEST seeds together
// with the random and rule-based reference agents, under identical conditions.

import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { createConfig, applyDifficulty } from '../src/core/config.js';
import { testSeeds } from '../src/core/seeds.js';
import { Network, parseArchitecture, PRESET_ARCHITECTURES, architectureToString } from '../src/nn/network.js';
import { modelToJSON } from '../src/nn/serialize.js';
import { NeuroevolutionTrainer } from '../src/evolution/trainer.js';
import { neuralAgent, randomAgent, ruleBasedAgent } from '../src/eval/agents.js';
import { evaluateAgent } from '../src/eval/evaluator.js';

function parseArgs(argv) {
  const args = {};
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
  return args;
}

const args = parseArgs(process.argv.slice(2));
const archArg = args.arch ?? 'baseline';
const preset = PRESET_ARCHITECTURES.find((p) => p.id === archArg);
const featureMask = (args.features ?? '11111').split('').map((c) => c === '1');
const inputs = featureMask.filter(Boolean).length;
let spec = preset ? preset.spec : archArg;
if (inputs !== 5) spec = [inputs, ...spec.split('-').slice(1)].join('-');
const architecture = parseArchitecture(spec, {
  hidden: args.hidden ?? 'tanh',
  output: args.output ?? 'sigmoid',
  bias: !args['no-bias'],
});
const template = new Network(architecture, { featureMask });

let gameConfig = createConfig({ environment: { mode: args.env ?? 'controlled' } });
gameConfig = applyDifficulty(gameConfig, args.difficulty ?? 'normal');

const trainer = new NeuroevolutionTrainer({
  template,
  gameConfig,
  trainerConfig: {
    populationSize: Number(args.population ?? 200),
    episodesPerGeneration: Number(args.episodes ?? 3),
    maxScorePerEpisode: Number(args.cap ?? 200),
    maxGenerations: Number(args.generations ?? 100),
    seed: Number(args.seed ?? 1),
  },
});

const counts = template.counts();
console.log(`Architecture ${architectureToString(architecture)} | features ${featureMask.map(Number).join('')} | ` +
  `${counts.total} total / ${counts.trainable} trainable params`);
console.log(`Environment ${gameConfig.environment.mode}/${gameConfig.difficulty} | population ${trainer.populationSize} | ` +
  `${trainer.config.episodesPerGeneration} episodes/gen | cap ${trainer.config.maxScorePerEpisode} pipes\n`);
console.log('gen  best-fit  mean-score  best-score  gen-best-val  champion-val  sigma  bird-steps     ms');

const t0 = performance.now();
trainer.train({
  onGeneration: (s) => {
    console.log(
      `${String(s.generation).padStart(3)}  ${s.bestFitness.toFixed(0).padStart(8)}  ${s.meanScore.toFixed(2).padStart(10)}  ` +
      `${s.bestScore.toFixed(1).padStart(10)}  ${s.generationBestValidation.toFixed(1).padStart(12)}  ` +
      `${s.championValidation.toFixed(1).padStart(12)}  ${s.sigma.toFixed(3)}  ${String(s.birdSteps).padStart(10)}  ${s.elapsedMs.toFixed(0).padStart(5)}`,
    );
  },
});
const trainMs = performance.now() - t0;
console.log(`\nStopped: ${trainer.stopReason() ?? 'generation limit of this run'} after ${trainer.generation} generations, ` +
  `${(trainMs / 1000).toFixed(1)} s`);

const champion = trainer.championNetwork();
const testCount = Number(args.test ?? 100);
const seeds = testSeeds(testCount);
const cap = trainer.config.maxScorePerEpisode;
console.log(`\nFinal evaluation on ${testCount} unseen test seeds (cap ${cap} pipes; bootstrap 95% CI of the mean):`);
const fmt = (r) => {
  const s = r.score;
  const tag = r.agent.learned ? 'learned' : r.agent.hardcoded ? 'HARDCODED' : 'random';
  return `${r.agent.label.padEnd(18)} [${tag.padEnd(9)}] mean ${s.mean.toFixed(2).padStart(7)}  ` +
    `95% CI [${s.ci95Bootstrap[0].toFixed(1)}, ${s.ci95Bootstrap[1].toFixed(1)}]  median ${s.median.toFixed(1).padStart(6)}  ` +
    `std ${s.std.toFixed(1).padStart(6)}  max ${String(s.max).padStart(4)}  success ${(r.successRate * 100).toFixed(0)}%`;
};
for (const agent of [neuralAgent(champion, { label: 'Champion network' }), ruleBasedAgent(), randomAgent()]) {
  console.log(fmt(evaluateAgent(agent, trainer.episodeConfig, seeds)));
}

if (args.out) {
  const out = path.resolve(args.out);
  await mkdir(path.dirname(out), { recursive: true });
  await writeFile(out, modelToJSON(champion, {
    createdAt: new Date().toISOString(),
    gameConfig,
    trainerConfig: trainer.config,
    championGeneration: trainer.champion.generation,
    championValidation: trainer.champion.validation,
    history: trainer.history,
  }, 2));
  console.log(`\nSaved champion to ${out}`);
}
