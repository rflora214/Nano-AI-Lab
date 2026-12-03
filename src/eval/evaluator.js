// Agent evaluation: one single-bird episode per seed, identical conditions for every agent.

import { mergeConfig } from '../core/config.js';
import { summarize, successRate } from '../core/stats.js';
import { runEpisode } from '../game/physics.js';

/**
 * @param {object} agent see agents.js
 * @param {object} config game config
 * @param {number[]} seeds one episode per seed
 * @param {{ maxScore?: number, scoreTarget?: number }} [options]
 *        maxScore caps each episode (pipes); scoreTarget defines "success" (default = maxScore)
 */
export function evaluateAgent(agent, config, seeds, options = {}) {
  const cfg = options.maxScore ? mergeConfig(config, { limits: { maxScore: options.maxScore } }) : config;
  const target = options.scoreTarget ?? cfg.limits.maxScore;
  const t0 = performance.now();
  const episodes = seeds.map((seed) => runEpisode(cfg, seed, agent.createPolicy(seed)));
  const elapsedMs = performance.now() - t0;

  const scores = episodes.map((e) => e.score);
  const endReasons = {};
  for (const e of episodes) endReasons[e.endReason] = (endReasons[e.endReason] ?? 0) + 1;

  return {
    agent: {
      id: agent.id, label: agent.label, kind: agent.kind,
      learned: agent.learned, hardcoded: agent.hardcoded, trainableParams: agent.trainableParams,
    },
    environment: cfg.environment.mode,
    episodeCap: cfg.limits.maxScore,
    scoreTarget: target,
    episodes,
    score: summarize(scores),
    survivalSteps: summarize(episodes.map((e) => e.steps)),
    successRate: successRate(scores, target),
    endReasons,
    elapsedMs,
  };
}
