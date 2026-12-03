# Nano AI Lab

A browser-based lab that searches for the smallest neural network, measured in trainable parameters, that can autonomously master a custom Flappy Bird game. The full specification is in [SPEC.md](SPEC.md).

> **Status:** Phases 0–2 implemented: game engine, environments, perception, rendering, human play, a neural network engine written from scratch, and neuroevolution (headless, from the command line). Training in the browser (Phase 3), compression (Phase 4) and autonomous discovery (Phase 5) are still to be built. No experimental results have been published yet.

## Requirements

- A modern browser (Chrome, Firefox, Safari or Edge).
- Node.js 20+ (for the dev server and the tests), **or** Docker.
- No npm packages: the project has zero dependencies.

## Run

The app must be served over HTTP. Opening `index.html` from disk (`file://`) blocks module workers and IndexedDB.

```bash
# Option A: Node (recommended for development)
npm start                      # http://127.0.0.1:8088

# Option B: Docker
docker compose up web          # http://localhost:8090
```

Both servers send the `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` headers, so the page is cross-origin isolated. That gives high-resolution timers for latency benchmarks. The Overview page shows whether this is working.

## Test

```bash
npm test                                  # unit tests (node --test)
docker compose run --rm test              # same, in a pinned Node 24 container
node scripts/verify-feasibility.js 20 30  # check that every difficulty preset is solvable
```

## Train from the command line

```bash
node scripts/train.js --arch baseline --generations 60 --out exports/baseline.json
node scripts/train.js --arch 5-8-1 --env dynamic --difficulty hard
node scripts/train.js --arch 1-1 --features 00001 --no-bias     # a 1-parameter network
```

Options: `--arch` (a preset name or a spec like `5-8-1`), `--hidden` / `--output` (activation), `--no-bias`, `--features` (5-character input mask), `--env`, `--difficulty`, `--population`, `--episodes`, `--cap`, `--generations`, `--seed`, `--test`, `--out`.

After training, the champion is evaluated on unseen **test** seeds next to the random and rule-based agents, under identical conditions.

## Project layout

```
src/core/       rng.js (seeded sfc32 streams), config.js (defaults, presets, validation),
                stats.js (summaries, t and bootstrap CIs), seeds.js (disjoint seed ranges)
src/game/       physics.js (headless engine), environment.js (controlled / dynamic),
                perception.js (AI inputs), feasibility.js (solvability oracle),
                renderer.js (Canvas), input.js (keyboard / mouse / touch)
src/nn/         network.js (architectures, forward pass, pruning, sharing, init),
                activations.js, backprop.js (gradients, Adam), serialize.js (JSON models)
src/evolution/  operators.js (selection, crossover, mutation), trainer.js (neuroevolution)
src/eval/       agents.js (random / rule-based / neural), evaluator.js
src/ui/         app.js, router.js, store.js, views/
tests/          unit tests
scripts/        command-line tools (train.js, verify-feasibility.js)
```

## Game engine (Phase 1)

- **Fixed timestep** (default 60 Hz) with semi-implicit Euler: on a flap `vy = flapVelocity`, then `vy = min(vy + g·dt, maxFall)`, then `y += vy·dt`.
- **Physics is separate from rendering.** `physics.js` never touches the DOM, so the same code runs in the page, in Web Workers and in Node.
- **Determinism.** Every random value comes from named, seeded streams (`pipes`, `environment`). The pipe sequence depends only on `(config, seed)`, never on the birds' actions. Tests check bit-exact replays.
- **Multi-bird worlds.** Any number of birds share one pipe sequence, so a population is evaluated on identical obstacles.
- **Environments.**
  - *Controlled* uses fixed values.
  - *Dynamic* randomizes gravity and pipe speed per episode, and gap size and spacing per pipe.
- **Collision.** The bird is a circle (radius 12) tested against the pipe rectangles, floor and ceiling. Pipe caps are visual only.
- **Feasibility oracle.** A breadth-first search over all flap sequences shows that a given level is solvable. All four presets (easy, normal, hard, extreme) were verified solvable in both environments on the sampled seeds. The oracle has full knowledge of the future; it is a testing tool, not an agent.

## AI perception (disclosed preprocessing)

| # | Feature | Formula |
|---|---|---|
| 1 | Bird vertical position | `2·y / floorY − 1` |
| 2 | Bird vertical velocity | `vy / maxFallSpeed` |
| 3 | Horizontal distance to next pipe | `(pipe.x − birdX) / worldWidth` |
| 4 | Distance to upper gap boundary | `(y − gapTop) / floorY` |
| 5 | Distance to lower gap boundary | `(gapBottom − y) / floorY` |

All features are clamped to [−1, 1]. The normalizers come from the base config, never from the randomized per-episode values, so the inputs don't leak hidden environment parameters. Each feature can be turned on or off.

## Neural network engine (Phase 2)

- **Layout.** All parameters are in one `Float32Array`. Each layer stores its weights (row-major, by output neuron) followed by its biases. Calculations run in float64.
- **Activations:** linear, tanh, sigmoid, ReLU, leaky ReLU, softsign and step, each with a derivative.
- **Pruning and sharing.** A mask removes slots. A sharing map ties slots to one representative value. The forward pass uses the *effective* weights.
- **Parameter counts:**
  - **total:** every slot the architecture defines.
  - **trainable:** unpruned representatives, which is also the genome length, so it's exactly what training searches over.
  - **nonzero:** trainable parameters whose value isn't 0.
  - **Byte sizes** (JSON size and raw Float32 payload) are reported separately. Quantization will change bytes, never counts.
- **Decision rule (disclosed).** Flap iff the output neuron's pre-activation is > 0, which equals sigmoid output > 0.5.
- **Backpropagation.** Supports binary cross-entropy (from logits) and MSE. Shared parameters receive the sum of their slots' gradients, and pruned slots receive none. Results are verified against numerical gradients. Training uses Adam with mini-batches; it will be used for distillation in Phase 4.
- **Serialization.** Versioned JSON that round-trips losslessly: every float32 is exactly representable in JSON.

## Neuroevolution (Phase 2)

Each generation runs these steps:

1. **Play.** Every genome plays `episodesPerGeneration` episodes. The whole population shares each episode's pipes. Training seeds change every generation and come only from the training range.
2. **Score.** Fitness = mean over episodes of `1000 × pipes + steps survived`.
3. **Validate.** The generation's best genome is re-evaluated on fixed **validation** seeds. The all-time champion is chosen by validation score, never by training fitness.
4. **Adapt mutation.** Sigma × 1.3 after 5 generations without champion improvement; × 0.95 after each improvement; bounded to [0.02, 2].
5. **Breed.** 10 elites are copied unchanged. The other genomes are children of 3-way tournament selection, with uniform crossover (p = 0.7) and Gaussian mutation (per-gene p = 0.1, at least one gene, values clamped to ±10).

Defaults: population 200, 3 episodes per generation, a 200-pipe cap per episode, 5 validation episodes.

- **Stopping.** Training stops when the champion's validation mean reaches the cap, or after the generation limit.
- **Checkpoints.** Taken between generations, they resume to a bit-identical run.

## Seeds and statistics

| Split | Seeds | Used for |
|---|---|---|
| Training | 0 – 9,999 | fitness during evolution |
| Validation | 10,000 – 19,999 | champion selection |
| Test | 20,000 + | final reporting only |

Score summaries report mean, median, standard deviation, min and max, with two 95% confidence intervals: Student's t, and a percentile bootstrap. **Use the bootstrap interval for scores.** Scores are bounded by 0 and the episode cap, and the t interval can extend past both bounds.

## Reproducibility

- Game physics, the RNG, mutation noise (Irwin–Hall, exact arithmetic only) and selection are bit-identical in every JavaScript engine.
- Network outputs use `Math.tanh` and `Math.exp`, whose last bit can differ between engines. Training is therefore reproducible within one engine: Chrome, Edge, Brave and Node (all V8) agree, but Firefox and Safari may diverge slightly. The `softsign`, `relu` and `linear` activations are exact everywhere.

## Reference agents

- **Random agent:** flaps with probability 1/33 per step (about the hover rate). It's seeded per episode.
- **Rule-based agent (HARDCODED):** flaps iff `gapBottom − y < radius + 12 px`. It uses only feature 5, and it isn't AI. It's a reference point for what one hand-chosen threshold can do.
