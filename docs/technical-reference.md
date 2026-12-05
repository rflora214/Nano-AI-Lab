# Technical reference and earlier experiments

[Documentation index](README.md) · [Current documentation run](experiments.md)

This reference preserves the original implementation notes and earlier measured runs. Historical timings, test counts and phase descriptions refer to those runs; use `npm test` for the current suite and [Experiments](experiments.md) for the bundled models. Commands assume the repository root.

# Original project reference

A browser-based lab that searches for the smallest neural network, measured in trainable parameters, that can autonomously master a custom Flappy Bird game. The full specification is in [SPEC.md](../SPEC.md).

> **Status:** all seven roadmap phases implemented: game engine, environments, perception, rendering, human play, a neural network engine written from scratch, neuroevolution (command line and browser, in visual, accelerated and headless modes), model compression (distillation, pruning, layer reduction, input elimination, parameter sharing, quantization), autonomous discovery of the smallest viable network, the research dashboard (network inspector, benchmarking with a Pareto frontier, model repository, experiment history, settings), and Phase 7: a wider test suite, a faster forward pass for wide networks (bit-identical results) and this documentation. Measured results are in the compression and discovery sections below.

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
npm test                                  # unit tests (node --test), about a minute
docker compose run --rm test              # same, in a pinned Node 24 container
node scripts/verify-feasibility.js 20 30  # check that every difficulty preset is solvable
node scripts/perf.js [--quick]            # micro-benchmarks of the hot paths (see Phase 7)
```

What the 185 tests cover (`tests/`):

| Area | Files | Checks |
|---|---|---|
| Physics and determinism | physics, determinism, config, perception, rng | integration step, collisions, scoring, bit-exact replays, config validation, feature formulas and clamping, seeded streams |
| Neural network | network, params, backprop, serialize, graph | forward pass against a plain reference (bit-identical), parameter counts for every spec architecture, pruning / sharing, gradients against numerical ones, lossless JSON round trips, inspector graph and manual edits |
| Training | evolution, session | operators, adaptive mutation, champion selection on validation seeds, checkpoints that resume bit-identically, all execution modes and mode switches giving identical results |
| Compression | compress, ui | every method, quantization and the binary format, counts vs bytes, before/after reports |
| Discovery | discovery | candidate ladder, verdicts and paired CIs, results independent of worker count and task order, resume |
| Benchmarking and storage | bench, storage | identical conditions for every agent, pool independence, retention / ratios / generalization / Pareto, CSV, champions, backup validation |
| Interface | ui, resize | every page's module loads and exports `render` (it is not rendered), hash routing, Inspect links resolve to the inspector with the right model id, chart scales, formatters, the chart resize helper (width changes only, deferred and coalesced redraws, cancelled on cleanup) |
| Statistics and agents | stats, agents | t and bootstrap intervals, success rate, reference agents |

The tests never render a page: no test proves that a page draws correctly or that a model actually opens in the inspector. Pages that need a browser (DOM, canvas, IndexedDB, workers) are checked by hand; the browser-independent logic behind every page lives in DOM-free modules that the tests import.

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
src/evolution/  operators.js (selection, crossover, mutation), trainer.js (neuroevolution),
                evaluate.js (pure population / validation evaluation, shared with workers)
src/eval/       agents.js (random / rule-based / neural), evaluator.js
src/workers/    eval.worker.js (module worker), tasks.js (task handlers), pool.js (worker pool)
src/training/   session.js (execution modes, pause / stop, checkpoints), registry.js
src/storage/    db.js (IndexedDB: checkpoints, models, experiments)
src/compress/   quantize.js, binary.js (compact model format), prune.js, share.js,
                distill.js (distillation, DAgger), report.js (measurements), jobs.js
src/discovery/  candidates.js (candidate levels), candidate.js (one training / distillation task),
                pipeline.js (protocol, verdicts, resume), export.js (CSV / JSON)
src/bench/      benchmark.js (agents x environments, derived metrics, Pareto frontier, champions, CSV / JSON)
src/nn/graph.js network graph, manual weight editing, activation traces (inspector)
src/core/labSettings.js  lab-wide evaluation defaults (Settings)
src/ui/         app.js, routes.js, router.js, store.js, dom.js, views/ (overview, arena, training, compression, discovery,
                inspector, benchmarking, repository, history, settings), charts/ (line, params, scatter, bar, resize)
tests/          unit tests (node --test)
scripts/        command-line tools (train.js, compress.js, discover.js, verify-feasibility.js, perf.js);
                lib/ runs the browser's worker pool on Node worker_threads
```

## Architecture

The code is layered so that everything that produces a number runs without a browser:

```
core/ ─► game/ (physics, perception) ─► nn/ ─► eval/ ─► evolution/ ─► compress/ ─► discovery/
                                                    └──────────────► bench/
workers/tasks.js: one entry point for every expensive job (evaluate, validate, compress,
                  discovery candidate / test, benchmark); runs in a Web Worker, in Node
                  worker_threads (scripts/), or in-process (tests)
storage/db.js:    IndexedDB (models, experiments, checkpoints); browser only
ui/:              views read and write storage, post jobs to a worker pool, and draw the results
```

- **Pure core.** `core`, `game` (except `renderer` and `input`), `nn`, `eval`, `evolution`, `compress`, `discovery` and `bench` never touch the DOM. The command-line scripts, the workers and the tests import the same modules as the page.
- **Jobs are plain data.** A worker task receives serialized models, configs and seeds, and returns plain results. Results never depend on the number of workers or the order tasks finish in, which the tests check.
- **Every reported number comes from a run.** Views only display stored measurements or start new runs; nothing is estimated or filled in.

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

- **Large caps are reachable.** The step limit (60,000 steps by default) is raised automatically (`withScoreCap`), so it can never end an episode before the pipe cap, even for the slowest pipes and widest spacing in dynamic mode. Caps up to 200 keep the default limit, so their results are unchanged.
- **Long episodes are expensive.** A bird that survives 5,707 pipes (the highest verified human score in the original game) plays about 470,000 steps on normal, about 2.7 s of compute for the 5-64-32-1 network.

- **Stopping.** Training stops when the champion's validation mean reaches the cap, or after the generation limit.
- **Checkpoints.** Taken between generations, they resume to a bit-identical run.

## Training in the browser (Phase 3)

Open **AI Training**, configure the network, environment and evolution settings, then press **Start**.

| Mode | Where it runs | Drawn | Speed |
|---|---|---|---|
| Visual | main thread, real time × speed (0.5×–16×) | every bird, live | slowest |
| Accelerated | main thread, ~10 ms of simulation per frame | every bird, live | medium |
| Headless | Web Workers (cores − 1, at most 16) | no | fastest |

- **All three modes produce bit-identical results**, the same as the command-line trainer, and you can switch modes mid-run. A switch to headless takes effect at the next generation.
  - Birds never interact, and fitness and scores are integers. So evaluating the population in chunks and merging the sums in any order gives exactly the single-threaded result. Tests check this for every mode and for mode switches.
- **How headless splits the work:**
  - Genomes are dealt round-robin into 2 × workers chunks, so the long-lived elites don't all land in one task.
  - Each (chunk, episode) pair is a separate task, and validation runs one task per seed.
  - Workers that crash are respawned.
- **Controls.**
  - **Pause / Resume** and **Stop**: stopping discards the generation in progress, and the trainer stays consistent.
  - **Checkpoint**: saves now, or at the end of the current generation.
  - **Reset**: asks for a second click while a run is active.
- **Checkpoints** are saved automatically to IndexedDB every N generations (default 10). Each session keeps its latest checkpoint.
  - **Resume** continues bit-identically.
  - A checkpoint that hit its generation limit can be extended by raising "Max generations" before resuming.
- **Live view.**
  - Stats: generation, birds alive, mutation σ and throughput in bird-steps/s.
  - A chart of champion validation, generation best and population mean, with a data-table view.
- **Champion.** **Save to model repository** stores it in IndexedDB with a version number per name. **Export JSON** downloads it.
- **Game Arena.** Saved models appear in the player list next to the random and rule-based agents. The arena shows the network's output and whether the decision came from a learned network or a hardcoded rule; human input is ignored while an AI plays.

**Performance (measured on this machine, 12 cores):**

- The 5-64-32-1 forward pass takes about 3.6 µs (4.5 µs before Phase 7), and the physics step about 12 ns per live bird-step, so network size dominates the cost.
- Headless parallel speedup is real but modest. Generations late in a run, where birds survive long, run 3–4× faster than single-threaded. Whole runs ran about 1.5× faster, and one short run was slower (0.8×).
  - Early generations are short, and per-task overhead (posting the template, unpacking genomes) dominates them.
  - Throughput saturated at about 3.2× with ~4 workers while the machine was under heavy background load.
- Tiny networks train in about a second on any mode.

## Model compression (Phase 4)

Open **Model Compression**, pick a saved model (or import a model JSON file), choose a method and press **Run**. From the command line:

```bash
node scripts/compress.js --model exports/baseline-dynamic-normal.json --method magnitudePrune --fraction 0.9
node scripts/compress.js --model <file> --method quantize --scheme int8 --out exports/int8.json
```

| Method | What it removes |
|---|---|
| Knowledge distillation | Trains a student of any architecture to copy the source, from states the source visits. Optional DAgger rounds add states the student visits, labeled by the source. |
| Layer reduction | Removes the last hidden layer (5-64-32-1 → 5-64-1), then distills. |
| Weight pruning | Masks the smallest weights. Neurons and inputs left with no outgoing weights are then removed, which changes nothing about the output. |
| Neuron pruning | Removes the least important hidden neurons (mean \|activation\| × outgoing weight). |
| Input elimination | Removes inputs one at a time, least important first. A removal is kept only if the validation score stays within the tolerance (default 5%). |
| Parameter sharing | Ties weights into k shared values (1-D k-means), so the trainable count is k plus the biases. |
| Quantization | Float16, INT8, and INT4 / INT2 (experimental), with one scale per tensor. **Bytes only: parameter counts never change.** |

- **Fine-tuning.** After pruning or sharing, the network is fine-tuned by distillation from the source.
- **Choosing the training method.** Flaps are rare (about 3.5% of states), so a student can get a low loss by never flapping. There are four training methods: soft labels or logit matching, each with or without flap states oversampled to 25%. Which one works differs from model to model.
  - **Auto (default):** trains one candidate per method, plus the network without fine-tuning, and keeps the best on **validation** seeds.
  - The **test** seeds are used only for the before/after report.
  - The log shows every candidate's validation score. It also shows the share of the teacher's flaps the student copies; agreement alone hides missed flaps.
- **Seeds:**
  - Distillation and fine-tuning data come from training seeds 5,000+.
  - Choices made inside a method use validation seeds.
  - Before and after are both measured on the same unseen test seeds, under the same game config and episode cap.
- **Sizes reported:**
  - total, trainable and nonzero parameters
  - the JSON file
  - a compact binary file (8-byte header, 4 bytes per layer, pruning bitmap, sharing indices, scales and packed values; it round-trips and is tested)
  - the packed values alone
  - operations per decision
  - measured latency
- **Sharing has a storage cost.** It cuts the trainable count, but the binary file stores a 2-byte index per connection, so the file shrinks much less than the parameter count.
- **Chaining.** Save a result and compress it again (e.g. prune → quantize). Each model records its lineage, and the Game Arena can play every saved model.

**Measured on the 5-64-32-1 dynamic / normal baseline** (100 unseen test episodes, cap 200; the baseline scores 64.6 pipes, bootstrap 95% CI 51.8–78.1):

| Method | Result | Trainable params | Binary bytes | Mean pipes [95% CI] | Retention |
|---|---|---|---|---|---|
| Quantize Float16 | 5-64-32-1 | 2,497 | 5,015 | 63.1 [50.3, 76.3] | 98% |
| Quantize INT8 | 5-64-32-1 | 2,497 | 2,544 | 67.8 [53.9, 82.3] | 105% |
| Quantize INT4 | 5-64-32-1 | 2,497 | 1,296 | 10.6 [8.4, 13.0] | 16% |
| Quantize INT2 | 5-64-32-1 | 2,497 | 672 | 0.1 [0.0, 0.2] | 0% |
| Weight pruning 50% | 5-64-17-1 | 807 | 3,438 | 71.3 [57.0, 86.0] | 110% |
| Weight pruning 90% | 5-15-2-1 | 43 | 209 | 71.9 [55.2, 89.2] | 111% |
| Weight pruning 97% | 1-3-2-1 | 12 | 72 | 181.1 [171.4, 189.9] | 280% |
| Neuron pruning 75% | 5-16-8-1 | 241 | 985 | 69.0 [54.0, 84.1] | 107% |
| Sharing, 16 values | 5-64-32-1 | 113 | 5,467 | 68.9 [54.6, 83.6] | 107% |
| Sharing, 4 values | 5-64-32-1 | 101 | 5,419 | 39.1 [29.4, 49.3] | 61% |
| Layer reduction | 5-64-1 | 449 | 1,813 | 64.9 [51.3, 79.3] | 100% |
| Distillation + 2 DAgger | 5-8-1 | 57 | 245 | 86.8 [70.3, 102.4] | 134% |
| Distillation + 2 DAgger | 5-2-1 | 15 | 77 | 77.5 [61.7, 92.6] | 120% |
| Input elimination | 4-64-32-1 (no birdY) | 2,433 | 9,753 | 82.8 [67.4, 98.5] | 128% |

Notes on these numbers:

- **Retention above 100% means the student beat its teacher.** The baseline is a weak, imperfect policy: the hardcoded rule scores about 195 here.
  - Students are trained to copy the teacher's decisions with balanced data, and the best candidate is kept on validation seeds. That can remove some of the teacher's errors.
  - The 97%-pruned network kept only one input, the distance to the lower gap edge. That is the same single input the hardcoded rule uses.
- **Many confidence intervals overlap the baseline's**, so most "improvements" between 100% and 135% are not distinguishable from equal performance at 100 episodes.
- **INT4 and INT2 fail** without quantization-aware training. Float16 and INT8 are safe here.
- **These are single runs (seed 1) on one baseline.** Phase 5 compares distillation against independent training at every size; the other compression methods are not repeated there.

## Autonomous discovery (Phase 5)

Open **Autonomous Discovery**, pick a baseline from the model repository (or train a new one), and press **Start**. From the command line, in parallel on all cores:

```bash
node scripts/discover.js --baseline exports/baseline-normal.json --out exports/discovery.json --csv exports/discovery.csv
node scripts/discover.js --baseline exports/baseline-normal.json --cap 1000      # a higher ceiling
node scripts/discover.js --train-baseline --env dynamic --difficulty normal      # train the baseline first
```

**Protocol** (`src/discovery/pipeline.js`):

1. **Baseline.** A saved model, or a 5-64-32-1 trained here. Its game config and episode cap are used for everything below.
2. **Baseline performance.** Mean pipes on 100 unseen **test** seeds.
3. **Candidates**, in levels of decreasing trainable-parameter count:
   - The spec's architectures: 5-16-8-1 (241), 5-8-1 (57), 5-4-1 (29), 5-2-1 (15), 5-1 (6).
   - The experimental 1–5 parameter family: a single output neuron reading *k* inputs, with or without a bias. Every subset of the five inputs is a separate candidate (61 networks), so the search chooses the inputs, not a person.
4. **Independent training.** Every candidate is trained from random weights by neuroevolution, 2 runs with different seeds (population 200, up to 100 generations, stopping when validation reaches the cap).
5. **Distillation.** The baseline is distilled into every candidate (2 DAgger rounds, four training recipes, the best kept on validation seeds).
6. **Screening.** Every trained network plays the same 100 **validation** episodes (seeds 15,000+). In each level, the best network of each approach becomes the level's representative. The choice is made on validation seeds, so the test seeds stay unbiased.
7. **Test.** Each representative plays the baseline's exact test episodes (same seeds, config and cap), once.
8. **Verdict.** A representative **passes** when its test mean is ≥ 95% of the baseline's test mean. A level is **viable** when any representative passes. Retention also gets a **paired** bootstrap 95% CI (pairs share a test seed): *clear pass*, *clear fail*, or *uncertain* when the interval straddles 95%.
9. **Search.** Every level is searched down to 1 parameter; failures are reported, not skipped. An optional stop rule ends the search after N consecutive non-viable levels.
10. **Result.** The smallest viable level, overall and per approach.

- **Reference agents.** The random and HARDCODED rule-based agents are measured on the same test seeds, for context only.
- **Deterministic and resumable.** Every task depends only on its inputs, so results never depend on the number of workers or the order tasks finish in (tested). Finished tasks are stored in IndexedDB as they arrive. A stopped run resumes from them with identical results. Running tasks restart from scratch on resume.
  - On the command line, `--resume <file>` always uses the options saved in that file. Flags that would change the experiment (cap, episodes, candidates, ...) are refused with `--resume`, so reused scores can never be reported under different settings.
  - Smaller levels are scheduled ahead of the verdicts, for parallelism. When the stop rule ends a run, every result from the skipped levels is discarded, so the record never depends on how far those levels got.
- **Options are checked before anything runs**, including the trainer settings each task will use (for example, the population must be larger than the 10 elites).
- **Exports.** CSV (one row per trained network; test columns for representatives only) and JSON (options, summary, every trained model).
- **Viewing results.** The page shows parameters vs. mean test score on a log axis, with CIs, the baseline and the pass line. It also shows a level table and every trained network's screening score, so the selection can be audited. Any representative can be saved to the repository and played in the Game Arena.

### Results (3 runs, measured on this machine)

Every number is a mean over 100 unseen test episodes. *Ind.* = independently trained, *dist.* = distilled from the baseline.

| Setting | Baseline (5-64-32-1) | Rule (HARDCODED) | Smallest viable | 1 parameter | Time |
|---|---|---|---|---|---|
| controlled / normal, cap 200 | 189.6 [181.9, 196.6] | 200.0 | **2 params**, ind. and dist.: 200.0 | 0.2, fails | 2.6 min |
| controlled / normal, cap 1000 | 817.3 [757.6, 876.8] | 1000.0 | **2 params**, ind. and dist.: 1000.0 | 0.2, fails | 3.0 min |
| dynamic / normal, cap 200 | 64.6 [51.8, 78.1] | 195.0 | **2 params**: dist. 195.5, ind. 188.0 | 0.2, fails | 1.1 min |

Representatives per level, controlled / normal at cap 1000 (the setting with the most headroom):

| Params | Independent | Distilled |
|---|---|---|
| 241 (5-16-8-1) | 1000.0 ✓ | 879.3 ✓ |
| 57 (5-8-1) | 1000.0 ✓ | 984.4 ✓ |
| 29, 15 | 1000.0 ✓ | 1000.0 ✓ |
| 6 (5-1) | 1000.0 ✓ | 768.5 ✗ (94%, uncertain) |
| 5, 4, 3 | 1000.0 ✓ | 1000.0 ✓ |
| 2 (vy, gapBottomDy, no bias) | 1000.0 ✓ | 1000.0 ✓ |
| 1 (best of 5 inputs) | 0.2 ✗ | 0.2 ✗ |

What the runs show:

- **Two trainable parameters are enough; one is not.** This held in all three settings. In both controlled runs, the 2-parameter network is `flap iff w₁·vy + w₂·gapBottomDy > 0`. It reached the cap on all 100 test episodes, at 200 and at 1,000 pipes.
- **Which two inputs win depends on the environment.** In dynamic mode, the winning distilled network reads both gap edges with no bias. That works as a learned threshold at a fixed fraction of the gap.
- **No single-weight network survives.** With one weight and no bias, a neuron can only flap when its input changes sign. A likely reason for the failure is that none of the five features changes sign at a safe moment: `gapBottomDy = 0`, for example, means the bird's center is already level with the lower pipe edge. This is a statement about these inputs. A differently normalized feature could make one parameter enough, and a raw-input control has not been run yet.
- **Small networks beat the baseline.** The 5-64-32-1 baseline is an imperfect policy, so retention is often above 100%: 122% at cap 1000, and about 300% on the weak dynamic baseline.
  - In this game, the 95% rule mostly measures how good the baseline is. The rule-based agent and the cap are the better yardsticks.
  - Against the weak dynamic baseline, distilled students inherit its weaknesses at 15–241 parameters (65–104 pipes). At 2–4 parameters they score 186–196 pipes, because they are too small to copy its mistakes.
- **Tiny networks are found almost by chance.** Several 2-parameter networks with a bias reached the cap in **generation 1**: a random population of 200 already contains a solver. For networks this small, neuroevolution works as random search, so "trained" means "selected" here.
- **Limits of these results.** One baseline per setting and one seed per run, in the normal difficulty only. Many representatives sit at the cap, so the passing sizes cannot be ranked against each other. Hard / extreme difficulty and raw (unnormalized) inputs are the obvious next experiments.

## Dashboard, repository and benchmarking (Phase 6)

**Benchmarking.** Pick any saved networks plus the random agent and the HARDCODED rule, then press **Run benchmark**. Every agent plays the same test seeds (20,000 + offset), at the same episode cap, in each chosen environment (controlled and/or dynamic, default game config with a difficulty preset). One worker task runs per (agent, environment); results don't depend on the number of workers (tested).

| Measured per agent and environment | Notes |
|---|---|
| Mean, median, std, min, max, bootstrap 95% CI | pipes passed |
| Success rate | share of episodes reaching the target (default: the cap) |
| Survival duration | mean steps alive |
| Trainable / total / nonzero parameters, binary and JSON bytes, ops per decision | networks only |
| Latency per decision | median policy call including perception, timed on the same world states for every agent (driven by the rule agent, so states never depend on the agent measured); the network-only latency is kept in the JSON |
| Training duration | wall-clock time recorded with the model: summed generation times for neuroevolution, the method time for a compression step, training time for discovery candidates. Older models show "not recorded". |

Derived, against a reference network you choose (default: the largest selected):

- **Performance retention**: mean / reference mean in the same environment, with a **paired** bootstrap 95% CI (pairs share a seed).
- **Compression ratios**: × fewer trainable parameters, × smaller binary file.
- **Generalization**: mean in an environment the model was *not* trained on / mean in the one it was (both must be in the benchmark; models trained with other difficulty presets have no "seen" cell).
- **Pareto frontier** of trainable parameters vs mean score, per environment, over networks only. A network is on the frontier when no other has fewer or equal parameters and a higher mean. Overlapping CIs mean the frontier order is not statistically established.

Charts: parameters vs performance with the frontier, controlled vs dynamic, model size, latency, compression vs retention. Finished runs are stored and can be reopened or exported (CSV, JSON).

**Model Repository.** Models grouped by name with versions (saving under an existing name adds a version; weights are never rewritten). For each model: architecture and activations, parameter counts, bytes, ops, training conditions, training-history chart, compression lineage with the last before/after measurement, and every benchmark it took part in. Rename, add notes, export JSON, import several JSON files at once, delete, and export the whole list as CSV.
- **Champions** are derived from measurements only: per benchmark setting (environment / difficulty / cap / episodes), the network with the highest mean in the most recent finished benchmark of that setting; ties go to fewer parameters.

**Network Inspector.** The graph of any saved network: inputs (by feature name), hidden layers, output, every connection (color = sign, width = |w| relative to its layer), pruned connections (dashed), shared values. While the network plays the game, neuron fills show live activations and the output shows z and the flap decision.
- **Manual editing.** Select a neuron (click, or the keyboard-accessible list) to edit its bias and incoming weights. Edits are stored as float32. Editing a shared value changes every tied slot; pruned slots can't be edited. **Compare on validation seeds** plays the stored and edited networks on the same 30 validation episodes; any further edit, revert or model switch discards the shown result and any comparison still running.
- An edited network is **no longer purely learned**: it is saved as a new version named "… (edited)", with source `manual-edit` and every hand-set value listed in its metadata. The original is never changed.

**Experiment History.** Every stored discovery run, benchmark, compression run (recorded automatically from now on) and training checkpoint, with its measured result. Export each as CSV / JSON, a summary CSV of all records, or everything (experiments and checkpoints) as one JSON file. Stopped runs are kept.

**Settings.** Lab-wide defaults: evaluation episodes (100), episode cap, allowed degradation (5%), success target, benchmark difficulty, environments and test-seed offset, and worker count. They seed new Compression, Discovery and Benchmarking forms; "apply to existing forms" updates saved forms too. The seed *ranges* are fixed by design. Storage: per-store counts and clearing, browser quota, full backup / restore (one JSON file; the whole file is validated first and written in one transaction, so a failed restore writes nothing; restore never deletes), and a reset of interface preferences.

**Overview** now includes a research dashboard drawn from stored runs: the latest benchmark's Pareto frontier and controlled vs dynamic results, compression vs retention for every stored compression run, and independent vs distilled networks per level from the latest discovery run. Fitness vs generation is charted live in AI Training and stored with each saved champion.

## Testing, performance and documentation (Phase 7)

**Tests.** The suite grew from 173 to 185 tests (see [Test](#test)). New in this phase: a bit-identity test of the forward pass against a plain reference definition, a check that every page module loads (without rendering it), hash routing and Inspect links, chart scales and formatters, the chart resize helper, and the compression report (quantization changes bytes, never counts).

**Profiling first.** `node scripts/perf.js` times the hot paths. On this machine (12 cores, Node 24), before any change:

| Hot path | Time |
|---|---|
| decide(), 5-64-32-1 / 5-16-8-1 / 5-8-1 / 5-1 | 4.5 µs / 0.77 µs / 0.24 µs / 28 ns |
| perceive() | 24 ns |
| physics `step()` only, 200 birds, random actions | 0.90 µs per step (12 ns per live bird-step) |
| population evaluation (`evaluateGenomes`), 5-64-32-1, population 200 × 3 episodes, cap 50 | 180–195 ms |

The population-evaluation row times only the play step of a generation (no selection, mutation or validation). The physics row times `step()` alone: worlds and actions are prepared before the clock starts. An earlier version of `perf.js` also timed world creation and the drawing of 200 random actions per step, and reported 7.1 µs per step (0.035 µs per bird); that number measured mostly the benchmark's own setup and is withdrawn. `physics.js` did not change in Phase 7.

The forward pass of the wide baseline dominates training cost, so that is what was optimized.

**Forward pass.** Wide tanh layers (≥ 8 neurons) now compute all weighted sums first and then apply `Math.tanh` in a separate tight loop; narrow layers keep the original fused loop in a small function that V8 still inlines. The arithmetic and its order are unchanged, so **results are bit-identical**: a test compares every z and activation against a plain reference definition, the existing determinism tests pass, and a training run of the 5-64-32-1 baseline produced the same champion weights and the same per-generation history before and after.

Measured A/B on the same committed tree, alternating runs (median of 3 runs each; the machine had a load average of about 5, so differences under ~5% are noise):

| | Before | After |
|---|---|---|
| decide(), 5-64-32-1 | 4.5 µs | 3.6 µs (−20%) |
| decide(), 5-16-8-1 | 0.77 µs | 0.64 µs (−17%) |
| decide(), 5-2-1 / 5-1 | 94 ns / 28 ns | 98 ns / 30 ns (within noise, maybe ~2 ns slower) |
| population evaluation, 5-64-32-1 | 177–194 ms | 137–164 ms (about −20%) |

Tried and rejected: a float64 copy of the weights (no measurable gain, extra memory and a second copy to keep in sync) and splitting every layer's activation loop (made tiny networks about 5–10% slower).

**Removed:** the placeholder page used for unbuilt views (every page now exists). The route table moved to `src/ui/routes.js` so it can be tested without a DOM.

**Fixed:** charts re-rendered inside their `ResizeObserver` callback, which made Chrome log "ResizeObserver loop completed with undelivered notifications" while the layout settled. `src/ui/charts/resize.js` (`observeWidth`) now ignores height-only changes and defers the redraw to the next animation frame. All four chart types use it. The inspector graph keeps its own observer, which follows the same rule (redraw on the next animation frame) but ignores width changes of 4 px or less.

## Seeds and statistics

| Split | Seeds | Used for |
|---|---|---|
| Training | 0 – 9,999 | fitness during evolution; distillation data uses 5,000+ |
| Validation | 10,000 – 19,999 | champion selection (10,000+); discovery screening (15,000+) |
| Test | 20,000 + | final reporting only |

Score summaries report mean, median, standard deviation, min and max, with two 95% confidence intervals: Student's t, and a percentile bootstrap. **Use the bootstrap interval for scores.** Scores are bounded by 0 and the episode cap, and the t interval can extend past both bounds.

## Reproducibility

- Game physics, the RNG, mutation noise (Irwin–Hall, exact arithmetic only) and selection are bit-identical in every JavaScript engine.
- Network outputs use `Math.tanh` and `Math.exp`, whose last bit can differ between engines. Training is therefore reproducible within one engine: Chrome, Edge, Brave and Node (all V8) agree, but Firefox and Safari may diverge slightly. The `softsign`, `relu` and `linear` activations are exact everywhere.

## Reference agents

- **Random agent:** flaps with probability 1/33 per step (about the hover rate). It's seeded per episode.
- **Rule-based agent (HARDCODED):** flaps iff `gapBottom − y < radius + 12 px`. It uses only feature 5, and it isn't AI. It's a reference point for what one hand-chosen threshold can do.
