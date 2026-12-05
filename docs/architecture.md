# Developer guide and architecture

Nano AI Lab uses JavaScript ES modules, Canvas, Web Workers and IndexedDB. The app and tests have no third-party package dependencies. Node serves static files and runs command-line experiments; browser training runs locally and does not call a hosted AI API.

## Module map

| Directory | Responsibility |
|---|---|
| `src/core` | Configuration, seeded RNG, seed ranges, statistics and lab settings |
| `src/game` | Deterministic physics, environments, perception, rendering, human input and audio |
| `src/nn` | Network layout, forward pass, activations, gradients, serialization and graph inspection |
| `src/evolution` | Population evaluation, selection, crossover, mutation and champion selection |
| `src/eval` | Neural, rule-based and random agents; episode evaluation |
| `src/training` | Training session lifecycle, mode changes and checkpoints |
| `src/workers` | Worker pool and shared task handlers |
| `src/compress` | Distillation, pruning, sharing, quantization and before/after reports |
| `src/discovery` | Candidate ladder, training tasks, protocol, verdicts and exports |
| `src/bench` | Common-condition comparisons, derived metrics and export |
| `src/storage` | IndexedDB model, experiment and checkpoint records |
| `src/ui` | Hash router, views, reusable DOM helpers, preferences and charts |
| `scripts` | Local server-independent CLI experiments, performance tools and docs build |
| `tests` | Node's built-in test runner |
| `docs` | Guides, measured evidence, actual screenshots and site source |

## One computation core, several ways to run it

```text
Game state → perception → network → flap/glide → physics → new game state
                               ↑
                 training, compression, discovery

Browser views ─┐
              ├→ shared tasks → evaluation and numerical modules
Node scripts ─┘

Browser views → IndexedDB → models / experiments / checkpoints
```

The numerical modules avoid the DOM. The UI submits plain-data jobs through the worker pool. Node scripts use `worker_threads` through `scripts/lib/node-pool.js`; tests can run the same logic in-process. Results are designed to be independent of task order and worker count.

## Important contracts

- Physics runs at a fixed timestep, separately from rendering. The seeded obstacle sequence does not depend on what the birds do.
- Features come from `src/game/perception.js`. Any change to their meaning changes the model's input contract and must be disclosed in experiments.
- A network stores Float32 parameters; arithmetic uses JavaScript numbers. Pruning and sharing change effective weights and trainable counts.
- The flap threshold is based on the output pre-activation being greater than zero.
- Champions and compression recipes are chosen on validation seeds. Final reports use the test range.
- Models are versioned records. Manual editing creates a new model and records its origin.
- Expensive calculations report measured data. Views should not fill empty plots with invented results.

The [technical reference](technical-reference.md) covers formulas, algorithms, statistical conventions and earlier profiling results. [Model formats](model-format.md) describes exports.

## Run and test

```bash
npm start
npm test
node scripts/verify-feasibility.js 20 30
node scripts/perf.js --quick
```

Node 20+ is required. Docker provides a pinned Node 24 test environment:

```bash
docker compose run --rm test
```

Tests cover physics, repeatability, configurations, RNG, network outputs, gradients, serialization, pruning/sharing, evolution, sessions, compression, discovery, statistics, benchmarking, storage validation and browser-independent UI helpers.

These tests do not render the application. Use a real browser to check canvas drawing, navigation, workers, IndexedDB, file imports, audio and mobile layouts. When changing a view, exercise its actual workflow and inspect browser errors.

## Add a feature

Put reusable calculations in a DOM-free module. Expose long-running work through the shared task dispatcher when appropriate. Validate inputs before starting a run, use the existing seed splits, and store enough configuration to reproduce the result. Add tests for meaningful behaviour and document changes to the model or data contract.

Do not silently turn a hand-authored rule into a learned-agent claim. Keep the rule-based player as a visible reference. Do not treat fewer parameters and fewer bytes as interchangeable measurements.

## Documentation site

`npm run docs:build` creates `site-dist/` from `docs/site/`, converts the Markdown guides to HTML, and copies a browser demo under `app/`. The generated output is ignored by Git. The application code remains the source for both local use and the published demo.

The custom Markdown renderer intentionally supports the syntax used by these guides, rather than the whole CommonMark specification. `npm run docs:check` checks generated links, anchors and media references. See [Publishing](publishing.md).
