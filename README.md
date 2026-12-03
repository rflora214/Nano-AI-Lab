# Nano AI Lab

A browser-based lab that searches for the smallest neural network, measured in trainable parameters, that can autonomously master a custom Flappy Bird game. The full specification is in [SPEC.md](SPEC.md).

> **Status:** Phase 0–1 implemented (game engine, environments, perception, rendering, human play). Neural networks, training, compression and discovery are still to be built. No experimental results exist yet.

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

## Project layout

```
src/core/      rng.js (seeded sfc32 streams), config.js (defaults, presets, validation)
src/game/      physics.js (headless engine), environment.js (controlled / dynamic),
               perception.js (AI inputs), feasibility.js (solvability oracle),
               renderer.js (Canvas), input.js (keyboard / mouse / touch)
src/ui/        app.js, router.js, store.js, views/
tests/         unit tests
scripts/       command-line tools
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
