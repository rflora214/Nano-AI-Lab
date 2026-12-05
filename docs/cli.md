# Command-line experiments

Run commands from the repository root with Node.js 20+. No browser or npm install is required for these numerical jobs. Output under `exports/` is ignored by Git.

## Train

```bash
node scripts/train.js --arch micro --generations 60 --out exports/micro.json
node scripts/train.js --arch baseline --env dynamic --difficulty normal --out exports/baseline-dynamic.json
node scripts/train.js --arch 2-1 --features 01001 --no-bias --generations 60 --seed 1 --out exports/tiny.json
```

The five feature-mask positions are: height, vertical velocity, pipe distance, upper gap distance, lower gap distance. `01001` enables velocity and lower gap distance. The first architecture size is adjusted to match the number of enabled inputs.

| Flag | Meaning | Default |
|---|---|---|
| `--arch` | Preset or architecture such as `5-8-1` | baseline |
| `--hidden`, `--output` | Hidden and output activation functions | tanh, sigmoid |
| `--no-bias` | Disable biases | Biases enabled |
| `--features` | Five-character input mask | 11111 |
| `--env`, `--difficulty` | Environment and difficulty | controlled, normal |
| `--population` | Networks per generation | 200 |
| `--episodes` | Training episodes per generation | 3 |
| `--cap` | Pipe limit per episode | 200 |
| `--generations` | Generation budget | 100 |
| `--seed` | Training seed | 1 |
| `--test` | Final test episodes | 100 |
| `--out` | Champion JSON output path | No file |

Presets: `baseline`, `small`, `micro`, `nano`, `ultraNano`, `minimal`. The script reports final performance alongside random and rule-based players. Its generation numbers start at zero.

## Compress

```bash
node scripts/compress.js --model exports/micro.json --method quantize --scheme int8 --out exports/micro-int8.json
node scripts/compress.js --model exports/micro.json --method magnitudePrune --fraction 0.5 --out exports/micro-pruned.json
```

Methods: `distill`, `layerReduction`, `magnitudePrune`, `neuronPrune`, `inputElimination`, `share`, `quantize`. Parameters depend on the method: student architecture for distillation, removal fraction for pruning, clusters for sharing, and scheme for quantization. The complete accepted flags are listed in the header and argument mapping of [compress.js](../scripts/compress.js).

JSON export keeps the model and its lineage. Binary sizes in the report are calculated from the compact encoder, not the JSON text. See [model formats](model-format.md) to write a binary file.

## Discover

```bash
node scripts/discover.js --baseline exports/micro.json --out exports/search.json --csv exports/search.csv --workers 4
node scripts/discover.js --resume exports/search.json --out exports/search.json --workers 4
```

For a smaller introductory search:

```bash
node scripts/discover.js --baseline exports/micro.json --approaches independent --presets nano,ultraNano,minimal --max-params 2 --min-params 1 --runs 1 --generations 30 --population 100 --workers 4 --out exports/intro-search.json
```

Use `--train-baseline` instead of `--baseline` to train the reference within discovery. Important options include `--cap`, `--test`, `--screening`, `--tolerance`, `--approaches`, `--runs`, `--generations`, `--population`, `--seed`, `--epochs`, `--dagger`, `--presets`, `--max-params`, `--min-params`, and `--stop-after`.

The default discovery uses two independent runs per candidate and both independent and distilled approaches. It is substantially more work than the introductory command. Resume uses the saved options: only output paths and worker count may change. Do not pass new experiment settings with `--resume`.

## Rebuild documentation evidence

```bash
node scripts/docs-evidence.mjs
```

This produces the documented training, compression, benchmark and discovery run, plus a browser-importable backup. Use a new output directory to keep an earlier record:

```bash
node scripts/docs-evidence.mjs exports/my-repeat
```

## Check feasibility and speed

```bash
node scripts/verify-feasibility.js 20 30
node scripts/perf.js --quick
npm test
```

The feasibility oracle explores possible actions with future knowledge to check whether sampled levels can be solved. It is a testing tool, not the AI player. Performance results depend on the computer and background load. Record runtime, configuration and timing method when publishing a comparison.
