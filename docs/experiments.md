# Results you can inspect and repeat

The headline result is specific: **the bundled two-parameter model passed all 200 pipes in each of 100 controlled, normal-difficulty test episodes. Its Float32 binary file is 21 bytes.**

This is a model file, not a standalone game or a complete AI runtime. It contains 8 bytes of learned values plus 13 bytes of structure. Input processing, inference, game logic and the browser are separate.

## Documentation run: 5 December 2026

Generated with Node.js v24.14.1 using [scripts/docs-evidence.mjs](../scripts/docs-evidence.mjs), from application source at commit `5a215ff`. The capture and documentation changes do not alter the training algorithms. All three original models were trained in controlled/normal conditions, seed 1, population 200, up to 60 generations, cap 200. The champions are selected on validation games.

Every row below was evaluated on the same 100 test seeds, 20,000–20,099, per environment, with a 200-pipe cap. Dynamic results measure transfer from the controlled training environment.

| Model | Trainable parameters | Compact binary bytes | Controlled mean pipes | Dynamic mean pipes |
|---|---|---|---|---|
| Baseline, 5-64-32-1 | 2,497 | 10,009 | 189.55 | 77.39 |
| Micro, 5-8-1 | 57 | 245 | 198.39 | 55.80 |
| Tiny, 2-1, no bias | 2 | 21 | 200.00 | 164.16 |
| Baseline quantized to INT8 | 2,497 | 2,544 | 200.00 | 56.19 |
| Programmed rule, not learned | — | — | 200.00 | 194.99 |
| Random flaps | — | — | 0.01 | 0.01 |

![Actual benchmark chart comparing compact model sizes and decision latency](media/benchmark.png)

The tiny model's dynamic mean has a bootstrap 95% confidence interval of **150.52–176.73** pipes. Its controlled interval is **200–200** because every sampled game reached the cap; this does not establish unlimited survival or success on every possible seed.

The tiny model's full pretty-printed JSON artifact is **3,162 bytes**, including configuration and training metadata. The repository includes both [tiny.json](evidence/tiny.json) for the app and [tiny.bin](evidence/tiny.bin) for checking compact size. Benchmark JSON size excludes training metadata, so it is a different measurement from the downloaded artifact's size.

## A smaller model can win

In this run, the tiny model outperformed the larger baseline. The baseline is an imperfect learned policy, not the best possible solution. Notice that the programmed rule still did better in dynamic conditions. A good comparison includes simple alternatives as well as neural networks.

INT8 improved the baseline's controlled score but reduced its dynamic score. Compression does not guarantee unchanged behaviour. The environment matters.

## Discovery walkthrough

The bundled discovery searched 57, 29, 15, 6, 2 and 1 trainable parameters. It used independent training only, one run per candidate, population 100, and up to 30 generations. There were 100 screening episodes and 100 final test episodes. The pass threshold was 95% of the baseline's mean under the same conditions.

Two parameters were viable; the tested one-parameter candidates were not. This is a bounded search over particular feature subsets and architectures. It is not a proof that one parameter could never solve the game. Better preprocessing, another candidate family or another training budget would be a different experiment.

![Actual completed discovery result showing a two-parameter winner](media/discovery.png)

## Reproduce the run

```bash
node scripts/docs-evidence.mjs
```

This trains the models and writes measurements, binaries and an importable backup into `exports/documentation/`. It uses four Node workers for benchmarks and discovery. It may take a few minutes depending on the machine. The output directory is ignored by Git.

To reproduce the documentation's browser state, open **Settings**, choose **Restore backup…**, and select [lab-backup.json](evidence/lab-backup.json). It adds four models and three experiment records using IDs beginning `docs-`; a repeat import replaces those IDs. Existing records with other IDs remain. For an isolated demonstration, use a separate browser profile or a separate local port.

Open Benchmarking and select **Open** beside the documentation run. Open Autonomous Discovery and choose the documentation experiment. Use Game Arena and Network Inspector to inspect the actual models.

## Evidence files

- [Summary](evidence/summary.json): sizes, scores, uncertainty intervals and parameter hashes.
- [Benchmark](evidence/benchmark.json): conditions and individual test scores.
- [Discovery](evidence/discovery.json): the bounded search, candidates and verdicts.
- [Baseline](evidence/baseline.json), [Micro](evidence/micro.json), [Tiny](evidence/tiny.json), [INT8 baseline](evidence/int8.json): playable models.
- [Complete demonstration backup](evidence/lab-backup.json): importable records for the dashboard.

## What this does not establish

One training seed and one baseline do not establish general superiority. A score cap hides differences between models that all reach it. Prepared inputs make the task easier than learning from pixels. File bytes are not RAM, energy use, firmware size, or general intelligence. Physical robot results have not been measured.

The [technical reference](technical-reference.md) preserves earlier runs, including a 1,000-pipe cap and a baseline trained in dynamic conditions. Those historical results use different protocols and should not be mixed with this run. Reproducibility of transcendental activations is strongest within the same JavaScript engine; final bits may differ across engines.
