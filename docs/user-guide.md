# A tour of the lab

Use the left sidebar to move between ten screens. Calculations run on your computer; models and experiment records are saved in the browser.

## Overview: your experiment dashboard

See the available features, runtime checks and charts from your saved experiments. Empty charts mean this browser does not yet contain a matching completed run. The page does not invent sample scores.

![Actual research dashboard populated with measured experiments](media/overview.png)

“Cross-origin isolated” indicates whether the server supplies the headers that enable finer timer resolution. Gameplay and training do not require those high-resolution timings. For very small latency measurements, use the included local server.

## Game Arena: play or watch

Select Human, Random, the hardcoded Rule-based player, or a saved network. Use the model filter when the list grows. Upload and download model JSON files directly from the Player panel.

**Use training settings** applies the selected model's saved game conditions and resets the current game. The mode badge and Decision source distinguish a learned network from a programmed rule.

![The Game Arena running a learned two-parameter network](media/arena.png)

| Control | What it does |
|---|---|
| Space, up arrow, click or tap | Flap during human play |
| P / Pause | Pause or resume |
| R / Restart | Start another game |
| Effects / Music | Toggle the corresponding audio |
| Speed | Change how fast the simulation plays |
| Environment | Controlled uses fixed physics; Dynamic varies conditions |
| Difficulty | Apply easy, normal, hard or extreme presets |
| Seed | Reproduce an obstacle sequence under the same configuration |
| Show AI sensor lines | Draw the clues used by the AI |

The settings include gravity, flap strength, pipe speed, gap, spacing, maximum gap shift, timestep and collisions. A saved network uses its own enabled-input mask. Human flap controls do not override a playing AI. The game's Best display is not a statistically evaluated benchmark.

## AI Training: create a model

Choose a preset or enter hidden-layer sizes, activations, enabled inputs and whether to use biases. The parameter counter updates from the architecture. Environment, cap and validation settings define the problem. Evolution settings control population, selection, crossover and mutation.

![Visual training in the running app](media/training.png)

| Execution mode | Behaviour |
|---|---|
| Visual | Draws the population as it plays; useful for understanding training |
| Accelerated | Calculates many steps between frames and still draws progress |
| Headless | Runs work in background workers without drawing birds |

Modes use the same training logic. Switching to headless takes effect at a generation boundary. Use Pause/Resume, Stop or Checkpoint as needed. Stopping discards the unfinished generation. Saved checkpoints resume completed progress; raise Max generations before resuming if its previous limit was reached.

The champion is chosen by validation performance. The chart separates champion validation, generation-best training score and population mean. **Save to model repository** stores the champion; **Export JSON** downloads it. Saving under an existing name creates another version.

## Model Compression: shrink and retest

Choose a model, a compression method and its options, then Run. The before/after report uses the same test seeds, configuration and episode cap for both models.

![Actual INT8 compression results](media/compression.png)

Methods include knowledge distillation, layer reduction, weight pruning, neuron pruning, input elimination, parameter sharing and quantization. Fine-tuning attempts to recover behaviour after pruning or sharing. The Auto recipe compares candidates on validation games, not final test games.

Read the parameter count, compact binary bytes and mean score together. Quantization changes numerical precision and file bytes; it does not remove parameters. INT4 and INT2 are experimental. Save the result to keep it, export it, or compress it again. The model records its lineage.

## Autonomous Discovery: search for the smallest viable network

Choose a saved baseline or train one. Configure the candidate ladder, independent training and/or distillation, evaluation budget and tolerated score drop. Start launches the search. Stop saves finished tasks, and Resume reuses them with the original settings.

![Actual autonomous discovery results](media/discovery.png)

A candidate passes when its final mean is at least the configured fraction of the baseline's mean. The default is 95%. “Uncertain” means the paired confidence interval crosses that threshold. A weak baseline makes this test easier to pass, so compare with the cap and the rule-based agent too.

Save a representative model to play it. Export CSV or JSON for the complete record. The smallest passing model is the smallest found in that search, not a universal minimum.

## Network Inspector: see the decisions

Select a model to view its graph while it plays. Connection color represents sign; width represents relative magnitude. Neuron fills show activation. Pruned connections are dashed and shared values are identified.

![The actual two-weight network in the inspector](media/inspector.png)

Choose a neuron through the graph or its keyboard-accessible list to inspect or change weights and biases. **Compare on validation seeds** evaluates the stored and edited versions together. Save an edit as a new version; its source is marked `manual-edit`. A hand-edited model is no longer purely learned.

## Benchmarking: compare fairly

Select saved models and reference players. Choose environments, difficulty, test episodes, cap and seed offset. Select a reference network if you want retention and compression ratios, then Run benchmark.

![Actual measurements of model size and latency](media/benchmark.png)

Every selected agent sees the same seeds per environment. Reports include score distributions, confidence intervals, success rate, survival time, parameters, file bytes, operations and measured latency. A frontier chart identifies networks for which no alternative is both at least as good and no larger. Overlapping uncertainty intervals limit the strength of rankings.

Open previous benchmarks from the stored list. Export CSV for a table or JSON for the underlying record. Latency depends on hardware, runtime, timer precision and load; it is not a universal speed guarantee.

## Model Repository: keep your discoveries

Models are grouped by name and version. Inspect architecture, parameter counts, training conditions, history, compression lineage and benchmark participation. Rename, add notes, inspect, import or export models, or export the list as CSV. Import accepts multiple JSON files.

Champion labels come from recorded benchmarks under a particular setting. They do not mean a model is best at every difficulty. Deleting a model removes its stored record; export anything you want to keep first.

## Experiment History: revisit evidence

Find discovery, benchmark and compression runs alongside training checkpoints. Open a stored result or export its CSV/JSON. Export a summary table or an archive of experiments and checkpoints. Use Settings for a backup that also includes models.

## Settings: defaults and backups

Set lab-wide evaluation defaults, success targets, worker counts and benchmark conditions. Save defaults affects new forms; Save and apply to existing forms also updates saved form values. Neither rewrites old results.

Download full backup exports every model, experiment and checkpoint in one JSON file. Restore backup adds or overwrites records by ID and does not remove unrelated records. Interface preferences and human best scores live separately in localStorage and are not included in that backup. Clearing a store or browser site data removes local records.

For errors and vocabulary, see [FAQ](faq.md).
