# Questions, vocabulary and troubleshooting

## What is this project for?

To explore how small a learned decision-maker can be while still doing a useful task. The task here is playing a Flappy Bird-style game. You can see training, try compression, inspect the model and repeat the measurements.

## Why use a game?

It gives the AI a clear decision and a visible outcome. You can watch mistakes, reproduce obstacles with seeds, and compare controllers under the same conditions. It is an approachable experimental testbed.

## Is this like ChatGPT?

It is a different kind of AI. These are small networks making a flap-or-glide decision from prepared numbers. They do not understand language or reason about arbitrary tasks.

## Does the AI see the screen?

No. The app calculates five possible numerical clues from game state. The model chooses from its enabled inputs. Learning directly from pixels would be a different and much larger problem.

## Does “21 bytes” mean the entire program?

No. It is the bundled Tiny model's compact Float32 binary encoding. The runtime, sensor/input calculations, game and UI are separate. Its full JSON download with training metadata is 3,162 bytes. Read [model formats](model-format.md).

## Is it the smallest AI in the world?

No such claim is made. Two parameters worked in the documented setting. The tested one-parameter candidates failed under a particular input representation and search budget. That is a result about those experiments.

## If a programmed rule works, why train AI?

The rule is a useful reference: it shows how well a simple human-written solution performs. The study asks whether a search can discover a small effective controller and which conditions it handles. A practical application must compare learned and programmed alternatives honestly.

## What is next in practical terms?

A proposed line-following robot experiment: shrink a controller, run it on a microcontroller, and measure track performance, memory, timing and power against threshold and PID control. This hardware work has not been implemented. See [What's next?](whats-next.md).

## Do I need an account, GPU or API key?

The lab runs locally in a modern browser without an AI-service account, GPU requirement or API key. Node or Docker serves the local files. Larger training searches can still consume significant CPU time.

## Where did my models go?

Check the browser profile, hostname and port. Each origin has its own storage. Clearing site data or private-browsing sessions can discard records. Restore an exported backup through Settings.

## The app is blank or workers fail

Use `npm start` and the printed HTTP address. Do not open `index.html` as a `file://` URL. Check the browser console and use a current browser supporting ES modules, Canvas, Web Workers and IndexedDB. A static host must serve `.js` with a JavaScript MIME type.

## The local port is busy

Run on another port:

```bash
PORT=8091 npm start
```

In PowerShell, set `$env:PORT = 8091` before `npm start`. Changing the port creates a different browser storage origin, so import your models or backup there if needed.

## Training is slow or makes my computer busy

Use a smaller architecture, lower episode cap or shorter generation budget for exploration. Headless mode avoids drawing but still uses CPU. Reduce worker count if you need capacity for other work. Long-surviving birds take longer to evaluate; a high score cap can make a run much slower.

## A model fails after I change difficulty

That is useful evidence about generalization. Start with **Use training settings** in Game Arena. Then use Benchmarking to compare performance under the changed conditions. A success in controlled/normal does not guarantee success elsewhere.

## A chart is empty

Run a relevant experiment in this browser or import the [demonstration backup](evidence/lab-backup.json). The Overview charts read stored measurements. They do not generate placeholder results.

## The overview says “not isolated”

The app's local Node and Docker servers set isolation headers. Another static host may not. Gameplay and workers can still function, but very small latency measurements may be limited by timer resolution. Use the local server for timing experiments.

## Glossary

| Word | Meaning here |
|---|---|
| Model | The network structure and numbers used to make decisions |
| Parameter | A learned number, such as a weight or bias |
| Weight | How strongly an input contributes to a neuron |
| Bias | An added offset that shifts a neuron's decision |
| Architecture | The sizes and arrangement of network layers |
| Generation | One evaluated population in evolutionary training |
| Episode | One game, ending in a crash or at its cap |
| Champion | A network selected by validation performance |
| Seed | A number that reproduces a random sequence |
| Validation | Separate games used to select models or recipes |
| Test | Separate games used for final reporting |
| Distillation | Training a student to copy a teacher's behaviour |
| Quantization | Storing values with less numerical precision |
| Inference | Using a model to make a decision |
| Retention | A model's mean score divided by its reference's mean |
| Confidence interval | An uncertainty range estimated from sampled games |
| Generalization | Performance under conditions outside training |
| Microcontroller | A small computer embedded in a device |
