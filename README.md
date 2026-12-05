# Nano AI Lab

### How small can an AI brain get and still play a game?

**Watch AI birds learn to fly. Shrink their decision-making networks. Find out how little they really need.**

Nano AI Lab is a hands-on experiment in tiny AI. It runs a custom Flappy Bird-style game in your browser, trains neural networks from scratch, and tests how much smaller they can become while still playing well.

[Start your first experiment](docs/getting-started.md) · [Watch the explainer](docs/media/nano-ai-lab-explainer.mp4) · [Explore the docs](docs/README.md) · [What's next?](docs/whats-next.md)

![Actual Nano AI Lab gameplay: a two-parameter model navigating the pipes](docs/media/arena.png)

*Real app, real model. The selected bird uses two learned numbers to decide when to flap. [See the experiment and its limits.](docs/experiments.md)*

## What is it for?

Imagine teaching a bird to play a game, then asking: **“Can it do the same job with a much smaller brain?”**

That is the experiment. You can play the game yourself, watch a population of AI birds try, and compare networks of different sizes. The lab makes ideas like learning, model compression and fair testing visible and approachable.

For a curious beginner, it is a place to see AI work. For a developer, it is a small research toolkit for exploring how much learned complexity a simple control task needs.

## Watch the idea in action

[![Watch the captioned Nano AI Lab explainer](docs/media/video-poster.png)](docs/media/nano-ai-lab-explainer.mp4)

**[Watch or download the explainer](docs/media/nano-ai-lab-explainer.mp4)** · [Read its transcript](docs/explainer.md)

The video combines actual recorded gameplay and training with screenshots of measured results. Captions explain the story without requiring sound.

<details>
<summary>See a short gameplay preview</summary>

![Six seconds of actual gameplay by the tiny model](docs/media/gameplay-preview.gif)

</details>

## Why I built this

> As a developer and AI enthusiast, I get real satisfaction from making something intelligent fit into a tiny file. I built Nano AI Lab to explore a simple question: how little does an AI need to play well?
>
> The pleasure is in building it, watching it work, and discovering that a smaller solution can sometimes do more than I expected.

## Play. Train. Shrink. Test.

| Try this | What you discover |
|---|---|
| **Play the game** | Feel the timing problem the AI must solve |
| **Train a population of birds** | Watch better-performing networks help produce the next generation |
| **Shrink a network** | Try fewer connections, fewer inputs, shared weights or lower numerical precision |
| **Inspect its decisions** | See the actual inputs, weights and flap decision |
| **Compare on the same games** | Check whether a smaller model still works on unfamiliar obstacles |
| **Search automatically** | Let the lab explore smaller architectures and record what passes or fails |

![A real training session in Nano AI Lab](docs/media/training.png)

*The first birds can fail. A generation is a group of attempts; the lab uses performance to choose what survives into the next group.*

## How tiny did it get?

In the documented run, a model with **2 trainable parameters** passed all **200 pipes in each of 100 controlled test games**. Its compact Float32 binary file is **21 bytes**.

| Model | Learned parameters | Compact model file | Mean pipes, controlled |
|---|---:|---:|---:|
| Baseline | 2,497 | 10,009 bytes | 189.55 |
| Micro | 57 | 245 bytes | 198.39 |
| Tiny | **2** | **21 bytes** | **200.00** |

Same 100 test seeds, normal difficulty, 200-pipe cap. All three models were independently trained in controlled conditions. The Tiny model was found in the first random population. [Download the models and inspect the complete results.](docs/experiments.md)

**21 bytes describes the encoded model, not the entire application.** The prepared inputs, inference code and game engine are separate. The playable JSON download is 3,162 bytes because it also includes configuration and training information. The tested one-parameter candidates failed; this is not a claim that two parameters are a universal minimum.

![Actual inspector view of the tiny neural network](docs/media/inspector.png)

## Try it on your computer

You need Node.js 20+ and a modern browser. No npm dependencies, GPU or AI API key are required.

```bash
git clone https://github.com/rflora214/Nano-AI-Lab.git
cd Nano-AI-Lab
npm start
```

Open **http://127.0.0.1:8088**. Choose **Game Arena** to play, or follow the [first experiment guide](docs/getting-started.md) to watch the bundled tiny model and train your own.

Prefer Docker? Run `docker compose up web` and open **http://localhost:8090**. Use HTTP rather than opening `index.html` directly.

## What's next? A tiny AI for a real robot

A practical next experiment is a small robot that follows a line on the floor. Its sensors describe where the line is; a tiny learned controller decides how to steer.

The next study would train and shrink that controller, port it to an inexpensive microcontroller, and test it on real tracks. We would measure **track completion, tracking error, total flash and RAM use, decision time, and power consumption**, comparing it with simple programmed rules and PID control.

The aim is to find out whether useful learned behaviour can run locally within a small device's limits. **The robot is a proposed application; the current project demonstrates the idea in a game.**

[Read the practical application and evaluation plan.](docs/whats-next.md)

## Explore further

| For curious learners | For developers and researchers |
|---|---|
| [Your first tiny AI](docs/getting-started.md) | [Architecture and development](docs/architecture.md) |
| [How learning and shrinking work](docs/how-it-works.md) | [Command-line experiments](docs/cli.md) |
| [Illustrated guide to all ten screens](docs/user-guide.md) | [Model files and storage](docs/model-format.md) |
| [FAQ and simple glossary](docs/faq.md) | [Results and reproducibility](docs/experiments.md) |
| [Video transcript](docs/explainer.md) | [Detailed technical reference](docs/technical-reference.md) |

Built with JavaScript, HTML Canvas, Web Workers and IndexedDB. The neural-network and training code is implemented in the project, with no external machine-learning library.

```bash
npm test                    # numerical and browser-independent logic
npm run docs:build          # build the GitHub Pages site and browser demo
npm run docs:check          # check the generated documentation links
```

[Contribute an experiment or improvement](CONTRIBUTING.md) · [Publishing and media guide](docs/publishing.md) · [Original specification](SPEC.md)
