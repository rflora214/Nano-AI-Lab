# PROJECT: NANO AI LABORATORY — FLAPPY BIRD

Act as a senior software engineer, machine learning engineer, and AI research scientist. Build a fully functional, browser-based AI experimentation platform that investigates the minimum number of trainable parameters required for an AI to autonomously master a custom Flappy Bird game.

## 1. Project Objectives

- Develop a custom Flappy Bird game from scratch.
- Implement a neural network engine from scratch.
- Train AI agents through neuroevolution.
- Implement progressive AI model compression.
- Compare compressed models against independently trained smaller models.
- Automatically discover the smallest viable AI model, targeting a single trainable parameter.
- Evaluate AI performance, computational efficiency, and adaptability.

## 2. Technology Stack

- JavaScript ES6+
- HTML5 Canvas
- HTML5 and CSS3
- Web Workers for background computation
- IndexedDB for persistent experiment and model storage
- No external machine learning libraries
- No external AI API dependency
- Modular, maintainable architecture

The entire application must run locally in a modern web browser.

## 3. Game Engine

Build a custom Flappy Bird game with configurable:

- Gravity
- Flap strength
- Pipe speed
- Pipe gap size
- Pipe spacing
- Game speed
- Difficulty level
- Collision detection
- Random seed
- Fixed simulation timestep

Separate the physics engine from the rendering engine to support accelerated and headless simulations.

Implement human gameplay using keyboard, mouse, and touch controls.

## 4. AI Perception

Use normalized state-based inputs rather than screen pixels.

Initial inputs:

1. Bird vertical position
2. Bird vertical velocity
3. Horizontal distance to the next pipe
4. Relative vertical distance to the upper gap boundary
5. Relative vertical distance to the lower gap boundary

Output:

- 1: Flap
- 0: No flap

Allow individual input features to be enabled or disabled.

## 5. Neural Network Engine

Implement feedforward neural networks mathematically from scratch, including weights, biases, activation functions, forward propagation, serialization, and backpropagation for knowledge distillation.

Support the following initial architectures:

| Model | Architecture | Trainable Parameters |
|---|---|---:|
| Baseline | 5-64-32-1 | 2,497 |
| Small | 5-16-8-1 | 241 |
| Micro | 5-8-1 | 57 |
| Nano | 5-4-1 | 29 |
| Ultra-Nano | 5-2-1 | 15 |
| Minimal | 5-1 | 6 |
| Experimental | Variable | 1-5 |

Dynamically calculate parameter counts from the actual architecture, including biases.

Support custom architectures and activation functions.

## 6. Training Engine

Implement neuroevolution with:

- Population initialization
- Fitness evaluation
- Elite selection
- Crossover
- Mutation
- Adaptive mutation rates
- Generational improvement
- Champion preservation
- Checkpoint recovery
- Configurable training limits

Default population: 200 birds.

Provide three execution modes:

- Visual training
- Accelerated training
- Headless training

Use Web Workers to prevent intensive training from freezing the interface.

## 7. AI Compression Engine

Implement actual model optimization algorithms, including:

- Knowledge distillation
- Weight pruning
- Neuron pruning
- Layer reduction
- Input feature elimination
- Parameter sharing
- Quantization using Float32, Float16, INT8, and experimentally lower precision

Distinguish between total parameters, trainable parameters, nonzero parameters, and actual serialized model size.

Quantization must not be reported as parameter-count reduction unless parameters are actually removed.

## 8. Autonomous Nano AI Discovery

Implement an automated experimentation pipeline:

1. Train the baseline neural network.
2. Establish baseline gameplay performance.
3. Generate smaller candidate architectures.
4. Train candidates independently.
5. Compress or distill the baseline into corresponding smaller architectures.
6. Evaluate both approaches under identical conditions.
7. Compare performance and efficiency.
8. Retain viable models.
9. Continue searching smaller configurations.
10. Identify the smallest empirically viable model.

Default acceptable performance degradation: 5%.

Default evaluation episodes: 100 per candidate.

Minimum target: one trainable parameter.

Use mean pipes passed as the primary performance metric. A candidate passes when its mean score is at least 95% of the baseline mean score under the same evaluation conditions.

Use separate training, validation, and final test seeds. Include episode limits, stopping conditions, and confidence intervals.

Do not guarantee that a one-parameter model will succeed. Report actual experimental findings.

## 9. Environment Adaptability

Implement two environments:

**Controlled Environment**

- Fixed gravity
- Fixed pipe speed
- Fixed gap size
- Reproducible pipe sequences

**Dynamic Environment**

- Randomized gravity
- Variable pipe speed
- Variable gap sizes
- Unfamiliar obstacle sequences

Evaluate generalization using previously unseen configurations and random seeds.

Report controlled and dynamic environment results separately.

## 10. Benchmarking

Compare the following agents:

- Random agent
- Rule-based agent
- Baseline neural network
- Independently trained smaller neural networks
- Compressed neural networks

Measure:

- Mean gameplay score
- Maximum score
- Median score
- Standard deviation
- Survival duration
- Success rate against a configurable score target
- Trainable parameter count
- Model size in bytes
- Inference latency
- Estimated arithmetic operations
- Training duration
- Compression ratio
- Performance retention
- Generalization performance

Use identical evaluation conditions for fair comparisons.

## 11. User Interface

Create a modern, professional AI research dashboard with a dark theme and responsive layout.

### Navigation

- Overview
- Game Arena
- AI Training
- Model Compression
- Autonomous Discovery
- Neural Network Inspector
- Benchmarking
- Model Repository
- Experiment History
- Settings

### Game Arena

Display:

- Live gameplay
- Active AI birds
- Current score
- Best score
- Survival count
- Simulation speed
- Current game state
- AI flap decisions

### Neural Network Inspector

Provide interactive visualization of:

- Input neurons
- Hidden layers
- Output neurons
- Connection weights
- Bias values
- Live activations
- Pruned connections
- Parameter counts

Allow manual modification of weights and biases.

### Research Dashboard

Include real-time charts for:

- Fitness versus generation
- Average and maximum scores
- Parameters versus performance
- Compression versus accuracy retention
- Model size comparison
- Inference latency comparison
- Independently trained versus compressed models
- Controlled versus dynamic environment performance

Display a Pareto frontier identifying models that provide the best trade-off between complexity and performance.

## 12. Operational Modes

Support:

- Human Play
- AI Play
- Manual AI Training
- Manual Model Compression
- Fully Autonomous Discovery
- Model Benchmarking

Include start, pause, resume, stop, reset, checkpoint, and simulation speed controls.

## 13. Model Repository

Support:

- Saving trained models
- Loading models
- Importing JSON models
- Exporting JSON models
- Model versioning
- Architecture metadata
- Training history
- Benchmark results
- Champion model identification

Export experimental results in CSV and JSON formats.

## 14. Research Integrity

- Never fabricate training results.
- Never use simulated dashboard metrics as actual experimental findings.
- Clearly distinguish learned AI from hardcoded decision logic.
- Disclose fixed constants and mathematical preprocessing.
- Do not hide computational complexity outside the neural network.
- Ensure experiments are reproducible.
- Calculate all performance indicators from actual simulations.
- Report unsuccessful experiments as valid findings.

## 15. Development Roadmap

Implement the application incrementally:

Phase 1 — Game physics and Canvas rendering.

Phase 2 — Neural network and neuroevolution engine.

Phase 3 — Visual, accelerated, and headless training.

Phase 4 — Model compression and knowledge distillation.

Phase 5 — Autonomous parameter discovery.

Phase 6 — Dashboard, model repository, and benchmarking.

Phase 7 — Testing, performance optimization, and documentation.

## 16. Development Instructions

Begin implementation immediately.

Create the project directory structure and all required source files. Implement a working application rather than merely generating a visual mockup.

Use modular JavaScript files with clear separation of responsibilities. Include unit tests for physics, neural network calculations, parameter counting, model serialization, and deterministic simulation.

Test each phase before proceeding. Resolve implementation errors as they arise.

Provide a README containing installation instructions, execution instructions, architecture documentation, training algorithms, and experimental methodology.

Prioritize functional AI training over decorative interface elements.

The ultimate goal is not merely to create an AI that plays Flappy Bird, but to experimentally discover the lower limits of neural network complexity required for effective autonomous decision-making.
