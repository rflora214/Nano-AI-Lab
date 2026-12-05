# Nano AI Lab in 80 seconds

[Watch or download the captioned video](media/nano-ai-lab-explainer.mp4).

The video uses actual recorded gameplay and visual training, screenshots of the app, and explanatory title cards. It is intentionally understandable without sound. The practical robot application is a proposal, not recorded hardware work.

## Transcript

| Time | On-screen explanation | What you see |
|---|---|---|
| 0:00–0:07 | This bird is flown by two numbers. Every frame, they decide one thing: flap or glide. | Actual gameplay by the bundled two-parameter model |
| 0:07–0:19 | Smaller, and in these controlled tests, better: average pipes passed in 100 games the models had never seen. | Three measured models side by side: Baseline (2,497 parameters, 10,009 bytes, 189.6 pipes), Micro (57, 245 bytes, 198.4) and Tiny (2, 21 bytes, 200.0), out of a 200-pipe cap |
| 0:19–0:31 | Many birds try. The best become parents of the next generation. This search is called neuroevolution. | Actual visual training footage, slowed to half speed, beside the steps Try, Keep the best, Change them slightly, Repeat |
| 0:31–0:43 | Two clues: how fast the bird is falling, and how far it is above the bottom of the gap. Two learned weights decide. | The real network inspector zooming in on the two-weight graph, with the model's rule: z = 0.098 × birdVy − 0.960 × gapBottomDy; flap if z > 0 |
| 0:43–0:53 | Or keep the network and store each number in fewer bytes. The file shrank almost four times; the controlled score held. | The baseline's file shrinking from 10,009 to 2,544 bytes with INT8, beside the app's completed compression result. The dynamic score fell from 77 to 56 |
| 0:53–1:03 | 21 bytes is the model file only. In changing conditions, a simple programmed rule still beat every network. | The study's limits beside the actual benchmark size chart: model file only; one test setup; the programmed rule averaged 195 dynamic pipes, the tiny model 164 |
| 1:03–1:13 | Next: test a tiny controller on a line-following robot, and compare it with programmed control. Not yet measured. | A conceptual sensor–controller–motor diagram, labeled as a proposed study |
| 1:13–1:20 | Start with a bird, and see where your curiosity takes you. | Play. Train. Shrink. Test. The repository address, the creator's statement and an actual game capture |

## Details behind the short explanation

In the comparison scene, only the parameter count animates; file sizes and scores always show their measured values. The two inputs are normalized: birdVy is vertical speed divided by the maximum fall speed, and gapBottomDy is the distance from the bird to the gap's lower edge divided by the floor height. The model's output is a sigmoid, so “flap if z > 0” is the same as an output above 0.5.

“Brain” is an analogy for a mathematical controller. The AI receives prepared numbers, not screen pixels. In the evidence run, the two-parameter model was already present in the first random population and was selected by validation performance.

The 21-byte figure is the compact Float32 model encoding. Its learned-value payload is 8 bytes; its structure accounts for the other 13 bytes. Its JSON artifact with training information is 3,162 bytes. None of those figures includes the browser, game, input preprocessing or inference runtime.

The documented result used normal difficulty, controlled conditions, test seeds 20,000–20,099 and a 200-pipe episode cap. It does not establish unlimited survival or a universal minimum. The simple rule-based reference did better in dynamic conditions.

Read the [full measurements](experiments.md), [first experiment guide](getting-started.md), or [practical robot proposal](whats-next.md).
