# Nano AI Lab in 80 seconds

[Watch or download the captioned video](media/nano-ai-lab-explainer.mp4).

The video uses actual recorded gameplay and visual training, screenshots of the app, and explanatory title cards. It is intentionally understandable without sound. The practical robot application is a proposal, not recorded hardware work.

## Transcript

| Time | On-screen explanation | What you see |
|---|---|---|
| 0:00–0:08 | How small can an AI brain get and still play a game? This bird has one decision: flap or glide. | Actual gameplay by the bundled two-parameter model |
| 0:08–0:18 | Let many birds try. Better performers help create the next generation. This search is called neuroevolution. | Actual visual training footage |
| 0:18–0:28 | Give the AI clues: how fast it is falling and where the gap is. Learned numbers turn those clues into a decision. | The real two-parameter network inspector |
| 0:28–0:38 | Now shrink it. Use fewer connections, or store numbers with less precision. Always test whether it still plays well. | The app's completed INT8 compression comparison |
| 0:38–0:49 | Our tiny model uses two learned numbers. Its compact file is 21 bytes. It passed 200 pipes in all 100 controlled test games. | Actual size measurements, with the study conditions |
| 0:49–0:59 | As a developer and AI enthusiast, I love making something intelligent fit into a tiny file. That curiosity is why I built this lab. | A creator statement beside an actual game capture |
| 0:59–1:14 | What's next? A small robot that follows a line. Test a tiny controller on a microcontroller. Compare track performance, memory, timing and power with simple programmed control. | A conceptual sensor–controller–motor diagram, labeled as proposed work |
| 1:14–1:20 | Play. Train. Shrink. Test. Start with a bird, and see where your curiosity takes you. | Project name and repository address |

## Details behind the short explanation

“Brain” is an analogy for a mathematical controller. The AI receives prepared numbers, not screen pixels. In the evidence run, the two-parameter model was already present in the first random population and was selected by validation performance.

The 21-byte figure is the compact Float32 model encoding. Its learned-value payload is 8 bytes; its structure accounts for the other 13 bytes. Its JSON artifact with training information is 3,162 bytes. None of those figures includes the browser, game, input preprocessing or inference runtime.

The documented result used normal difficulty, controlled conditions, test seeds 20,000–20,099 and a 200-pipe episode cap. It does not establish unlimited survival or a universal minimum. The simple rule-based reference did better in dynamic conditions.

Read the [full measurements](experiments.md), [first experiment guide](getting-started.md), or [practical robot proposal](whats-next.md).
