# How does a tiny AI learn?

Imagine a bird with a small decision machine. Every moment, it answers one question: **flap, or keep falling?**

## The bird receives clues

The AI does not look at a screenshot. The program gives it numbers describing the game: the bird's height, its up-or-down speed, the next pipe's distance, and where the two edges of the opening are relative to the bird.

These are called **inputs**. The lab scales them into a convenient range, from −1 to 1. That preparation is part of the system and helps make tiny networks possible.

## Learned numbers turn clues into a decision

A **parameter** is a number the training process can change. Think of it as a dial controlling how much a clue matters. A neural network combines its inputs using weights and optional biases, then produces an output.

The app flaps when the output's weighted sum is greater than zero. With a sigmoid output, that is the same as an output greater than 0.5.

The bundled tiny model has just two weights and no bias:

```text
score = weight A × vertical speed
      + weight B × distance from the lower gap edge

If score > 0: flap.
Otherwise: glide.
```

![The actual inspector showing the tiny model's inputs and output](media/inspector.png)

The word “brain” is a friendly analogy. This is a small mathematical controller. It cannot talk, understand a picture, or think like a person.

## Training is a tournament of attempts

1. Start with many networks containing random numbers.
2. Let each network play the same set of games.
3. Give higher scores to networks that pass pipes and survive longer.
4. Keep good networks and create new ones by mixing and slightly changing their numbers.
5. Repeat with fresh games, checking the best network on a separate validation set.

This is **neuroevolution**: a search inspired by inheritance and variation. The program decides which networks to keep from their performance; the developer does not type the winning weights by hand.

For a tiny network, a good solution may already be in the first random group. That happened to our bundled two-parameter model. Its weights were selected from that group, rather than improved over many generations.

## There are several ways to shrink an AI

| Technique | Everyday explanation | What can get smaller? |
|---|---|---|
| Smaller architecture | Build a smaller decision machine from the start | Parameters, operations, bytes |
| Distillation | Let a smaller student copy a larger teacher's decisions | Student architecture |
| Pruning | Remove connections or neurons that seem less useful | Effective network |
| Input elimination | See which clues it can do without | Input set |
| Parameter sharing | Make several connections use the same number | Distinct learned values |
| Quantization | Store numbers with less precision | Bytes per stored value |

Each attempt needs another test. A smaller file that crashes immediately is not a successful controller.

## A fair test uses unfamiliar games

Training games are practice. Validation games help choose the champion. Test games are the final exam. The lab uses separate random-seed ranges for each split, so the normal training process does not select a model on its test games.

A **seed** is a number that reproduces a sequence of obstacles. Giving two models the same test seeds makes the comparison fairer.

## What the experiment teaches

A task can sometimes be solved with surprisingly little learned information, especially when the inputs already describe what matters. Bigger networks are not automatically better. The interesting engineering question is: **what is the smallest complete solution that still works under the conditions we care about?**

Next: [see the actual measurements](experiments.md) or [apply the idea to a robot](whats-next.md).
