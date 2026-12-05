# What's next? A tiny AI for a line-following robot

**The next practical experiment is a small robot that follows a line on the floor using a learned controller running on an inexpensive microcontroller.**

Imagine a toy car following a strip of dark tape. Sensors underneath it report where the line is. The controller decides how to adjust the left and right motors. Like the bird's flap decision, a simple action must be chosen repeatedly from a few clues.

This is a proposed application of the study. Nano AI Lab currently demonstrates controllers in a game; it does not yet train or deploy a physical robot.

## How the study could become useful

The lab already provides a useful experimental pattern: train a controller, shrink it, and measure whether it still performs its task. A robot project would adapt that pattern to sensor readings and motor commands, then test the controller on real hardware.

| In the bird game | In a proposed robot experiment |
|---|---|
| Position and velocity clues | Line sensors and, if available, wheel-speed readings |
| Flap or glide | Choose left and right motor commands |
| Pipes passed | Track completion, tracking error and time |
| Changing gravity and pipe spacing | Different curves, lighting, floor surfaces and battery levels |
| Model bytes and decision time | Flash use, RAM use and worst-case decision time on the device |
| Rule-based reference bird | Simple threshold steering and a tuned PID controller |

## A concrete first prototype

1. Define a short track and a small two-motor robot with line sensors. Record the sensor and motor limits.
2. Build a simple simulator or collect supervised examples from a working controller. Choose training, validation and final test tracks before tuning.
3. Train several small controllers. Search for fewer parameters and test reduced numerical precision.
4. Port the input calculations, model decoder and forward pass to the target microcontroller. The current JavaScript export is not a ready-to-flash firmware image.
5. Run all controllers on the same physical courses, with an emergency stop and conservative motor limits.
6. Compare against the simple programmed alternatives. Publish the successes, failures and complete resource costs.

## What would count as success?

Before testing, choose a required course-completion rate and acceptable tracking error. The learned controller must meet those targets on held-out courses and conditions, fit the device's flash and RAM, and finish every decision within the motor-control deadline.

Measure the **whole firmware**, including sensor processing and inference code, alongside the model file. Measure power over the same task and separate controller consumption from motor consumption. A 21-byte model does not imply 21-byte firmware or lower total power.

The useful finding might be a tiny learned controller that handles varied conditions well. It might also be that a few programmed rules or PID control work better. Both outcomes tell us when AI is worth using.

## Why run it locally?

Once deployed, the proposed controller would make decisions on the device without needing a network request. Training could still happen on a computer. The point is to test whether a useful learned behaviour can fit within a small device's limits.

**Getting the bird to fly is the beginning. A robot would test whether the same search for simplicity survives contact with the real world.**

Read the [current evidence and its limits](experiments.md).
