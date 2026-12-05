# Your first tiny AI

The challenge: get an AI bird through the pipes, then see how little it needs to make that decision.

## Run the lab

You need a modern browser and Node.js 20 or newer. There are no npm packages to install and no AI API key to obtain.

```bash
git clone https://github.com/rflora214/Nano-AI-Lab.git
cd Nano-AI-Lab
npm start
```

Open **http://127.0.0.1:8088**. Keep the terminal running while you use the lab. Press Ctrl+C in that terminal when you are finished.

If you already use Docker, the alternative is:

```bash
docker compose up web
```

Open **http://localhost:8090** for Docker. Serve the app over HTTP; double-clicking `index.html` does not provide the environment its workers need.

## Watch a working tiny AI first

1. Open **Game Arena**.
2. Click **Upload model (.json)** and choose [tiny.json](evidence/tiny.json) from this repository's `docs/evidence` folder.
3. Select the imported model if it is not already selected.
4. Click **Use training settings** if the game conditions differ.
5. Click **Watch model play**.

![The actual Game Arena with the two-parameter model playing](media/arena.png)

This model uses two learned numbers. The game engine, input calculations and browser still do the surrounding work. The score shown beside a saved model may be a validation score; use Benchmarking for a controlled final comparison.

## Try the game yourself

Choose **Human**, then **Start**. Press Space or the up arrow, click the game, or tap to flap. Each passed pipe is one point. Press P to pause and R to restart. The effects and music buttons control the game's audio.

Try a few rounds. Deciding when to flap is the entire job we will give the AI.

## Train your own bird

1. Open **AI Training** and click **Defaults** to begin with known settings.
2. Choose **Micro (5-8-1)** in Architecture preset. It has 57 trainable parameters.
3. Keep Controlled environment, normal difficulty, population 200 and the 200-pipe episode cap.
4. Choose **Visual**, then **Start**. Watch the birds try different behaviours.
5. Switch to **Headless** if you want to finish faster. It calculates the games without drawing the birds.
6. When training finishes, click **Save to model repository**. Open Game Arena, choose the saved model, and watch it play.

![A real visual training session showing birds and live statistics](media/training.png)

The first birds may crash immediately. That is expected. A generation is a group of attempts. Better performers help create the next group. A run stops when its champion reaches the validation cap or its generation budget ends. The strongest training score is not a guarantee that every new game will go well.

## Make the model file smaller

Open **Model Compression**, choose your saved model, select **Quantization**, and choose **INT8**. Set the episode cap to 200 and test episodes to 100, then click **Run**.

Compare both **binary bytes** and **mean pipes**. INT8 stores weights with fewer bits. It changes file size without removing parameters. Save the result to compare it with the original in Benchmarking.

## Three challenges to try

- Train the 57-parameter Micro model and the 6-parameter Minimal model. Which plays better on the same test games?
- Change the environment from Controlled to Dynamic. Does your champion still play well?
- Give your model fewer inputs. Which clues can it lose before its score drops?

For the two-parameter recipe, use the [CLI guide](cli.md), or choose no hidden layers, disable biases, and keep only vertical velocity and distance to the lower gap boundary enabled in AI Training.

## Save your work

Use **Export JSON** to save a model. For everything, open **Settings** and choose **Download full backup**. Models and experiments live in this browser's local storage; clearing site data can remove them. A different browser, hostname or port has a separate lab.

Next: [How it works](how-it-works.md) or the [complete screen guide](user-guide.md).
