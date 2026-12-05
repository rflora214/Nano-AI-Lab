# Publishing and maintaining the presentation

The repository contains a visual README, Markdown guides, an HTML landing page, real screenshots, a captioned explainer, and the experiments behind its claims.

## Preview the finished site

```bash
npm run docs:build
npm run docs:check
npm start
```

Open **http://127.0.0.1:8088/site-dist/**. The landing page links to generated HTML documentation and a copy of the app under `app/`. Edit `docs/site/` and the Markdown sources, then rebuild. `site-dist/` is generated and ignored by Git; the build only replaces that directory.

The app itself still opens at **http://127.0.0.1:8088/**. The landing page source at `docs/site/index.html` is a build input; preview the generated site so its media and guide paths resolve.

## Publish with GitHub Pages

The included `.github/workflows/pages.yml` validates the project and builds an artifact. It deploys only from the repository's default branch. Pushes to `main` and `phase-7` and pull requests trigger validation; a manual run is also available. If the default branch is renamed, update the push filter.

1. Commit and push the reviewed changes to the intended branch, then merge to the default branch when appropriate.
2. In the repository's **Settings → Pages**, choose **GitHub Actions** as the source.
3. Run the **Documentation and Pages** workflow on the default branch, or push a new commit there.
4. Check the deployment's returned URL and open the landing page, guides, video and app.

The intended project URL is `https://rflora214.github.io/Nano-AI-Lab/`; the presence of these files alone does not mean it is live. Follow [GitHub's custom Pages workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages) for the hosting setup.

## Static-host compatibility

The app uses relative module paths and hash routes. It can be copied under a project subpath. The Node and Docker servers add cross-origin isolation headers for more precise timing; an ordinary Pages deployment does not reproduce that server configuration. Use the included local server for very small latency measurements.

The public demo has its own origin and browser storage. Your locally saved models are not automatically transferred. Import the bundled Tiny model or demonstration backup. No model data is uploaded by the app to a hosted AI service.

## Repository presentation

Suggested About text:

> Teach a bird to fly, then shrink its AI. A browser lab for neural networks, neuroevolution and model compression, built from scratch in JavaScript.

Suggested topics: `artificial-intelligence`, `neural-network`, `neuroevolution`, `model-compression`, `tinyml`, `flappy-bird`, `javascript`, `education`, `web-workers`.

Use [social-preview.png](media/social-preview.png) as the repository social preview. It is 1280 × 640 and includes an actual game capture. GitHub's [social preview guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/customizing-your-repositorys-social-media-preview) explains the upload setting. Once Pages is live, add its verified URL to the repository website field and the README.

Do not add a license badge until the owner has chosen a license. Keep result badges tied to a linked experiment and its conditions. The landing page's Open Graph image uses the intended Pages URL; update it if hosting elsewhere.

## Evidence and screenshots

Rebuild measurements with `npm run docs:evidence`. It writes to `exports/documentation/`; copy a deliberately selected run into `docs/evidence/` only after reviewing it. Update the results table and date if the run changes. JSON artifacts contain timing and metadata, so their full file hashes need not match across runs even when learned weights do.

Import the backup through Settings and capture the actual app in a browser. Use Game Arena, Visual Training, Network Inspector, completed Compression and Discovery results, Benchmarking, and Overview. Crop out browser tabs, bookmarks and other personal UI before adding images. Keep text and numbers intact.

The documentation captures used Chrome and Safari on macOS on 5 December 2026. Source UI captures were 3456 × 2168 pixels; the browser chrome was removed and screenshots were cropped and resized for reading. The Game Arena uses the bundled Tiny model; visual training footage shows a separate baseline run. Dashboard, discovery and benchmark crops focus on the actual result panels; the full settings and measurements are recorded in the evidence JSON. The Network Inspector screenshot was recaptured later the same day in headless Chrome (1600 × 892 viewport at 2× scale, resized to 1600 × 892) after restoring `docs/evidence/lab-backup.json`; it shows the Tiny model paused after five pipes.

## Video and accessible alternatives

[nano-ai-lab-explainer.mp4](media/nano-ai-lab-explainer.mp4) is an 80-second, 1920 × 1080 captioned video combining actual game/training captures (the training clip slowed to half speed) with screenshots, measured numbers from the evidence run, and animated title cards. The robot sequence is a conceptual diagram labeled as a proposed experiment. There is no narration track.

The [transcript](explainer.md) and [WebVTT captions](media/explainer.vtt) provide text alternatives. The video has captions built into the picture so it remains understandable when downloaded. The optional caption track can repeat them if enabled. The README links a poster to the MP4 because a repository Markdown page is not a full video player.

The source capture clips are kept in `docs/media/source/`. To rebuild the edit, use Python with Pillow and an FFmpeg installation, then run `python3 scripts/render-docs-video.py`. These are optional media-authoring tools; the application and documentation build still require no npm dependencies.

## Review before publishing an update

Check the first-experiment instructions in a clean browser profile. Run the test suite and documentation build/check. Inspect the landing page at desktop and mobile widths, play the full video, inspect representative frames, and verify downloadable artifacts. Make sure new claims distinguish parameters, model bytes and total system cost.
