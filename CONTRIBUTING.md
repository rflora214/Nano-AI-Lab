# Contributing to Nano AI Lab

Help make tiny AI easier to understand and its results easier to trust. Useful contributions include clearer explanations, reproducible experiments, accessibility improvements, bug fixes and new environments.

## Get started

```bash
npm start
npm test
```

Use Node 20+ or the Docker workflow in the [getting-started guide](docs/getting-started.md). Read the [architecture](docs/architecture.md) before changing training or evaluation.

## Report a bug

Describe the steps, expected result and actual result. Include browser/runtime version, operating system, environment, difficulty and seed when relevant. Attach a minimal model or experiment export if it helps reproduce the problem. Remove unrelated personal information from screenshots and exported notes.

## Propose a change

Explain the concrete problem and resulting behaviour. Keep numerical logic reusable outside the browser. Preserve train/validation/test separation and record any changes to input preprocessing or the model format. Add meaningful regression tests for algorithmic changes and inspect UI changes in a real browser.

For a research result, include configuration, seeds, training budget, evaluation episodes, cap, actual model files and failure cases. Compare against the existing rule and random agents. Report parameter counts and file bytes separately. Repeat across training seeds before claiming a general improvement.

## Documentation and media

Use plain language and define new terms where readers encounter them. Screenshots should come from the running app; plots should come from actual experiments. Update the media provenance and transcript when recapturing the demo.

```bash
npm run docs:build
npm run docs:check
```

See [Publishing and media](docs/publishing.md) for the site workflow. No license file is currently included; the repository owner should choose an explicit license before contributors assume reuse or distribution terms.
