// Placeholder for views that are scheduled for a later roadmap phase.
// Deliberately shows no sample data: nothing here may be mistaken for a result.

const PLANNED = {
  training: ['Visual, accelerated and headless neuroevolution', 'Population, elitism, crossover, adaptive mutation', 'Checkpoints and resume', 'Fitness vs generation charts'],
  compression: ['Knowledge distillation', 'Weight and neuron pruning', 'Layer reduction and input elimination', 'Parameter sharing', 'Float32 / Float16 / INT8 / low-bit quantization'],
  discovery: ['Baseline training and evaluation', 'Candidate generation down to 1 trainable parameter', 'Independent training vs distillation, identical evaluation', 'Confidence intervals and pass/fail at 95% of baseline'],
  inspector: ['Live network graph with activations', 'Weights, biases and pruned connections', 'Manual weight editing'],
  benchmarking: ['Random, rule-based and neural agents', 'Score statistics, latency, model size, operations', 'Controlled vs dynamic environments', 'Pareto frontier'],
  repository: ['Save, load, version models', 'JSON import / export', 'Champion identification'],
  history: ['Stored experiment runs', 'CSV / JSON export'],
  settings: ['Default evaluation episodes, thresholds and seeds', 'Storage management'],
};

export function render(root, route) {
  const items = PLANNED[route.id] ?? [];
  root.innerHTML = `
    <div class="view-header"><div><h1>${route.label}</h1>
      <p>Scheduled for Phase ${route.phase}. Not implemented yet.</p></div>
      <span class="badge muted">Phase ${route.phase}</span></div>
    <div class="card placeholder">
      <h2>Planned scope</h2>
      <ul>${items.map((i) => `<li>${i}</li>`).join('')}</ul>
      <p class="note">This page intentionally shows no example numbers. Every metric in the lab will come from actual simulations.</p>
    </div>`;
}
