// Navigation: one entry per view. `phase` = roadmap phase in which the view was built.
// Kept free of DOM access so the route table can be tested in Node.

export const ROUTES = Object.freeze([
  { id: 'overview', label: 'Overview', phase: 1, load: () => import('./views/overview.js') },
  { id: 'arena', label: 'Game Arena', phase: 1, load: () => import('./views/arena.js') },
  { id: 'training', label: 'AI Training', phase: 3, load: () => import('./views/training.js') },
  { id: 'compression', label: 'Model Compression', phase: 4, load: () => import('./views/compression.js') },
  { id: 'discovery', label: 'Autonomous Discovery', phase: 5, load: () => import('./views/discovery.js') },
  { id: 'inspector', label: 'Network Inspector', phase: 6, load: () => import('./views/inspector.js') },
  { id: 'benchmarking', label: 'Benchmarking', phase: 6, load: () => import('./views/benchmarking.js') },
  { id: 'repository', label: 'Model Repository', phase: 6, load: () => import('./views/repository.js') },
  { id: 'history', label: 'Experiment History', phase: 6, load: () => import('./views/history.js') },
  { id: 'settings', label: 'Settings', phase: 6, load: () => import('./views/settings.js') },
]);

/** Link that opens a stored model in the Network Inspector. */
export function inspectorHref(modelId) {
  return `#/inspector?model=${encodeURIComponent(modelId)}`;
}
