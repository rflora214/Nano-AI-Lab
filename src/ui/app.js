// Application entry point: routes and navigation.

import { createRouter } from './router.js';

// `phase` = roadmap phase in which the view becomes functional.
export const ROUTES = [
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
];

for (const route of ROUTES) {
  if (!route.load) route.load = () => import('./views/placeholder.js');
}

function renderEnvBadge() {
  const el = document.getElementById('env-badge');
  const isolated = globalThis.crossOriginIsolated === true;
  el.innerHTML = `
    <div>${isolated ? '<span class="badge good">isolated</span>' : '<span class="badge warn">not isolated</span>'}
    <span title="logical CPU cores available to workers">${navigator.hardwareConcurrency ?? '?'} cores</span></div>`;
}

renderEnvBadge();
createRouter({
  routes: ROUTES,
  outlet: document.getElementById('view'),
  nav: document.getElementById('nav'),
  fallback: 'overview',
}).start();
