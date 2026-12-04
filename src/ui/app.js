// Application entry point: environment badge and navigation.

import { createRouter } from './router.js';
import { ROUTES } from './routes.js';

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
