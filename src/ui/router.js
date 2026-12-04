// Minimal hash router. Each route's view module exports `render(container, route, params) => cleanup?`,
// where params are the query string of the hash (#/view?key=value).

/**
 * "#/inspector?model=abc" -> { route: <inspector route>, params: { model: 'abc' } }.
 * Unknown or empty paths resolve to the fallback route.
 */
export function resolveHash(hash, routes, fallback) {
  const [path, query = ''] = String(hash).replace(/^#\/?/, '').split('?');
  const id = path || fallback;
  const route = routes.find((r) => r.id === id) ?? routes.find((r) => r.id === fallback);
  return { route, params: Object.fromEntries(new URLSearchParams(query)) };
}

export function createRouter({ routes, outlet, nav, fallback }) {
  let cleanup = null;
  let token = 0;

  nav.innerHTML = routes
    .map((r) => `<a href="#/${r.id}" data-route="${r.id}">${r.label}${r.tag ? `<span class="tag">${r.tag}</span>` : ''}</a>`)
    .join('');

  async function navigate() {
    const { route, params } = resolveHash(location.hash, routes, fallback);
    const current = ++token;

    if (cleanup) {
      try {
        cleanup();
      } catch (err) {
        console.error('[router] cleanup failed', err);
      }
      cleanup = null;
    }
    for (const a of nav.querySelectorAll('a')) {
      if (a.dataset.route === route.id) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    }
    document.title = `${route.label} · Nano AI Lab`;
    outlet.innerHTML = '';

    try {
      const mod = await route.load();
      if (current !== token) return; // a newer navigation started meanwhile
      const result = mod.render(outlet, route, params);
      cleanup = typeof result === 'function' ? result : null;
      outlet.focus({ preventScroll: true });
    } catch (err) {
      console.error(`[router] failed to render ${route.id}`, err);
      outlet.innerHTML = `<div class="card"><h2>Failed to load view</h2><p class="error">${String(err.message ?? err)}</p></div>`;
    }
  }

  window.addEventListener('hashchange', navigate);
  return { start: navigate };
}
