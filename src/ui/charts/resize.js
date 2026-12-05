// Re-render a chart when its container's WIDTH changes. The render runs on the next animation
// frame, outside the ResizeObserver callback, so a chart that changes its own height while
// rendering cannot trigger a "ResizeObserver loop" warning. Returns a disconnect function.

export function observeWidth(container, render) {
  if (typeof ResizeObserver !== 'function') return () => {};
  let lastWidth = container.clientWidth;
  let frame = 0;
  const ro = new ResizeObserver(() => {
    const w = container.clientWidth;
    if (w === lastWidth) return;
    lastWidth = w;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      frame = 0;
      render(); // no arguments: never pass the frame timestamp into a chart's render
    });
  });
  ro.observe(container);
  return () => {
    cancelAnimationFrame(frame);
    ro.disconnect();
  };
}
