// Human input: keyboard, mouse and touch (Pointer Events cover both mouse and touch).
//
//   Flap:    Space, ArrowUp, W, click / tap on the canvas
//   Pause:   P, Escape
//   Restart: R

const FLAP_KEYS = new Set(['Space', 'ArrowUp', 'KeyW']);
const PAUSE_KEYS = new Set(['KeyP', 'Escape']);
const RESTART_KEYS = new Set(['KeyR']);

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || el.isContentEditable;
}

export class InputController {
  /**
   * @param {HTMLElement} surface element that receives clicks / taps
   * @param {{ onFlap?: () => void, onPause?: () => void, onRestart?: () => void }} handlers
   */
  constructor(surface, handlers) {
    this.surface = surface;
    this.handlers = handlers;
    this.onKeyDown = this.onKeyDown.bind(this);
    this.onPointerDown = this.onPointerDown.bind(this);
    this.attached = false;
  }

  attach() {
    if (this.attached) return;
    window.addEventListener('keydown', this.onKeyDown);
    this.surface.addEventListener('pointerdown', this.onPointerDown);
    this.attached = true;
  }

  detach() {
    if (!this.attached) return;
    window.removeEventListener('keydown', this.onKeyDown);
    this.surface.removeEventListener('pointerdown', this.onPointerDown);
    this.attached = false;
  }

  onKeyDown(e) {
    if (e.repeat || e.metaKey || e.ctrlKey || e.altKey || isTypingTarget(e.target)) return;
    if (FLAP_KEYS.has(e.code)) {
      e.preventDefault(); // keep Space / ArrowUp from scrolling the page
      this.handlers.onFlap?.();
    } else if (PAUSE_KEYS.has(e.code)) {
      e.preventDefault();
      this.handlers.onPause?.();
    } else if (RESTART_KEYS.has(e.code)) {
      e.preventDefault();
      this.handlers.onRestart?.();
    }
  }

  onPointerDown(e) {
    if (e.button !== undefined && e.button !== 0) return; // primary button / touch only
    e.preventDefault();
    this.handlers.onFlap?.();
  }
}
