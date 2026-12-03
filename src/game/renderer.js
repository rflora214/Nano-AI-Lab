// Canvas renderer. Reads world state, never modifies it. The world is drawn in logical units
// and scaled to the canvas size (device-pixel-ratio aware).

import { nextPipe } from './physics.js';

const COLORS = {
  skyTop: '#0b1530',
  skyBottom: '#1d3b6b',
  pipe: '#2fbf71',
  pipeDark: '#1f8a50',
  pipeLight: '#5fe39a',
  ground: '#3a2f25',
  groundTop: '#6bbf4e',
  groundStripe: '#4a3c2f',
  bird: '#ffcc33',
  birdFocus: '#ffd84d',
  birdOther: '#9fb4ff',
  beak: '#f08c00',
  sensorTop: '#ff6b6b',
  sensorBottom: '#4dabf7',
  sensorDx: '#ffe066',
  text: '#ffffff',
};

export class Renderer {
  /** @param {HTMLCanvasElement} canvas */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.scale = 1;
    this.skyGradient = null;
    this.gradientFor = null;
  }

  /** Match the backing store to the displayed size. Call before drawing. */
  fit(world) {
    const dpr = globalThis.devicePixelRatio || 1;
    const cssWidth = this.canvas.clientWidth || world.width;
    const w = Math.max(1, Math.round(cssWidth * dpr));
    const h = Math.max(1, Math.round((cssWidth * world.height / world.width) * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.gradientFor = null;
    }
    this.scale = w / world.width;
  }

  /**
   * @param {object} world
   * @param {{ focus?: number, showSensors?: boolean, message?: string[], showScore?: boolean }} [opts]
   */
  render(world, opts = {}) {
    const { focus = 0, showSensors = false, message = null, showScore = true } = opts;
    this.fit(world);
    const ctx = this.ctx;
    ctx.setTransform(this.scale, 0, 0, this.scale, 0, 0);

    this.drawSky(world);
    for (const pipe of world.pipes) this.drawPipe(world, pipe);
    this.drawGround(world);

    const many = world.birds.length > 1;
    for (let i = 0; i < world.birds.length; i++) {
      if (i === focus || !world.birds[i].alive) continue;
      this.drawBird(world, world.birds[i], many ? 0.35 : 1, COLORS.birdOther);
    }
    const focused = world.birds[focus];
    if (focused?.alive) {
      if (showSensors) this.drawSensors(world, focused);
      this.drawBird(world, focused, 1, COLORS.birdFocus);
    }

    if (showScore) this.drawScore(world, focused ? focused.score : world.pipesPassed);
    if (message) this.drawMessage(world, message);
  }

  drawSky(world) {
    const ctx = this.ctx;
    if (this.gradientFor !== world.height) {
      this.skyGradient = ctx.createLinearGradient(0, 0, 0, world.height);
      this.skyGradient.addColorStop(0, COLORS.skyTop);
      this.skyGradient.addColorStop(1, COLORS.skyBottom);
      this.gradientFor = world.height;
    }
    ctx.fillStyle = this.skyGradient;
    ctx.fillRect(0, 0, world.width, world.height);
  }

  drawPipe(world, pipe) {
    const ctx = this.ctx;
    const capH = 18;
    const capOut = 4;
    const { x, width } = pipe;
    // bodies
    ctx.fillStyle = COLORS.pipe;
    ctx.fillRect(x, 0, width, pipe.gapTop);
    ctx.fillRect(x, pipe.gapBottom, width, world.floorY - pipe.gapBottom);
    // shading
    ctx.fillStyle = COLORS.pipeLight;
    ctx.fillRect(x + 6, 0, 6, pipe.gapTop - capH);
    ctx.fillRect(x + 6, pipe.gapBottom + capH, 6, world.floorY - pipe.gapBottom - capH);
    ctx.fillStyle = COLORS.pipeDark;
    ctx.fillRect(x + width - 8, 0, 8, pipe.gapTop);
    ctx.fillRect(x + width - 8, pipe.gapBottom, 8, world.floorY - pipe.gapBottom);
    // caps (visual only; the hitbox is the pipe body rectangle)
    ctx.fillStyle = COLORS.pipe;
    ctx.fillRect(x - capOut, pipe.gapTop - capH, width + 2 * capOut, capH);
    ctx.fillRect(x - capOut, pipe.gapBottom, width + 2 * capOut, capH);
    ctx.strokeStyle = COLORS.pipeDark;
    ctx.lineWidth = 2;
    ctx.strokeRect(x - capOut, pipe.gapTop - capH, width + 2 * capOut, capH);
    ctx.strokeRect(x - capOut, pipe.gapBottom, width + 2 * capOut, capH);
  }

  drawGround(world) {
    const ctx = this.ctx;
    const h = world.height - world.floorY;
    ctx.fillStyle = COLORS.ground;
    ctx.fillRect(0, world.floorY, world.width, h);
    ctx.fillStyle = COLORS.groundStripe;
    const stripe = 24;
    const offset = world.distance % stripe;
    for (let x = -offset; x < world.width; x += stripe) {
      ctx.fillRect(x, world.floorY + 12, stripe / 2, h - 12);
    }
    ctx.fillStyle = COLORS.groundTop;
    ctx.fillRect(0, world.floorY, world.width, 8);
  }

  drawBird(world, bird, alpha, color) {
    const ctx = this.ctx;
    const r = world.radius;
    const tilt = Math.max(-0.5, Math.min(1.1, bird.vy / world.params.maxFallSpeed));
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(world.birdX, bird.y);
    ctx.rotate(tilt * 0.9);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.fill();
    // wing
    ctx.fillStyle = 'rgba(0,0,0,0.18)';
    ctx.beginPath();
    ctx.ellipse(-3, bird.flapped ? -3 : 3, r * 0.55, r * 0.32, 0, 0, Math.PI * 2);
    ctx.fill();
    // eye
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(r * 0.35, -r * 0.3, r * 0.32, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#111';
    ctx.beginPath();
    ctx.arc(r * 0.45, -r * 0.3, r * 0.14, 0, Math.PI * 2);
    ctx.fill();
    // beak
    ctx.fillStyle = COLORS.beak;
    ctx.beginPath();
    ctx.moveTo(r * 0.7, 0);
    ctx.lineTo(r * 1.35, r * 0.15);
    ctx.lineTo(r * 0.7, r * 0.4);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  drawSensors(world, bird) {
    const pipe = nextPipe(world);
    if (!pipe) return;
    const ctx = this.ctx;
    const x = world.birdX;
    ctx.save();
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    // horizontal distance to the pipe's leading edge
    ctx.strokeStyle = COLORS.sensorDx;
    ctx.beginPath();
    ctx.moveTo(x, bird.y);
    ctx.lineTo(pipe.x, bird.y);
    ctx.stroke();
    // vertical distances to the gap edges, measured at the pipe's leading edge
    ctx.strokeStyle = COLORS.sensorTop;
    ctx.beginPath();
    ctx.moveTo(pipe.x, bird.y);
    ctx.lineTo(pipe.x, pipe.gapTop);
    ctx.stroke();
    ctx.strokeStyle = COLORS.sensorBottom;
    ctx.beginPath();
    ctx.moveTo(pipe.x + 3, bird.y);
    ctx.lineTo(pipe.x + 3, pipe.gapBottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = COLORS.sensorTop;
    ctx.fillRect(pipe.x - 3, pipe.gapTop - 3, 6, 6);
    ctx.fillStyle = COLORS.sensorBottom;
    ctx.fillRect(pipe.x, pipe.gapBottom - 3, 6, 6);
    ctx.restore();
  }

  drawScore(world, score) {
    const ctx = this.ctx;
    ctx.save();
    ctx.font = '700 44px system-ui, -apple-system, Segoe UI, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.lineWidth = 6;
    ctx.strokeStyle = 'rgba(0,0,0,0.55)';
    ctx.strokeText(String(score), world.width / 2, 24);
    ctx.fillStyle = COLORS.text;
    ctx.fillText(String(score), world.width / 2, 24);
    ctx.restore();
  }

  drawMessage(world, lines) {
    const ctx = this.ctx;
    const lineH = 26;
    const boxH = lines.length * lineH + 28;
    const y0 = world.floorY / 2 - boxH / 2 + 40;
    ctx.save();
    ctx.fillStyle = 'rgba(5, 10, 25, 0.72)';
    ctx.fillRect(30, y0, world.width - 60, boxH);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = COLORS.text;
    lines.forEach((line, i) => {
      ctx.font = i === 0 ? '700 22px system-ui, sans-serif' : '15px system-ui, sans-serif';
      ctx.fillText(line, world.width / 2, y0 + 14 + lineH / 2 + i * lineH);
    });
    ctx.restore();
  }
}
