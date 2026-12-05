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
    this.drawParallax(world);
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

  drawParallax(world) {
    const ctx = this.ctx;
    // Use simulation distance so scenery pauses and resets with the episode.
    // Each tile repeats seamlessly without consuming the game's random streams.
    const tileWidth = 800;
    const repeat = (speed, draw) => {
      const offset = (world.distance * speed) % tileWidth;
      for (let x = -offset - tileWidth; x < world.width; x += tileWidth) draw(x);
    };
    ctx.save();
    ctx.fillStyle = 'rgba(211, 230, 255, 0.55)';
    repeat(0.035, (origin) => {
      for (let i = 0; i < 24; i++) {
        const x = origin + (i * 137 + 31) % tileWidth;
        const y = 20 + ((i * 73) % 260) / 300 * world.floorY * 0.6;
        const size = i % 5 === 0 ? 2 : 1;
        ctx.fillRect(x, y, size, size);
      }
    });

    ctx.fillStyle = 'rgba(154, 185, 224, 0.09)';
    repeat(0.12, (origin) => {
      for (let i = 0; i < 3; i++) {
        const x = origin + 100 + i * 260;
        const y = world.floorY * (0.21 + i * 0.085);
        ctx.beginPath();
        ctx.ellipse(x, y, 66, 12, 0, 0, Math.PI * 2);
        ctx.ellipse(x - 20, y - 8, 30, 16, 0, 0, Math.PI * 2);
        ctx.ellipse(x + 16, y - 12, 26, 20, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    const hills = (speed, color, base, rise) => {
      ctx.fillStyle = color;
      repeat(speed, (origin) => {
        const y = world.floorY * base;
        const height = world.floorY * rise;
        ctx.beginPath();
        ctx.moveTo(origin, world.floorY);
        ctx.lineTo(origin, y);
        ctx.bezierCurveTo(origin + 100, y, origin + 100, y - height, origin + 200, y - height);
        ctx.bezierCurveTo(origin + 300, y - height, origin + 300, y, origin + 400, y);
        ctx.bezierCurveTo(origin + 500, y, origin + 500, y - height * 0.65, origin + 600, y - height * 0.65);
        ctx.bezierCurveTo(origin + 700, y - height * 0.65, origin + 700, y, origin + tileWidth, y);
        ctx.lineTo(origin + tileWidth, world.floorY);
        ctx.closePath();
        ctx.fill();
      });
    };
    hills(0.22, '#244764', 0.89, 0.2);
    hills(0.45, '#234e59', 0.98, 0.13);
    ctx.restore();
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
    // Normalized artwork stays crisp at every canvas size; physics keeps its circular hitbox.
    ctx.scale(r, r);
    ctx.lineWidth = 0.09;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    const outline = '#493326';
    const blue = color === COLORS.birdOther;
    const shade = blue ? '#6579cf' : '#e99a22';
    const light = blue ? '#dce5ff' : '#fff2a6';
    ctx.strokeStyle = outline;

    // Two swept tail feathers behind the body.
    ctx.fillStyle = shade;
    ctx.beginPath();
    ctx.moveTo(-0.68, -0.15);
    ctx.lineTo(-1.23, -0.43);
    ctx.quadraticCurveTo(-1.3, -0.05, -1.02, 0.12);
    ctx.lineTo(-1.25, 0.2);
    ctx.quadraticCurveTo(-1.08, 0.53, -0.65, 0.38);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    const body = ctx.createLinearGradient(-0.25, -0.9, 0.35, 0.95);
    body.addColorStop(0, light);
    body.addColorStop(0.38, color);
    body.addColorStop(1, shade);
    ctx.fillStyle = body;
    ctx.beginPath();
    ctx.ellipse(0, 0, 0.96, 0.92, -0.12, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // A cream breast and small crown feathers give the silhouette character.
    ctx.fillStyle = blue ? '#e8edff' : '#fff0bd';
    ctx.beginPath();
    ctx.ellipse(0.27, 0.4, 0.53, 0.39, -0.3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(-0.35, -0.78);
    ctx.quadraticCurveTo(-0.55, -1.15, -0.17, -0.99);
    ctx.quadraticCurveTo(-0.1, -1.23, 0.12, -0.87);
    ctx.fill();
    ctx.stroke();

    // A quick downstroke and eased recovery, timed to the simulation so pauses
    // freeze the pose and flaps between rendered frames are still visible.
    const restAngle = 0.2 + tilt * 0.3;
    const flapAge = bird.lastFlapStep >= 0 ? (world.step - bird.lastFlapStep) * world.dt : Infinity;
    const phase = Math.max(0, Math.min(1, flapAge / 0.16));
    const ease = (t) => (1 - Math.cos(Math.PI * t)) / 2;
    const wingAngle = phase < 0.35
      ? 1.1 - 1.9 * ease(phase / 0.35)
      : -0.8 + (restAngle + 0.8) * ease((phase - 0.35) / 0.65);
    ctx.save();
    ctx.translate(-0.39, 0.12);
    ctx.rotate(wingAngle);
    ctx.fillStyle = shade;
    ctx.beginPath();
    ctx.moveTo(0.33, -0.17);
    ctx.bezierCurveTo(-0.03, -0.48, -0.55, -0.36, -0.53, -0.04);
    ctx.bezierCurveTo(-0.46, 0.43, 0.11, 0.5, 0.33, -0.17);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = light;
    ctx.lineWidth = 0.065;
    ctx.beginPath();
    ctx.moveTo(-0.36, -0.06);
    ctx.quadraticCurveTo(-0.17, 0.14, 0.07, 0.02);
    ctx.stroke();
    ctx.restore();

    // Large forward-looking eye with a catchlight, readable at the default 24px size.
    ctx.fillStyle = '#fffdf4';
    ctx.beginPath();
    ctx.ellipse(0.42, -0.3, 0.35, 0.4, -0.1, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#252c40';
    ctx.beginPath();
    ctx.ellipse(0.54, -0.27, 0.145, 0.22, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(0.57, -0.36, 0.065, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = COLORS.beak;
    ctx.beginPath();
    ctx.moveTo(0.73, -0.02);
    ctx.quadraticCurveTo(1.02, -0.08, 1.31, 0.16);
    ctx.quadraticCurveTo(1.08, 0.48, 0.73, 0.32);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0.82, 0.17);
    ctx.lineTo(1.22, 0.17);
    ctx.stroke();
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
