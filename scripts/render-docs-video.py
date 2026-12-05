"""Render the captioned Nano AI Lab explainer (80 s, 1920 x 1080) from actual app captures.

Optional authoring tools: Python + Pillow, FFmpeg. No generated app imagery: every
screenshot and clip comes from docs/media. Animated numbers are the measured values
in docs/evidence/summary.json and docs/experiments.md (controlled/normal, test seeds
20,000-20,099, 200-pipe cap). Run from any directory: python3 scripts/render-docs-video.py

Every frame is drawn with Pillow and streamed to FFmpeg as raw RGB.
Also writes the poster, captions (WebVTT), social preview and gameplay GIF.
"""
from pathlib import Path
import os
import subprocess
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / 'docs/media'
W, H, FPS = 1920, 1080, 24
FADE = 0.4  # crossfade between scenes, seconds
BG = '#10151e'
PANEL = '#182230'
BORDER = '#3a4a5e'
TEXT = '#f3f5f2'
MUTED = '#b7c2ce'
YELLOW = '#ffcf46'
GREEN = '#92d6ad'
BLUE = '#6fa8ff'

_fonts = {}
def font(size, bold=False, mono=False):
    key = (size, bold, mono)
    if key in _fonts:
        return _fonts[key]
    if mono:
        override = os.environ.get('NANO_DOCS_FONT_MONO')
        paths = [override] if override else []
        paths += ['/System/Library/Fonts/Menlo.ttc', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf']
    else:
        override = os.environ.get('NANO_DOCS_FONT_BOLD' if bold else 'NANO_DOCS_FONT')
        paths = [override] if override else []
        paths += ['/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf',
                  '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for path in paths:
        if path and Path(path).exists():
            _fonts[key] = ImageFont.truetype(path, size)
            return _fonts[key]
    raise RuntimeError('Set NANO_DOCS_FONT, NANO_DOCS_FONT_BOLD and NANO_DOCS_FONT_MONO to TrueType font paths.')

def wrapped(draw, text, xy, width, size=29, color=TEXT, bold=False, leading=1.3, mono=False):
    """Draw word-wrapped text; returns the y below the last line."""
    face = font(size, bold, mono)
    x, y = xy
    for para in text.split('\n'):
        line = ''
        for word in para.split():
            trial = (line + ' ' + word).strip()
            if draw.textlength(trial, font=face) > width and line:
                draw.text((x, y), line, font=face, fill=color)
                y += size*leading
                line = word
            else:
                line = trial
        draw.text((x, y), line, font=face, fill=color)
        y += size*leading
    return y

def picture(im, name, box, crop=None):
    source = Image.open(MEDIA/name).convert('RGB')
    if crop: source = source.crop(crop)
    thumb = ImageOps.contain(source, (box[2]-box[0], box[3]-box[1]), Image.Resampling.LANCZOS)
    im.paste(thumb, (box[0]+(box[2]-box[0]-thumb.width)//2, box[1]+(box[3]-box[1]-thumb.height)//2))
    return thumb.size

def ease(x):
    x = max(0.0, min(1.0, x))
    return x*x*(3 - 2*x)

def ramp(t, start, length=0.6):
    return ease((t - start)/length)

def fade_in(im, a, draw_fn):
    """Draw a group with opacity a (0..1); returns the new frame."""
    if a <= 0:
        return im
    if a >= 1:
        draw_fn(ImageDraw.Draw(im))
        return im
    layer = im.copy()
    draw_fn(ImageDraw.Draw(layer))
    return Image.blend(im, layer, a)

def frame_box(d, box, color=BORDER, width=2, radius=14):
    d.rounded_rectangle((box[0]-width, box[1]-width, box[2]+width, box[3]+width), radius=radius, outline=color, width=width)

def fmt(n, decimals=0):
    return f'{n:,.{decimals}f}'

class Clip:
    """Sequential frame reader for a source clip, scaled by FFmpeg; holds the last frame at the end."""
    def __init__(self, name, size):
        self.name, self.size = name, size
        self.proc, self.index, self.frame = None, -1, None
    def _open(self):
        if self.proc: self.proc.kill()
        self.proc = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', str(MEDIA/self.name),
                                      '-vf', f'scale={self.size[0]}:{self.size[1]}:flags=lanczos', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.index, self.frame = -1, None
    def close(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc = None
    def at(self, t):
        target = int(t*FPS)
        if self.proc is None or target < self.index: self._open()
        n = self.size[0]*self.size[1]*3
        while self.index < target:
            data = self.proc.stdout.read(n)
            if len(data) < n: break  # end of clip: keep the last frame
            self.frame = Image.frombytes('RGB', self.size, data)
            self.index += 1
        return self.frame

class Scene:
    def __init__(self, duration, label, title, caption):
        self.duration, self.label, self.title, self.caption = duration, label, title, caption
    def base(self):
        im = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(im)
        d.ellipse((66, 44, 108, 86), fill=YELLOW)
        d.ellipse((88, 50, 99, 61), fill='white')
        d.text((126, 46), 'NANO AI LAB', font=font(33, True), fill=TEXT)
        d.text((W - 75, 54), self.label, font=font(22, True), fill=GREEN, anchor='ra')
        d.line((66, 120, W - 66, 120), fill='#34404e', width=2)
        d.line((66, 882, W - 66, 882), fill='#34404e', width=2)
        bottom = wrapped(d, self.caption, (75, 905), 1770, size=40, leading=1.22)
        if bottom > 1062: raise RuntimeError(f'Caption too long: {self.caption}')
        self.static(d, im)
        return im
    def static(self, d, im): pass
    def draw(self, im, t): return im

# 1. Hook: actual gameplay by the bundled two-parameter model.
class Hook(Scene):
    def __init__(self):
        super().__init__(7, 'TWO NUMBERS', 'This bird is flown by two numbers.',
                         'This bird is flown by two numbers. Every frame, they decide one thing: flap or glide.')
        self.clip = Clip('source/gameplay.mp4', (460, 690))
    def static(self, d, im):
        d.text((1290, 850), 'ACTUAL GAMEPLAY · 2-PARAMETER MODEL', font=font(20, True), fill=GREEN)
        frame_box(d, (1290, 145, 1750, 835))
    def draw(self, im, t):
        im.paste(self.clip.at(t), (1290, 145))
        for start, dy, fn in [
            (0.2, 0, lambda d, y: d.text((90, 250 + y), 'This bird is flown by', font=font(84, True), fill=TEXT)),
            (1.0, 0, lambda d, y: d.text((86, 360 + y), 'two numbers.', font=font(150, True), fill=YELLOW)),
            (2.4, 0, lambda d, y: wrapped(d, 'Every frame, they decide one thing:\nflap or glide.', (92, 590 + y), 1100, size=44, color=MUTED)),
        ]:
            a = ramp(t, start)
            im = fade_in(im, a, lambda d, fn=fn, a=a: fn(d, int((1 - a)*24)))
        return im

# 2. The result: three measured models, counting down.
MODELS = [  # name, parameters, compact binary bytes, controlled mean pipes (docs/evidence/summary.json)
    ('BASELINE', 2497, 10009, 189.55),
    ('MICRO', 57, 245, 198.39),
    ('TINY', 2, 21, 200.00),
]
class Result(Scene):
    def __init__(self):
        super().__init__(12, 'THE RESULT', 'Smaller. And in these tests, better.',
                         'Smaller, and in these controlled tests, better: average pipes passed in 100 games the models had never seen.')
    def static(self, d, im):
        d.text((90, 150), 'Smaller. And in these tests, better.', font=font(64, True), fill=TEXT)
        d.text((130, 836), 'Controlled tests · normal difficulty · 100 unseen games · 200-pipe cap',
               font=font(24), fill=MUTED)
    def draw(self, im, t):
        for i, (name, params, size, score) in enumerate(MODELS):
            start = 0.6 + 3.0*i
            a = ramp(t, start)
            if a <= 0: continue
            # Only the parameter count animates (down from the previous model's); file size and
            # score always show their measured values, so a paused frame never shows a made-up number.
            k = ease((t - start - 0.3)/1.6)
            prev = MODELS[i - 1][1] if i else params
            p = prev + (params - prev)*k
            b, s = size, score
            x, y = 130 + i*570, 290 + int((1 - a)*30)
            tiny = i == 2
            def card(d, x=x, y=y, p=p, b=b, s=s, name=name, tiny=tiny):
                d.rounded_rectangle((x, y, x + 520, y + 520), radius=18, fill=PANEL,
                                    outline=YELLOW if tiny else BORDER, width=4 if tiny else 2)
                d.text((x + 36, y + 32), name, font=font(30, True), fill=YELLOW if tiny else MUTED)
                d.text((x + 34, y + 78), fmt(round(p)), font=font(124, True), fill=TEXT)
                d.text((x + 38, y + 222), 'parameters', font=font(30), fill=MUTED)
                d.line((x + 36, y + 278, x + 484, y + 278), fill=BORDER, width=2)
                d.text((x + 38, y + 298), 'model file', font=font(28), fill=MUTED)
                d.text((x + 38, y + 334), f'{fmt(round(b))} bytes', font=font(44, True), fill=TEXT)
                d.text((x + 38, y + 402), 'average pipes (of 200)', font=font(28), fill=MUTED)
                d.text((x + 38, y + 438), fmt(s, 1), font=font(44, True), fill=GREEN)
                d.rounded_rectangle((x + 190, y + 458, x + 484, y + 474), radius=8, fill='#263345')
                d.rounded_rectangle((x + 190, y + 458, x + 190 + int(294*s/200), y + 474), radius=8, fill=GREEN)
            im = fade_in(im, a, card)
        return im

# 3. Learn: actual visual training footage, slowed to half speed.
class Learn(Scene):
    STEPS = ['Try', 'Keep the best', 'Change them slightly', 'Repeat']
    def __init__(self):
        super().__init__(12, 'LEARN', 'Many birds try.',
                         'Many birds try. The best become parents of the next generation. This search is called neuroevolution.')
        self.clip = Clip('source/training.mp4', (1100, 614))
    def static(self, d, im):
        d.text((90, 170), 'Many birds', font=font(84, True), fill=TEXT)
        d.text((90, 270), 'try.', font=font(84, True), fill=TEXT)
        frame_box(d, (740, 175, 1840, 789))
        d.text((740, 808), 'ACTUAL TRAINING FOOTAGE · HALF SPEED', font=font(20, True), fill=GREEN)
    def draw(self, im, t):
        im.paste(self.clip.at(t*0.5), (740, 175))
        for i, step in enumerate(self.STEPS):
            a = ramp(t, 1.2 + 1.3*i, 0.5)
            y = 440 + i*92
            def row(d, i=i, y=y, step=step):
                d.ellipse((92, y, 148, y + 56), fill=YELLOW)
                d.text((120, y + 28), str(i + 1), font=font(30, True), fill=BG, anchor='mm')
                d.text((172, y + 7), step, font=font(40, True), fill=TEXT)
            im = fade_in(im, a, row)
        return im

# 4. Understand: the actual inspector, zooming in on the two-weight graph.
class Understand(Scene):
    PANEL = (700, 150, 1830, 780)  # 1130 x 630
    FULL = (0, 0, 1600, 892)
    ZOOM = (600, 100, 1600, 657)
    def __init__(self):
        super().__init__(12, 'UNDERSTAND', 'Two clues. Two weights.',
                         'Two clues: how fast the bird is falling, and how far it is above the bottom of the gap. Two learned weights decide.')
        self.shot = Image.open(MEDIA/'inspector.png').convert('RGB')
    def static(self, d, im):
        d.text((90, 170), 'Two clues.', font=font(76, True), fill=TEXT)
        d.text((90, 262), 'Two weights.', font=font(76, True), fill=YELLOW)
        frame_box(d, self.PANEL)
        d.text((700, 800), 'ACTUAL NETWORK INSPECTOR · TINY MODEL', font=font(20, True), fill=GREEN)
    def draw(self, im, t):
        k = ease((t - 0.6)/3.0)
        box = tuple(f + (z - f)*k for f, z in zip(self.FULL, self.ZOOM))
        view = self.shot.resize((self.PANEL[2] - self.PANEL[0], self.PANEL[3] - self.PANEL[1]), Image.Resampling.LANCZOS, box=box)
        im.paste(view, self.PANEL[:2])
        def formula(d):
            d.rounded_rectangle((750, 470, 1780, 690), radius=16, fill='#0b1018', outline=YELLOW, width=3)
            d.text((790, 510), 'z = 0.098 × birdVy − 0.960 × gapBottomDy', font=font(38, mono=True), fill=TEXT)
            d.text((790, 590), 'flap if z > 0', font=font(46, True, mono=True), fill=YELLOW)
        im = fade_in(im, ramp(t, 4.0, 0.8), formula)
        for start, y, key, text in [(5.6, 440, 'birdVy', 'how fast it is falling'),
                                    (7.0, 590, 'gapBottomDy', 'how far it is above the lower edge of the gap')]:
            def clue(d, y=y, key=key, text=text):
                d.text((92, y), key, font=font(36, True, mono=True), fill=GREEN)
                wrapped(d, text, (92, y + 52), 560, size=34, color=MUTED, leading=1.25)
            im = fade_in(im, ramp(t, start), clue)
        return im

# 5. Shrink another way: INT8 quantization of the baseline.
class Shrink(Scene):
    MAXW = 640
    def __init__(self):
        super().__init__(10, 'SHRINK', 'Same network. Smaller numbers.',
                         'Or keep the network and store each number in fewer bytes. The file shrank almost four times; the controlled score held.')
    def static(self, d, im):
        d.text((90, 160), 'Same network.', font=font(70, True), fill=TEXT)
        d.text((90, 250), 'Smaller numbers.', font=font(70, True), fill=YELLOW)
        d.text((90, 400), 'Float32 · 4 bytes per number', font=font(30), fill=MUTED)
        d.rounded_rectangle((90, 448, 90 + self.MAXW, 492), radius=10, fill=BLUE)
        d.text((90 + self.MAXW + 20, 448), '10,009 bytes', font=font(36, True), fill=TEXT)
        d.text((90, 530), 'INT8 · about 1 byte per number', font=font(30), fill=MUTED)
        size = picture(im, 'compression.png', (1050, 190, 1830, 770), crop=(918, 112, 1575, 600))
        frame_box(d, (1050, 190, 1050 + size[0], 190 + size[1]))
        d.text((1050, 200 + size[1] + 14), 'ACTUAL COMPRESSION RESULT IN THE APP', font=font(20, True), fill=GREEN)
    def draw(self, im, t):
        k = ease((t - 1.0)/2.5)
        b = 10009 + (2544 - 10009)*k
        w = int(self.MAXW*b/10009)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((90, 578, 90 + w, 622), radius=10, fill=YELLOW)
        d.text((90 + w + 20, 578), f'{fmt(round(b))} bytes', font=font(36, True), fill=TEXT)
        im = fade_in(im, ramp(t, 3.8), lambda d: d.text((90, 680), '3.9× smaller', font=font(60, True), fill=YELLOW))
        im = fade_in(im, ramp(t, 5.0), lambda d: wrapped(
            d, 'Controlled score held at 200 of 200. In changing conditions it fell, from 77 to 56.', (92, 770), 900, size=30, color=MUTED, leading=1.25))
        return im

# 6. Honest limits.
class Limits(Scene):
    ITEMS = [('Model file only.', 'Not the game, browser, input preparation or runtime.'),
             ('One test setup.', 'Normal difficulty, 100 unseen games, 200-pipe cap.'),
             ('Not the best controller.', 'In changing conditions, a programmed rule averaged 195 pipes; the tiny model, 164.')]
    def __init__(self):
        super().__init__(10, 'HONEST LIMITS', 'What the 21 bytes means.',
                         '21 bytes is the model file only. In changing conditions, a simple programmed rule still beat every network.')
    def static(self, d, im):
        d.text((90, 160), 'What the 21 bytes means.', font=font(68, True), fill=TEXT)
        size = picture(im, 'benchmark.png', (1060, 330, 1840, 640), crop=(0, 0, 792, 303))
        frame_box(d, (1060, 330, 1060 + size[0], 330 + size[1]))
        d.text((1060, 340 + size[1] + 14), 'ACTUAL BENCHMARK · MODEL FILE SIZE, LOG SCALE', font=font(20, True), fill=GREEN)
    def draw(self, im, t):
        for i, (head, body) in enumerate(self.ITEMS):
            y = 310 + i*170
            def item(d, y=y, head=head, body=body):
                d.rounded_rectangle((92, y + 10, 104, y + 46), radius=4, fill=YELLOW)
                d.text((130, y), head, font=font(42, True), fill=TEXT)
                wrapped(d, body, (130, y + 58), 830, size=32, color=MUTED, leading=1.25)
            im = fade_in(im, ramp(t, 0.8 + 1.5*i), item)
        return im

# 7. What is next: a proposed robot study (conceptual diagram, not recorded work).
class Next(Scene):
    BOXES = [('SENSE', 'Line sensors', 'Where is the line?'),
             ('DECIDE', 'Tiny controller', 'A few learned numbers'),
             ('MOVE', 'Motor commands', 'Steer left or right')]
    XS = [120, 740, 1360]
    def __init__(self):
        super().__init__(10, 'WHAT IS NEXT?', 'Next: a tiny controller for a real robot.',
                         'Next: test a tiny controller on a line-following robot, and compare it with programmed control. Not yet measured.')
    def static(self, d, im):
        d.text((90, 160), 'Next: a tiny controller for a real robot.', font=font(66, True), fill=TEXT)
        d.text((120, 680), 'PROPOSED NEXT STUDY · HARDWARE RESULTS ARE NOT YET MEASURED', font=font(30, True), fill=YELLOW)
        d.text((120, 740), 'Compare with programmed control: track performance, memory, timing and power.', font=font(32), fill=MUTED)
    def draw(self, im, t):
        for i, (head, body, sub) in enumerate(self.BOXES):
            x = self.XS[i]
            def box(d, x=x, head=head, body=body, sub=sub):
                d.rounded_rectangle((x, 360, x + 440, 600), radius=18, fill=PANEL, outline=BORDER, width=2)
                d.text((x + 36, 392), head, font=font(26, True), fill=GREEN)
                d.text((x + 36, 450), body, font=font(46, True), fill=TEXT)
                d.text((x + 36, 528), sub, font=font(28), fill=MUTED)
            im = fade_in(im, ramp(t, 0.5 + 1.0*i, 0.5), box)
            if i < 2:
                k = ease((t - 1.0 - 1.0*i)/0.5)
                if k > 0:
                    d = ImageDraw.Draw(im)
                    x0, x1 = x + 455, self.XS[i + 1] - 15
                    xe = x0 + (x1 - x0)*k
                    d.line((x0, 480, xe, 480), fill=YELLOW, width=5)
                    if k >= 1: d.polygon([(x1, 480), (x1 - 18, 469), (x1 - 18, 491)], fill=YELLOW)
        if t > 3.5:  # a signal pulse travelling sense -> decide -> move
            u = ((t - 3.5)/2.0) % 1.0
            px = self.XS[0] + 220 + (self.XS[2] + 220 - self.XS[0] - 220)*u
            d = ImageDraw.Draw(im)
            if not any(x <= px <= x + 440 for x in self.XS):
                d.ellipse((px - 11, 469, px + 11, 491), fill=TEXT)
        return im

# 8. Your turn.
class End(Scene):
    def __init__(self):
        super().__init__(7, 'YOUR TURN', 'Play. Train. Shrink. Test.',
                         'Start with a bird, and see where your curiosity takes you.')
    def static(self, d, im):
        size = picture(im, 'game-crop.png', (1400, 160, 1830, 810))
        x0 = 1400 + (430 - size[0])//2
        frame_box(d, (x0, 160 + (650 - size[1])//2, x0 + size[0], 160 + (650 + size[1])//2))
    def draw(self, im, t):
        im = fade_in(im, ramp(t, 0.1), lambda d: (d.text((88, 160), 'Play. Train.', font=font(120, True), fill=YELLOW),
                                                d.text((88, 300), 'Shrink. Test.', font=font(120, True), fill=YELLOW)))
        im = fade_in(im, ramp(t, 1.0), lambda d: d.text((92, 500), 'github.com/rflora214/Nano-AI-Lab', font=font(48, True), fill=GREEN))
        im = fade_in(im, ramp(t, 2.0), lambda d: wrapped(
            d, '“As a developer and AI enthusiast, I love making something intelligent fit into a tiny file. That curiosity is why I built this lab.”',
            (92, 620), 1200, size=36, color=MUTED, leading=1.3))
        return im

SCENES = [Hook(), Result(), Learn(), Understand(), Shrink(), Limits(), Next(), End()]
TOTAL = sum(s.duration for s in SCENES)

def blank():
    """Header-only frame: scene changes dip through it so two scenes' text never overlap."""
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    d.ellipse((66, 44, 108, 86), fill=YELLOW)
    d.ellipse((88, 50, 99, 61), fill='white')
    d.text((126, 46), 'NANO AI LAB', font=font(33, True), fill=TEXT)
    d.line((66, 120, W - 66, 120), fill='#34404e', width=2)
    d.line((66, 882, W - 66, 882), fill='#34404e', width=2)
    return im
BLANK = blank()

def progress_bar(im, t):
    ImageDraw.Draw(im).rectangle((0, H - 10, int(W*t/TOTAL), H), fill=YELLOW)
    return im

out = MEDIA/'nano-ai-lab-explainer.mp4'
encoder = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                            '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
                            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
vtt = ['WEBVTT', '']
def timestamp(sec): return f'{sec//3600:02d}:{sec//60%60:02d}:{sec%60:02d}.000'
elapsed = 0
previous_last = None
poster = None
for n, scene in enumerate(SCENES):
    base = scene.base()
    frames = scene.duration*FPS
    for f in range(frames):
        t = f/FPS
        im = scene.draw(base.copy(), t)
        last = im
        if previous_last is not None and t < FADE:
            half = FADE/2
            im = Image.blend(previous_last, BLANK, ease(t/half)) if t < half else Image.blend(BLANK, im, ease((t - half)/half))
        if n == 0 and f == int(6.5*FPS):
            poster = im.copy()
        encoder.stdin.write(progress_bar(im, elapsed + t).tobytes())
    previous_last = last
    if hasattr(scene, 'clip'): scene.clip.close()
    cue = [scene.caption] if scene.caption.startswith(scene.title) else [scene.title, scene.caption]
    vtt += [f'{timestamp(elapsed)} --> {timestamp(elapsed + scene.duration)}', *cue, '']
    elapsed += scene.duration
    print(f'Rendered scene {n + 1}/{len(SCENES)}', flush=True)
encoder.stdin.close()
if encoder.wait(): raise RuntimeError('FFmpeg failed while encoding the explainer')
(MEDIA/'explainer.vtt').write_text('\n'.join(vtt), encoding='utf8')

# Poster: the opening scene with a watch badge, at 1280 x 720.
pd = ImageDraw.Draw(poster)
pd.rounded_rectangle((90, 730, 660, 820), radius=14, fill=YELLOW)
pd.polygon([(126, 752), (126, 798), (160, 775)], fill=BG)
pd.text((184, 754), f'WATCH · {TOTAL} SECONDS', font=font(34, True), fill=BG)
poster.resize((1280, 720), Image.Resampling.LANCZOS).save(MEDIA/'video-poster.png', optimize=True)

# Social preview and GIF (unchanged layout).
social = Image.new('RGB', (1280, 640), BG); sd = ImageDraw.Draw(social)
sd.ellipse((56, 45, 88, 77), fill=YELLOW); sd.ellipse((74, 50, 82, 58), fill='white')
sd.text((105, 48), 'NANO AI LAB', font=font(24, True), fill=TEXT)
wrapped(sd, 'Little bird.\nTiny brain.\nBig question.', (56, 135), 740, size=72, bold=True)
wrapped(sd, 'How small can an AI get\nand still play a game?', (60, 410), 740, size=30, color=GREEN)
wrapped(sd, '2 learned parameters · 21-byte model*', (60, 540), 780, size=24, bold=True, color=YELLOW)
sd.text((60, 585), '*Model file only. See the experiment and its limits.', font=font(15), fill=MUTED)
picture(social, 'game-crop.png', (875, 65, 1225, 590)); social.save(MEDIA/'social-preview.png', optimize=True)
subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(MEDIA/'source/gameplay.mp4'), '-t', '6', '-vf',
                'fps=8,scale=240:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer',
                '-loop', '0', str(MEDIA/'gameplay-preview.gif')], check=True)
print(f'Wrote {TOTAL}-second explainer ({W}x{H}), poster, social preview, GIF and captions.', flush=True)
