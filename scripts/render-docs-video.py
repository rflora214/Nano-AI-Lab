"""Assemble the captioned explainer from actual app captures.

Optional authoring tools: Python + Pillow, FFmpeg. No generated app imagery.
Run from any directory: python3 scripts/render-docs-video.py
Source clips are recorded UI captures; see docs/publishing.md.
"""
from pathlib import Path
import os
import subprocess
import tempfile
import textwrap
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / 'docs/media'
TMP = Path(tempfile.mkdtemp(prefix='nano-video-'))
BG = '#10151e'
TEXT = '#f3f5f2'
MUTED = '#b7c2ce'
YELLOW = '#ffcf46'
GREEN = '#92d6ad'

def font(size, bold=False):
    override = os.environ.get('NANO_DOCS_FONT_BOLD' if bold else 'NANO_DOCS_FONT')
    paths = [override] if override else []
    paths += ['/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for path in paths:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    raise RuntimeError('Set NANO_DOCS_FONT and NANO_DOCS_FONT_BOLD to TrueType font paths.')

def wrapped(draw, text, xy, width, size=29, color=TEXT, bold=False, leading=1.3):
    face = font(size, bold)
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

def canvas(label, progress):
    im = Image.new('RGB', (1280,720), BG)
    d = ImageDraw.Draw(im)
    d.ellipse((44,29,72,57),fill=YELLOW)
    d.ellipse((59,33,66,40),fill='white')
    d.text((84,29),'NANO AI LAB',font=font(22,True),fill=TEXT)
    d.text((1040,34),label,font=font(14),fill=GREEN)
    d.line((44,80,1236,80),fill='#34404e',width=1)
    d.rectangle((0,712,int(1280*progress),720),fill=YELLOW)
    return im,d

def picture(im, name, box, crop=None):
    source=Image.open(MEDIA/name).convert('RGB')
    if crop: source=source.crop(crop)
    thumb=ImageOps.contain(source,(box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS)
    im.paste(thumb,(box[0]+(box[2]-box[0]-thumb.width)//2,box[1]+(box[3]-box[1]-thumb.height)//2))

SCENES = [
    (8, 'THE QUESTION', 'Little bird.\nTiny brain.\nBig question.', 'How small can an AI brain get and still play a game? This bird has one decision: flap or glide.'),
    (10, 'LEARN', 'Let the\nbirds try.', 'Better performers help create the next generation. This search is called neuroevolution.'),
    (10, 'UNDERSTAND', 'Clues become\na decision.', 'How fast is the bird falling? Where is the gap? Learned numbers turn those clues into flap or glide.'),
    (10, 'SHRINK', 'Can it work\nwith less?', 'Use fewer connections, or store numbers with less precision. Always test whether it still plays well.'),
    (11, 'MEASURE', 'Two numbers.\n21 bytes.', 'The tiny model passed 200 pipes in all 100 controlled test games. The 21-byte file excludes the game and runtime.'),
    (10, 'WHY I BUILT IT', 'The pleasure\nof making\nsomething tiny.', 'As a developer and AI enthusiast, I love making something intelligent fit into a tiny file. That curiosity is why I built this lab.'),
    (15, 'WHAT IS NEXT?', 'A tiny controller for a real robot.', "A small robot that follows a line. Test a tiny controller on a microcontroller, then compare performance, memory, timing and power with programmed control."),
    (6, 'YOUR TURN', 'Play. Train.\nShrink. Test.', 'Start with a bird, and see where your curiosity takes you.'),
]

segments=[]
vtt=['WEBVTT','']
elapsed=0
def timestamp(sec): return f'{sec//3600:02d}:{sec//60%60:02d}:{sec%60:02d}.000'
for i,(duration,label,title,caption) in enumerate(SCENES):
    im,d=canvas(label,(elapsed+duration)/80)
    motion=None
    if i in (0,5):
        wrapped(d,title,(50,127),490,size=55,bold=True,color=YELLOW if i==0 else TEXT)
        if i==0:
            wrapped(d,'One decision.\nFlap or glide.',(52,390),420,size=28,color=MUTED)
            d.text((820,565),'ACTUAL GAMEPLAY',font=font(13),fill=GREEN)
            motion=('source/gameplay.mp4',850,110,280,420)
        else:
            picture(im,'game-crop.png',(850,110,1130,530))
            d.text((52,410),'A DEVELOPER’S CURIOSITY',font=font(15),fill=GREEN)
    elif i in (1,2,3):
        wrapped(d,title,(50,145),440,size=52,bold=True)
        if i==1:
            wrapped(d,'Try. Select.\nChange. Repeat.',(52,335),400,size=28,color=GREEN)
            motion=('source/training.mp4',510,150,720,402)
        elif i==2:
            wrapped(d,'2 weights\n0 hidden layers\n1 flap decision',(52,340),400,size=27,color=GREEN)
            picture(im,'inspector.png',(510,125,1230,540))
        else:
            wrapped(d,'Fewer parameters\nor fewer bytes.\nMeasure both.',(52,340),400,size=27,color=GREEN)
            picture(im,'compression.png',(525,115,1225,550),crop=(880,90,1595,800))
    elif i==4:
        wrapped(d,title,(50,130),470,size=58,bold=True,color=YELLOW)
        wrapped(d,'Normal difficulty\n100 unfamiliar games\n200-pipe cap',(52,340),440,size=26,color=MUTED)
        picture(im,'benchmark.png',(520,165,1230,380))
        wrapped(d,'The compact MODEL file.\nNot the whole application.',(560,415),650,size=27,color=GREEN)
    elif i==6:
        wrapped(d,title,(50,115),1150,size=46,bold=True)
        for x,heading,body in [(70,'SENSE','Line sensors'),(480,'DECIDE','Tiny controller'),(890,'MOVE','Motor commands')]:
            d.rounded_rectangle((x,245,x+310,405),radius=14,fill='#1b2735',outline='#4a5b70',width=2)
            d.text((x+25,270),heading,font=font(16,True),fill=GREEN)
            d.text((x+25,321),body,font=font(28,True),fill=TEXT)
        for x in [395,805]:
            d.line((x,325,x+65,325),fill=YELLOW,width=3)
            d.polygon([(x+65,325),(x+55,319),(x+55,331)],fill=YELLOW)
        wrapped(d,'PROPOSED NEXT STUDY · Hardware results are not yet measured.',(70,455),1120,size=23,color=YELLOW)
    else:
        wrapped(d,title,(50,125),1100,size=79,bold=True,color=YELLOW)
        wrapped(d,'github.com/rflora214/Nano-AI-Lab',(54,415),1120,size=31,color=GREEN)
    d.line((44,584,1236,584),fill='#34404e',width=1)
    bottom=wrapped(d,caption,(50,603),1170,size=27,leading=1.2)
    if bottom>704: raise RuntimeError(f'Caption too long in scene {i+1}')
    frame=TMP/f'scene-{i:02d}.png';im.save(frame)
    if i==0:
        poster=im.copy();picture(poster,'game-crop.png',(850,110,1130,530))
        pd=ImageDraw.Draw(poster);pd.rounded_rectangle((54,478,440,545),radius=10,fill=YELLOW)
        pd.polygon([(80,494),(80,528),(104,511)],fill=BG)
        pd.text((120,495),'WATCH · 80 SECONDS',font=font(22,True),fill=BG)
        poster.save(MEDIA/'video-poster.png',optimize=True)
    segment=TMP/f'scene-{i:02d}.mp4';segments.append(segment)
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-loop','1','-framerate','24','-i',str(frame)]
    if motion:
        path,x,y,w,h=motion;cmd+=['-i',str(MEDIA/path),'-filter_complex',f'[1:v]scale={w}:{h},tpad=stop_mode=clone:stop_duration=12[v];[0:v][v]overlay={x}:{y}:shortest=1[out]','-map','[out]']
    cmd+=['-t',str(duration),'-r','24','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p',str(segment)]
    subprocess.run(cmd,check=True)
    vtt += [f'{timestamp(elapsed)} --> {timestamp(elapsed+duration)}',title.replace('\n',' '),caption,'']
    elapsed+=duration
    print(f'Rendered scene {i+1}/{len(SCENES)}',flush=True)

manifest=TMP/'segments.txt';manifest.write_text('\n'.join("file '"+str(p)+"'" for p in segments)+'\n')
subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(manifest),'-c','copy','-movflags','+faststart',str(MEDIA/'nano-ai-lab-explainer.mp4')],check=True)
(MEDIA/'explainer.vtt').write_text('\n'.join(vtt),encoding='utf8')

social=Image.new('RGB',(1280,640),BG);sd=ImageDraw.Draw(social)
sd.ellipse((56,45,88,77),fill=YELLOW);sd.ellipse((74,50,82,58),fill='white')
sd.text((105,48),'NANO AI LAB',font=font(24,True),fill=TEXT)
wrapped(sd,'Little bird.\nTiny brain.\nBig question.',(56,135),740,size=72,bold=True)
wrapped(sd,'How small can an AI get\nand still play a game?',(60,410),740,size=30,color=GREEN)
wrapped(sd,'2 learned parameters · 21-byte model*',(60,540),780,size=24,bold=True,color=YELLOW)
sd.text((60,585),'*Model file only. See the experiment and its limits.',font=font(15),fill=MUTED)
picture(social,'game-crop.png',(875,65,1225,590));social.save(MEDIA/'social-preview.png',optimize=True)
subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(MEDIA/'source/gameplay.mp4'),'-t','6','-vf','fps=8,scale=240:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer','-loop','0',str(MEDIA/'gameplay-preview.gif')],check=True)
print(f'Wrote {elapsed}-second explainer, poster, social preview, GIF and captions. Intermediate scenes: {TMP}',flush=True)
