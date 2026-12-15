"""Repeatable offline regression check on synthetic Korean plates with known text.

python -X utf8 benchmark_local.py              # 일반 합성 번호판
python -X utf8 benchmark_local.py --hide-hangul  # 한글을 얼룩으로 가린 번호판
"""
from pathlib import Path
import sys
from PIL import Image,ImageFont,ImageDraw
import numpy as np
import cv2 as cv

def samples(text,hide=False):
    img=Image.new('L',(520,110),225)
    draw=ImageDraw.Draw(img)
    for x,c in zip(np.linspace(49,474,len(text)),text):
        if hide and not c.isdigit():
            # A smudge where the Hangul would be: no readable strokes remain.
            draw.ellipse((round(x)-24,22,round(x)+24,82),fill=150)
            continue
        size=78 if c.isdigit() else 53
        font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',size)
        draw.text((round(x),51),c,anchor='mm',font=font,fill=12)
    rng=np.random.default_rng(508)
    for i in range(5):
        M=cv.getRotationMatrix2D((260,55),-3+i*.7,1)
        z=cv.warpAffine(np.asarray(img),M,(520,110),borderValue=210)
        z=cv.GaussianBlur(z,(0,0),2+i*.75)
        z=cv.resize(z,(128,30),interpolation=cv.INTER_AREA)
        z=z.astype(float)*np.linspace(.52,1.06,128)+rng.normal(0,4,z.shape)
        yield np.uint8(z.clip(0,255))

def digits_match(got,text):
    """Digits must all be right; the hidden Hangul may only be ? (never a guess)."""
    return len(got)==len(text) and all(g==t if t.isdigit() else g=='?' for g,t in zip(got,text))

if __name__=='__main__':
    import tempfile
    from analysis_plate import composite_study,save
    hide='--hide-hangul' in sys.argv
    plates=('123가4567','87누2025','245허3981','91버8832','302구1078','16하6259',
            '73머6901','139도0482','52소7656','491고5063','41자2312','825어3045')
    check=digits_match if hide else (lambda got,text:got==text)
    before=after=0
    for text in plates:
        with tempfile.TemporaryDirectory() as tmp:
            for i,a in enumerate(samples(text,hide)):
                save(Path(tmp)/f'{i}.png',a)
            d=composite_study(sorted(Path(tmp).glob('*.png')),Path(tmp),lambda _:None)
            previous=d.get('before_strips',d['candidate'])
            before+=check(previous,text)
            after+=check(d['candidate'],text)
            print(text,d['used'],previous,d['candidate'],'split' if 'geometry' in d else '-',flush=True)
    label='Digits right, Hangul abstained' if hide else 'Exact matches'
    print(f'{label} out of {len(plates)}: {before} -> {after}')
