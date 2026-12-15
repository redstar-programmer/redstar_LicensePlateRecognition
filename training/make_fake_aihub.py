"""파이프라인 점검 전용: AI Hub와 같은 구조(번호판 JPG + value JSON)의 가짜 데이터를 만듭니다.
실제 학습에는 쓰지 마세요. 글꼴이 실제 번호판 글꼴과 다릅니다.

python training/make_fake_aihub.py 출력폴더 [개수]
"""
from pathlib import Path
import json, random, sys
import numpy as np
import cv2 as cv
from PIL import Image, ImageDraw, ImageFont

HANGUL = '가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주아바사자배허하호'
FONT = 'C:/Windows/Fonts/malgunbd.ttf'


def plate(text, rng):
    img = Image.new('L', (520, 110), rng.randint(190, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, 515, 105), outline=20, width=4)
    for x, c in zip(np.linspace(52, 468, len(text)), text):
        font = ImageFont.truetype(FONT, 80 if c.isdigit() else 56)
        draw.text((round(x), 54), c, anchor='mm', font=font, fill=rng.randint(5, 40))
    a = np.asarray(img)
    w = rng.randint(90, 260)
    return cv.resize(a, (w, round(w * 110 / 520)), interpolation=cv.INTER_AREA)


def main(out, count):
    rng = random.Random(1)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        text = (str(rng.randint(10, 999)) + rng.choice(HANGUL) + f'{rng.randint(0, 9999):04d}')
        name = f'{text}_{i}'
        cv.imencode('.jpg', plate(text, rng))[1].tofile(str(out / f'{name}.jpg'))
        (out / f'{name}.json').write_text(json.dumps({'imagePath': f'{name}.jpg', 'value': [text]},
                                                     ensure_ascii=False), encoding='utf8')


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
