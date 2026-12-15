"""앱 아이콘 생성: assets/icon.png(256), assets/icon.ico(16~256).

python tools/make_icon.py
청록 바탕에 흰 번호판, 그 위를 비추는 돋보기. 앱 색(layout.TEAL)과 맞춘다.
"""
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / 'assets'
TEAL, DARK, MINT, INK = (0, 107, 97), (8, 38, 43), (69, 255, 189), (22, 41, 59)


def draw(size=1024):
    s = size / 256
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((8 * s, 8 * s, 248 * s, 248 * s), radius=52 * s, fill=TEAL)
    # 번호판
    d.rounded_rectangle((30 * s, 84 * s, 226 * s, 152 * s), radius=12 * s, fill='white', outline=INK, width=round(6 * s))
    for x in (52, 82, 136, 162, 188):  # 글자 대신 굵은 막대: 작은 크기에서도 번호판으로 읽히게
        d.rounded_rectangle((x * s, 100 * s, (x + 14) * s, 136 * s), radius=3 * s, fill=INK)
    d.ellipse((106 * s, 104 * s, 126 * s, 132 * s), outline=INK, width=round(6 * s))
    # 돋보기
    cx, cy, r = 168, 150, 46
    d.line(((cx + 30) * s, (cy + 30) * s, 226 * s, 226 * s), fill=DARK, width=round(22 * s))
    d.ellipse(((cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s), outline=DARK, width=round(16 * s))
    d.ellipse(((cx - r + 8) * s, (cy - r + 8) * s, (cx + r - 8) * s, (cy + r - 8) * s), outline=MINT, width=round(6 * s))
    return img


def main():
    OUT.mkdir(exist_ok=True)
    big = draw()
    big.resize((256, 256), Image.Resampling.LANCZOS).save(OUT / 'icon.png')
    big.resize((256, 256), Image.Resampling.LANCZOS).save(
        OUT / 'icon.ico', sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    print('saved', OUT / 'icon.png', OUT / 'icon.ico')


if __name__ == '__main__':
    main()
