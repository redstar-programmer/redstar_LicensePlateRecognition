"""앱 아이콘 생성(뷰파인더 디자인): PC와 안드로이드 아이콘을 한 번에 만든다.

python tools/make_icon.py

어두운 남색 바탕, 민트색 인식 괄호 안의 번호판(예시 번호 12가 3456), 아래에서 올라오는 스캔 빛.
- assets/icon.png(256), assets/icon.ico(16~256): PC 앱
- android/app/src/main/res/mipmap-*/ic_launcher.png: 안드로이드 예전 방식 아이콘
- android/.../mipmap-*/ic_launcher_{background,foreground,monochrome}.png + mipmap-anydpi-v26/ic_launcher.xml:
  안드로이드 적응형 아이콘(런처가 모양을 씌운다, 테마 아이콘은 단색 레이어 사용)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
RES = ROOT / 'android' / 'app' / 'src' / 'main' / 'res'
FONT = 'C:/Windows/Fonts/malgunbd.ttf'
S = 1024                      # 아이콘 한 변(그리는 크기)
NAVY1, NAVY2 = (21, 34, 56), (8, 13, 24)
MINT = (45, 212, 191)
INK = (15, 23, 42)
BAND = (30, 64, 175)
LABEL = '12가 3456'           # 실제 번호가 아닌 예시
DENSITIES = {'mdpi': 1, 'hdpi': 1.5, 'xhdpi': 2, 'xxhdpi': 3, 'xxxhdpi': 4}


def layer(size=S):
    return Image.new('RGBA', (size, size), (0, 0, 0, 0))


def gradient(size=S):
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    t = ((x + y) / 2)[..., None]
    a = np.array(NAVY1)[None, None, :] * (1 - t) + np.array(NAVY2)[None, None, :] * t
    return Image.fromarray(a.astype(np.uint8), 'RGB').convert('RGBA')


def glow(base, draw_fn, blur, strength=1.0):
    g = layer(base.width)
    draw_fn(ImageDraw.Draw(g))
    halo = np.array(g.filter(ImageFilter.GaussianBlur(blur)))
    halo[..., 3] = np.clip(halo[..., 3] * strength, 0, 255).astype(np.uint8)
    base.alpha_composite(Image.fromarray(halo))
    base.alpha_composite(g)


def font_fit(d, text, size, width):
    f = ImageFont.truetype(FONT, size)
    while size > 10 and d.textlength(text, font=f) > width:
        size -= 4
        f = ImageFont.truetype(FONT, size)
    return f


def text_center(d, box, text, size, fill, width):
    f = font_fit(d, text, size, width)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    x0, y0, x1, y1 = box
    d.text(((x0 + x1 - (r - l)) / 2 - l, (y0 + y1 - (b - t)) / 2 - t), text, font=f, fill=fill)


def brackets(d, box, length, width, fill):
    x0, y0, x1, y1 = box
    r = width / 2
    for x, y, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line((x, y, x + sx * length, y), fill=fill, width=width)
        d.line((x, y, x, y + sy * length), fill=fill, width=width)
        for px, py in ((x, y), (x + sx * length, y), (x, y + sy * length)):
            d.ellipse((px - r, py - r, px + r, py + r), fill=fill)


PLATE = (230, 404, 794, 620)
BRACKETS = (170, 250, 854, 774)


def plate(base):
    x0, y0, x1, y1 = PLATE
    h = y1 - y0
    r = int(h * 0.16)
    sh = layer()
    ImageDraw.Draw(sh).rounded_rectangle((x0, y0 + 18, x1, y1 + 18), radius=r, fill=(0, 0, 0, 110))
    base.alpha_composite(sh.filter(ImageFilter.GaussianBlur(30)))
    body = layer()
    bd = ImageDraw.Draw(body)
    bd.rounded_rectangle(PLATE, radius=r, fill=(255, 255, 255, 255))
    bw = int(h * 0.36)
    band = layer()
    ImageDraw.Draw(band).rectangle((x0, y0, x0 + bw, y1), fill=BAND + (255,))
    body.alpha_composite(Image.composite(band, layer(), body.split()[3]))
    bd = ImageDraw.Draw(body)
    c, rr = (x0 + bw / 2, y0 + h / 2), h * 0.09
    bd.ellipse((c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr), fill=(255, 255, 255, 255))
    text_center(bd, (x0 + bw, y0, x1, y1), LABEL, int(h * 0.6), INK + (255,), (x1 - x0 - bw) * 0.84)
    base.alpha_composite(body)


def beam(base):
    """번호판 아래에서 위로 옅어지는 스캔 빛과 밝은 선"""
    x0, x1, y, height = 214, 810, 668, 230
    band = np.zeros((S, S, 4), np.uint8)
    band[y - height:y, x0:x1, :3] = MINT
    band[y - height:y, x0:x1, 3] = (np.linspace(0, 1, height)[:, None] * 95).astype(np.uint8)
    base.alpha_composite(Image.fromarray(band, 'RGBA'))
    glow(base, lambda g: g.rounded_rectangle((x0, y - 6, x1, y + 6), radius=6, fill=(190, 255, 240, 255)), blur=16)


def foreground():
    """바탕을 뺀 그림(투명 배경)"""
    img = layer()
    glow(img, lambda g: brackets(g, BRACKETS, 150, 46, MINT + (255,)), blur=22, strength=.7)
    plate(img)
    beam(img)
    return img


def monochrome():
    """테마 아이콘용 단색 실루엣: 괄호, 번호판(글자는 뚫음)"""
    img = layer()
    d = ImageDraw.Draw(img)
    brackets(d, BRACKETS, 150, 46, (255, 255, 255, 255))
    x0, y0, x1, y1 = PLATE
    d.rounded_rectangle(PLATE, radius=int((y1 - y0) * 0.16), fill=(255, 255, 255, 255))
    cut = layer()
    text_center(ImageDraw.Draw(cut), (x0, y0, x1, y1), LABEL, int((y1 - y0) * 0.6), (0, 0, 0, 255), (x1 - x0) * 0.84)
    a = np.array(img)
    a[..., 3] = np.where(np.array(cut)[..., 3] > 0, 255 - np.array(cut)[..., 3], a[..., 3])
    return Image.fromarray(a)


def rounded(img):
    m = Image.new('L', (S, S), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, S - 1, S - 1), radius=232, fill=255)
    out = layer()
    out.paste(img, (0, 0), m)
    return out


def adaptive(img):
    """적응형 아이콘 레이어: 108dp 캔버스 중 보이는 72dp에 기존 아이콘 한 장이 맞도록 가운데 둔다"""
    big = int(S * 108 / 72)
    canvas = layer(big)
    off = (big - S) // 2
    canvas.alpha_composite(img, (off, off))
    return canvas


def save(img, path, px):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.resize((px, px), Image.Resampling.LANCZOS).save(path)


def main():
    fg = foreground()
    icon = gradient()
    icon.alpha_composite(fg)
    icon = rounded(icon)

    ASSETS.mkdir(exist_ok=True)
    small = icon.resize((256, 256), Image.Resampling.LANCZOS)
    small.save(ASSETS / 'icon.png')
    small.save(ASSETS / 'icon.ico', sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])

    bg_big = gradient(int(S * 108 / 72))
    fg_big, mono_big = adaptive(fg), adaptive(monochrome())
    for name, k in DENSITIES.items():
        d = RES / f'mipmap-{name}'
        save(icon, d / 'ic_launcher.png', round(48 * k))
        save(bg_big, d / 'ic_launcher_background.png', round(108 * k))
        save(fg_big, d / 'ic_launcher_foreground.png', round(108 * k))
        save(mono_big, d / 'ic_launcher_monochrome.png', round(108 * k))
    xml = RES / 'mipmap-anydpi-v26' / 'ic_launcher.xml'
    xml.parent.mkdir(parents=True, exist_ok=True)
    xml.write_text('''<?xml version="1.0" encoding="utf-8"?>
<!-- tools/make_icon.py가 만든다 -->
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@mipmap/ic_launcher_background" />
    <foreground android:drawable="@mipmap/ic_launcher_foreground" />
    <monochrome android:drawable="@mipmap/ic_launcher_monochrome" />
</adaptive-icon>
''', encoding='utf-8')
    print('saved', ASSETS / 'icon.png', ASSETS / 'icon.ico', RES)


if __name__ == '__main__':
    main()
