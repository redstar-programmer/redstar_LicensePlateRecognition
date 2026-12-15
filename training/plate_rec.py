"""번호판 글자 인식 모델(CRNN + CTC), 전처리, 블랙박스 야간 손상 증강.

입출력은 local_ocr.read()와 같은 규약을 따릅니다.
- 입력: (N, 3, 48, W) float32, 회색조를 3채널로 복제, 화소/127.5 - 1, 오른쪽은 0으로 채움
- 출력: (N, W/4, C) softmax 확률. 0번은 CTC blank, 마지막은 공백
- ONNX 메타데이터 'character'에 문자 목록(줄바꿈 구분)을 저장
"""
import math, random
import cv2 as cv
import numpy as np
import torch
from torch import nn

HEIGHT = 48
WIDTH = 320


# ---------------------------------------------------------------- 전처리
def to_tensor(gray, width=WIDTH):
    """Same normalization and right padding as local_ocr.read()."""
    h, w = gray.shape
    target = max(1, min(width, round(HEIGHT * w / h)))
    resized = cv.resize(gray, (target, HEIGHT)).astype(np.float32)
    out = np.zeros((3, HEIGHT, width), np.float32)
    out[:, :, :target] = resized / 127.5 - 1
    return out


# ---------------------------------------------------------------- 증강
def motion_blur(a, length, angle):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    k = cv.warpAffine(k, cv.getRotationMatrix2D((length / 2 - .5, length / 2 - .5), angle, 1), (length, length))
    return cv.filter2D(a, -1, k / max(k.sum(), 1e-6))


def degrade(a, rng=random):
    """CCTV 번호판 → 블랙박스 야간 영상처럼 손상. 입력/출력은 uint8 회색조."""
    a = a.astype(np.float32)
    h, w = a.shape

    # 사용자가 잡는 영역의 여백과 기울기
    pad_x, pad_y = int(w * rng.uniform(0, .12)), int(h * rng.uniform(0, .25))
    border = rng.choice([cv.BORDER_REPLICATE, cv.BORDER_CONSTANT])
    a = cv.copyMakeBorder(a, pad_y, pad_y, pad_x, pad_x, border, value=rng.uniform(20, 230))
    h, w = a.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = np.float32([[rng.uniform(-.06, .06) * w, rng.uniform(-.12, .12) * h] for _ in range(4)])
    M = cv.getPerspectiveTransform(src, src + jitter)
    a = cv.warpPerspective(a, M, (w, h), borderMode=cv.BORDER_REPLICATE)
    angle = rng.uniform(-6, 6)
    a = cv.warpAffine(a, cv.getRotationMatrix2D((w / 2, h / 2), angle, 1), (w, h), borderMode=cv.BORDER_REPLICATE)
    # 영역을 빡빡하게 잡은 경우
    if rng.random() < .3:
        cut = int(w * rng.uniform(0, .04))
        a = a[:, cut:w - cut] if cut else a

    # 조명: 어두운 밤, 헤드라이트 반사(과노출), 불균일 조명
    a = (a / 255) ** rng.uniform(.5, 2.6) * 255
    a = a * rng.uniform(.35, 1.2) + rng.uniform(-25, 40)
    if rng.random() < .35:
        h, w = a.shape
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        yy, xx = np.mgrid[0:h, 0:w]
        glow = np.exp(-(((xx - cx) / (w * rng.uniform(.15, .6))) ** 2 + ((yy - cy) / (h * rng.uniform(.4, 1.2))) ** 2))
        a = a + glow * rng.uniform(60, 220)
    if rng.random() < .3:
        a = a * np.linspace(rng.uniform(.4, 1), rng.uniform(.4, 1), a.shape[1])[None]
    a = np.clip(a, 0, 255)

    # 저해상도: 원거리 번호판은 가로 30~160 화소
    h, w = a.shape
    small_w = int(rng.uniform(30, 160)) if rng.random() < .85 else w
    if small_w < w:
        small_h = max(7, round(h * small_w / w))
        a = cv.resize(a, (small_w, small_h), interpolation=cv.INTER_AREA)

    # 흐림: 차량 이동, 초점
    if rng.random() < .55:
        length = rng.randint(2, 6)
        a = motion_blur(a, length, rng.uniform(-25, 25))
    if rng.random() < .5:
        a = cv.GaussianBlur(a, (0, 0), rng.uniform(.3, 1.3))

    # 센서 잡음과 영상 압축
    a = a + np.random.normal(0, rng.uniform(0, 12), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    if rng.random() < .8:
        ok, buf = cv.imencode('.jpg', a, [cv.IMWRITE_JPEG_QUALITY, rng.randint(15, 85)])
        a = cv.imdecode(buf, cv.IMREAD_GRAYSCALE)
    # 앱처럼 확대해서 OCR에 넣는 경우
    if rng.random() < .5:
        a = cv.resize(a, (a.shape[1] * 3, a.shape[0] * 3), interpolation=cv.INTER_CUBIC)
    return a


# ---------------------------------------------------------------- 모델
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.cnn = nn.Sequential(
            block(3, 32), nn.MaxPool2d(2, 2),                       # 24 x W/2
            block(32, 64), nn.MaxPool2d(2, 2),                      # 12 x W/4
            block(64, 128), block(128, 128), nn.MaxPool2d((2, 1)),  # 6 x W/4
            block(128, 256), block(256, 256), nn.MaxPool2d((2, 1)), # 3 x W/4
            nn.Conv2d(256, 256, (3, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),  # 1 x W/4
            nn.Dropout2d(.1))
        self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=.1)
        self.head = nn.Linear(256, classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2).transpose(1, 2)  # N, T, 256
        if f.is_cuda:
            # cuDNN LSTM은 Windows + RTX 50 + CUDA 13에서 프로세스 종료 시 0xC0000409로 충돌함.
            # 학습은 이미지 증강(CPU)이 병목이라 cuDNN을 꺼도 전체 시간은 거의 같음.
            with torch.backends.cudnn.flags(enabled=False):
                return self.head(self.rnn(f)[0])
        return self.head(self.rnn(f)[0])            # N, T, C (logits)


class Exported(nn.Module):
    """Softmax output for ONNX, as local_ocr.read() expects probabilities."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).softmax(-1)


# ---------------------------------------------------------------- 문자 목록과 디코딩
class Alphabet:
    def __init__(self, chars):
        self.chars = list(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}  # 0 = blank

    @property
    def classes(self):
        return len(self.chars) + 2  # blank + chars + space

    def encode(self, text):
        return [self.index[c] for c in text if c in self.index]

    def decode(self, ids):
        out, prev = [], 0
        for i in ids:
            if i != prev and 0 < i <= len(self.chars):
                out.append(self.chars[i - 1])
            prev = i
        return ''.join(out)


def cosine(step, total, warmup):
    if step < warmup:
        return step / max(1, warmup)
    return .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
