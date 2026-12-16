"""Offline greedy CTC recognition on single-line Korean plates and number groups."""
from functools import cache
from pathlib import Path
import unicodedata
import cv2 as cv
import numpy as np
import onnxruntime as ort
ort.disable_telemetry_events()  # 오프라인 전용: ONNX Runtime 텔레메트리(Windows ETW 이벤트)를 끈다. 세션 생성 전에 호출

MODELS = {'v5': 'korean_PP-OCRv5_rec_mobile.onnx', 'v6': 'PP-OCRv6_rec_small.onnx'}
# 보조 모델: 주 판독 투표에는 쓰지 않고, 확정되지 않은 ? 자리만 엄격한 조건으로 채운다.
ASSIST = {'plate': 'plate_rec.onnx'}


def available(version):
    return (Path(__file__).parent / 'models' / ASSIST.get(version, MODELS.get(version, ''))).is_file()


@cache
def load(version):
    path = Path(__file__).parent / 'models' / (MODELS[version] if version in MODELS else ASSIST[version])
    if not path.is_file():
        raise FileNotFoundError(f'로컬 OCR 모델이 없습니다. models 폴더에 {path.name} 파일을 복원하세요.')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    net = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    alphabet = [''] + net.get_modelmeta().custom_metadata_map['character'].splitlines() + [' ']
    if len(alphabet) != net.get_outputs()[0].shape[-1]:
        raise ValueError('OCR 모델과 문자 목록 크기가 일치하지 않습니다.')
    return net, alphabet


def read(gray, version):
    net, alphabet = load(version)
    h, w = gray.shape
    width = max(1, round(48 * w / h))
    blob = np.zeros((1, 3, 48, max(320, width)), np.float32)
    resized = cv.resize(gray, (width, 48)).astype(np.float32)
    blob[0, :, :, :width] = resized / 127.5 - 1
    probs = net.run(None, {net.get_inputs()[0].name: blob})[0][0]
    ids = probs.argmax(1)
    steps = np.flatnonzero((ids != 0) & (ids != np.r_[-1, ids[:-1]]))
    text = ''.join(alphabet[ids[t]] for t in steps)
    scores = [round(float(probs[t, ids[t]]), 4) for t in steps]
    return unicodedata.normalize('NFC', text), scores
