"""실제 블랙박스 영상(regression/cases.json)으로 OCR 모델을 프레임 단위로 비교합니다.

python -X utf8 training/real_eval.py                         # 기존 v5, v6
python -X utf8 training/real_eval.py training/runs/X/plate_rec.onnx   # 새 모델 추가 비교

각 사례를 추적해 얻은 모든 프레임을 앱의 read_plate와 같은 방식(회전 보정, 테두리)으로 읽습니다.
정답의 ?는 채점하지 않습니다. 정답이 확인되지 않은 사례(confirmed=false)도 포함되므로 참고 지표입니다.
- 일치: 채점 가능한 글자가 전부 맞은 프레임 비율
- 글자: 길이가 맞은 판독에서 맞은 글자 비율
- 오답 글자: 형식(길이)은 맞았는데 틀린 글자 수. 가장 위험한 오류
"""
from pathlib import Path
import json, re, sys
import cv2 as cv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import local_ocr  # noqa: E402
from analysis_plate import track, straighten  # noqa: E402


def prepare(crop):
    a = cv.resize(crop, (320, 80), interpolation=cv.INTER_CUBIC)
    b = straighten(a)[10:64, 10:310]
    return cv.copyMakeBorder(b, 6, 6, 8, 8, cv.BORDER_CONSTANT, value=230)


def clean(text, scores=None, min_mean=.5, min_char=.55):
    """앱과 같은 기준: 평균 점수 0.5 미만은 판독 무효, 글자 점수 0.55 미만은 ?로 기권."""
    if scores is None:
        return re.sub(r'[\s.·\-]', '', text)
    if not scores or sum(scores) / len(scores) < min_mean:
        return ''
    return ''.join(c if s >= min_char else '?' for c, s in zip(text, scores) if not re.match(r'[\s.·\-]', c))


def compare(text, expected):
    """Return (all known chars right, right chars, wrong chars, scored chars). ? in text is an abstention."""
    scored = sum(c != '?' for c in expected)
    if len(text) != len(expected):
        return False, 0, 0, scored
    right = sum(t == e for t, e in zip(text, expected) if e != '?')
    wrong = sum(t != e and t != '?' for t, e in zip(text, expected) if e != '?')
    return right == scored, right, wrong, scored


def main(extra):
    models = ['v5', 'v6']
    for i, path in enumerate(extra):
        name = f'new{i + 1}' if len(extra) > 1 else 'new'
        local_ocr.MODELS[name] = str(Path(path).resolve())  # 절대 경로는 models 폴더 대신 사용
        models.append(name)
    source = ROOT / 'regression' / 'cases.json'
    if not source.exists():
        sys.exit('regression/cases.json이 없습니다. regression/cases.example.json을 참고해 만드세요.')
    cases = [c for c in json.loads(source.read_text(encoding='utf8'))['cases']
             if c.get('expected')]
    totals = {m: dict(frames=0, exact=0, right=0, wrong=0, scored=0) for m in models}
    print(f'{"사례":<5}{"정답":<11}' + ''.join(f'{m + " 일치":>11}' for m in models))
    for case in cases:
        rows = track(ROOT / case['video'], case['frame'], tuple(case['box']), case.get('radius', 30), lambda _: None)
        images = [prepare(crop) for *_, crop in rows]
        line = f"{case['name']:<5}{case['expected']:<11}"
        for m in models:
            t = totals[m]
            hits = 0
            for img in images:
                text, scores = local_ocr.read(img, m)
                ok, right, wrong, scored = compare(clean(text, scores if GATED else None), case['expected'])
                hits += ok
                t['right'] += right
                t['wrong'] += wrong
                t['scored'] += scored
            t['frames'] += len(images)
            t['exact'] += hits
            line += f'{hits:>6}/{len(images):<4}'
        print(line, flush=True)
    print('\n모델   프레임 일치   글자 정확   오답 글자')
    for m, t in totals.items():
        print(f"{m:<6}{t['exact'] / max(1, t['frames']):>10.1%}{t['right'] / max(1, t['scored']):>11.1%}{t['wrong']:>10}")


GATED = False

if __name__ == '__main__':
    args = sys.argv[1:]
    # --gated: 앱처럼 점수 낮은 판독/글자를 버린 뒤 채점 (앱에 넣었을 때의 위험에 더 가까움)
    GATED = '--gated' in args
    main([a for a in args if a != '--gated'])
