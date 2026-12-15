"""AI Hub 「자동차 차종/연식/번호판 인식용 영상」(dataSetSn=172)의 번호판 이미지를 학습 목록으로 정리합니다.

python training/prepare_aihub.py 압축을_푼_폴더 [--out training/data]

- 번호판 JPG와 같은 이름의 JSON을 찾아 번호 문자열(value)을 읽습니다.
  JSON이 없거나 value가 없으면 파일 이름(예: 12가3456.jpg)을 정답으로 사용합니다.
- 한 줄 번호판 형식만 남기고, 두 줄 번호판(가로세로 비율 2.5 미만)은 제외해 개수를 보고합니다.
- 같은 번호가 학습/검증/시험에 동시에 들어가지 않도록 번호 문자열의 해시로 나눕니다 (90/5/5).
결과: out/train.jsonl, val.jsonl, test.jsonl, charset.txt, stats.json
"""
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, re, sys, unicodedata
import cv2 as cv
import numpy as np

# 지역명(서울 등) 접두는 허용, 본체는 숫자 2~3 + 한글 1 + 숫자 4
PLATE = re.compile(r'^([가-힣]{2})?[0-9]{2,3}[가-힣][0-9]{4}$')


def find_label(data):
    """Return the plate string from an AI Hub JSON object, tolerating key case and nesting."""
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lower() == 'value':
                if isinstance(value, list) and value and isinstance(value[0], str):
                    return value[0]
                if isinstance(value, str):
                    return value
        for value in data.values():
            found = find_label(value)
            if found:
                return found
    elif isinstance(data, list):
        for value in data:
            found = find_label(value)
            if found:
                return found
    return None


def normalize(text):
    return re.sub(r'\s', '', unicodedata.normalize('NFC', text or ''))


def split_of(label):
    bucket = int(hashlib.md5(label.encode('utf8')).hexdigest(), 16) % 100
    return 'train' if bucket < 90 else 'val' if bucket < 95 else 'test'


def plate_box(path):
    """Tight plate box from the app's plate detector. AI Hub crops include a lot of car body,
    so the whole-image aspect ratio cannot tell one-line from two-line plates."""
    import korean  # 프로젝트 루트의 번호판 검출기
    a = cv.imdecode(np.fromfile(str(path), np.uint8), cv.IMREAD_GRAYSCALE)
    if a is None:
        return 'broken'
    hits = [h for h in korean.detect(a, plate=True) if h['score'] >= .35]
    if not hits:
        # 어두운 야간 이미지는 대비를 올리면 검출되는 경우가 많음
        bright = cv.createCLAHE(clipLimit=3, tileGridSize=(4, 4)).apply(a)
        hits = [h for h in korean.detect(bright, plate=True) if h['score'] >= .3]
    if not hits:
        return None
    x, y, w, h = max(hits, key=lambda h: h['score'])['box']
    H, W = a.shape
    x, y = max(0, round(x)), max(0, round(y))
    return [x, y, min(round(w), W - x), min(round(h), H - y)]


def detect_all(paths, workers, cache_path):
    """검출 결과를 cache_path에 저장. 판정 기준만 바꿀 때는 다시 검출하지 않음."""
    from multiprocessing import Pool
    cache = json.loads(cache_path.read_text(encoding='utf8')) if cache_path.exists() else {}
    todo = [p for p in paths if str(p) not in cache]
    print(f'검출 캐시 {len(paths) - len(todo)}장 재사용 · 새로 검출 {len(todo)}장', flush=True)
    if todo:
        with Pool(workers, initializer=_init_worker) as pool:
            for i, (p, box) in enumerate(zip(todo, pool.imap(plate_box, todo, chunksize=64))):
                if i % 5000 == 0:
                    print(f'  번호판 검출 {i}/{len(todo)}', flush=True)
                cache[str(p)] = box
                if i % 20000 == 19999:
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf8')
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf8')
    return [cache[str(p)] for p in paths]


def _init_worker():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cv.setNumThreads(1)
    import korean
    import onnxruntime as ort

    # 작업 프로세스 8개가 각자 스레드 4개를 쓰면 CPU가 과부하되어 오히려 느려짐
    def single_thread(plate):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        model = 'yolov8n_plate_detect' if plate else 'yolov8m_number_detect'
        return ort.InferenceSession(str(Path(korean.__file__).parent / 'models' / (model + '.onnx')),
                                    opts, providers=['CPUExecutionProvider'])
    korean.session = __import__('functools').cache(single_thread)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'data')
    parser.add_argument('--min-ratio', type=float, default=2.3,
                        help='검출 영역의 최소 가로/세로 비율. 검출 영역이 넉넉해 한 줄 번호판도 2.3~3.1, '
                             '두 줄 번호판은 1.4~2.1로 나옴 (2026-12-14 표본 확인)')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()

    jsons = {p.stem: p for p in args.source.rglob('*.json')}
    images = [p for p in args.source.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    if not images:
        sys.exit(f'{args.source}에서 이미지를 찾지 못했습니다.')
    print(f'이미지 {len(images)}장, JSON {len(jsons)}개 발견', flush=True)

    rows = {'train': [], 'val': [], 'test': []}
    dropped = Counter()
    chars, widths = Counter(), []
    labeled = []
    for path in images:
        label = None
        if path.stem in jsons:
            try:
                label = find_label(json.loads(jsons[path.stem].read_text(encoding='utf-8-sig')))
            except (OSError, ValueError):
                dropped['JSON 읽기 실패'] += 1
        label = normalize(label or path.stem.split('_')[0])
        if not PLATE.match(label):
            dropped['형식 불일치'] += 1
            continue
        labeled.append((path, label))

    print(f'형식 통과 {len(labeled)}장 · 번호판 영역 검출 시작', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    boxes = detect_all([p for p, _ in labeled], args.workers, args.out / 'boxes_cache.json')
    for (path, label), box in zip(labeled, boxes):
        if box == 'broken':
            dropped['이미지 손상'] += 1
            continue
        if box is None:
            dropped['번호판 검출 실패'] += 1
            continue
        x, y, w, h = box
        if w < 20 or h < 8:
            dropped['번호판 너무 작음'] += 1
            continue
        if w / h < args.min_ratio:
            dropped['두 줄 번호판'] += 1
            continue
        widths.append(w)
        chars.update(label)
        rows[split_of(label)].append(dict(path=str(path.resolve()), label=label, box=box))

    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in rows.items():
        with open(args.out / f'{name}.jsonl', 'w', encoding='utf8') as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    charset = sorted(chars)
    (args.out / 'charset.txt').write_text('\n'.join(charset), encoding='utf8')
    stats = dict(source=str(args.source), splits={k: len(v) for k, v in rows.items()},
                 dropped=dict(dropped), charset_size=len(charset),
                 width_percentiles=dict(zip(['p5', 'p50', 'p95'],
                                            np.percentile(widths, [5, 50, 95]).round().tolist())) if widths else {},
                 regional_prefix=sum(1 for r in rows['train'] if r['label'][:2].isalpha()))
    (args.out / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
