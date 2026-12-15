"""영상 전체에서 번호판을 미리 찾아 차량별로 묶습니다.

일정 간격의 프레임마다 화면을 겹치는 타일로 나눠 번호판 검출 모델을 돌리고,
가까운 프레임의 검출을 위치로 이어 하나의 번호판(트랙)으로 만듭니다.
트랙마다 가장 큰 검출 몇 장을 빠르게 읽어 예비 판독을 붙입니다. 최종 판독은 기존 분석으로 합니다.
"""
from collections import Counter
import cv2 as cv
import numpy as np
import korean
from analysis_plate import read_plate


def starts(total, size, step):
    if total <= size:
        return [0]
    return list(range(0, total - size, step)) + [total - size]


def detect_frame(gray, size=960, overlap=200, min_score=.35):
    """Plate boxes [x,y,w,h] in full-frame pixels."""
    h, w = gray.shape
    boxes, scores = [], []
    for y in starts(h, size, size - overlap):
        for x in starts(w, size, size - overlap):
            for r in korean.detect(gray[y:y + size, x:x + size], plate=True):
                a, b, c, d = r['box']
                if r['score'] >= min_score and c >= 18 and d >= 7 and 1.3 < c / d < 7:
                    boxes.append([a + x, b + y, c, d])
                    scores.append(r['score'])
    keep = cv.dnn.NMSBoxes(boxes, scores, min_score, .3) if boxes else []
    out = []
    for i in np.array(keep).flatten():
        x, y, c, d = boxes[i]
        x, y = max(0, round(x)), max(0, round(y))
        out.append(dict(score=round(float(scores[i]), 3),
                        box=[x, y, min(round(c), w - x), min(round(d), h - y)]))
    return out


def near(a, b):
    """Distance between box centers in units of plate width."""
    (x, y, w, h), (u, v, p, q) = a, b
    return np.hypot(x + w / 2 - u - p / 2, y + h / 2 - v - q / 2) / max(w, p)


def link(hits, step, gap=3):
    """Greedy frame-to-frame linking. hits: [(frame, [det,...]), ...] in frame order."""
    tracks, active = [], []
    for frame, dets in hits:
        active = [t for t in active if frame - t[-1]['frame'] <= gap * step]
        free = list(range(len(dets)))
        for t in sorted(active, key=len, reverse=True):
            last = t[-1]['box']
            choice = min(free, key=lambda i: near(last, dets[i]['box']), default=None)
            if choice is None:
                continue
            w = dets[choice]['box'][2]
            if near(last, dets[choice]['box']) < 2 and .6 < w / last[2] < 1.6:
                t.append(dict(frame=frame, **dets[choice]))
                free.remove(choice)
        for i in free:
            t = [dict(frame=frame, **dets[i])]
            tracks.append(t)
            active.append(t)
    return tracks


def digits(a):
    """Number of digit glyphs the character detector finds; signs and reflections have few."""
    z = cv.resize(a, (640, 160), interpolation=cv.INTER_CUBIC)
    return sum(r['char'].isdigit() and r['score'] >= .3 for r in korean.glyphs(z))


def bright_background(a):
    """Plates are dark characters on a lighter background; lit signs are the reverse."""
    t, _ = cv.threshold(a, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return (a > t).mean() > .38  # 실제 영상: 번호판 0.44~0.57, 간판 0.31


def label(crops):
    """Quick preliminary reading from a few crops."""
    fulls, parts = Counter(), Counter()
    for a in crops:
        r = read_plate(cv.resize(a, (320, 80), interpolation=cv.INTER_CUBIC))
        if r['full']:
            fulls[r['full']] += 1
        elif r['head'] or r['tail']:
            parts[(r['head'] or '…') + '?' + (r['tail'] or '????')] += 1
    if fulls:
        return fulls.most_common(1)[0][0]
    return parts.most_common(1)[0][0] if parts else '판독 보류'


def plausible(crops):
    """Reject signs, windows and hood reflections: need a light background and at least 3 digits."""
    return any(bright_background(a) for a in crops) and max(map(digits, crops)) >= 3


def scan(path, progress=print, every=None, min_hits=3, reads=3, stop=None, workers=4, first=0, last=None):
    """Return plate tracks: dict(frames=[first,last], best=frame, box=[...], hits=[...], label=str).
    Only frames first..last (inclusive) are scanned. Returns None when stop() becomes true."""
    from concurrent.futures import ThreadPoolExecutor

    def work(i, gray):
        dets = detect_frame(gray)
        return i, dets, {tuple(d['box']): gray[d['box'][1]:d['box'][1] + d['box'][3],
                                               d['box'][0]:d['box'][0] + d['box'][2]].copy() for d in dets}

    cap = cv.VideoCapture(str(path))
    hits, crops, pending = [], {}, []
    try:
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv.CAP_PROP_FPS) or 30
        step = every or max(1, round(fps / 6))
        with ThreadPoolExecutor(workers) as pool:
            def collect(limit):
                while len(pending) > limit:
                    i, dets, cut = pending.pop(0).result()
                    hits.append((i, dets))
                    crops.update({(i, k): v for k, v in cut.items()})
            end = total - 1 if last is None else min(last, total - 1)
            i = max(0, first)
            if i:
                cap.set(cv.CAP_PROP_POS_FRAMES, i)
            while i <= end:
                if stop and stop():
                    return None
                if (i - first) % step:
                    if not cap.grab():
                        break
                    i += 1
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                pending.append(pool.submit(work, i, cv.cvtColor(img, cv.COLOR_BGR2GRAY)))
                collect(2 * workers)  # bounded memory: full frames are large
                if len(hits) % 10 == 1:
                    progress(f'번호판 스캔 중   {i - first + 1} / {end - first + 1} 프레임')
                i += 1
            collect(0)
    finally:
        cap.release()
    tracks = [t for t in link(hits, step) if len(t) >= min_hits]
    result = []
    for k, t in enumerate(tracks):
        if stop and stop():
            return None
        progress(f'번호판 확인   {k + 1} / {len(tracks)}')
        top = sorted(t, key=lambda h: h['box'][2] * h['score'], reverse=True)
        best = top[0]
        sample = [crops[h['frame'], tuple(h['box'])] for h in top[:2]]
        if not plausible(sample):
            continue  # 간판·창문·보닛 반사 등
        result.append(dict(frames=[t[0]['frame'], t[-1]['frame']], best=best['frame'], box=best['box'],
                           score=best['score'], hits=[dict(frame=h['frame'], box=h['box']) for h in t],
                           label=label([crops[h['frame'], tuple(h['box'])] for h in top[:reads]])))
    return sorted(result, key=lambda r: r['frames'][0])


def box_at(track, frame):
    """Box of a track at any frame inside its range, interpolated between sampled hits."""
    hits = track['hits']
    if not hits[0]['frame'] <= frame <= hits[-1]['frame']:
        return None
    for a, b in zip(hits, hits[1:] + hits[-1:]):
        if a['frame'] <= frame <= b['frame']:
            if a['frame'] == b['frame']:
                return a['box']
            t = (frame - a['frame']) / (b['frame'] - a['frame'])
            return [round(p + (q - p) * t) for p, q in zip(a['box'], b['box'])]


def refine(gray, box, min_score=.3):
    """Exact plate box near an approximate one, by detecting in a local window."""
    x, y, w, h = box
    m = max(w, 3 * h)
    l, t = max(0, x - m), max(0, y - m)
    roi = gray[t:y + h + m, l:x + w + m]
    best = None
    for r in korean.detect(roi, plate=True):
        a, b, c, d = r['box']
        cand = [round(a + l), round(b + t), round(c), round(d)]
        if r['score'] >= min_score and near(box, cand) < .6 and (best is None or r['score'] > best[0]):
            best = r['score'], cand
    return best[1] if best else box


if __name__ == '__main__':
    import sys, time
    started = time.time()
    found = scan(sys.argv[1], progress=lambda s: None)
    for r in found:
        print(r['frames'], r['best'], r['box'], len(r['hits']), r['label'])
    print(f'{len(found)}개 · {time.time() - started:.1f}초')
