"""영상의 프레임 이동(cap.set)이 실제 프레임 번호와 맞는지 확인합니다.

python -X utf8 tools/check_seek.py 영상.mp4 [영상2.avi ...]
python -X utf8 tools/check_seek.py --synthetic     # 코덱별 합성 영상으로 확인

처음부터 순서대로 읽은 프레임과, 임의 위치로 이동해 읽은 프레임을 비교합니다.
어긋난 위치가 있으면 그 영상에서는 앱의 프레임 번호와 분석 프레임이 다를 수 있습니다.
"""
from pathlib import Path
import sys, tempfile
import numpy as np
import cv2 as cv


def thumb(a):
    return cv.resize(a, (96, 54), interpolation=cv.INTER_AREA).astype(np.int16)


def check(path, samples=40, limit=3000):
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        return f'{path}: 열 수 없음'
    codec = int(cap.get(cv.CAP_PROP_FOURCC)).to_bytes(4, 'little').decode(errors='replace')
    reported = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    seq = []
    while len(seq) < limit:
        ok, a = cap.read()
        if not ok:
            break
        seq.append(thumb(a))
    cap.release()
    if not seq:
        return f'{path}: 프레임 없음'
    rng = np.random.default_rng(7)
    picks = sorted(set([0, len(seq) - 1] + rng.integers(0, len(seq), samples).tolist()))
    cap = cv.VideoCapture(str(path))
    wrong = []
    for i in rng.permutation(picks):  # 앞뒤로 섞어서 이동
        cap.set(cv.CAP_PROP_POS_FRAMES, int(i))
        ok, a = cap.read()
        if not ok:
            wrong.append((int(i), '읽기 실패'))
            continue
        t = thumb(a)
        lo, hi = max(0, i - 15), min(len(seq), i + 16)
        diffs = [np.abs(t - seq[j]).mean() for j in range(lo, hi)]
        best = lo + int(np.argmin(diffs))
        if best != i and diffs[i - lo] > diffs[best - lo] + .5:
            wrong.append((int(i), f'{best - i:+d}'))
    cap.release()
    head = (f'{Path(path).name}: 코덱 {codec}, 순차 {len(seq)}장'
            f'{"" if reported == len(seq) else f" (메타데이터 {reported}장)"}, 이동 {len(picks)}회')
    if not wrong:
        return head + ' → 모두 정확'
    return head + f' → 어긋남 {len(wrong)}회: ' + ', '.join(f'#{i} {d}' for i, d in sorted(wrong)[:10])


def synthetic():
    """Frame index encoded as moving texture, written with each available codec."""
    rng = np.random.default_rng(1)
    texture = rng.integers(0, 255, (720, 2000), np.uint8)
    texture = cv.GaussianBlur(texture, (0, 0), 3)
    with tempfile.TemporaryDirectory() as tmp:
        for ext, fourcc in [('mp4', 'mp4v'), ('mp4', 'avc1'), ('avi', 'MJPG'), ('mkv', 'X264'), ('avi', 'XVID')]:
            path = Path(tmp) / f'seek_{fourcc}.{ext}'
            video = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*fourcc), 30, (640, 360))
            if not video.isOpened():
                print(f'{fourcc}: 이 OpenCV에서 인코딩 불가, 건너뜀')
                continue
            for i in range(450):
                a = cv.resize(texture[:, i * 3 % 1200:i * 3 % 1200 + 800], (640, 360))
                cv.putText(a, str(i), (20, 60), 0, 2, 255, 4)
                video.write(cv.cvtColor(a, cv.COLOR_GRAY2BGR))
            video.release()
            print(check(path), flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    if not args or '--synthetic' in args:
        synthetic()
    for p in args:
        if p != '--synthetic':
            print(check(p), flush=True)
