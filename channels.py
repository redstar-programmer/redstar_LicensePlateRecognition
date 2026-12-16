"""블랙박스 다채널 AVI(전방·후방 등) 채널 분리와 구간 저장. 외부 라이브러리 없이 RIFF를 직접 다룹니다.

OpenCV는 파일의 첫 영상 트랙만 읽습니다. 다른 채널은 그 트랙만 재압축 없이 새 AVI로 복사해 엽니다.
구간 저장은 모든 트랙(영상·GPS 텍스트 등)을 원본 그대로 잘라 씁니다. H.264는 키프레임부터
디코딩할 수 있으므로 영상은 시작 시각 직전의 키프레임부터 들어갑니다(보통 0.5~1초 이내).
AVI가 아니거나 OpenDML(1GB 이상) 형식이면 단일 채널로 취급하고, 구간 저장은 OpenCV로 다시 압축합니다.
"""
from pathlib import Path
import hashlib, os, struct, tempfile, time
import cv2 as cv

KEYFRAME = 0x10
MAX_HEADER = 16 << 20  # 헤더(hdrl) 크기 상한. 실제 블랙박스는 수 KB
MAX_SAMPLE = 64 << 20  # 영상 한 조각 크기 상한. 4K 키프레임도 수 MB
MAX_INDEX = 256 << 20  # idx1 크기 상한(1600만 항목)


class Unsupported(ValueError):
    pass


def chunks(f, pos, end, partial=False):
    """(fourcc, pos, size) of the chunks in [pos, end). A chunk running past `end` stops the walk;
    with partial=True it is yielded once, cut to `end` (블랙박스 전원이 끊겨 잘린 파일의 movi)."""
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        fourcc, n = struct.unpack('<4sI', head)
        if n > end - pos - 8:
            if partial:
                yield fourcc, pos, end - pos - 8
            return
        yield fourcc, pos, n
        pos += 8 + n + (n & 1)


def parse(path):
    """Header pieces and the chunk index of a plain AVI. Raises Unsupported otherwise."""
    with open(path, 'rb') as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b'RIFF' or head[8:] != b'AVI ':
            raise Unsupported('AVI 파일이 아닙니다')
        size = f.seek(0, 2)
        hdrl = movi = idx1 = None
        for fourcc, pos, n in chunks(f, 12, size, partial=True):
            if fourcc == b'LIST' and n >= 4:
                f.seek(pos + 8)
                kind = f.read(4)
                if kind == b'hdrl': hdrl = (pos, n)
                elif kind == b'movi': movi = (pos, n)
            elif fourcc == b'idx1':
                idx1 = (pos, n)
        if f.seek(min(size, 8 + struct.unpack('<I', head[4:8])[0] + 1)) < size - 1:
            raise Unsupported('여러 RIFF로 된 대용량(OpenDML) AVI는 지원하지 않습니다')
        if not hdrl or not movi:
            raise Unsupported('AVI 헤더가 없습니다')
        if hdrl[1] > MAX_HEADER:
            raise Unsupported('AVI 헤더가 비정상적으로 큽니다')
        avih, streams = None, []
        for fourcc, pos, n in chunks(f, hdrl[0] + 12, hdrl[0] + 8 + hdrl[1]):
            f.seek(pos + 8)
            data = f.read(n)
            if fourcc == b'avih':
                avih = bytearray(data)
            elif fourcc == b'LIST' and data[:4] == b'strl' and n >= 4:
                parts = {}
                for cc, p, m in chunks(f, pos + 12, pos + 8 + n):
                    f.seek(p + 8)
                    parts[cc] = f.read(m)
                if b'indx' in parts:
                    raise Unsupported('OpenDML 색인 AVI는 지원하지 않습니다')
                strh = parts.get(b'strh', b'')
                if len(strh) < 28:
                    raise Unsupported('AVI 스트림 헤더가 손상되었습니다')
                streams.append(dict(raw=data, type=strh[:4], scale=struct.unpack('<I', strh[20:24])[0] or 1,
                                    rate=struct.unpack('<I', strh[24:28])[0] or 1, strf=parts.get(b'strf', b'')))
        if avih is None:
            raise Unsupported('avih 헤더가 없습니다')
        base = movi[0] + 8  # 'movi' fourcc: idx1 offsets are relative to it
        movi_end = movi[0] + 8 + movi[1]
        entries = []
        if idx1:
            if idx1[1] > MAX_INDEX:
                raise Unsupported('AVI 색인이 비정상적으로 큽니다')
            f.seek(idx1[0] + 8)
            raw = f.read(idx1[1])
            rows = [struct.unpack_from('<4sIII', raw, i) for i in range(0, len(raw) - 15, 16)]
            if rows:
                f.seek(base + rows[0][2])
                relative = f.read(4) == rows[0][0]
                for cc, flags, off, n in rows:
                    pos = off + base if relative else off
                    # movi 밖을 가리키거나 너무 큰 항목은 버린다(잘린 파일·손상된 색인)
                    if base + 4 <= pos and pos + 8 + n <= movi_end and n <= MAX_SAMPLE:
                        entries.append((cc, flags, pos, n))
        else:  # 색인이 없으면 movi를 훑는다 (키프레임 정보 없음: 모두 키프레임으로 간주)
            for cc, pos, n in chunks(f, movi[0] + 12, movi_end):
                if cc != b'LIST' and n <= MAX_SAMPLE:
                    entries.append((cc, KEYFRAME, pos, n))
    by_stream = {}
    for cc, flags, pos, n in entries:
        if cc[:2].isdigit():
            by_stream.setdefault(int(cc[:2]), []).append((flags, pos, n))
    return dict(path=str(path), avih=avih, streams=streams, entries=entries, by_stream=by_stream)


def video_streams(info):
    return [i for i, s in enumerate(info['streams']) if s['type'] == b'vids' and info['by_stream'].get(i)]


def describe(path):
    """[(stream index, label)] of video channels. One entry for single-channel or non-AVI files."""
    try:
        info = parse(path)
    except (Unsupported, OSError, struct.error):
        return [(None, '채널 1')]
    vids = video_streams(info)
    out = []
    for k, i in enumerate(vids):
        strf = info['streams'][i]['strf']
        w, h = struct.unpack('<ii', strf[4:12]) if len(strf) >= 12 else (0, 0)
        out.append((i, f'채널 {k + 1}' + (f'  ({w}x{abs(h)})' if w else '')))
    return out or [(None, '채널 1')]


def _select(info, keep, start, end):
    """Chunks (original order) of the kept streams inside [start, end] seconds.
    Video starts at the last keyframe at or before start so it can be decoded."""
    chosen = {}
    for i in keep:
        s = info['streams'][i]
        rows = info['by_stream'].get(i, [])
        per = s['scale'] / s['rate']
        lo, hi = 0, len(rows) - 1
        if start is not None:
            first = min(len(rows) - 1, max(0, int(start / per + 1e-6)))
            if s['type'] == b'vids':
                while first > 0 and not rows[first][0] & KEYFRAME:
                    first -= 1
            lo = first
        if end is not None:
            hi = min(len(rows) - 1, int(end / per + 1e-6))
        chosen[i] = {rows[j][1]: (rows[j][0], j - lo) for j in range(lo, hi + 1)}
    return chosen


def write(info, out, keep, start=None, end=None):
    """Write an AVI with only the streams in `keep`, optionally cut to [start, end] seconds."""
    chosen = _select(info, keep, start, end)
    if not any(chosen.values()):
        raise ValueError('저장할 프레임이 없습니다')
    new_id = {i: k for k, i in enumerate(keep)}
    order = sorted((pos, i, n, cc) for cc, flags, pos, n in info['entries'] if cc[:2].isdigit()
                   for i in [int(cc[:2])] if i in chosen and pos in chosen[i])
    avih = bytearray(info['avih'])
    first_video = next((i for i in keep if info['streams'][i]['type'] == b'vids'), keep[0])
    struct.pack_into('<I', avih, 16, len(chosen[first_video]))  # dwTotalFrames
    struct.pack_into('<I', avih, 24, len(keep))  # dwStreams
    strf = info['streams'][first_video]['strf']
    if info['streams'][first_video]['type'] == b'vids' and len(strf) >= 12 and len(avih) >= 40:
        w, h = struct.unpack('<ii', strf[4:12])
        struct.pack_into('<II', avih, 32, w, abs(h))
    hdrl = struct.pack('<4sI', b'avih', len(avih)) + avih
    for i in keep:
        raw = bytearray(info['streams'][i]['raw'])  # 'strl' + subchunks
        for cc, p, m in _iter_bytes(raw, 4):
            if cc == b'strh' and m >= 36:
                struct.pack_into('<I', raw, p + 8 + 32, len(chosen[i]))  # dwLength
        hdrl += struct.pack('<4sI', b'LIST', len(raw)) + raw
    tmp = Path(str(out) + '.part')
    try:
        _write_body(info, tmp, hdrl, order, chosen, new_id)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)  # 실패하면 쓰다 만 파일을 남기지 않는다
    return out


def _write_body(info, tmp, hdrl, order, chosen, new_id):
    with open(info['path'], 'rb') as src, open(tmp, 'wb') as dst:
        dst.write(b'RIFF\0\0\0\0AVI ')
        dst.write(struct.pack('<4sI4s', b'LIST', len(hdrl) + 4, b'hdrl') + hdrl)
        movi_at = dst.tell()
        dst.write(b'LIST\0\0\0\0movi')
        index = []
        for pos, i, n, cc in order:
            src.seek(pos + 8)
            data = src.read(n)
            if len(data) != n:
                raise ValueError('원본 영상을 끝까지 읽지 못했습니다(파일이 잘렸거나 바뀌었습니다)')
            cc = f'{new_id[i]:02d}'.encode() + cc[2:]  # 00dc, 01dc … 새 번호로
            index.append(struct.pack('<4sIII', cc, chosen[i][pos][0], dst.tell() - (movi_at + 8), n))
            dst.write(struct.pack('<4sI', cc, n) + data + (b'\0' if n & 1 else b''))
        movi_end = dst.tell()
        dst.write(struct.pack('<4sI', b'idx1', 16 * len(index)) + b''.join(index))
        total = dst.tell()
        dst.seek(4)
        dst.write(struct.pack('<I', total - 8))
        dst.seek(movi_at + 4)
        dst.write(struct.pack('<I', movi_end - movi_at - 8))


def _iter_bytes(raw, pos):
    while pos + 8 <= len(raw):
        cc, n = struct.unpack_from('<4sI', raw, pos)
        yield cc, pos, n
        pos += 8 + n + (n & 1)


def channel_path(path, stream):
    """A readable file for one channel. Stream None or the first video stream is the original file."""
    if stream is None:
        return str(path)
    info = parse(path)
    if stream == video_streams(info)[0]:
        return str(path)
    st = os.stat(path)
    key = hashlib.sha1(f'{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}'.encode()).hexdigest()[:16]
    TEMP.mkdir(exist_ok=True)
    out = TEMP / f'{key}_s{stream}.avi'  # 원본 파일 이름은 남기지 않는다
    if not out.exists():
        write(info, out, [stream])
    _created.add(out)
    return str(out)


# 다른 채널의 임시 사본. 앱을 닫을 때 이번에 만든 것을 지우고(cleanup), 시작할 때 오래된 것을 지운다(prune).
TEMP = Path(tempfile.gettempdir()) / 'carnumber_channels'
_created = set()


def cleanup():
    for f in list(_created):
        try:
            f.unlink(missing_ok=True)
            _created.discard(f)
        except OSError:
            pass  # 아직 열려 있으면 다음 실행의 prune이 지운다


def prune(max_age=86400):
    """비정상 종료로 남은 임시 사본 정리. 다른 창이 쓰는 중일 수 있어 오래된 것만 지운다."""
    if not TEMP.is_dir():
        return
    now = time.time()
    for f in TEMP.iterdir():
        try:
            if f.suffix in ('.avi', '.part') and now - f.stat().st_mtime > max_age:
                f.unlink()
        except OSError:
            pass


def export(path, out, start, end, stream=None, progress=print):
    """Save [start, end] seconds. AVI: every track copied losslessly. Otherwise: current channel re-encoded."""
    try:
        info = parse(path)
        keep = [i for i in range(len(info['streams'])) if info['by_stream'].get(i)]
        write(info, out, keep, start, end)
        return '원본 그대로(모든 채널)'
    except Unsupported:
        pass
    cap = cv.VideoCapture(str(path))
    try:
        fps = cap.get(cv.CAP_PROP_FPS) or 30
        a, b = round(start * fps), round(end * fps)
        cap.set(cv.CAP_PROP_POS_FRAMES, a)
        ok, img = cap.read()
        if not ok:
            raise ValueError('구간 첫 프레임을 읽지 못했습니다')
        codec = 'mp4v' if str(out).lower().endswith('.mp4') else 'MJPG'
        w = cv.VideoWriter(str(out), cv.VideoWriter_fourcc(*codec), fps, (img.shape[1], img.shape[0]))
        if not w.isOpened():
            raise ValueError('영상 저장기를 열지 못했습니다')
        try:
            for i in range(a, b + 1):
                w.write(img)
                if (i - a) % 30 == 0:
                    progress(f'구간 저장 중   {i - a + 1} / {b - a + 1}')
                ok, img = cap.read()
                if not ok:
                    break
        finally:
            w.release()
        return '다시 압축(현재 채널)'
    finally:
        cap.release()
