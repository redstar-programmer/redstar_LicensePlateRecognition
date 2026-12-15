"""AI Hub API로 받은 분할 파일(이름.zip.part0, part1 ...)을 윈도우에서 합치고 압축을 풉니다.

python training/merge_parts.py 내려받은_폴더 [--extract 압축_풀_폴더]

AI Hub 안내는 리눅스 cat을 쓰지만, 같은 일(순서대로 이어 붙이기)을 파이썬으로 합니다.
"""
from pathlib import Path
import argparse, re, shutil, zipfile


def part_number(path):
    return int(re.search(r'\.part(\d+)$', path.name).group(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    groups = {}
    for p in args.folder.rglob('*.part*'):
        if re.search(r'\.part\d+$', p.name):
            groups.setdefault(p.with_name(re.sub(r'\.part\d+$', '', p.name)), []).append(p)
    if not groups:
        print('분할 파일이 없습니다. 이미 합쳐진 zip이면 --extract만 사용하세요.')
    for target, parts in groups.items():
        parts.sort(key=part_number)
        numbers = [part_number(p) for p in parts]
        if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
            raise SystemExit(f'{target.name}: 빠진 분할 파일이 있습니다 {numbers}')
        print(f'{target.name} ← {len(parts)}개 합치는 중', flush=True)
        with open(target, 'wb') as out:
            for p in parts:
                with open(p, 'rb') as src:
                    shutil.copyfileobj(src, out, 1 << 24)
    if args.extract:
        for z in sorted(args.folder.rglob('*.zip')):
            dest = args.extract / z.stem
            print(f'압축 해제 {z.name} → {dest}', flush=True)
            # 한글 파일명이 UTF-8 표시 없이 CP949로 저장된 경우가 있어 지정 (정답이 파일명에 있음)
            with zipfile.ZipFile(z, metadata_encoding='cp949') as f:
                bad = f.testzip()
                if bad:
                    raise SystemExit(f'{z.name}: 손상된 항목 {bad}')
                f.extractall(dest)


if __name__ == '__main__':
    main()
