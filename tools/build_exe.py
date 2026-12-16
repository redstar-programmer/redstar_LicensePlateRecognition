"""Windows 실행 파일(zip) 만들기.

Python 없이 실행되는 폴더를 PyInstaller로 만들고 dist/LicensePlate-<버전>-windows-x64.zip으로 묶습니다.

준비(한 번만):
    py -3.14 -m venv .win_build
    .win_build\\Scripts\\python -m pip install -r requirements.txt pyinstaller
실행:
    .win_build\\Scripts\\python tools\\build_exe.py

models 폴더에 앱이 쓰는 ONNX 모델 5개가 있어야 합니다(git에는 없음).
"""
import shutil, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = 'LicensePlate'
MODELS = ['yolov8n_plate_detect.onnx', 'yolov8m_number_detect.onnx',
          'korean_PP-OCRv5_rec_mobile.onnx', 'PP-OCRv6_rec_small.onnx', 'plate_rec.onnx']
NOTICE = '''번호판 분석 {ver} (Windows 64비트)

실행: 압축을 푼 폴더에서 LicensePlate.exe를 더블클릭합니다.
      Python을 설치할 필요가 없고, 인터넷을 쓰지 않습니다.
      폴더 안의 _internal은 실행에 필요하니 exe와 함께 두세요.
결과: 분석 결과는 exe 옆 results 폴더에 저장됩니다.

데이터 출처
보조 글자 인식 모델(plate_rec.onnx)은 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의
지원을 받아 구축된 "자동차 차종/연식/번호판 인식용 영상"(AI 허브, aihub.or.kr)을 활용해 학습했습니다.
- 이 배포물에는 학습된 모델 가중치만 있고, AI 허브 데이터의 원본이나 재가공 데이터는 없습니다.
- MIT 라이선스(LICENSE.txt)는 코드와 자체 학습 모델에 적용되며, AI 허브 데이터에 대한 이용 권한을 주지 않습니다.
- 번호판은 개인정보가 될 수 있습니다. 앱 사용과 결과 공유는 「개인정보 보호법」 등 관련 법령에 맞게 하세요.

사용한 모델과 라이선스
- 번호판 검출(VRPDetectorKOR): MIT
- PP-OCR 한국어 인식(RapidOCR 배포 모델): Apache-2.0 (licenses/RapidOCR-LICENSE.txt)
- ONNX Runtime, OpenCV, NumPy, Pillow, Python 및 Tcl/Tk: 각 라이선스(_internal 폴더 안)

소스: https://github.com/redstar-programmer/redstar_LicensePlateRecognition
'''


def main():
    sys.path.insert(0, str(ROOT))
    from version import __version__ as ver
    missing = [m for m in MODELS if not (ROOT / 'models' / m).is_file()]
    if missing:
        sys.exit(f'models 폴더에 없는 모델: {", ".join(missing)}')
    work, dist = ROOT / 'build', ROOT / 'dist'
    out = dist / NAME
    shutil.rmtree(out, ignore_errors=True)
    data = [f'models/{m};models' for m in MODELS] + ['assets/icon.ico;assets', 'assets/icon.png;assets',
                                                   'LICENSE;.', 'models/RapidOCR-LICENSE;models']  # 정보 창에 원문 표시
    cmd = [sys.executable, '-m', 'PyInstaller', str(ROOT / 'app.py'), '--noconfirm', '--clean', '--windowed',
           '--name', NAME, '--icon', str(ROOT / 'assets' / 'icon.ico'), '--python-option', 'X utf8',
           '--distpath', str(dist), '--workpath', str(work), '--specpath', str(work)]
    for d in data:
        src, dst = d.split(';')
        cmd += ['--add-data', f'{ROOT / src}{";"}{dst}']
    subprocess.run(cmd, cwd=ROOT, check=True)

    (out / '읽어 주세요.txt').write_text(NOTICE.format(ver=ver), encoding='utf-8-sig')
    shutil.copy(ROOT / 'LICENSE', out / 'LICENSE.txt')
    (out / 'licenses').mkdir(exist_ok=True)
    shutil.copy(ROOT / 'models' / 'RapidOCR-LICENSE', out / 'licenses' / 'RapidOCR-LICENSE.txt')

    zpath = dist / f'{NAME}-{ver}-windows-x64.zip'
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                z.write(f, Path(NAME) / f.relative_to(out))
    print(f'{zpath} ({zpath.stat().st_size / 2**20:.0f} MB)')


if __name__ == '__main__':
    main()
