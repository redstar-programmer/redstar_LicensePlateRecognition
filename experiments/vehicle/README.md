# 차량 외형 인식 실험 (미사용)

번호판 판독 앱(app.py)은 이 폴더를 사용하지 않습니다. 차종·색상·모델 후보를 추정하려던 실험 코드입니다.

- 모델: 프로젝트 루트의 `models/vehicles/` (약 780MB, git 제외)
- torch 변환 도구: 프로젝트 루트의 `.vehicle_build/` (약 680MB, git 제외). `build_sig.py`, `convert_vehicle.py`만 사용합니다.
- `probe_*.py`는 프로젝트 루트에서 실행하세요. 작업 폴더의 첫 AVI를 사용합니다.

```
python -X utf8 experiments/vehicle/probe_vehicle.py
```

앱 배포 시 이 폴더, `models/vehicles/`, `.vehicle_build/`는 복사하지 않아도 됩니다.
