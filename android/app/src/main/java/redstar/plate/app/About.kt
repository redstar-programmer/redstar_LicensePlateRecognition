package redstar.plate.app

/** 앱 정보 화면의 고지. AI 허브 안내에 따라 사용자가 언제든 볼 수 있는 곳(상단 "정보")에 둔다. */
const val ABOUT_TEXT = """블랙박스 영상에서 한국 번호판을 찾아 여러 프레임을 추적·합성해 판독합니다. 모든 처리는 휴대폰 안에서 하며 영상이나 결과를 밖으로 보내지 않습니다.

■ 데이터 출처
보조 글자 인식 모델(plate_rec.onnx)은 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 "자동차 차종/연식/번호판 인식용 영상"(AI 허브, aihub.or.kr)을 활용해 학습했습니다.
앱에는 학습된 모델 가중치만 들어 있으며, AI 허브 데이터의 원본이나 가공 데이터는 들어 있지 않습니다. 이 앱의 라이선스는 AI 허브 데이터에 대한 이용 권한이나 재배포 권한을 주지 않습니다.

■ 모델
• 번호판·문자 검출: VRPDetectorKOR (Copyright (c) 2023 HK416, MIT 라이선스)
• 글자 인식: PP-OCRv5 한국어, PP-OCRv6 (RapidOCR 배포 모델, Apache-2.0 라이선스)
• 보조 글자 인식: plate_rec (위 AI 허브 데이터로 자체 학습)

■ 라이브러리
OpenCV (Apache-2.0), ONNX Runtime (MIT)

■ 앱 라이선스
MIT 라이선스. 소스: github.com/redstar-programmer/redstar_LicensePlateRecognition

■ 유의 사항
판독 결과와 일치율은 정답을 보장하지 않습니다. 원본 영상과 대조하세요. 번호판은 개인정보가 될 수 있으니 「개인정보 보호법」 등 관련 법령에 맞게 쓰세요."""
