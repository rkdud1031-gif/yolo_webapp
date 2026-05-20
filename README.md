# YOLOv5 실시간 객체 탐지 웹앱

YOLOv5 Python 프로젝트를 **순수 브라우저 기반 웹앱**으로 변환한 프로젝트입니다.  
TensorFlow.js + COCO-SSD 모델을 사용하여 웹캠에서 실시간으로 80가지 객체를 탐지합니다.

## ✅ 구현된 기능

- **실시간 객체 탐지** — 웹캠 스트림에서 COCO-SSD 모델로 실시간 탐지
- **바운딩 박스 렌더링** — 클래스별 색상, 신뢰도 표시, 코너 강조 효과
- **FPS 표시** — 실시간 처리 속도 모니터링
- **신뢰도 임계값 조절** — 슬라이더로 10%~95% 동적 설정
- **프레임 스킵** — 성능 최적화 (1/2/3/5 프레임 간격)
- **모델 선택** — COCO-SSD Lite (빠름) / COCO-SSD (균형) 전환
- **실시간 통계** — 총 탐지 수, 처리 프레임, 평균 신뢰도, 경과 시간
- **탐지 로그** — 새로운 객체 등장 시 시간 기록
- **객체별 누적 집계** — 가로 바 차트로 시각화
- **스크린샷 캡처 & 다운로드** — 탐지 결과 이미지 저장
- **다크 모드 UI** — 모던 사이버 스타일 디자인

## 🚀 주요 경로

| 경로 | 설명 |
|------|------|
| `/index.html` | 메인 웹앱 (단일 페이지) |
| `/css/style.css` | 전체 스타일시트 |
| `/js/detector.js` | 탐지 로직 (TF.js + COCO-SSD) |

## 🛠️ 기술 스택

| 구분 | 기술 |
|------|------|
| 프레임워크 | Vanilla HTML5 / CSS3 / JS (ES2022) |
| AI 추론 | TensorFlow.js v4.13 (WebGL 백엔드) |
| 탐지 모델 | COCO-SSD v2.2 (MobileNetV2 기반) |
| 렌더링 | HTML5 Canvas API |
| 폰트 | Google Fonts (Inter, JetBrains Mono) |
| 아이콘 | Font Awesome 6 |

## 🎯 탐지 가능 클래스 (80가지 COCO)

person, bicycle, car, motorcycle, airplane, bus, train, truck, boat,
traffic light, fire hydrant, stop sign, parking meter, bench, bird,
cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack,
umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball,
kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket,
bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple,
sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair,
couch, potted plant, bed, dining table, toilet, tv, laptop, mouse,
remote, keyboard, cell phone, microwave, oven, toaster, sink,
refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush

## ⚙️ 설정 옵션

| 옵션 | 범위 | 기본값 | 설명 |
|------|------|--------|------|
| 모델 | Lite / 기본 | 기본 | 추론 속도 vs 정확도 |
| 프레임 스킵 | 1~5 | 1 | 처리할 프레임 간격 |
| 신뢰도 임계값 | 10~95% | 50% | 탐지 최소 신뢰도 |

## ❌ 미구현 기능

- 비디오 파일 업로드 탐지 (웹캠만 지원)
- YOLOv5 전용 ONNX/TFLite 모델 직접 로드
- 탐지 결과 서버 저장/이력 관리
- 모바일 후면 카메라 선택 UI
- 탐지 통계 CSV 내보내기

## 🔮 다음 개발 추천 사항

1. **비디오 파일 지원** — `<input type="file">` + `video.src = URL.createObjectURL(file)`
2. **YOLOv5 ONNX 모델 로드** — `onnxruntime-web` 라이브러리 활용
3. **탐지 이력 저장** — 테이블 API를 이용한 세션 기록 관리
4. **실시간 차트** — Chart.js로 FPS/신뢰도 시계열 그래프 추가
5. **카메라 선택** — `enumerateDevices()`로 멀티 카메라 지원

---
## 실행해보기 https://www.genspark.ai/api/code_sandbox_light_git/preview/1bb3c05f-286c-43ae-b26f-3461cdf46966/index.html?canvas_history_id=50ad9d221d10e9dcceb3abfb8c3ca0d27817248f
**작성일**: 2026-05-20  
**원본 프로젝트**: [rkdud1031-gif/yolov5ReadTime](https://github.com/rkdud1031-gif/yolov5ReadTime)
