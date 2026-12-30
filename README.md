# GuitarVisionTab — 오디오-비전 멀티모달 기타 연주법 자동 추출 스튜디오

통기타(어쿠스틱/클래식)와 일렉기타 연주 영상(로컬 파일 또는 YouTube URL)을 분석해 **타브(TAB) 악보, 운지(손가락 번호·바레), 코드 네임, 오른손 스트로크 방향, 세부 주법(벤딩·비브라토·슬라이드·해머온/풀오프·팜뮤트)**을 추출하는 100% 무료 로컬 오픈소스 애플리케이션입니다.

> **v2 주요 업데이트:** 실제 기타 이미지로 사전학습·파인튜닝한 **YOLO-Pose 4점 지판 검출 + 헤드스톡/바디 하드 경계 제약 + 지판 끝 클리핑**, **오프라인 2-Pass 강체(`SE(2)`) 추적·RTS 스무딩**, **`Guitar Scale Tuner` 기반 오른손잡이 정밀 WebGL2 3D 기타**, **3단계 스마트 기타 확대 토글(`🔍 기타 확대`)**, **사용자 `4점 보정` 능동 학습 자동 저장**이 반영되었습니다.

---

## 시연 영상 및 이전 버전(v1) vs 현재 버전(v2) 비교

> 아래 GIF 프리뷰를 클릭하면 사운드가 포함된 원본 **Full HD (`1920×1080`, `24fps`, `18.0s`) `.mp4`** 영상으로 이동합니다.
> 모든 비교 영상은 **상단: 전체 스튜디오 화면** / **하단: 우측 AI 지판 오버레이 확대 + 3D 보조 지판 확대**의 2단 분할 레이아웃으로 프레임 단위 동기화되어 있습니다.

### 1. 일렉기타 솔로 (Stratocaster · Maple 지판) — `v1` vs `v2`
[![v1 vs v2 일렉기타 솔로 비교 프리뷰](docs/showcases/preview_compare_electric_solo.gif)](docs/showcases/compare_v1_vs_v2_electric_solo.mp4)

- **원본 비교 MP4 (유음):** [`docs/showcases/compare_v1_vs_v2_electric_solo.mp4`](docs/showcases/compare_v1_vs_v2_electric_solo.mp4) (`6.59 MB`)
- **개선 포인트:** v1에서 흰색 스트라토캐스터 상단 혼·픽가드 위로 크게 팽창했던 지판 박스가 v2에서는 좁은 메이플 지판 폭에만 칼같이 밀착하며(`lh_on_neck: 2.4% → 88.1%`), 3D 기타 방향도 오른손잡이(바디 좌측 / 헤드 우측)로 교정되었습니다.

### 2. 클래식 기타 (`Asturias` · Ebony 지판) — `v1` vs `v2`
[![v1 vs v2 클래식 기타 비교 프리뷰](docs/showcases/preview_compare_asturias.gif)](docs/showcases/compare_v1_vs_v2_asturias.mp4)

- **원본 비교 MP4 (유음):** [`docs/showcases/compare_v1_vs_v2_asturias.mp4`](docs/showcases/compare_v1_vs_v2_asturias.mp4) (`5.70 MB`)
- **개선 포인트:** 어두운 무대 조명에서도 지판 격자 크기 변동이 `0.0%`로 고정되고, 오른손잡이 OM 컷어웨이 3D 기타와 불투명 리얼 스킨 왼손이 실시간 동기화됩니다.

### 3. 신규 v2 풀HD 개별 쇼케이스 영상 (`1920×1080`, `24fps`, `18.0s`)

| 영상 | 기타/목재 설정 | 핵심 검증 포인트 | 파일 |
| --- | --- | --- | --- |
| **일렉기타 솔로 (`fast_solo`)** | `electric_high_gain` / `maple` | 흰색 바디/픽가드 침범 제거, 좁은 메이플 지판 밀착, `🔍 기타 확대` | [showcase_v2_electric_solo_ccby4.mp4](docs/showcases/showcase_v2_electric_solo_ccby4.mp4) (`5.72 MB`) |
| **클래식 기타 (`asturias`)** | `acoustic` / `ebony` | 어두운 무대 조명 추적 안정성(`0.0%` 크기 변동), 오른손잡이 3D 손·지판 | [showcase_v2_acoustic_asturias_pd.mp4](docs/showcases/showcase_v2_acoustic_asturias_pd.mp4) (`4.48 MB`) |
| **슬롯형 헤드스톡 클래식 (`malbrook`)** | `acoustic` / `ebony` | 슬롯형 헤드스톡 튜닝 롤러 100% 배제, 실제 뼈 너트~사운드홀 직전 클리핑 | [showcase_v2_classical_malbrook_ccby3.mp4](docs/showcases/showcase_v2_classical_malbrook_ccby3.mp4) (`4.21 MB`) |

> **쇼케이스 타임라인 (`18.0s` 공통):** `0~3s` 분석 설정·사전 진단·진행률 → `3~5s` 가로 흐름(고정 기준선) 악보 → `5~8.5s` `🔍 기타 확대` 토글 ON → `8.5~11.5s` 좌측 `🧊 3D 손·지판` (`Studio 40°` → `연주자 28°`) → `11.5~14.5s` `측면 56°` 입체 시점 → `14.5~18s` 가로 커서 패닝 & `AlphaTab` 전체 마디 뷰
>
> 시연 영상의 저작자·원본 링크·라이선스·2차 변경 고지 및 비보증 안내(TASL)는 문서 하단 [오픈소스 모델 및 시연 영상 출처](#오픈소스-모델-및-시연-영상-출처-credits--licenses)에 명시되어 있습니다.

### 4. 지판 경계 정합 & 3D 기타 모델링 정밀 비교 이미지

**클래식 슬롯형 헤드스톡(`malbrook`) & 일렉 흰색 바디/픽가드(`fast_solo`) 전후 비교**
![지판 경계 정합 전후 비교](docs/showcases/yolo_pose_boundary_before_after.png)

**오른손잡이 정밀 3D 기타(`Custom 24` / `OM Cutaway`) & 해부학적 왼손 리그 검증 시트**
![오른손잡이 3D 기타 모델링 검증](docs/showcases/verify_ported_3d_guitar.png)

---

## 전체 멀티모달 파이프라인 아키텍처

```mermaid
flowchart LR
  IN["입력 영상 (로컬 MP4 / YouTube 구간)"] --> PF["사전 가시성 · 튜닝 진단 스캔"]
  PF --> AUD["오디오 분석 (Demucs 선택 · Basic Pitch · 주법 추출)"]
  PF --> VIS["비전 1차 (MediaPipe 양손/포즈 · CLIPSeg · YOLO-Pose/OBB)"]
  VIS --> CON["경계 제약 (헤드스톡/바디 제외 · 테이퍼 게이트 · 지판 끝 클리핑)"]
  CON --> TRK["오프라인 2-Pass 강체 추적 (SE(2) 광류 · ECC · RTS 스무더)"]
  AUD --> FUS["5계층 Viterbi 오디오-비전 융합 (648mm 생체역학 제약)"]
  TRK --> FUS
  FUS --> UI["웹 스튜디오 (가로 스크롤 악보 · 3D 손/지판 · 스마트 기타 확대)"]
  FUS --> EXP["내보내기 (.gp5 · MusicXML · PDF · MIDI)"]
  UI -. "4점 보정 샘플 자동 저장" .-> CAL["능동 학습 데이터셋 (finetune_yolo_neck_pose.py)"]
  CAL -. "YOLO-Pose 파인튜닝" .-> VIS
```

---

## 주요 기능 및 v2 기술 업데이트 상세

### 1. 실제 기타 이미지 YOLO-Pose / OBB 지판 검출 & 하드 경계 제약
- **공개 실영상 모델 앙상블:** `Guitar-Detection.pt`(기타 전체 ROI), `yolo_neck_kp_finetuned.pt`(없으면 `Neck-Keypoints.pt` 폴백, 지판 4모서리 Pose), `Neck-OBB.pt`(슬롯형 클래식 및 근접 샷에 강한 회전 바운딩 박스)를 결합해 검출합니다 (`backend/core/vision_neural.py`).
- **고해상도 크롭 우선 가중치 (`1.22`):** 광각 샷에서 전체 프레임을 `640px`로 축소할 때 하단 모서리가 흰색 픽가드로 흘러내리는 문제를 막기 위해, `Guitar-Detection` 크롭 면적이 프레임의 `72%` 미만이고 신뢰도가 `0.45` 이상이면 고해상도 크롭 추론을 우선 채택합니다.
- **물리 불변식 게이트 & 지판 끝 클리핑:**
  - 지판 종횡비 `0.040 <= h_mid / length <= 0.175` 및 테이퍼 `0.85 <= h_end / h_nut <= 1.56` 게이트로 상단 혼·픽가드가 섞인 오검출 박스를 원천 차단합니다.
  - 운지 손 근접 하드 게이트로 창틀/책장 등 배경 오검출을 제거합니다.
  - CLIPSeg 넥 마스크에서 `p_head`(0.85)와 `p_body`(0.65) 확률을 차감하고, `build_grid_from_quad(..., max_u_end=...)`로 사운드홀/픽업 직전의 실제 지판 끝에서 프렛선·현선을 깔끔하게 멈춥니다 (`backend/core/vision_fretboard.py`).
- **사용자 `4점 보정` 능동 학습(Active Learning):** 웹 UI에서 `4점 보정` 좌표를 적용해 재분석하면 해당 프레임(`.jpg`), 메타데이터(`.json`), YOLO-Pose 정규화 라벨(`.txt`)이 `backend/data/user_calibration/`에 자동 저장됩니다 (`backend/api/server.py`).

### 2. 오프라인 2-Pass 강체(`SE(2)`) 추적 & 스무딩
- **손 오클루전 마스킹 `SE(2)` 광류 + `PlanarECCAligner`:** 연주자 손 영역을 제외한 지판 목재·바인딩 픽셀만으로 강체 이동·회전을 추정하고 `cv2.findTransformECC(MOTION_EUCLIDEAN)`로 서브픽셀 정렬합니다.
- **샷별 크기 고정 & Forward-Backward RTS 스무더:** 샷(`shot_id`) 단위로 지판 길이(`L_12`)와 폭(`H_nut, H_12`) 중앙값을 고정(`span12_cv = 0.0%`, `thick_cv = 0.0%`)하고, Hampel 이상치 제거와 6-상태 `[cx, cy, θ, vx, vy, ω]` 양방향 RTS 스무딩으로 프레임 간 떨림·점프를 제거합니다.
- **수동 4점 양방향 강체 추적:** 사용자가 지정한 기준 시점(`manual_quad_time_sec`)을 중심으로 앞/뒤 방향 모두 강체 크기를 잠근 채 추적합니다.

### 3. 오른손잡이 정밀 WebGL2 3D 기타 & 3단계 스마트 기타 확대
- **정밀 3D 모델링 이식:** `Custom 24` 일렉기타와 `OM Venetian-Cutaway` 어쿠스틱 기타, 7파트 크롬 다이캐스트 튜닝 머신, Studio 환경 셰이더, 카포 바(Capo Bar), 지판 목재(`Ebony / Maple`), 100% 불투명 리얼 스킨 해부학적 왼손 모델을 탑재했습니다 (`frontend/js/Fretboard3DHand.js`).
- **오른손잡이 표준 방향 교정:** 기본 오른손잡이 모드에서 **바디 좌측 / 헤드 우측 / 6번줄(E) 상단 / 1번줄(e) 하단**으로 정렬되며, `왼손잡이 모드` 토글 시 정확히 대칭 전환됩니다.
- **3단계 스마트 기타 확대 토글:** 우측 연주 영상 헤더의 버튼으로 `🔍 기타 확대 OFF` → `🔍 기타 확대`(1.5×) → `🔍 운지 클로즈업`(3.1×)을 전환하며, `<video>`와 hi-DPI `#vision-canvas`가 동일한 아핀 변환을 공유해 4:3 레터박스 환경에서도 오버레이 어긋남이 없습니다 (`frontend/js/SyncVideoPlayer.js`).

### 4. 기타 핵심 기능
- **가로 스크롤 애니메이션 악보 & 인캔버스 편집:** 고정 기준선 흐름 / 커서 패닝 / 전체 마디 AlphaTab / `🧊 3D 손·지판` 뷰 전환 및 원클릭 점선 대체 프렛(고스트) 교정
- **9종 튜닝 프리셋 · 6줄 커스텀 · 멀티모달 자동 튜닝 감지:** `Standard`, `Drop D`, `Eb`, `D Standard`, `Drop C`, `DADGAD`, `Open D`, `Open G`, `FACGCE` + 저음역 변칙 튜닝(`60Hz` / 하이패스 `55Hz`) 대응
- **헤드리스(너트 잘림) & 멀티컷 샷별 추적:** 상현주/바디 끝이 화면 경계에 잘린 근접 샷은 12-TET 부분 샷 RANSAC(`partial_12tet=True`)으로 자동 위임
- **하드웨어 자동 전환 & 4종 내보내기:** `CUDA` → `DirectML` → `CPU` 자동 선택 및 `.gp5` / `MusicXML` / `PDF` / `MIDI` 내보내기

---

## 정량 벤치마크 결과 (실제 기타 영상 4종)

| 영상 | 지판 검출률 | `nut` 방향 정확도 | 왼손-지판 정렬률 | `span12_cv` (길이 변동) | `thick_cv` (두께 변동) | 프레임 점프율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `asturias` (클래식, 어두운 무대) | 100.0% | 100.0% | 100.0% | **0.0%** | **0.0%** | **0.0%** |
| `romanza` (클래식, 근접 샷) | 100.0% | 100.0% | 100.0% | **0.0%** | **0.0%** | **0.0%** |
| `malbrook` (클래식, 슬롯형 헤드스톡) | 100.0% | 100.0% | 100.0% | **0.0%** | **0.0%** | **0.0%** |
| `fast_solo` (일렉, 흰색 스트라토캐스터) | 100.0% | 100.0% | **88.1%** *(이전 2.4%)* | **0.0%** | **0.0%** | **1.6%** *(이전 2.7%)* |

---

## 시스템 요구 사항 (최소 사양 및 권장 사양)

| 항목 | 최소 사양 (CPU 전용 구동 가능) | 권장 사양 (쾌적한 실사용 · 반주 분리 포함) |
| --- | --- | --- |
| **운영체제** | Windows 10 / 11 (64-bit) | Windows 10 / 11 (64-bit) |
| **CPU** | 4코어 8스레드 이상 (Intel i5 10세대 / Ryzen 5 3600 급) | **6~8코어 이상** (Intel i5 12세대+ / Ryzen 5 5600X+) |
| **RAM** | **8 GB** *(Demucs 반주 분리 미사용 시)* | **16 GB 이상** *(Demucs 반주 분리 및 긴 영상 분석 시 안정적)* |
| **그래픽카드 (GPU)** | 내장 그래픽 (Intel UHD / Iris Xe, AMD Radeon Graphics — WebGL2 지원) | **NVIDIA RTX 3050 / GTX 1660 이상 (VRAM 4~6 GB+)**<br>*(AMD/Intel 외장 GPU는 DirectML 가속 지원)* |
| **저장공간** | SSD 여유 공간 **10 GB 이상** | NVMe SSD 여유 공간 **15~20 GB 이상** |
| **브라우저** | Chrome / Edge 최신 버전 (WebGL2 필수) | Chrome / Edge 최신 버전 (하드웨어 가속 ON) |

> **용량 참고:** PyTorch CUDA + Ultralytics + Demucs 등 가상환경 패키지 설치 자체가 약 **6~7 GB**, 비전/오디오 모델 가중치가 약 **200 MB**를 차지합니다.

### 기능별 부하 및 체감 속도 (1분 분량 영상 기준)
- **일반 솔로 기타 채보 (`Demucs 반주 분리 OFF`):** YOLO 지판 모델이 경량(Nano 급, 추론 시 VRAM **1 GB 미만**, 파인튜닝 시에도 실측 **약 0.82 GB VRAM**)이라 사양이 높지 않습니다. NVIDIA GPU에서는 약 **15~35초**, CPU 전용 환경에서는 약 **1~2분** 내외로 분석됩니다.
- **`Demucs 반주 분리 ON` (드럼·베이스 MR이 섞인 원곡):** 전체 파이프라인 중 가장 무거운 작업입니다. VRAM 4 GB+ NVIDIA GPU에서는 수십 초 내 분리되지만, CPU 전용(RAM 8 GB 이하)에서는 3~5분 이상 소요되거나 메모리가 부족할 수 있어 **RAM 16 GB + NVIDIA GPU(VRAM 4 GB+)** 조합을 권장합니다.
- **3D 손·지판 뷰어 (WebGL2):** 폴리곤 수가 최적화되어 있어 최근 4~5년 내 노트북 내장 그래픽(Iris Xe / Radeon 680M 등)에서도 60fps로 동작하며 외장 GPU에서는 부하가 거의 없습니다.

---

## 처음 설치하기 (Windows)
> 사전 요구 사항: Python 3.11+ 및 `ffmpeg` (`PATH` 등록)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe scripts\install_deps.py
.\.venv\Scripts\python.exe scripts\setup_assets.py
```

`scripts/setup_assets.py`는 아래 오픈웨이트 모델 및 프런트엔드 에셋을 자동으로 내려받습니다(`backend/models/*.pt`, `*.onnx`는 `.gitignore` 처리):
- MediaPipe `hand_landmarker.task`, `pose_landmarker_lite.task`
- `CLIPSeg` ONNX (`clipseg_rd64_quantized.onnx` + vocab/merges)
- YOLO 기타/지판 모델 (`Guitar-Detection.pt`, `Neck-Keypoints.pt`, `Neck-OBB.pt`)
- `AlphaTab` 프런트엔드 번들 (`frontend/vendor/alphatab/`)

## 실행 방법
1. `Run_GuitarVisionTab.bat` 더블클릭 (또는 터미널에서 실행)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8765
```
2. 브라우저에서 `http://127.0.0.1:8765` 접속

## YOLO-Pose 지판 모델 파인튜닝 (선택)
사용자 `4점 보정` 샘플(`backend/data/user_calibration/`)이 쌓이거나 별도 실제 기타 영상이 있을 때 아래 스크립트로 파인튜닝하여 `backend/models/yolo_neck_kp_finetuned.pt`를 갱신할 수 있습니다:
```powershell
# 데이터셋 + 라벨 검수 시트만 먼저 생성
.\.venv\Scripts\python.exe scripts\finetune_yolo_neck_pose.py --build-only
# CUDA 파인튜닝 실행 및 배포
.\.venv\Scripts\python.exe scripts\finetune_yolo_neck_pose.py --epochs 35 --batch 8 --device cuda:0
```

## 테스트 실행
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_e2e_pipeline.py -q
```
- 오디오-비전 융합, 변칙/커스텀 튜닝, 헤드리스/멀티컷 추적, 2-Pass 강체 스무딩, 양방향 수동 보정, 지판 끝 클리핑(`max_u_end`), 물리 종횡비/헤드스톡 배제, 능동 학습 샘플 자동 저장 등 **전체 16개 E2E·단위 테스트**가 포함되어 있습니다.

---

## 디렉터리 구조
```text
guitar-vision-tab/
├── backend/
│   ├── api/server.py              # FastAPI 서버 및 4점 보정 능동 학습 샘플 자동 저장
│   └── core/
│       ├── audio_analyzer.py      # 음색 분류, Basic Pitch, 주법/코드 분석
│       ├── vision_neural.py       # CLIPSeg ONNX, MediaPipe Pose, YOLO-Pose/OBB 앙상블
│       ├── vision_fretboard.py    # 경계 제약, 12-TET 보정, 지판 끝 클리핑, 2-Pass RTS 추적
│       ├── vision_hands.py        # 양손 관절 추적 및 역할 판별
│       ├── fusion_inference.py    # 5계층 Viterbi 오디오-비전 융합 & 결측 구간 유추
│       ├── preflight_scanner.py   # 사전 가시성/변칙 튜닝 진단 스캔
│       └── exporter.py            # .gp5 / MusicXML / PDF / MIDI 내보내기
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/
│       ├── SyncTabViewer.js       # 가로 스크롤 악보, AlphaTab, 3D 탭 통합 뷰어
│       ├── SyncVideoPlayer.js     # AI 오버레이 & 3단계 스마트 기타 확대 플레이어
│       ├── Fretboard3DHand.js     # WebGL2 오른손잡이 3D 기타 & 불투명 손 모델
│       └── MiniFretboard.js       # 우측 보조 지판 (3D 손 / 2D 미니 전환)
├── scripts/
│   ├── install_deps.py            # GPU/CPU 자동 감지 의존성 설치 (cu130 torchvision 포함)
│   ├── setup_assets.py            # 사전학습 비전 모델 및 AlphaTab 다운로드
│   ├── finetune_yolo_neck_pose.py # 실제 기타 이미지 + 사용자 보정 YOLO-Pose 파인튜닝
│   └── train_fretboard_kp_model.py
├── docs/showcases/                # 비교/쇼케이스 MP4, README 프리뷰 GIF, 검증 PNG
└── tests/test_e2e_pipeline.py     # 전체 16개 E2E·단위 테스트
```

---

## 오픈소스 모델 및 시연 영상 출처 (Credits & Licenses)

### 오픈소스 모델 및 라이브러리
- **YOLO 기타/지판 사전학습 가중치:** [MaksymMaryniuk/Guitar-Analyzer](https://github.com/MaksymMaryniuk/Guitar-Analyzer) ([MIT License](https://github.com/MaksymMaryniuk/Guitar-Analyzer/blob/master/LICENSE) — `Guitar-Detection.pt`, `Neck-Keypoints.pt`, `Neck-OBB.pt`)
- **멀티모달/오디오/표기 오픈소스:** `CLIPSeg (Xenova/clipseg-rd64-refined)`, `MediaPipe Hand/Pose Landmarker`, `Spotify Basic Pitch`, `Meta Demucs`, `AlphaTab`

### 시연 영상 출처 · 라이선스 · 변경 고지 (TASL)

본 저장소의 `docs/showcases/`에 포함된 시연 영상·GIF·검증 이미지는 아래의 퍼블릭 도메인 및 크리에이티브 커먼즈(CC BY 3.0 / 4.0) 원본 자료를 기반으로 제작되었습니다.

1. **`20091104 Sharon Isbin - Isaac Albéniz's Asturias.ogv`**
   - **사용 파일:** `showcase_v2_acoustic_asturias_pd.mp4`, `compare_v1_vs_v2_asturias.mp4`, `preview_compare_asturias.gif`
   - **저작자 / 연주 / 원곡:** 영상 촬영 White House (미국 연방정부 공식 기록물) · 연주 Sharon Isbin · 작곡 Isaac Albéniz (1860–1909) · 기타 편곡 Francisco Tárrega (1852–1909)
   - **원본 출처:** https://commons.wikimedia.org/wiki/File:20091104_Sharon_Isbin_-_Isaac_Alb%C3%A9niz%27s_Asturias.ogv
   - **라이선스:** **Public Domain** (`PD-USGov` 미국 연방정부 저작물 17 U.S.C. § 105 + `PD-old-100` 원곡·편곡 사후 100년 경과)
   - **변경 사항 (Modification Notice):** 원본 영상에서 15초 구간(`312s~327s`)을 발췌하고, `GuitarVisionTab` 스튜디오 UI 화면, AI 지판 격자·양손 관절 추적 오버레이 및 전후 비교 레이아웃을 합성함.

2. **`Madame Sidney Pratten's Guitar.webm`** (수록곡: *Malbrook Fantasy*)
   - **사용 파일:** `showcase_v2_classical_malbrook_ccby3.mp4`, `yolo_pose_boundary_before_after.png`
   - **저작자 / 연주 / 원곡:** **St Cecilia's Hall: all things musical instruments** (St Cecilia's Hall: Concert Room & Music Museum, University of Edinburgh) · 연주 Tim Beattie · 작곡 Catharina Josepha Pratten / Madame Sidney Pratten (1824–1895, 원곡 Public Domain)
   - **원본 출처:** [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Madame_Sidney_Pratten%27s_Guitar.webm) / [원본 YouTube](https://www.youtube.com/watch?v=ly5EgGnOkGk)
   - **라이선스:** [Creative Commons Attribution 3.0 Unported (CC BY 3.0)](https://creativecommons.org/licenses/by/3.0/)
   - **변경 사항 (Modification Notice):** 원본 영상에서 15초 구간(`9s~24s`)을 발췌하여 리사이즈하고, `GuitarVisionTab` 스튜디오 UI 캡처 및 AI 지판 격자·양손 관절 추적 오버레이를 합성한 2차적 저작물임.

3. **`FAST GUITAR SOLO.webm`**
   - **사용 파일:** `showcase_v2_electric_solo_ccby4.mp4`, `compare_v1_vs_v2_electric_solo.mp4`, `preview_compare_electric_solo.gif`, `yolo_pose_boundary_before_after.png`
   - **저작자:** **Guitinst72** (Wikimedia Commons `User:Guitinst72`)
   - **원본 출처:** [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:FAST_GUITAR_SOLO.webm)
   - **라이선스:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
   - **변경 사항 (Modification Notice):** 원본 영상에서 15초 구간(`36s~51s`)을 발췌하여 리사이즈하고, `GuitarVisionTab` 스튜디오 UI 캡처, AI 지판 격자·양손 관절 추적 오버레이 및 전후 비교 분할 화면을 합성한 2차적 저작물임.

> **비보증 및 권리 고지 (Non-Endorsement & Rights Notice):** 위 시연 영상에 등장하는 어떠한 연주자·기관·원저작자도 본 소프트웨어(`GuitarVisionTab`)를 보증·후원·추천(Endorse)하지 않습니다. 모든 시연 자료는 오픈소스 기술 시연 및 알고리즘 정확도 검증 목적으로만 사용되었습니다. 혹시 제3자 권리(예: 배경 반주 등)와 관련된 문의 또는 삭제 요청이 있을 경우 GitHub Issue를 통해 알려주시면 즉시 확인 후 조치하겠습니다.
