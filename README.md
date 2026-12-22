# GuitarVisionTab — 오디오-비전 멀티모달 기타 연주법 자동 추출 스튜디오

통기타와 일렉기타 연주 영상(로컬 파일 또는 YouTube URL)을 분석해 **타브(TAB) 악보, 운지(손가락 번호/바레), 코드 네임, 오른손 스트로크 방향, 세부 주법(벤딩·비브라토·슬라이드·해머온/풀오프·팜뮤트)**을 추출하는 100% 무료 로컬 오픈소스 애플리케이션입니다.

## 주요 기능
- **가로 스크롤 애니메이션 악보 & 인캔버스 편집:** 좌측 대형 가로 타브 악보(고정 기준선 흐름 / 커서 패닝 / 전체 마디 AlphaTab 뷰)에서 음표 원형 숫자를 클릭하면 같은 세로선 다른 줄에 점선 대체 프렛(고스트)이 나타나 원클릭으로 운지를 교정할 수 있습니다.
- **실시간 연주 영상·보조 지판 미러링:** 우측 축소 동영상의 AI 지판·양손 관절 오버레이 및 0~12+ 프렛 보조 지판 GUI가 악보 재생 커서와 양방향으로 동기화됩니다(배속 `0.25x~1.25x`, 마디 구간 반복, 브라우저 타브 사운드 미리듣기 지원).
- **로컬 영상 & 유튜브 구간 지정 입력:** 로컬 동영상 업로드 및 YouTube URL 입력 시 원하는 구간(`시작 ~ 종료`, 예: `0:30` ~ `1:45`)만 잘라내어 빠르게 채보할 수 있습니다.
- **사전 가시성 & 변칙 튜닝 진단 경고창:** 본격적인 채보 전 샘플 프레임을 스캔해 지판/왼손/오른손 미노출, 컷 편집, 원곡 반주 혼입, 저음역 변칙 튜닝 여부를 먼저 안내하고 **유추 모드** 또는 **지판 4점 수동 보정** 선택을 제공합니다.
- **9종 튜닝 프리셋 · 6줄 커스텀 · 멀티모달 자동 튜닝 감지:** `Standard`, `Drop D`, `Eb`, `D Standard`, `Drop C`, `DADGAD`, `Open D`, `Open G`, `FACGCE` 및 6줄 개별 커스텀 튜닝을 지원하며, `자동 감지` 모드에서는 영상 속 손가락 위치와 오디오 음높이를 대조해 변칙 튜닝을 역산합니다.
- **헤드리스(너트 잘림) & 멀티컷 샷별 추적:** 기타 헤드/너트가 잘린 클로즈업 샷에서도 12평균율 지수 간격 비율과 오디오-비전 정수 오프셋 역산(`partial_12tet`)으로 실제 프렛 번호를 복원하며, 컷 편집 시 샷(`shot_id`) 단위로 지판 좌표·방향·오프셋을 독립적으로 재추적합니다.
- **통기타 & 일렉기타 통합 분석:** 음색 자동 판별(Acoustic / Electric Clean / Electric High-Gain), 하이게인 배음 고스트 노트 억제 필터, 선택형 `Demucs` 반주 분리, 저음역 변칙 튜닝 대응(`60Hz` / 하이패스 `55Hz`)을 내장했습니다.
- **하드웨어 자동 전환 (GPU + CPU 호환):** `CUDA`(NVIDIA) → `DirectML`(AMD/Intel GPU) → `CPU` 순으로 자동 선택하며 `⚙ 분석 설정` 메뉴에서 수동 전환할 수 있습니다.
- **다중 포맷 내보내기:** Guitar Pro (`.gp5`), `MusicXML`(`<capo>` 지원), 벡터 `PDF` 악보, `MIDI`

## 처음 설치하기 (Windows)
> 사전 요구 사항: Python 3.11+ 및 `ffmpeg` (`PATH` 등록)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe scripts\install_deps.py
.\.venv\Scripts\python.exe scripts\setup_assets.py
```

## 실행 방법
1. `Run_GuitarVisionTab.bat` 더블클릭 (또는 터미널에서 실행)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.server:app --host 127.0.0.1 --port 8765
```
2. 브라우저에서 `http://127.0.0.1:8765` 접속

## 테스트 실행
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_e2e_pipeline.py -v
```
