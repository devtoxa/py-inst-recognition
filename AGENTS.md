# AGENTS.md

## 프로젝트 개요

마이크 입력을 실시간으로 분석해 **피치(MIDI 노트)** 와 **악기 종류**를 인식하고, 그 결과를
MIDI 롱노트 폭포수(waterfall) 형태로 시각화하는 데스크톱 앱입니다.

- 언어: Python 3.12
- 구성: 단일 파일 `main.py` (약 635줄). 패키지/모듈 구조 없음.
- GUI: Tkinter + matplotlib(`FigureCanvasTkAgg`)
- 오디오: `sounddevice`
- 신호처리/수치: `numpy`

## 실행 방법

```powershell
pip install numpy sounddevice matplotlib
python main.py
```

`main.py`를 실행하면 두 단계의 창이 순서대로 열립니다.

1. `DeviceSelectApp` — 입력(마이크)/출력(스피커) 장치와 샘플레이트 선택
2. `MidiWaterfallApp` — 실시간 피치·악기 인식 및 폭포수 시각화 (장치 선택 완료 시)

오디오 장치가 없는 환경(CI, 헤드리스 서버)에서는 실행 즉시 오류가 나므로, 검증은
`python -m py_compile main.py` 같은 문법 검사 위주로 수행합니다.

## 코드 구조 (`main.py`)

파일은 아래 순서로 구성되어 있으며, 이 순서와 섹션 주석 스타일을 유지합니다.

| 위치 | 구성 요소 | 역할 |
| --- | --- | --- |
| 상단 | `hz_to_midi(hz)` | 주파수 → (MIDI 번호, 노트 이름). 0 이하 입력은 `(0, "None")` |
| 상단 | `PitchDetectorModel` | YIN 알고리즘 기반 피치 검출. 16Hz~4200Hz(C0~C8) 범위 |
| 상단 | `InstrumentClassifierModel` | 신호를 `Silence`(0) / `Kick Drum`(1) / `피아노 계열`(2) / `보컬 계열`(3)로 분류 |
| 중단 | `DeviceSelectApp` | 1단계 장치 선택 GUI. 선택 결과를 속성으로 보관 |
| 하단 | `MidiWaterfallApp` | 2단계 시각화 GUI. 오디오 콜백 + 40ms 주기 렌더링 루프 |
| 맨 아래 | `if __name__ == "__main__":` | 1단계 → 2단계 순차 실행 |

### 핵심 동작 규칙

- **악기 코드 ↔ 색상 ↔ 레이블은 인덱스로 강하게 결합되어 있습니다.**
  `InstrumentClassifierModel.instruments`, `MidiWaterfallApp.inst_colors`, 라디오 버튼의
  `value`, `ListedColormap`의 `vmin`/`vmax`(0~3)가 모두 같은 순서를 가정합니다.
  악기 종류를 추가/변경할 때는 **이 네 곳을 함께** 수정하세요.
- 피치 검출은 `buffer_size=4096` 고정, `stream.blocksize`도 동일 값을 사용합니다.
- `audio_callback`은 사운드 장치 스레드에서 실행됩니다. 여기서는 상태 갱신만 하고
  matplotlib/Tk 위젯을 직접 건드리지 마세요. 모든 UI 갱신은 `update_plot()`에서 합니다.
- 롱노트 유지 로직은 `update_plot()`에 있습니다. 최근 3프레임 중앙값 필터(`pitch_history`)와
  `max_drop_frames=4` 드롭아웃 보정으로 짧은 무음에도 노트를 유지합니다.
- `is_closing` 플래그로 종료 중 콜백/렌더 루프의 재진입을 막습니다. 종료 경로를 수정할 때
  이 플래그와 `stream.stop()/close()` 순서를 유지하세요.
- 샘플레이트 선택은 `44100/48000/96000` 세 값만 지원하며, 콤보박스 문자열에서 값을 파싱합니다.
- 주석과 사용자에게 보이는 문자열은 한국어입니다. 새 주석/UI 텍스트도 한국어로 작성하세요.

## 코드 스타일

- 표준 라이브러리 → 서드파티 → 로컬 순서로 import, 그룹당 빈 줄 1개.
- PEP 8 준수. 줄 길이는 대체로 79~88자, 긴 표현은 괄호로 감싸 줄바꿈.
- 클래스/함수는 `snake_case`, 클래스는 `PascalCase`.
- 각 클래스/함수 위에는 `# --- 설명 ---` 형태의 구분 주석을 둡니다.
- 타입 힌트와 docstring은 거의 쓰지 않습니다. 기존 스타일을 따르세요.

## 변경 시 유의사항

- 새 기능은 기존 2클래스 GUI 구조를 크게 깨지 않는 선에서 추가합니다.
  별도 모듈 분리가 필요하면 먼저 사용자와 상의하세요.
- 의존성을 추가하면 이 문서의 "실행 방법"과 `pip install` 목록도 갱신하세요.
- GUI/오디오 관련 변경은 실제 오디오 장치가 필요하므로, 가능하면 사용자가 직접 실행해
  확인할 수 있도록 변경 요약과 확인 절차를 함께 안내하세요.
- `main.py` 이외의 파일은 현재 없습니다. 테스트 프레임워크, 린터 설정, CI가 없으므로
  새로운 도구를 도입할 때는 사용자 확인을 받으세요.

## 커밋

- 커밋 메시지는 간결한 명령형/서술형 한 줄 (예: `init`, `롱노트 유지 로직 개선`).
