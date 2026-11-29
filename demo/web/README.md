# ToneMatch 페달 데모 (발표 영상용)

`demo_bundle_v1`의 결과를 실제 페달처럼 생긴 화면으로 보여 주는 정적 웹 페이지입니다.
노브는 찾은 값만큼 돌아가 있고(0% = 7시, 50% = 12시, 100% = 5시), 페달을 누르면 그 설정의 소리가 나옵니다.
새로 탐색하지는 않고, 미리 계산한 결과만 재생합니다. 직접 탐색은 Streamlit 앱(`demo/app.py`)에서 합니다.

## 실행

Python 3.10 이상만 있으면 됩니다. 추가 설치는 없습니다.

```powershell
python demo/web/serve.py --bundle <demo_bundle_v1 폴더>
```

- 브라우저가 자동으로 열립니다: http://127.0.0.1:8765/
- 번들 폴더는 공유 드라이브 `results/demo_bundle_v1`입니다 (약 490 MB). `results/demo_bundle_v1`에 두면 `--bundle` 없이도 찾습니다.
- 종료: 터미널에서 Ctrl+C
- 음원은 저작권 문제로 저장소에 올리지 않습니다. 코드만 커밋합니다.

## 화면 구성

| 영역 | 내용 |
|---|---|
| 왼쪽 목록 | 추천 시연 (`featured.json`) → 실제 곡 11곡 → 실물 페달 녹음 15개 |
| 위 | 목표 톤 이름, 실물 녹음이면 "정답 보기" (실물 페달 · 노브 위치 · 정답이 몇 위인지) |
| 가운데 | 비슷한 설정 3개: 페달 그림, 노브와 시계 위치, 앰프 크런치 |
| 아래 | 소리 고르기: 목표 톤 / 기타 원음 / 1위 페달 기본 노브 / 결과 / 결과 + EQ, 리버브 없음 · 약 · 강 |

- 소리를 바꿔도 재생 위치가 유지되어 바로 비교할 수 있습니다.
- 단축키: Space 재생 · 1–5 소리 · ← → 순위 · R 리버브 · F 녹화 모드 (목록 숨김)
- `?focus`를 붙여 열면 처음부터 녹화 모드입니다: http://127.0.0.1:8765/?focus

### 추천 예시 바꾸기

`demo/web/featured.json`의 `featured`에 폴더 이름(번들의 `separated/`, `isolated/` 아래 이름)을 원하는 순서로 적고 새로고침하면 됩니다.
`titles`는 화면 표시 이름을 덮어씁니다.

현재 추천 예시와 고른 이유 (개선 수치는 `outputs/stylematch/step3_intro_v1` 독립 지표, 7종 기본 노브 대비):

| 순서 | 예시 | 이유 |
|---|---|---|
| 1 | Ibanez TS808DX · Drive 9 Tone 12 Level 12 (실물 녹음, 앞부분에 같은 기타의 클린 연주 있음) | 정답이 있고 1위가 맞음. 슬라이드 4번의 TS808과 이어짐 |
| 2 | Green Day - When I Come Around | 독립 지표 개선이 큰 곡 (스펙트럼 −44%, 포화 −86%, 기본 노브 대비) |
| 3 | Black Sabbath - Paranoid | 잘 알려진 곡, 개선 폭 큼 (스펙트럼 −45%, 포화 −65%) |

## 영상 녹화 (Windows Game Bar)

1. **소리 확인:** 스피커나 이어폰으로 페이지 소리가 나는지 확인합니다. 녹화에는 마이크를 끕니다.
2. **창 준비:** Chrome을 최대화하고 `http://127.0.0.1:8765/?focus#ibanez_ts808dx_drive_9_tone_12_level_12`로 엽니다. F11로 전체 화면으로 하면 주소창도 숨겨집니다.
3. **녹화 시작:** Chrome 창을 한 번 클릭한 뒤 `Win + Alt + R`을 누릅니다.
   - 처음이면 `Win + G` → 설정 → 캡처에서 "오디오: 게임만"(또는 모두)인지, 마이크가 꺼져 있는지 확인합니다.
4. **녹화 끝:** 다시 `Win + Alt + R`을 누릅니다. 파일은 `동영상\캡처` 폴더에 mp4로 저장됩니다.
5. **슬라이드에 넣기:** PowerPoint 19번에서 삽입 → 비디오 → 이 디바이스로 넣습니다.

### 녹화 순서 (약 2분 30초)

각 소리는 2–3번 반복될 때까지 들려준 뒤 넘어갑니다. 반복 재생이 켜져 있습니다.

| 시간 | 화면 | 조작 |
|---|---|---|
| 0:00 | TS808 실물 녹음 | `1` 목표 톤 재생 |
| 0:12 | | `2` 기타 원음 → 원재료가 깨끗한 연주임을 보여 줌 |
| 0:22 | | `4` 결과 (1위 TS808): 노브 위치가 화면에 보임 |
| 0:35 | | `1` ↔ `4`를 한 번 더 번갈아 비교 |
| 0:45 | | "정답 보기" 클릭 → 실물 페달 · 노브 · "정답 페달이 1위" |
| 0:55 | | 2위, 3위 페달을 눌러 비슷한 설정 3개를 보여 줌 |
| 1:05 | Green Day 곡 (F로 목록 → 선택 → F) | `1` 목표 톤 |
| 1:15 | | `3` 1위 페달 기본 노브 → `4` 결과: 노브를 찾은 효과 |
| 1:30 | | `5` 결과 + EQ: 녹음 밝기를 맞추면 더 가까워짐 |
| 1:42 | | `R`로 리버브 약 → 강 (공간감은 듣고 고르는 옵션) |
| 1:55 | Black Sabbath 곡 | `1` 목표 → `4` 결과 → `5` + EQ |
| 2:25 | | 끝 |

## 목표 구간 · 기타 원음 바꾸기 (`custom_dry.py`)

VST 렌더링이 필요한 명령은 프로젝트 가상환경 python으로 실행합니다 (MultiDrive PRO가 동작해야 함).

```powershell
# 목표를 곡 · 녹음의 앞부분 10초로 (VST 불필요, 이미 적용됨 — 기존 목표는 target_mid.wav)
.venv-cnn\Scripts\python.exe demo/web/custom_dry.py targets --bundle outputs/stylematch/demo_bundle_v1

# 실물 녹음 11개: 녹음 앞부분의 클린 연주(같은 기타 · 같은 연주자)를 원음으로 다시 탐색 → dry_clean/
.venv-cnn\Scripts\python.exe demo/web/custom_dry.py clean --bundle outputs/stylematch/demo_bundle_v1

# 아무 클린 기타 wav로 한 샘플 다시 만들기 (기본: 찾은 설정 그대로 적용, --search: 이 원음으로 다시 탐색)
.venv-cnn\Scripts\python.exe demo/web/custom_dry.py render --bundle outputs/stylematch/demo_bundle_v1 `
    --sample separated/green_day_when_i_come_around --dry 내연주.wav --name mine --label "직접 친 인트로" --search
```

- 페이지의 **+ 내 원음 올리기**도 같은 일을 합니다 (서버가 `.venv-cnn` python으로 실행). "이 원음으로 다시 찾기"를 켜면 `--search`.
- 만든 원음은 **기타 원음** 줄에 버튼으로 생기고, 샘플을 열면 따로 만든 원음이 먼저 선택됩니다.
- 실제 곡의 원래 dry(DI) 녹음은 공개된 것이 없습니다. 같은 리프를 클린으로 직접 녹음해 올리는 것이 가장 확실합니다 (오디오 인터페이스 DI, 앰프 · 이펙터 끔, 10초 안팎).
