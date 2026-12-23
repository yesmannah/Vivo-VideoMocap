# Vivo VideoMocap: 영상 → 3D 모션 (몸 + 손가락)

[English](README.md)

일반 영상 1개(휴대폰 영상도 OK)로 한 명 또는 최대 10명의 전신과 손가락 모션을 추출해서, 원본 영상 옆에 3D로 보여주고 FBX/BVH로 내보내요.

> [!IMPORTANT]
> **비상업적 용도로만 쓸 수 있어요.** 프로그램 자체 코드는 GPL-3.0이지만, 실행하는 AI 모델(GVHMR, WiLoR)과 몸/손 모델(SMPL-X, MANO)이 모두 **비상업적 연구용** 라이선스예요. 그래서 이 프로그램으로 만든 모션은 각 모델의 상업 라이선스를 따로 받지 않는 한 상업 작업에 쓸 수 없어요. 자세한 내용은 [THIRD_PARTY.md](THIRD_PARTY.md).

```
영상 ─┬─ GVHMR  : 몸 포즈 + 월드 궤적 (SMPL-X)
      ├─ WiLoR  : 양손 포즈 (MANO)  ← GVHMR 손목 위치로 좌/우 손 매칭
      └─ 합치기 : 팔을 영상의 2D 관절에 맞춤 → SMPL-X 몸 + 손목 + 손가락 → 이상치 제거 → 빈 구간 보간 → 시간축 스무딩
           → 정리 (Lissom Motion Refine: 튐 제거, 가려진 팔 잇기, 떨림 필터, 발 고정. 뼈 길이와 손가락은 그대로)
           → 디딘 발로 바닥 맞추기 → 3D 뷰 → BVH → FBX (Blender)
```

## 필요한 것
- Windows 10/11 64비트
- NVIDIA 그래픽카드, 비디오 메모리 8GB 이상 (RTX 20 시리즈 이상), 최신 드라이버
- 디스크 여유 공간 약 20GB
- SMPL-X, MANO 사이트 무료 가입 (아래 3번)

RTX 5060 Ti 기준으로 한 명이 나오는 10초 영상은 1분 남짓, 30초 영상은 약 2분 30초 걸리고, 사람이 늘면 그만큼 더 걸려요.

## 설치
1. [Releases](https://github.com/yesmannah/Vivo-VideoMocap/releases/latest)에서 `Vivo-VideoMocap-<버전>-win64.zip`을 받아서, **띄어쓰기와 한글이 없는 짧은 경로**에 풀어요. 예: `C:\Vivo-VideoMocap`, `D:\Tools\Vivo-VideoMocap`
2. **`Setup Engine.bat`** 를 더블클릭해요. AI 실행에 필요한 것(Python 3.10, CUDA용 PyTorch, GVHMR/WiLoR 원본 코드와 가중치, ffmpeg, Blender가 없으면 휴대용 Blender)을 그 폴더 안에만 설치해요. 약 8GB를 받고 20~40분 걸려요. 다시 실행해도 괜찮고, 끝난 단계는 건너뛰어요.
3. SMPL-X와 MANO 모델은 무료지만 가입이 필요하고, 라이선스상 다른 사람이 대신 배포할 수 없어요.
   - SMPL-X: [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) → Download → *Download SMPL-X v1.1 (NPZ+PKL, 830 MB)*
   - MANO: [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) → Download → *Models & Code* (`mano_v1_2.zip`)

   받은 zip 두 개를 그대로 `models` 폴더에 넣고 **`Setup Engine.bat`** 를 한 번 더 실행해요.
4. **`Vivo VideoMocap.exe`** 를 실행해요. 왼쪽 **Engine** 항목에 `Engine ready`가 나오거나, 아직 빠진 게 뭔지 알려줘요.

## 프로그램 (Vivo VideoMocap)

![Vivo VideoMocap](docs/preview.png)

`Vivo VideoMocap.exe`를 실행해요.

1. 영상을 창에 끌어다 놓거나 **Open Video**를 눌러요.
2. 긴 영상은 **Range**(Only part of the video)를 켜고 `Start`/`End`를 넣거나, 재생바를 원하는 곳에 두고 **Set to Playhead**를 눌러 필요한 부분만 잡아요. 그 부분이 `<영상>_<시작>-<끝>` 이름의 별도 테이크가 되고, 길이에 비례해서 빨라져요.
3. 왼쪽 **Extraction**에서 설정해요.
   - **People to Track**: 몇 명을 잡을지 (1~10). 화면에 크게, 오래 보이는 사람부터 순서대로 잡아요. 한 명이 늘 때마다 몸/손 단계가 한 번씩 더 돌아요.
   - **Lens Focal Length**: 목록에서 촬영한 렌즈를 고르거나(폰 0.5x/1x/2x/3x/5x, 24/28/35/50/85mm 등) `Custom…`으로 직접 입력해요. 모르면 `Auto`.
   - **Feet on Floor**: 켜면(기본) 발을 딛는 순간마다 발을 바닥에 붙여서, 몸이 서서히 떠오르거나 가라앉는 현상을 없애요. 와이어 액션, 매달리기, 트램펄린처럼 땅을 거의 안 딛는 영상은 끄세요. 끄면 테이크 전체에 바닥 높이를 한 번만 맞춰요. 이미 추출한 테이크도 바꾸고 다시 누르면 마지막 단계만 몇 초 만에 다시 해요.
   - **Lying on Floor**: 켜면(기본) 고정된 카메라로 찍은 영상에서 쓰러지거나 누운 몸이 공중에 뜨지 않고 바닥에 놓여요. 서 있거나 걷는 동작과 카메라가 움직이는 영상은 바뀌지 않아요. 소파나 침대에 눕는 영상이면 끄세요.
   - **Clean Up (Lissom)**: Lissom Motion Refine을 찾으면 기본으로 켜져요. 딛고 선 발이 미끄러지지 않게 고정하고, 한 프레임 튐과 떨림을 없애요(뼈 길이와 손가락은 그대로). Lissom은 이 프로그램 폴더 옆에 있으면 저절로 찾고, 아니면 Engine > Lissom Folder에서 지정해요. 켜고 끌 때도 마지막 단계만 다시 해요.
4. **Extract Motion**: 몸(GVHMR) → 손(WiLoR) → 합치기/스무딩 → 정리(Lissom) → 3D 뷰 준비 → FBX/BVH 순서로 진행돼요. 진행률과 남은 시간(대략)이 왼쪽 아래에 나와요. 남은 시간은 추출할수록 이 PC 속도에 맞춰져요. 이미 끝난 단계는 건너뛰어요. 3D 뷰 준비 단계에서 발을 딛고 있는 순간마다 발이 바닥에 닿게 높이를 맞춰요(점프, 발 든 동작, 잠깐 매달린 동작은 그대로). 휴대폰 영상의 회전 표시도 반영해서 똑바로 추출해요.
5. 왼쪽은 **원본 영상**, 오른쪽은 **3D 뷰포트**이고, 아래 재생바 하나로 둘이 같이 움직여요.
   - 원본 영상 위 오버레이: `Mesh` / `Bones` / `Hand Points`(스무딩 전 손 검출점)를 각각 켜고 끌 수 있고, `Opacity`로 메쉬 투명도를 조절해요. `Video`를 끄면 검은 배경 위에 오버레이만 보여요.
   - 영상: 휠로 확대(커서 위치 기준), 드래그로 이동, 더블클릭으로 원래 크기. 손가락 확인할 때 유용해요.
   - 3D: 왼쪽 드래그 회전, 오른쪽 드래그 이동, 휠 줌, 더블클릭 리셋. `Trail`(골반 궤적), `Camera`(촬영 카메라 위치), `Follow`(켜면 카메라가 인물을 따라가요, 기본은 꺼짐). 툴바의 화면 구성 목록에서 1뷰 / 2뷰(좌우, 위아래) / 3뷰(왼쪽 크게, 위 크게, 세로 3칸) / 4뷰(2x2)를 골라요. 각 화면 왼쪽 아래 이름을 눌러 Perspective, Top, Bottom, Front, Back, Side로 바꿀 수 있고, 구성마다 고른 화면을 기억해요. 더블클릭하면 그 화면만 크게 봐요. 평면 화면은 드래그로 이동, 휠로 줌.
   - 재생바: ⏮ 처음 / ◀ 역재생 / ▶ 재생 / ⏭ 끝. 재생 중인 버튼을 다시 누르면 멈춰요. 한 프레임씩은 키보드 ← →. 타임라인 선을 클릭하면 그 위치로 바로 이동해요.
   - 여러 명이면 사람마다 색이 달라요. 화면 밖으로 나간 구간에는 그 사람을 숨겨요.
   - 단축키: Space 재생/정지, ←/→ 한 프레임, Home/End. Ctrl+Z는 왼쪽 설정 변경을 되돌리고, Ctrl+Shift+Z나 Ctrl+Y는 다시 실행해요(테이크와 파일은 제외).
   - **↺ Reset**: *Options Only*는 설정만 기본값으로, *Video and Take Only*는 열어 둔 영상·테이크만 닫기, *Everything*은 둘 다예요. 테이크와 영상 파일은 지워지지 않아요.
6. **Smoothing**: `Default`(추천), `Smooth`(더 차분하게), `Detailed`(빠르고 작은 움직임까지) 중에서 고르거나, `Custom`으로 값을 직접 바꿔요. 바꾼 뒤 **Re-apply Smoothing**을 누르면 합치기 단계부터 다시 계산해요.
7. **Export FBX / BVH**: 고른 폴더에 `<take>.fbx`, `<take>.bvh`를 저장해요. 2번째 사람부터는 `<take>_p2.fbx`처럼 번호가 붙고, 모두 3D 뷰와 같은 공간(서로의 위치 그대로)에 맞춰져 있어요.

**Takes** 목록: 추출한 결과가 쌓여요. 누르면 다시 보고, 추출 전인 영상은 맨 위에 주황색 `not extracted yet`으로 남아요. 지우려면 고르고 **Delete** 버튼(또는 Delete 키, 오른쪽 클릭 → `Delete Take…`)을 눌러요. 테이크 폴더는 휴지통으로 가고 원본 영상은 그대로예요.

프로그램은 가벼운 창(PySide6 + OpenGL)이고, AI 모델은 `engine\env`의 Python에서 따로 실행돼요. 엔진 위치는 자동으로 찾고, 못 찾으면 왼쪽 **Engine** 항목에서 지정하면 돼요.

## 명령줄 실행

```powershell
.\run_vivo.bat D:\clips\take01.mp4 --people 2 --f_mm 24
```

결과는 프로그램 폴더의 `outputs\<영상 이름>\` 폴더에 생겨요.

| 파일 | 내용 |
|---|---|
| `final_compare.mp4` | 원본과 오버레이를 나란히 놓은 영상 |
| `final_overlay.mp4` | 원본 위에 손가락까지 포함한 3D 메시를 겹친 영상 |
| `final_global.mp4` | 월드 좌표 시점 (바닥 포함) |
| `final_hands_kp.mp4` | (`--hand_kp` 옵션) WiLoR 손 검출 디버그 영상 |
| `<이름>.fbx` / `<이름>.bvh` | SMPL-X 스켈레톤 애니메이션 (몸 22 + 손가락 30 관절, Y-up, cm) |
| `smplx_result.npz` | SMPL-X 파라미터 원본 (월드 / 카메라 좌표) |
| `smplx_refined.npz`, `refine_report.json` | Lissom 정리를 거친 결과와 그 수치 (발 미끄러짐, 떨림, 발 접촉) |

### 옵션
- `--f_mm 24` : 촬영 렌즈의 35mm 환산 초점거리를 알면 넣어주세요. 정확도가 올라가요. (아이폰 1x는 약 24)
- `--people 2` : 잡을 사람 수 (기본 1)
- `--start 12.5 --end 20` : 영상의 이 구간만 (초)
- `--floor once` : 디딘 발 대신 테이크 전체에 바닥 높이를 한 번만 맞춤
- `--level off` : 누운 몸을 바닥에 맞추지 않고 GVHMR이 추정한 기울기를 그대로 씀
- `--no_render` : 오버레이 영상 렌더 생략
- `--hand_kp` : 손 검출 디버그 영상도 렌더
- `--force wilor` : 해당 단계부터 다시 실행 (`gvhmr`, `wilor`, `merge`, `refine`, `scene`, `render`, `export`)
- `--refine on` / `off` : Lissom Motion Refine으로 몸 모션 정리 (기본 `auto`: Lissom을 찾으면 켬)
  - `--lissom_dir D:\lissom` : Lissom 폴더 (기본: 이 프로그램 폴더 옆에서 찾거나 `VIVO_LISSOM_DIR`)
  - `--refine_args "--smooth_s 0.15"` : 정리 세부 조정 (`--smooth_s`, `--no_footlock`, `--no_adapt`, `--save_motion`)
- `--merge_args "--smooth_finger_sec 0.06"` : 합치기 단계 세부 조정
  - `--smooth_finger_sec` (기본 0.045) / `--smooth_wrist_sec` (기본 0.035) : 클수록 부드럽고 반응이 느려져요
  - `--min_conf` (기본 0.3) : 손 검출 신뢰도 기준
  - `--max_gap_sec` (기본 0.4) : 이보다 짧게 손이 안 보이면 보간, 길면 자연스러운 손 모양으로 전환
  - `--wrist_weight` (기본 1.0) : 0이면 GVHMR 손목, 1이면 WiLoR 손목 방향 사용

## 촬영 팁
- 4K 60fps 이상, 빠른 셔터(1/250 이상), 밝은 조명
- 인물이 화면을 크게 채우게, 손이 카메라를 향하도록
- 소매가 손목을 가리지 않는 옷

## 소스로 실행 / 빌드
- 엔진: `Setup Engine.bat` (위 설치와 같음)
- 창: `py -3.12 -m venv .venv` → `.venv\Scripts\python -m pip install -r requirements-app.txt` → `run_app.bat`
- exe 빌드: `powershell -ExecutionPolicy Bypass -File build_exe.ps1` (`-Shortcut`을 붙이면 바탕화면 바로가기도 만들어요)
- 배포 zip: `tools\make_release.ps1`
- pytorch3d 0.7.9 휠은 공식 소스에서 RTX 20~50 시리즈용으로 빌드해요 (`third_party_build\build_pytorch3d_wheel.bat`, setup.py에 MSVC 플래그만 추가).

## 라이선스
프로그램 자체 코드는 [GPL-3.0](LICENSE)이에요. 설치 때 받는 GVHMR, WiLoR와 직접 받는 SMPL-X, MANO는 모두 **비상업적 연구용** 라이선스예요. 자세한 내용은 [THIRD_PARTY.md](THIRD_PARTY.md).
