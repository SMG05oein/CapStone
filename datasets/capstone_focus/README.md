# Capstone Focus Dataset

목표 클래스: `braille_block`, `person`, `bicycle`, `motorcycle`, `kickboard`, `street_lamp`

## 학교 영상 → 데이터셋 (자동 초안)

1. `raw_videos/` 에 캠퍼스 보행 영상 넣기  
2. 실행:

```powershell
py -3.12 video_to_dataset.py
```

자동으로 하는 것:
- 영상에서 프레임 샘플링 (기본 15프레임마다 1장)
- YOLO로 person / bicycle / motorcycle 예비 라벨
- HSV로 점자블록 **라인 → seg 폴리곤** 예비 라벨
- `images/`, `labels/`, `auto_previews/` 저장

**못 하는 것 (Cursor/GPT도 동일):**
- 킥보드·가로등 완벽한 자동 라벨
- 점자블록 오탐(연석/잔디) 완전 제거
- 학습용 **최종** 라벨 품질 보장  

→ `auto_previews/` 보고 틀린 라벨만 고친 뒤 학습하는 흐름이 맞음.

## 라벨 규칙 (수동 수정 시)

| 클래스 | 권장 형식 | 메모 |
|--------|-----------|------|
| braille_block | **seg polygon** | 노란 띠를 **따라** 칠하기. 큰 네모 X |
| 나머지 | bbox/seg | 객체 단위 |

## 학습

```powershell
yolo segment train data=datasets/capstone_focus/data.yaml model=yolo11n-seg.pt epochs=100 imgsz=640
```

## 웹캠 한 장씩 수집

```powershell
py -3.12 capture_dataset.py
```
