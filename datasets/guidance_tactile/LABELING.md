# 보행 안내 데이터셋

`data/yolo_indo1`부터 `data/yolo_indo5`까지의 원본 사진 235장을 기존 train·val 구분대로 사용한다. 학습 데이터셋의 진입점은 `data.yaml`이다.

## 클래스와 좌표

- `0 tactile_directional`은 줄무늬가 보이는 선형 점자블록이다. 폴리곤은 타일 양쪽 가장자리를 따르고, 중심선은 보이는 타일의 가운데를 잇는다. 첫 타일부터 마지막 타일까지 표시하며, 맨홀이나 가림으로 구간이 끊어지면 나눈다.
- `1 tactile_warning`은 점형 경고 블록이다. 보이는 점형 구간의 외곽을 표시한다.
- `2 crosswalk`는 횡단보도, `3 streetlight`는 가로등이다. `20261112_135734(0)`의 기준에 맞춰 사각형 범위를 표시한다. YOLO 세그멘테이션 형식에는 사각형도 네 꼭짓점으로 적는다.
- 도로 황색선, 연석, 과속방지턱과 일반 보도 포장은 점자블록 라벨에서 제외한다.

`labels/`에는 이미지별 정규화 폴리곤을, `annotations.json`에는 같은 폴리곤과 선형 점자블록 중심선 좌표를 담았다. `review/`에서 보라색 중심선, 하늘색 점형 영역, 초록색 횡단보도, 주황색 가로등을 확인할 수 있다.

## 노트북 웹캠 테스트

Capstone 폴더에서 실행하면 `guidance_tactile.pt`를 사용한다.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" .\yolo11_webcam_test.py
```

화면 상단 중앙에는 `LAPTOP TEST MODE`를 표시한다. 가까운 선형 점자블록이 왼쪽에 있으면 왼쪽 상단이 켜지고 비프음이 한 번 난다. 오른쪽에 있으면 오른쪽 상단이 켜지고 두 번 난다. 가운데에 맞았거나 선형 점자블록을 찾지 못하면 조용히 유지한다. `q` 또는 Esc로 종료한다.

`--beep-test left`와 `--beep-test right`로 카메라 없이 소리를 재생할 수 있다. `--source`에 사진이나 동영상 경로를 넣어 안내 화면을 확인할 수 있다.

## 라즈베리파이 부저

`gpiozero`가 설치된 라즈베리파이에서 능동 부저를 연결한 BCM 핀 번호를 지정한다. 아래의 18은 예시다. 모듈이 active-low 방식이면 `--buzzer-active-low`를 추가한다. [GPIO Zero 부저 문서](https://gpiozero.readthedocs.io/en/stable/api_output.html#buzzer)

```bash
python3 yolo11_webcam_test.py --buzzer-pin 18
```
