# 손목 진동 기반 보행 보조 시스템 (Walking Aid System)

라즈베리파이와 젯슨나노 엣지 디바이스를 연동하여 전방 카메라의 YOLO AI 객체 감지를 통해 보행 장애물을 실시간 인지하고, 손목 진동 피드백으로 시각장애인 및 보행 약자에게 위험을 알려주는 보행 보조 시스템입니다.

---

## 1. 시스템 아키텍처

```
+--------------------------------------------------------------------------+
|                        엣지 디바이스 (Jetson Nano)                       |
|  +--------------------+      +--------------------+      +-------------+ |
|  | 카메라 (USB / CSI) | ---> | YOLOv8 모델 추론   | ---> | 상태 머신 & | |
|  | 실시간 영상 획득   |      | 전방 장애물 감지   |      | 타게팅 관리 | |
|  +--------------------+      +--------------------+      +------+------+ |
+-----------------------------------------------------------------|--------+
                                                                  | HTTP POST /api/v1/alerts
                                                                  v
+--------------------------------------------------------------------------+
|                       백엔드 서버 (Raspberry Pi)                         |
|  +--------------------+      +--------------------+      +-------------+ |
|  | FastAPI ASGI       | ---> | 안전 워치독 제어기 | ---> | 손목 진동   | |
|  | REST API 엔드포인트|      | 상태 검증 및 타임아웃|      | 모터 구동   | |
|  +--------------------+      +--------------------+      +-------------+ |
+--------------------------------------------------------------------------+
```

---

## 2. 기술 스펙 (Technical Specifications)

### 2.1 하드웨어 사양
| 구분 | 디바이스 | 역할 및 상세 스펙 |
| :--- | :--- | :--- |
| **엣지 디바이스** | NVIDIA Jetson Nano | 128코어 NVIDIA Maxwell GPU, Quad-core ARM Cortex-A57 @ 1.43 GHz, 4GB 64-bit LPDDR4 |
| **영상 센서** | USB 웹캠 / CSI 카메라 | 720p / 1080p @ 30fps 실시간 영상 스트림 |
| **백엔드 서버** | Raspberry Pi 4B / 5 | Quad-core ARM Cortex-A72 / A76, 4GB+ RAM, Raspberry Pi OS (64-bit) |
| **진동 액추에이터** | ERM / LRA 진동 모터 | 손목 밴드형 진동 모듈 (NPN 트랜지스터/MOSFET을 거쳐 라즈베리파이 GPIO on/off 제어) |

### 2.2 소프트웨어 스택
- **엣지 (Edge)**:
  - 언어: `Python 3.8+`
  - 객체 감지 AI: `Ultralytics YOLO11 Small (yolo11s.pt)` (옵션: yolov8n.pt, yolov8s.pt 지원)
  - 비전 처리: `OpenCV (opencv-python >= 4.8.0)`
  - 네트워크 클라이언트: `Requests (requests >= 2.31.0)`
  - 점자블록 방향 안내: `datasets/guidance_tactile/weights/guidance_tactile.pt` (저장소에 없음. 파일이 없으면 방향 안내만 꺼짐)
- **백엔드 (Back)**:
  - 프레임워크: `FastAPI (fastapi >= 0.100.0)`
  - 비동기 서버: `Uvicorn (uvicorn >= 0.23.0)`
  - 데이터 유효성 검증: `Pydantic v2 (pydantic >= 2.0.0)`
  - 하드웨어 핀 제어: `gpiozero` (환경변수 `VIBRATION_PIN` 설정 시)

---

## 3. 통신 프로토콜 및 REST API 규격

엣지와 백엔드 서버는 로컬 무선 네트워크 환경에서 RESTful HTTP 통신을 수행합니다.

### 3.1 장애물 경보 전송 엔드포인트 (`POST /api/v1/alerts`)
엣지는 감지 상태나 방향이 바뀔 때 이벤트를 보내고, 장애물 추적 중이거나 방향 안내가 있는 동안에는 0.5초마다 다시 보냅니다(전송 실패 재시도 겸용).

**요청 본문 (Request Body - `application/json`):**
```json
{
  "device_id": "jetson_nano_01",
  "timestamp": 1729580400.123,
  "status": "ALERT",
  "obstacle_type": "chair",
  "confidence": 0.88,
  "distance_level": "DANGER",
  "detail": "Target detected in hazard zone",
  "direction": "LEFT"
}
```

- `status` (감지 상태):
  - `ALERT`: 위험 영역 내 객체 감지. 장애물 진동 패턴을 재생합니다.
  - `TRACKING_LOST`: 장애물이 프레임에서 순간적으로 유실됨. 진행 중인 5초 진동을 마친 뒤 멈춥니다.
  - `CLEAR`: 전방에 장애물이 완전히 사라짐. 진행 중인 5초 진동은 마친 뒤 멈춥니다.
- `distance_level` (위험도 수준):
  - `INFO`, `WARNING`, `DANGER`, `CRITICAL` (현재 진동 패턴에는 영향 없음)
- `direction` (선택): `LEFT`, `RIGHT`, 없으면 `null`. 화면 속 점자블록이 중앙에서 벗어난 쪽입니다.

**진동 패턴** (신호가 유지되는 동안 반복, 장애물이 방향보다 우선):

| 상황 | 조건 | 패턴 |
| :--- | :--- | :--- |
| 장애물 | `status`가 `ALERT` | 5초 진동, 1초 휴식 |
| 왼쪽 | `ALERT`가 아니고 `direction`이 `LEFT` | 1초 진동, 0.5초 휴식 |
| 오른쪽 | `ALERT`가 아니고 `direction`이 `RIGHT` | 0.4초 진동, 0.2초 끊김, 0.4초 진동, 0.5초 휴식 |
| 정지 | 그 외 | 진동 없음 |

**응답 본문 (Response - `200 OK`):**
```json
{
  "success": true,
  "action": "vibration_triggered",
  "level": "DANGER"
}
```

### 3.2 헬스체크 및 진동 상태 조회 (`GET /api/v1/health`)
서버 가동 상태 및 현재 진동 모터의 동작 여부를 조회합니다.

**응답 본문 (Response - `200 OK`):**
```json
{
  "status": "ok",
  "service": "walking-aid-backend",
  "vibration": {
    "is_active": true,
    "pattern": "OBSTACLE",
    "is_on": true,
    "last_update_time": 1729580400.123
  },
  "last_alert": {
    "status": "ALERT",
    "obstacle_type": "chair",
    "direction": null,
    "received_at": 1729580400.123,
    "age": 0.4
  }
}
```

`last_alert`는 마지막으로 받은 신호이며, 받은 적이 없으면 `null`입니다. `age`는 수신 후 지난 초입니다.

### 상태 웹 화면 (`GET /`)
`http://<라즈베리파이_IP>:8000/`에 접속하면 진동 패턴, 부저 켜짐 여부, 감지 상태를 0.5초마다 갱신해 보여줍니다. 부저 소리 끄기/켜기 버튼이 있습니다.

### 카메라 화면 (`POST /api/v1/frame`, `GET /api/v1/frame`)
엣지가 약 0.3초마다 인식 결과를 그린 JPEG를 보내고, 상태 웹 화면이 이를 보여줍니다. 최신 한 장만 메모리에 보관하며(1MB 이하), 3초가 지나면 404를 반환합니다. 로그인이 없으므로 같은 네트워크의 사용자는 영상을 볼 수 있습니다.

### 부저 소리 끄기/켜기 (`POST /api/v1/vibration/mute`)
`{"muted": true}`를 보내면 출력만 끄고 감지와 패턴 계산은 계속합니다. 상태 웹 화면의 버튼이 이 API를 씁니다. 서버가 재시작되면 다시 켜집니다. 모터를 연결한 경우 진동도 꺼지며, 로그인이 없으므로 시험용으로만 쓰세요.

### 카메라 다시 켜기 (`POST /api/v1/camera/restart`)
파이의 `camera_stream.py`를 끄고 `Edge/venv`로 다시 실행합니다(로그 `~/camera_stream.log`). 상태 웹 화면의 버튼이 이 API를 씁니다. 노트북의 `client.py`는 켜 주지 않습니다. `fastapi` 서비스를 재시작하면 이렇게 켠 송출도 함께 꺼집니다.

### 3.3 진동 수동 강제 정지 (`POST /api/v1/vibration/stop`)
긴급 상황 시 진동을 즉각 중지하는 오버라이드 엔드포인트입니다.

---

## 4. 타게팅 소실(Tracking Loss) 및 안전 워치독 메커니즘

조명 변화, 보행 중 흔들림, 일시적 가려짐으로 인해 YOLO 타게팅이 깜빡일 때 진동이 오작동하거나 멈추지 않는 현상을 방지하기 위해 이중 안전 계층을 적용했습니다.

```
          [ 장애물 획득 ]
   +------------------------------> TRACKING (ALERT 전송)
   |                                   |
   |                                   | 5프레임 이상 연속 미감지
   |                                   v
  IDLE <-------------------------- LOST (TRACKING_LOST 전송)
          15프레임 이상 연속 미감지
          (CLEAR 전송)
```

1. **엣지 유예 프레임 상태 머신**: 타게팅이 1~2프레임 가려졌다고 해서 즉시 경보를 끊지 않고, 5프레임 이상 연속 미감지 시 `TRACKING_LOST` 이벤트를 보냅니다. 백엔드는 진행 중인 5초 진동을 마친 뒤 멈춥니다(휴식 중이면 즉시 멈춤, 수동 정지는 항상 즉시). 15프레임 이상 부재 시 최종 `CLEAR`로 전이됩니다.
2. **백엔드 하드웨어 세이프티 워치독**: 네트워크 단절이나 엣지 기기 다운으로 인해 STOP 신호를 받지 못하는 경우를 대비해, 2초 동안 신호가 없으면 백엔드의 진동 스레드가 스스로 진동을 멈춥니다.
3. **네트워크 예외 방어**: 엣지 클라이언트의 HTTP 요청 타임아웃(0.5초) 및 소켓 통신 예외를 분리 처리하여, 네트워크가 일시 불안정해도 카메라 추론 루프가 다운되지 않고 유지됩니다.

---

## 5. 실행 및 테스트 가이드

### 로컬 PC 시뮬레이션 환경 (웹캠 기반)
실제 젯슨나노/라즈베리파이 하드웨어 없이 일반 PC 웹캠으로 통합 테스트를 수행합니다.

1. **필수 패키지 설치**:
   ```bash
   pip install -r Back/requirements.txt -r Edge/requirements.txt
   ```

2. **백엔드 서버 구동**:
   ```bash
   cd Back
   python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **엣지 감지 클라이언트 구동 (별도 터미널)**:
   ```bash
   cd Edge
   python client.py
   ```
   *참고: 웹캠 화면 상단에 실시간 감지 상태(IDLE, TRACKING, LOST)가 표시되며, 종료는 화면 창에서 `q` 키를 누릅니다.*

4. **테스트** (저장소 루트):
   ```bash
   python -m unittest discover -s test -p "test_*.py"
   ```

### 실제 디바이스 배포 (Production)
- **라즈베리파이 (Back)**: `systemd` 서비스(`walking-aid-back.service`)로 등록하여 부팅 시 8000번 포트에서 자동 실행되도록 설정하고, 진동 모터는 GPIO에 직접 연결하지 말고 드라이버 회로를 거쳐 결합합니다. `.env`에 `VIBRATION_PIN=<BCM 핀 번호>`를 넣어야 모터가 구동되며, 없으면 로그만 남습니다. 켜고 끄기만으로 "틱" 소리만 나는 수동(passive) 부저를 쓸 때는 `.env`에 `BUZZER_HZ=2000`도 넣습니다(진동 모터와 능동 부저에는 넣지 않음).
- **젯슨나노 (Edge)**: 환경변수 `BACKEND_URL=http://<라즈베리파이_IP>:8000`을 지정해 `client.py`를 실행하고(미지정 시 `localhost`), 자동 실행 데몬으로 등록합니다.

### 라즈베리파이 한 대에서 전부 실행 (파이에 카메라 연결)
최초 1회 설치:
```bash
cd /home/mrlee/Capstone_Design/Edge
python3 -m venv venv
venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -r requirements.txt
```
실행:
```bash
cd /home/mrlee/Capstone_Design/Edge
YOLO_MODEL=yolo11n.pt venv/bin/python client.py
```
모니터가 없으면 창 없이 동작하며, 화면은 `http://<라즈베리파이_IP>:8000/`에서 봅니다.

### 파이는 촬영만, 노트북에서 인식
파이(카메라, 부저, 상태 화면):
```bash
cd /home/mrlee/Capstone_Design/Edge
venv/bin/python camera_stream.py
```
노트북(PowerShell, `Edge` 폴더):
```powershell
$env:CAMERA_URL = "http://<라즈베리파이_IP>:8001/video"
$env:BACKEND_URL = "http://<라즈베리파이_IP>:8000"
python client.py
```
`CAMERA_URL`이 없으면 그 컴퓨터의 카메라를 씁니다. 파이의 카메라는 한 프로그램만 열 수 있으므로 `camera_stream.py`와 파이의 `client.py`는 동시에 실행하지 않습니다. 8001번 영상도 로그인이 없습니다.

### 파이는 촬영만, Jetson Orin Nano에서 인식 (JetPack 6)
최초 1회 설치(`python3 -m venv`에 pip가 없으면 `--without-pip`로 만든 뒤 `get-pip.py`로 설치):
```bash
git clone https://github.com/SMG05oein/CapStone.git ~/CapStone
cd ~/CapStone/Edge
python3 -m venv venv
B=https://github.com/ultralytics/assets/releases/download/v0.0.0
venv/bin/pip install numpy==1.26.4 "$B/torch-2.5.0a0+872d972e41.nv24.08-cp310-cp310-linux_aarch64.whl" "$B/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl"
venv/bin/pip install numpy==1.26.4 "opencv-python<4.12" ultralytics requests
venv/bin/pip install --no-deps nvidia-cusparselt-cu12==0.6.3   # torch가 필요로 하는 libcusparseLt
```
자동 실행 `~/.config/systemd/user/edge-client.service`:
```ini
[Unit]
Description=Walking aid edge detection
StartLimitIntervalSec=0

[Service]
WorkingDirectory=%h/CapStone/Edge
Environment=CAMERA_URL=http://<라즈베리파이_IP>:8001/video
Environment=BACKEND_URL=http://<라즈베리파이_IP>:8000
Environment=LD_LIBRARY_PATH=%h/CapStone/Edge/venv/lib/python3.10/site-packages/cusparselt/lib
UnsetEnvironment=DISPLAY
ExecStart=%h/CapStone/Edge/venv/bin/python client.py
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
```
```bash
systemctl --user enable --now edge-client
loginctl enable-linger "$USER"   # 로그인하지 않아도 부팅 시 시작
journalctl _SYSTEMD_USER_UNIT=edge-client.service -f   # 로그
```
영상은 카메라 속도로 계속 올리고 YOLO는 `INFER_INTERVAL`초(기본 0.2)마다 한 번만 돌립니다. 그 사이 프레임에는 직전 박스를 그립니다. 목표를 놓친 것으로 보는 시간(약 0.4초)과 해제 시간(약 1초)은 이 간격에 맞춰 자동 계산됩니다.
파이의 방화벽이 8001번을 막으면 Tailscale 주소를 씁니다. Jetson에는 자동 배포가 없으므로 코드가 바뀌면 `git pull` 후 `systemctl --user restart edge-client`를 실행합니다. 노트북의 `client.py`는 동시에 켜지 않습니다.

---

## 6. GitHub

원격 저장소: `https://github.com/SMG05oein/CapStone.git`

`.gitignore`가 YOLO 가중치(`*.pt`), `.env`, IDE 설정(`.idea/`, `.cursor/`), 가상환경을 제외합니다. 가중치는 클론 후 각자 `Edge/`에 두거나 Ultralytics가 자동 다운로드하게 둡니다.

```bash
git clone https://github.com/SMG05oein/CapStone.git
cd CapStone
```

### 6.1 브랜치 전략

소규모 팀 + `main` 푸시 시 라즈베리파이 배포 CI를 전제로 한 단순 전략입니다.

| 브랜치 | 용도 |
| :--- | :--- |
| `main` | 배포 기준. CI가 여기 푸시/머지 시 라즈베리파이로 배포 작업을 돌림 |
| `feature/<이름>` | 기능/수정 작업. 예: `feature/vibration-watchdog` |
| `fix/<이름>` | 급한 핫픽스. 예: `fix/alert-timeout` |

규칙:
1. 일상 작업은 `main`에서 `feature/*`를 따서 진행한다.
2. `main`에는 가급적 직접 푸시하지 않고 Pull Request로 머지한다. (실수로 깨진 코드가 바로 파이 배포로 가는 것을 줄임)
3. PR 머지(= `main` 갱신)가 배포 CI 트리거가 된다. 별도 CD 파이프라인은 두지 않는다.
4. 실험/공유용 장기 브랜치가 필요하면 `develop`을 둘 수 있으나, 인원이 적으면 `main` + `feature/*`만으로 충분하다.

로컬에서 새 작업 시작 예시:

```bash
git checkout main
git pull origin main
git checkout -b feature/my-change
# ... edit ...
git add .
git commit -m "feat: short summary"
git push -u origin feature/my-change
# GitHub에서 PR → main
```

### 6.2 main 배포 CI (GitHub Actions + Tailscale)

`main` 푸시(또는 Actions에서 `workflow_dispatch`) 시 워크플로가 돕니다. 파일: `.github/workflows/deploy-main.yml`

1. **verify (A)**: `python -m compileall`로 문법 검사 후 `Back`/`Edge` requirements 설치·`pip check`
2. **deploy (D)**: verify가 성공한 뒤에만 Tailscale로 파이(`PI_HOST`)에 `rsync` 배포

파이가 꺼져 있거나 Tailscale/SSH가 안 되면 deploy job만 실패합니다. verify는 파이 전원과 무관합니다. 파이 켠 뒤 **Re-run failed jobs** 또는 **Run workflow**로 배포를 다시 돌리면 됩니다. `.env`와 `*.pt`는 배포에서 제외합니다.

#### 필요한 GitHub Secrets

저장소 → Settings → Secrets and variables → Actions 에 추가합니다.

| Secret | 내용 |
| :--- | :--- |
| `TS_OAUTH_CLIENT_ID` | Tailscale OAuth client id |
| `TS_OAUTH_SECRET` | Tailscale OAuth client secret |
| `PI_SSH_PRIVATE_KEY` | 배포용 SSH 개인키 전체 PEM |
| `PI_HOST` | 파이 Tailscale IP (예: `100.65.108.86`) |
| `PI_USER` | SSH 사용자 (예: `mrlee`) |
| `PI_DEPLOY_PATH` | (선택) 배포 경로. 기본 `/home/mrlee/Capstone_Design` |

#### 1) Tailscale OAuth (CI용)

1. [Tailscale Admin → Trust credentials / OAuth clients](https://login.tailscale.com/admin/settings/oauth) 에서 OAuth client 생성
2. 권한에 Devices Core write, 필요 시 Keys 관련 권한 포함
3. 태그 `tag:ci` 를 쓸 수 있게 ACL에 CI 태그 허용
4. 발급된 client id/secret을 `TS_OAUTH_*` 시크릿에 넣기

ACL 예시(팀 정책에 맞게 조정):

```json
{
  "tagOwners": {
    "tag:ci": ["autogroup:admin"]
  },
  "grants": [
    {
      "src": ["tag:ci"],
      "dst": ["*"],
      "ip": ["22"]
    }
  ]
}
```

#### 2) 배포용 SSH 키

로컬에서 키 생성 후, 공개키를 파이 `~/.ssh/authorized_keys`에 넣고 개인키만 GitHub 시크릿에 넣습니다.

```bash
ssh-keygen -t ed25519 -f capstone_deploy -N ""
# 공개키 → 파이
ssh-copy-id -i capstone_deploy.pub mrlee@100.65.108.86
# 개인키 내용 전체를 PI_SSH_PRIVATE_KEY 시크릿에 붙여넣기
```

파이 쪽 `.env`는 최초 1회 수동 생성합니다. 배포가 `.env`를 덮어쓰지 않습니다.

```bash
cp /home/mrlee/Capstone_Design/.env.example /home/mrlee/Capstone_Design/.env
# DB_URL 등 수정, 모터를 쓰려면 VIBRATION_PIN=<BCM 핀 번호> 추가
```

