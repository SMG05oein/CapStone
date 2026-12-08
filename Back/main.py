"""
FastAPI Backend Server running on Raspberry Pi.
Receives obstacle detection events from Jetson Nano Edge device,
manages wrist vibration motor control, and checks MariaDB connectivity.
"""

from contextlib import asynccontextmanager
from enum import Enum
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.DatabaseConnect import get_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("back_server")


class QuietPolling(logging.Filter):
    """Drops access log lines for endpoints hit several times a second (spares the SD card)."""

    def filter(self, record):
        args = record.args
        if not isinstance(args, tuple) or len(args) < 3:
            return True
        return str(args[2]).split("?")[0] not in ("/api/v1/health", "/api/v1/frame")


logging.getLogger("uvicorn.access").addFilter(QuietPolling())

class AlertStatus(str, Enum):
    ALERT = "ALERT"
    CLEAR = "CLEAR"
    TRACKING_LOST = "TRACKING_LOST"


class DistanceLevel(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    DANGER = "DANGER"
    CRITICAL = "CRITICAL"


class Direction(str, Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class AlertPayload(BaseModel):
    device_id: str = Field(default="jetson_edge_01", description="Identifier of the edge device")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of detection")
    status: AlertStatus = Field(description="Detection alert status")
    obstacle_type: Optional[str] = Field(default=None, description="YOLO detected class label")
    confidence: Optional[float] = Field(default=None, description="Detection confidence score")
    distance_level: Optional[DistanceLevel] = Field(
        default=DistanceLevel.WARNING, description="Hazard distance severity level"
    )
    detail: Optional[str] = Field(default=None, description="Additional context or diagnostics")
    direction: Optional[Direction] = Field(default=None, description="Tactile paving direction cue")


# (motor_on, seconds) steps, repeated while the edge keeps sending the signal
PATTERNS = {
    "OBSTACLE": ((True, 5.0), (False, 1.0)),
    "LEFT": ((True, 1.0), (False, 0.5)),
    "RIGHT": ((True, 0.4), (False, 0.2), (True, 0.4), (False, 0.5)),
}


class VibrationController:
    """Plays vibration patterns on one motor and stops them when the signal goes silent."""

    def __init__(self, safety_timeout_seconds: float = 2.0, motor=None):
        self.motor = motor
        self.pattern: Optional[str] = None
        self.is_on = False
        self.muted = False  # silences the output only; patterns keep running
        self.last_update_time = 0.0
        self.safety_timeout = safety_timeout_seconds
        self._deadline = 0.0
        self._block_end = 0.0  # end of the current obstacle buzz
        self._pending = None  # (pattern,) to switch to when that buzz ends
        self._cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def set_pattern(self, name: Optional[str], reason: str = "signal"):
        """Starts, keeps alive or (name=None) stops a pattern; repeats do not restart it."""
        with self._cond:
            self._pending = None
            if name:
                self._deadline = time.monotonic() + self.safety_timeout
                self.last_update_time = time.time()
            if name != self.pattern:
                self.pattern = name
                if name == "OBSTACLE":
                    self._block_end = time.monotonic() + PATTERNS[name][0][1]
                logger.info(f"Vibration pattern: {name or 'STOPPED'} (reason: {reason})")
                if not name:
                    self._drive(False)
                self._cond.notify()

    def release(self, name: Optional[str], reason: str):
        """Applies a non-obstacle signal, but lets a running obstacle buzz finish first.

        Detection often drops out for a moment, which would cut the buzz short.
        """
        with self._cond:
            if self.pattern == "OBSTACLE" and time.monotonic() < self._block_end:
                self._pending = (name,)
                self._deadline = self._block_end  # the edge is alive, so no silence timeout
                self._cond.notify()
            else:
                self.set_pattern(name, reason)

    def get_state(self) -> dict:
        return {
            "is_active": self.pattern is not None,
            "pattern": self.pattern,
            "is_on": self.is_on,
            "muted": self.muted,
            "last_update_time": self.last_update_time,
        }

    def _drive(self, on: bool):
        if on == self.is_on:
            return
        self.is_on = on
        logger.info(f"Motor {'ON' if on else 'OFF'}")
        self._apply()

    def _apply(self):
        if self.motor:
            self.motor.on() if self.is_on and not self.muted else self.motor.off()

    def set_muted(self, muted: bool):
        with self._cond:
            self.muted = muted
            logger.info(f"Output {'MUTED' if muted else 'UNMUTED'}")
            self._apply()

    def _run(self):
        with self._cond:
            while True:
                self._cond.wait_for(lambda: self.pattern)
                name = self.pattern
                for on, seconds in PATTERNS[name]:
                    if self.pattern != name:
                        break
                    self._drive(on)
                    end = time.monotonic() + seconds
                    if on and name == "OBSTACLE":
                        self._block_end = end
                        if self._pending:
                            self._deadline = end
                    while self.pattern == name:
                        now = time.monotonic()
                        if now >= end and self._pending:
                            self.set_pattern(self._pending[0], reason="obstacle_buzz_finished")
                        elif now >= self._deadline:
                            self.set_pattern(None, reason="safety_timeout_exceeded")
                        elif now >= end:
                            break
                        else:
                            self._cond.wait(min(end, self._deadline) - now)


vibration_ctrl = VibrationController()


def make_output(pin: int, buzzer_hz: Optional[str] = None):
    """On/off output for a motor or active buzzer; with buzzer_hz, a tone for a passive buzzer."""
    from gpiozero import DigitalOutputDevice, PWMOutputDevice

    if not buzzer_hz:
        return DigitalOutputDevice(pin)

    class ToneOutput(PWMOutputDevice):
        def on(self):
            self.value = 0.5  # a square wave; full on would only click a passive buzzer

    return ToneOutput(pin, frequency=int(buzzer_hz))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Claimed at startup, not import, so the uvicorn reloader parent does not hold the pin
    pin = os.getenv("VIBRATION_PIN")
    if pin:
        vibration_ctrl.motor = make_output(int(pin), os.getenv("BUZZER_HZ"))
    else:
        logger.warning("VIBRATION_PIN not set; vibration is log-only")
    try:
        yield
    finally:
        vibration_ctrl.set_pattern(None, reason="shutdown")
        if vibration_ctrl.motor:
            vibration_ctrl.motor.close()
            vibration_ctrl.motor = None


app = FastAPI(
    title="Walking Aid Backend Server",
    version="1.0.0",
    description="Backend service running on Raspberry Pi for obstacle alerts and vibration control",
    lifespan=lifespan,
)


# Most recent edge signal, shown by the dashboard
last_alert: Optional[dict] = None


# Latest camera picture as (jpeg, received time); kept in memory only
latest_frame: Optional[tuple] = None
MAX_FRAME_BYTES = 1_000_000


@app.post("/api/v1/frame")
async def receive_frame(request: Request):
    global latest_frame
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_FRAME_BYTES:
            raise HTTPException(status_code=413, detail="Frame too large")
    if not data.startswith(b"\xff\xd8"):
        raise HTTPException(status_code=415, detail="JPEG required")
    latest_frame = (bytes(data), time.monotonic())
    return {"success": True}


@app.get("/api/v1/frame")
def get_frame():
    if not latest_frame or time.monotonic() - latest_frame[1] > 3:
        raise HTTPException(status_code=404, detail="No recent frame")
    return Response(latest_frame[0], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# camera_stream.py runs from the Edge virtualenv next to this folder
EDGE_DIR = Path(__file__).resolve().parent.parent / "Edge"
CAMERA_LOG = Path.home() / "camera_stream.log"
camera_lock = threading.Lock()
last_camera_restart = float("-inf")


@app.post("/api/v1/camera/restart")
def restart_camera():
    global last_camera_restart
    python = EDGE_DIR / "venv/bin/python"
    if not python.exists():
        raise HTTPException(status_code=503, detail="Camera runtime is not installed here")
    with camera_lock:
        if time.monotonic() - last_camera_restart < 5:
            return {"success": True, "restarted": False}
        subprocess.run(["/usr/bin/pkill", "-f", r"python camera_stream\.py"], check=False)
        time.sleep(1)  # let the camera and the port free up
        with open(CAMERA_LOG, "w") as log:
            process = subprocess.Popen(
                [str(python), "camera_stream.py"],
                cwd=EDGE_DIR,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        time.sleep(3)  # a missing camera makes it exit right away
        if process.poll() is not None:
            raise HTTPException(status_code=500, detail="Camera stream exited; see camera_stream.log")
        last_camera_restart = time.monotonic()
    logger.info("Camera stream restarted")
    return {"success": True, "restarted": True}


@app.get("/")
def dashboard():
    return FileResponse(Path(__file__).with_name("dashboard.html"))


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "ok",
        "service": "walking-aid-backend",
        "vibration": vibration_ctrl.get_state(),
        "last_alert": last_alert
        and {**last_alert, "age": round(time.time() - last_alert["received_at"], 1)},
    }


@app.get("/health/db")
def health_check_db(db: Session = Depends(get_db)):
    """MariaDB connectivity check preserved from Capstone_Design on the Pi."""
    try:
        db.execute(text("SELECT 1"))
        return {
            "status": "connected",
            "database": "MariaDB (capstone_db)",
            "result": "success",
        }
    except Exception as e:
        return {
            "status": "disconnected",
            "error": str(e),
        }


@app.post("/api/v1/alerts")
def receive_alert(payload: AlertPayload):
    """
    Receives detection alerts from Jetson Nano Edge device.
    Handles ALERT, CLEAR, and TRACKING_LOST exception states.
    """
    logger.info(
        f"Alert received: status={payload.status.value}, "
        f"obstacle={payload.obstacle_type}, level={payload.distance_level}, "
        f"direction={payload.direction}"
    )

    global last_alert
    last_alert = {
        "status": payload.status.value,
        "obstacle_type": payload.obstacle_type,
        "direction": payload.direction.value if payload.direction else None,
        "received_at": time.time(),
    }

    # Obstacle outranks direction; without an obstacle the direction cue (or nothing) plays
    direction = payload.direction.value if payload.direction else None
    if payload.status == AlertStatus.ALERT:
        vibration_ctrl.set_pattern("OBSTACLE", reason=payload.status.value)
    else:
        vibration_ctrl.release(direction, reason=payload.status.value)

    if payload.status == AlertStatus.ALERT:
        return {
            "success": True,
            "action": "vibration_triggered",
            "level": payload.distance_level,
        }

    elif payload.status == AlertStatus.TRACKING_LOST:
        logger.warning("Target tracking lost on edge device.")
        return {
            "success": True,
            "action": "tracking_lost_handled",
            "message": "Vibration stops after the current obstacle buzz",
        }

    elif payload.status == AlertStatus.CLEAR:
        return {"success": True, "action": "vibration_stopped"}

    else:
        raise HTTPException(status_code=400, detail="Unknown alert status")


class MutePayload(BaseModel):
    muted: bool


@app.post("/api/v1/vibration/mute")
def mute_vibration(payload: MutePayload):
    vibration_ctrl.set_muted(payload.muted)
    return {"success": True, "muted": vibration_ctrl.muted}


@app.post("/api/v1/vibration/stop")
def manual_stop_vibration():
    vibration_ctrl.set_pattern(None, reason="manual_stop_request")
    return {"success": True, "action": "stopped"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
