"""
Local virtual Raspberry Pi host for the advisor demo dashboard.

Serves dashboard static + Pi-shaped APIs + a fixed 7-frame dataset pack
(4 tactile / 3 other) from datasets/guidance_tactile.

  pip install fastapi uvicorn
  python dashboard/mock_pi_host.py
  → http://127.0.0.1:8000/
"""
from __future__ import annotations

import json
import time
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

FRONT_DIR = Path(__file__).resolve().parent
REPO_ROOT = FRONT_DIR.parent
GUIDANCE_DIR = REPO_ROOT / "datasets" / "guidance_tactile"
ANNOTATIONS_PATH = GUIDANCE_DIR / "annotations.json"
REVIEW_DIR = GUIDANCE_DIR / "review"

ALIGN_TOL = 0.08
# Prefer diverse tactile guides, then fill; then 3 non-tactile.
TACTILE_PICK = 4
OTHER_PICK = 3

app = FastAPI(title="Walking Aid Mock Pi", version="0.3.0")


class AlertStatus(str, Enum):
    ALERT = "ALERT"
    CLEAR = "CLEAR"
    TRACKING_LOST = "TRACKING_LOST"


class DistanceLevel(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    DANGER = "DANGER"
    CRITICAL = "CRITICAL"


class AlertPayload(BaseModel):
    device_id: str = "demo_edge_01"
    timestamp: float = Field(default_factory=time.time)
    status: AlertStatus
    obstacle_type: Optional[str] = None
    confidence: Optional[float] = None
    distance_level: Optional[DistanceLevel] = DistanceLevel.WARNING
    detail: Optional[str] = None


class VibrationState:
    def __init__(self) -> None:
        self.is_active = False
        self.current_level: Optional[str] = None
        self.last_update_time = 0.0

    def trigger(self, level: DistanceLevel) -> None:
        self.is_active = True
        self.current_level = level.value
        self.last_update_time = time.time()

    def stop(self) -> None:
        self.is_active = False
        self.current_level = None
        self.last_update_time = time.time()

    def as_dict(self) -> dict:
        return {
            "is_active": self.is_active,
            "current_level": self.current_level,
            "last_update_time": self.last_update_time,
        }


vibration = VibrationState()


def _guide_from_objects(objects: list[dict[str, Any]]) -> tuple[str, Optional[float]]:
    xs: list[float] = []
    for obj in objects:
        if int(obj.get("class_id", -1)) != 0:
            continue
        for pt in obj.get("centerline") or []:
            if len(pt) >= 1:
                xs.append(float(pt[0]))
    if not xs:
        return "NO PATH", None
    cx = sum(xs) / len(xs)
    off = cx - 0.5
    if abs(off) < ALIGN_TOL:
        return "ALIGNED", off
    return ("LEFT" if off < 0 else "RIGHT"), off


def _guide_copy(guide: str) -> str:
    if guide == "LEFT":
        return "점자 중심 왼쪽 · LEFT · 비프 1회"
    if guide == "RIGHT":
        return "점자 중심 오른쪽 · RIGHT · 비프 2회"
    if guide == "ALIGNED":
        return "점자 정렬 · ALIGNED"
    return "점자 미검출 · NO PATH"


def _resolve_review(stem: str) -> Optional[Path]:
    exact = REVIEW_DIR / f"{stem}.jpg"
    if exact.is_file():
        return exact
    base = stem.split("(")[0]
    candidate = REVIEW_DIR / f"{base}.jpg"
    if candidate.is_file():
        return candidate
    # e.g. stem 20261112_135734 → review/20261112_135734(0).jpg
    matches = sorted(REVIEW_DIR.glob(f"{base}*.jpg"))
    for path in matches:
        if path.stem == stem or path.stem.startswith(base):
            return path
    return None


def _hazards_for(objects: list[dict[str, Any]], classes: list[str]) -> list[str]:
    found: set[str] = set()
    for obj in objects:
        cid = int(obj.get("class_id", -1))
        if cid < 0 or cid >= len(classes):
            continue
        name = classes[cid]
        if name in {"streetlight", "stairs", "kickboard", "bicycle", "planter"}:
            found.add(name)
    return sorted(found)


def _frame_payload(
    *,
    index: int,
    kind: str,
    review: Path,
    stem: str,
    guide: str,
    offset: Optional[float],
    hazards: list[str],
) -> dict[str, Any]:
    if hazards:
        primary = hazards[0]
        hazard = {
            "status": "ALERT",
            "obstacle_type": primary,
            "confidence": 0.88,
            "distance_level": "DANGER" if primary in {"kickboard", "bicycle"} else "WARNING",
            "text": f"전방 {', '.join(hazards)} · 손목 진동",
        }
    else:
        hazard = {
            "status": "CLEAR",
            "obstacle_type": None,
            "confidence": None,
            "distance_level": None,
            "text": "위험 없음 · 진동 정지",
        }
    return {
        "id": index,
        "kind": kind,
        "stem": stem,
        "image": f"/demo-data/review/{review.name}",
        "guide": guide,
        "offset": None if offset is None else round(offset, 4),
        "hazards": hazards,
        "nav_text": _guide_copy(guide),
        "hazard": hazard,
        "caption": f"{kind} · {review.name} · {guide}",
    }


def build_demo_pack() -> dict[str, Any]:
    if not ANNOTATIONS_PATH.is_file() or not REVIEW_DIR.is_dir():
        return {
            "label": "missing-dataset",
            "source": "datasets/guidance_tactile",
            "counts": {"tactile": 0, "other": 0},
            "frames": [],
            "error": "annotations.json 또는 review/ 없음",
        }

    data = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    classes: list[str] = list(data.get("classes") or [])

    tactile_pool: list[dict[str, Any]] = []
    other_pool: list[dict[str, Any]] = []
    used_files: set[str] = set()

    for im in data.get("images") or []:
        stem = Path(im.get("image") or "").stem
        if not stem:
            continue
        review = _resolve_review(stem)
        if review is None:
            continue
        key = str(review.resolve())
        if key in used_files:
            continue
        used_files.add(key)

        objects = list(im.get("objects") or [])
        guide, offset = _guide_from_objects(objects)
        hazards = _hazards_for(objects, classes)
        entry = {
            "stem": stem,
            "review": review,
            "guide": guide,
            "offset": offset,
            "hazards": hazards,
        }
        if guide == "NO PATH":
            other_pool.append(entry)
        else:
            tactile_pool.append(entry)

    # Prefer one of each guide when possible, then fill.
    preferred_order = ("LEFT", "ALIGNED", "RIGHT", "LEFT")
    picked_tactile: list[dict[str, Any]] = []
    remaining = list(tactile_pool)
    for want in preferred_order:
        if len(picked_tactile) >= TACTILE_PICK:
            break
        idx = next((i for i, e in enumerate(remaining) if e["guide"] == want), None)
        if idx is None:
            continue
        picked_tactile.append(remaining.pop(idx))
    while len(picked_tactile) < TACTILE_PICK and remaining:
        picked_tactile.append(remaining.pop(0))

    picked_other = other_pool[:OTHER_PICK]
    selected = picked_tactile + picked_other

    frames: list[dict[str, Any]] = []
    for i, entry in enumerate(selected, start=1):
        kind = "tactile" if entry["guide"] != "NO PATH" else "other"
        frames.append(
            _frame_payload(
                index=i,
                kind=kind,
                review=entry["review"],
                stem=entry["stem"],
                guide=entry["guide"],
                offset=entry["offset"],
                hazards=entry["hazards"],
            )
        )

    return {
        "label": "dataset:guidance_tactile-7pack",
        "source": "datasets/guidance_tactile/annotations.json + review/",
        "counts": {
            "tactile": sum(1 for f in frames if f["kind"] == "tactile"),
            "other": sum(1 for f in frames if f["kind"] == "other"),
            "total": len(frames),
        },
        "frames": frames,
    }


@app.get("/api/v1/health")
def health() -> dict:
    pack = build_demo_pack()
    return {
        "status": "ok",
        "service": "walking-aid-mock-pi",
        "mode": "dataset-step",
        "counts": pack.get("counts"),
        "vibration": vibration.as_dict(),
    }


@app.get("/api/v1/demo/script")
def demo_script() -> dict:
    """Frame pack for manual step UI (not auto-play timeline)."""
    return build_demo_pack()


@app.post("/api/v1/alerts")
def receive_alert(payload: AlertPayload) -> dict:
    if payload.status == AlertStatus.ALERT:
        vibration.trigger(payload.distance_level or DistanceLevel.WARNING)
        return {"success": True, "action": "vibration_triggered", "level": payload.distance_level}
    if payload.status == AlertStatus.TRACKING_LOST:
        vibration.stop()
        return {"success": True, "action": "tracking_lost_handled"}
    if payload.status == AlertStatus.CLEAR:
        vibration.stop()
        return {"success": True, "action": "vibration_stopped"}
    raise HTTPException(status_code=400, detail="Unknown alert status")


@app.post("/api/v1/vibration/stop")
def stop_vibration() -> dict:
    vibration.stop()
    return {"success": True, "action": "stopped"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONT_DIR / "index.html")


@app.get("/styles.css")
def styles() -> FileResponse:
    return FileResponse(FRONT_DIR / "styles.css", media_type="text/css")


@app.get("/app.js")
def script() -> FileResponse:
    return FileResponse(FRONT_DIR / "app.js", media_type="text/javascript")


if REVIEW_DIR.is_dir():
    app.mount(
        "/demo-data/review",
        StaticFiles(directory=str(REVIEW_DIR)),
        name="demo-review",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
