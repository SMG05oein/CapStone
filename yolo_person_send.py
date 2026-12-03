"""YOLO11 webcam focus detect → JSON POST (non-blocking network send)."""

from __future__ import annotations

import argparse
import base64
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue

import cv2
import requests
import torch
from dotenv import load_dotenv
from ultralytics import YOLO

from detect_focus import (
    YOLO_FOCUS,
    detect_braille_blocks,
    detect_street_lamp_candidates,
    detect_yolo_focus,
    draw_detections,
)

load_dotenv(Path(__file__).resolve().parent / ".env")


def build_url() -> str:
    """
    Cross-network: set TARGET_URL to a public tunnel, e.g.
      TARGET_URL=https://xxxx.ngrok-free.app/detect
    Same LAN/hotspot: TARGET_IP + TARGET_PORT
    """
    full = os.getenv("TARGET_URL", "").strip()
    if full:
        return full.rstrip("/")
    ip = os.getenv("TARGET_IP", "127.0.0.1").strip()
    port = os.getenv("TARGET_PORT", "9876").strip()
    return f"http://{ip}:{port}/detect"


class AsyncSender:
    """POST in a background thread so webcam loop never waits on network."""

    def __init__(self, url: str, timeout: float = 1.0) -> None:
        self.url = url
        self.timeout = timeout
        self._q: Queue = Queue(maxsize=1)  # keep only latest payload
        self._stop = threading.Event()
        self._fail_log_t = 0.0
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def submit(self, payload: dict) -> None:
        # drop older unsent payload if still waiting
        try:
            while True:
                self._q.get_nowait()
        except Empty:
            pass
        try:
            self._q.put_nowait(payload)
        except Full:
            pass

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._q.get(timeout=0.2)
            except Empty:
                continue
            summary = payload.get("summary", {})
            try:
                r = requests.post(self.url, json=payload, timeout=self.timeout)
                print(f"[send] ok={r.status_code} {summary}", flush=True)
            except requests.RequestException as e:
                now = time.perf_counter()
                # avoid spamming the same timeout every second
                if now - self._fail_log_t >= 10.0:
                    print(f"[send] failed (retrying quietly): {e}", flush=True)
                    print(
                        f"[send] check receiver at {self.url} — IP/port/firewall/same Wi-Fi",
                        flush=True,
                    )
                    self._fail_log_t = now

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def encode_preview_b64(frame_bgr, max_width: int = 640, quality: int = 55) -> str | None:
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame_bgr = cv2.resize(frame_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Focus detect → JSON POST")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--no-lamp", action="store_true", help="Disable street-lamp heuristic")
    parser.add_argument("--no-image", action="store_true", help="Send JSON without base64 image (faster)")
    args = parser.parse_args()

    url = build_url()
    conf_th = float(os.getenv("CONF_THRESHOLD", "0.35"))
    send_interval = float(os.getenv("SEND_INTERVAL", "1.0"))
    send_image = os.getenv("SEND_IMAGE", "1").strip() not in {"0", "false", "False"} and not args.no_image

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    model.to(device)
    sender = AsyncSender(url, timeout=1.0)

    print(f"Model: {args.model} | device: {device}")
    print(f"POST target: {url} (async, timeout=1s)")
    print(f"YOLO classes: {list(YOLO_FOCUS.values())} | conf>={conf_th}")
    print(f"send_image={send_image} | interval={send_interval}s")
    print("Press 'q' to quit.\n", flush=True)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Webcam (index {args.camera}) could not be opened.")

    # lower cam res = faster read/infer; still OK for detection
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    last_send = 0.0
    live_fps = 0.0
    window_frames = 0
    window_t0 = time.perf_counter()

    try:
        while True:
            # discard buffered old frames so preview stays live
            for _ in range(2):
                cap.grab()
            ok, frame = cap.retrieve()
            if not ok:
                ok, frame = cap.read()
            if not ok:
                print("Failed to read frame.")
                break

            results = model.predict(
                frame,
                device=device,
                conf=conf_th,
                classes=list(YOLO_FOCUS.keys()),
                imgsz=640,
                verbose=False,
            )[0]

            dets = detect_yolo_focus(results, conf_th)
            dets.extend(detect_braille_blocks(frame))
            if not args.no_lamp:
                dets.extend(detect_street_lamp_candidates(frame))

            now = time.perf_counter()
            window_frames += 1
            if now - window_t0 >= 1.0:
                live_fps = window_frames / (now - window_t0)
                window_frames = 0
                window_t0 = now

            annotated = draw_detections(frame, dets)
            by_label: dict[str, int] = {}
            for d in dets:
                by_label[d["label"]] = by_label.get(d["label"], 0) + 1

            # network never blocks the webcam loop
            if dets and (now - last_send) >= send_interval:
                h, w = frame.shape[:2]
                payload = {
                    "event": "focus_detected",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "camera": args.camera,
                    "frame": {"width": int(w), "height": int(h)},
                    "count": len(dets),
                    "summary": by_label,
                    "objects": dets,
                }
                if send_image:
                    payload["image"] = {
                        "format": "jpeg",
                        "encoding": "base64",
                        "data": encode_preview_b64(annotated),
                    }
                else:
                    payload["image"] = None
                sender.submit(payload)
                last_send = now

            summary = " ".join(f"{k}:{v}" for k, v in sorted(by_label.items())) or "none"
            cv2.putText(
                annotated,
                f"{summary} | FPS {live_fps:.1f}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if not args.no_show:
                cv2.imshow("Focus detect (braille/person/bike/moto)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        sender.close()
        cap.release()
        if not args.no_show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
