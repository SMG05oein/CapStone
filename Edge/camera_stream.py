"""
Sends the Raspberry Pi camera as an MJPEG stream so another computer can run detection.
Run on the Pi: venv/bin/python camera_stream.py  ->  http://<pi>:8001/video
"""

import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import os
import threading
import time

import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("camera_stream")


def find_camera():
    """USB camera by its stable name: the /dev/videoN number changes when it is re-plugged."""
    found = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
    return os.path.realpath(found[0]) if found else 0


class Camera:
    """Keeps only the newest JPEG so every viewer gets a live picture."""

    @staticmethod
    def _open():
        for _ in range(3):
            cap = cv2.VideoCapture(find_camera(), cv2.CAP_V4L2)
            # Without CAP_V4L2 the size below can be ignored on a /dev/videoN path
            # The camera defaults to uncompressed 1080p, which USB 2 carries at 5 fps; 640x480 MJPG runs at 30
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = cap.read()
            # The first open after the previous stream was killed can ignore the settings; opening again works
            if not ok or frame.shape[1] <= 640:
                return cap
            cap.release()
            time.sleep(1)
        return cv2.VideoCapture(find_camera(), cv2.CAP_V4L2)

    def __init__(self, max_fps: float = 20.0):
        self.cap = self._open()
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open the camera")
        self.interval = 1.0 / max_fps
        self.jpeg = b""
        self.number = 0
        self.new_frame = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        next_time = 0.0
        failures = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                failures += 1
                time.sleep(0.1)
                if failures >= 10:  # unplugged or moved to another port
                    logger.warning("Camera lost. Reopening...")
                    self.cap.release()
                    self.cap = self._open()
                    failures = 0
                continue
            failures = 0
            # Read at camera speed so frames never queue up; encode at max_fps
            if time.monotonic() < next_time:
                continue
            next_time = time.monotonic() + self.interval
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.new_frame:
                    self.jpeg = jpeg.tobytes()
                    self.number += 1
                    self.new_frame.notify_all()


def make_server(camera: Camera, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/video":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = 0
            try:
                while True:
                    with camera.new_frame:
                        # A dead camera ends the response so the viewer reconnects
                        if not camera.new_frame.wait_for(lambda: camera.number != seen, timeout=5):
                            return
                        seen, jpeg = camera.number, camera.jpeg
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        + jpeg
                        + b"\r\n"
                    )
            except (BrokenPipeError, ConnectionError):
                pass

        def log_message(self, fmt, *args):
            logger.info(f"{self.client_address[0]} {fmt % args}")

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    return server


if __name__ == "__main__":
    server = make_server(Camera(), 8001)
    logger.info("Streaming on port 8001, path /video. Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
