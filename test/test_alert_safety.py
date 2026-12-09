"""Safety checks for vibration patterns and edge re-sending. Run from the repo root:
python -m unittest discover -s test -p "test_*.py"
"""

from pathlib import Path
import sys
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "Back"), str(ROOT / "Edge")]

import camera_stream  # noqa: E402
import client  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import main  # noqa: E402
import numpy as np  # noqa: E402


class FakeMotor:
    def __init__(self):
        self.events = []

    def on(self):
        self.events.append((time.monotonic(), True))

    def off(self):
        self.events.append((time.monotonic(), False))


def alert(status, direction=None):
    main.receive_alert(main.AlertPayload(status=status, direction=direction))


class BackendTest(unittest.TestCase):
    def tearDown(self):
        main.vibration_ctrl.set_pattern(None)

    def test_obstacle_outranks_direction(self):
        alert("ALERT", "LEFT")
        self.assertEqual(main.vibration_ctrl.pattern, "OBSTACLE")
        main.vibration_ctrl.set_pattern(None)
        alert("CLEAR", "LEFT")
        self.assertEqual(main.vibration_ctrl.pattern, "LEFT")
        alert("TRACKING_LOST", "RIGHT")
        self.assertEqual(main.vibration_ctrl.pattern, "RIGHT")
        alert("CLEAR")
        self.assertIsNone(main.vibration_ctrl.pattern)
        self.assertFalse(main.vibration_ctrl.is_on)

    def test_obstacle_buzz_finishes_after_target_is_lost(self):
        short = {"OBSTACLE": ((True, 1.0), (False, 0.3))}
        with mock.patch.dict(main.PATTERNS, short):
            for after in (None, "LEFT"):
                motor = FakeMotor()
                ctrl = main.VibrationController(safety_timeout_seconds=0.4, motor=motor)
                ctrl.set_pattern("OBSTACLE")
                time.sleep(0.2)
                ctrl.release(after, "TRACKING_LOST")
                time.sleep(0.5)  # past the silence timeout, still inside the buzz
                self.assertEqual((ctrl.pattern, ctrl.is_on), ("OBSTACLE", True))
                time.sleep(0.5)
                self.assertEqual(ctrl.pattern, after)
                if after is None:
                    self.assertAlmostEqual(motor.events[-1][0] - motor.events[0][0], 1.0, delta=0.1)
                ctrl.set_pattern(None)

            ctrl = main.VibrationController(safety_timeout_seconds=5)
            ctrl.set_pattern("OBSTACLE")
            time.sleep(1.15)  # in the rest between buzzes
            ctrl.release(None, "CLEAR")
            self.assertIsNone(ctrl.pattern)

            ctrl.set_pattern("OBSTACLE")
            ctrl.release(None, "CLEAR")
            ctrl.set_pattern(None, "manual_stop_request")
            self.assertFalse(ctrl.is_on)

    def test_mute_silences_output_but_keeps_the_pattern(self):
        motor = FakeMotor()
        ctrl = main.VibrationController(motor=motor)
        ctrl.set_pattern("LEFT")
        time.sleep(0.1)
        ctrl.set_muted(True)
        self.assertFalse(motor.events[-1][1])
        before = len(motor.events)
        time.sleep(1.6)  # a full LEFT cycle
        self.assertEqual(ctrl.pattern, "LEFT")
        self.assertFalse(any(on for _, on in motor.events[before:]))
        ctrl.set_pattern("LEFT")
        ctrl.set_muted(False)
        self.assertTrue(motor.events[-1][1] == ctrl.is_on)
        ctrl.set_pattern(None)

    def test_dashboard_page_and_last_alert(self):
        main.receive_alert(main.AlertPayload(status="ALERT", obstacle_type="chair", direction="LEFT"))
        state = main.health_check()
        self.assertEqual(state["last_alert"]["obstacle_type"], "chair")
        self.assertEqual(state["last_alert"]["direction"], "LEFT")
        self.assertGreaterEqual(state["last_alert"]["age"], 0)
        self.assertEqual(state["vibration"]["pattern"], "OBSTACLE")
        self.assertTrue(Path(main.dashboard().path).is_file())

    def test_right_pattern_survives_repeats_then_times_out(self):
        motor = FakeMotor()
        ctrl = main.VibrationController(safety_timeout_seconds=0.6, motor=motor)
        for _ in range(8):  # repeated signal every 0.25s, longer than one 1.5s cycle
            ctrl.set_pattern("RIGHT")
            time.sleep(0.25)
        time.sleep(0.8)  # silence, nobody queries the state
        self.assertIsNone(ctrl.pattern)
        self.assertFalse(motor.events[-1][1])
        times = [t for t, _ in motor.events]
        gaps = [b - a for a, b in zip(times, times[1:])][:4]
        for got, want in zip(gaps, (0.4, 0.2, 0.4, 0.5)):
            self.assertAlmostEqual(got, want, delta=0.1)


class CameraRestartTest(unittest.TestCase):
    def test_restart_kills_then_starts_and_reports_failure(self):
        api = TestClient(main.app)
        alive = mock.Mock(**{"poll.return_value": None})
        dead = mock.Mock(**{"poll.return_value": 1})
        with mock.patch.object(main, "EDGE_DIR", ROOT / "missing"):
            self.assertEqual(api.post("/api/v1/camera/restart").status_code, 503)
        with mock.patch.object(main, "EDGE_DIR") as edge, \
                mock.patch.object(main, "CAMERA_LOG", ROOT / "test" / "camera.tmp"), \
                mock.patch.object(main.subprocess, "run") as kill, \
                mock.patch.object(main.subprocess, "Popen", side_effect=[alive, dead]) as start, \
                mock.patch.object(main.time, "sleep"):
            edge.__truediv__.return_value.exists.return_value = True
            main.last_camera_restart = float("-inf")
            self.assertTrue(api.post("/api/v1/camera/restart").json()["restarted"])
            self.assertFalse(api.post("/api/v1/camera/restart").json()["restarted"])
            self.assertEqual((kill.call_count, start.call_count), (1, 1))
            main.last_camera_restart = float("-inf")
            self.assertEqual(api.post("/api/v1/camera/restart").status_code, 500)
        (ROOT / "test" / "camera.tmp").unlink()


class OutputTest(unittest.TestCase):
    def test_passive_buzzer_gets_a_tone_and_motor_stays_on_off(self):
        class Device:
            def __init__(self, pin, frequency=None):
                self.pin, self.frequency, self.value = pin, frequency, 0

            def on(self):
                self.value = 1

        fake = mock.Mock(DigitalOutputDevice=Device, PWMOutputDevice=type("Pwm", (Device,), {}))
        with mock.patch.dict(sys.modules, {"gpiozero": fake}):
            motor, buzzer = main.make_output(17), main.make_output(17, "2000")
        motor.on()
        buzzer.on()
        self.assertEqual((motor.value, motor.frequency), (1, None))
        self.assertEqual((buzzer.value, buzzer.frequency), (0.5, 2000))


class FrameTest(unittest.TestCase):
    def test_only_recent_small_jpeg_is_served(self):
        api = TestClient(main.app)
        main.latest_frame = None
        self.assertEqual(api.get("/api/v1/frame").status_code, 404)
        self.assertEqual(api.post("/api/v1/frame", content=b"<script>").status_code, 415)
        big = b"\xff\xd8" + bytes(main.MAX_FRAME_BYTES)
        self.assertEqual(api.post("/api/v1/frame", content=big).status_code, 413)
        self.assertEqual(api.post("/api/v1/frame", content=b"\xff\xd8ok").status_code, 200)
        self.assertEqual(api.get("/api/v1/frame").content, b"\xff\xd8ok")
        main.latest_frame = (main.latest_frame[0], time.monotonic() - 4)
        self.assertEqual(api.get("/api/v1/frame").status_code, 404)

    def test_edge_uploads_resized_jpeg_at_interval(self):
        detector = client.EdgeDetector(backend_url="http://pi:8000/api/v1/alerts")
        with mock.patch.object(client.requests, "post") as post:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            detector.send_frame(frame)
            detector.send_frame(frame)
            detector._upload.join(timeout=2)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.args[0], "http://pi:8000/api/v1/frame")
        self.assertTrue(post.call_args.kwargs["data"].startswith(b"\xff\xd8"))


class FakeCapture:
    """A 100fps camera whose brightness counts up."""

    def __init__(self):
        self.count = 0
        self.settings = {}

    def set(self, prop, value):
        self.settings[prop] = value

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.01)
        self.count += 1
        return True, np.full((48, 64, 3), self.count % 256, dtype=np.uint8)


class StreamTest(unittest.TestCase):
    def test_slow_reader_gets_recent_frames(self):
        with mock.patch.object(camera_stream.cv2, "VideoCapture", return_value=FakeCapture()):
            camera = camera_stream.Camera(max_fps=20)
        server = camera_stream.make_server(camera, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cap = client.LatestFrame(f"http://127.0.0.1:{server.server_address[1]}/video")
        try:
            ok, first = cap.read()
            self.assertTrue(ok)
            time.sleep(1.0)  # about 20 frames arrive while nobody reads
            ok, latest = cap.read()
            self.assertTrue(ok)
            sent_now = camera.cap.count % 256
            self.assertLess((sent_now - int(latest[0, 0, 0])) % 256, 40)
        finally:
            cap.release()
            server.shutdown()
            server.server_close()


class CameraReopenTest(unittest.TestCase):
    def test_reopens_after_the_camera_is_replugged(self):
        gone = mock.Mock(**{"isOpened.return_value": True, "read.return_value": (False, None)})
        replugged = FakeCapture()
        with mock.patch.object(camera_stream.cv2, "VideoCapture", side_effect=[gone, replugged]):
            camera = camera_stream.Camera()
            time.sleep(2.0)
        self.assertGreater(camera.number, 0)
        gone.release.assert_called_once()
        self.assertEqual(replugged.settings[camera_stream.cv2.CAP_PROP_FRAME_WIDTH], 640)


class CameraSizeTest(unittest.TestCase):
    def test_reopens_when_the_first_open_ignores_the_size(self):
        stuck = mock.Mock(**{"read.return_value": (True, np.zeros((1080, 1920, 3), np.uint8))})
        good = FakeCapture()
        with mock.patch.object(camera_stream.cv2, "VideoCapture", side_effect=[stuck, good]), \
                mock.patch.object(camera_stream.time, "sleep"):
            self.assertIs(camera_stream.Camera._open(), good)
        stuck.release.assert_called_once()


class InferIntervalTest(unittest.TestCase):
    def test_video_runs_every_frame_but_detection_only_every_interval(self):
        calls = []

        def model(frame, verbose=False):
            calls.append(time.monotonic())
            result = mock.Mock(boxes=[])
            result.plot.side_effect = lambda img=None: img
            return [result]

        model_class = mock.Mock(return_value=mock.Mock(side_effect=model, names={}))
        started = time.monotonic()
        capture = mock.Mock()
        capture.isOpened.side_effect = lambda: time.monotonic() - started < 1.0
        capture.read.side_effect = lambda: (time.sleep(0.01) or True, np.zeros((48, 64, 3), np.uint8))

        detector = client.EdgeDetector(infer_interval=0.2)
        with mock.patch.dict(sys.modules, {"ultralytics": mock.Mock(YOLO=model_class)}), \
                mock.patch.object(client.cv2, "VideoCapture", return_value=capture), \
                mock.patch.object(client.cv2, "imshow"), \
                mock.patch.object(client.cv2, "waitKey", return_value=0), \
                mock.patch.object(client.cv2, "destroyAllWindows"), \
                mock.patch.object(client.requests, "post"), \
                mock.patch.object(detector, "send_frame") as send_frame:
            detector.run_inference_loop()
        self.assertGreater(send_frame.call_count, 30)
        self.assertTrue(3 <= len(calls) <= 7, len(calls))


class EdgeResendTest(unittest.TestCase):
    def test_failed_alert_is_retried_after_interval(self):
        detector = client.EdgeDetector()
        detector.request_llm_guidance = lambda label: None
        down = client.requests.exceptions.ConnectionError("down")
        with mock.patch.object(client.requests, "post", side_effect=down) as post:
            detector.process_detection_result(True, "person", 0.9)
            detector.process_detection_result(True, "person", 0.9)
            self.assertEqual(post.call_count, 1)
            detector.last_attempt_time -= 1
            detector.process_detection_result(True, "person", 0.9)
            self.assertEqual(post.call_count, 2)
            self.assertEqual(post.call_args.kwargs["json"]["status"], "ALERT")
            detector.process_detection_result(True, "person", 0.9, "LEFT")
            self.assertEqual(post.call_args.kwargs["json"]["direction"], "LEFT")


if __name__ == "__main__":
    unittest.main()
