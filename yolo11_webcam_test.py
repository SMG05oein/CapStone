"""YOLO tactile-paving guidance with obstacle awareness (webcam / image / video)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import cv2

from detect_focus import (
    YOLO_FOCUS,
    detect_braille_blocks,
    detect_street_lamp_candidates,
    detect_yolo_focus,
    draw_detections,
)
from tactile_guidance import DirectionBeeper, TactileGuidance, draw_guidance, tactile_target


DEFAULT_MODEL = Path(__file__).parent / "datasets/guidance_tactile/weights/guidance_tactile.pt"
DEFAULT_OBSTACLE_MODEL = "yolo11n.pt"

# Obstacles the walker should avoid (COCO + lamp heuristics).
AVOID_LABELS = {
    "person",
    "bicycle",
    "motorcycle",
    "kickboard_proxy",
    "streetlight",
    "street_lamp_candidate",
}

# Always draw these from the guidance seg model (not only masks).
GUIDANCE_DRAW = {
    "tactile_directional",
    "tactile_warning",
    "crosswalk",
    "streetlight",
}


def _ahead_obstacle_note(detections: list[dict], width: int, height: int) -> str | None:
    """Flag avoid-objects that sit in the lower-center walking corridor."""
    x0, x1 = width * 0.22, width * 0.78
    y0 = height * 0.42
    hits: list[str] = []
    for det in detections:
        if det["label"] not in AVOID_LABELS:
            continue
        bx0, by0, bx1, by1 = det["bbox"]
        cx = 0.5 * (bx0 + bx1)
        # bottom of box near camera / crossing the corridor
        if by1 < y0 or cx < x0 or cx > x1:
            continue
        hits.append(det["label"])
    if not hits:
        return None
    counts = Counter(hits)
    parts = [f"{label}:{counts[label]}" for label in sorted(counts)]
    return "AVOID " + " ".join(parts)


def _guidance_dets(result, names: dict, conf_th: float) -> list[dict]:
    """Boxes for tactile / crosswalk / streetlight so they stay visible on screen."""
    out: list[dict] = []
    if result.boxes is None:
        return out
    for box in result.boxes:
        class_id = int(box.cls.item())
        name = names.get(class_id, "")
        if name not in GUIDANCE_DRAW:
            continue
        conf = float(box.conf.item())
        if conf < conf_th:
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        out.append(
            {
                "label": name,
                "source": "guidance",
                "confidence": round(conf, 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )
    return out


def _polyline_target(polyline: list[list[float]], height: int) -> tuple[int, int] | None:
    """Fallback guidance point from HSV braille centerline."""
    if len(polyline) < 4:
        return None
    # prefer a point near the lower third of the tracked strip
    y_goal = 0.78 * height
    best = min(polyline, key=lambda p: abs(p[1] - y_goal))
    if best[1] < 0.45 * height:
        return None
    return int(best[0]), int(best[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument(
        "--obstacle-model",
        default=DEFAULT_OBSTACLE_MODEL,
        help="COCO YOLO weights for person/bike/motorcycle/kickboard proxy.",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--source", type=Path, help="Test on a local image or video instead of the webcam.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence for tactile/crosswalk seg model.")
    parser.add_argument("--obstacle-conf", type=float, default=0.40, help="Confidence for COCO obstacles.")
    parser.add_argument("--obstacle-every", type=int, default=2, help="Run obstacle YOLO every N frames.")
    parser.add_argument("--no-lamp", action="store_true")
    parser.add_argument("--seconds", type=float, default=0.0, help="0 = until 'q' or end of input")
    parser.add_argument("--no-show", action="store_true", help="Run without opening a preview window.")
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--mute", action="store_true")
    audio.add_argument("--beep-test", choices=("left", "right"), help="Play a direction cue and exit.")
    parser.add_argument("--buzzer-pin", type=int, help="BCM GPIO pin of a Raspberry Pi active buzzer.")
    parser.add_argument("--buzzer-active-low", action="store_true", help="Use an active-low buzzer module.")
    args = parser.parse_args()
    if args.buzzer_active_low and args.buzzer_pin is None:
        parser.error("--buzzer-active-low requires --buzzer-pin.")
    if args.obstacle_every < 1:
        parser.error("--obstacle-every must be >= 1.")

    if args.beep_test:
        beeper = DirectionBeeper(args.buzzer_pin, args.buzzer_active_low)
        try:
            beeper.test(args.beep_test.upper())
        finally:
            beeper.close()
        return

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    obstacle_model = YOLO(args.obstacle_model)
    directional_class = next(
        (class_id for class_id, name in model.names.items() if name == "tactile_directional"),
        None,
    )
    guidance = None
    if model.task == "segment":
        if directional_class is None:
            parser.error("The segmentation model needs a tactile_directional class.")
        guidance = TactileGuidance()
    classes = (
        [class_id for class_id, name in model.names.items() if not args.no_lamp or name != "streetlight"]
        if guidance is not None
        else list(YOLO_FOCUS)
    )
    obstacle_classes = list(YOLO_FOCUS)

    window = "Tactile Guidance" if guidance else "Focus Webcam"
    if guidance:
        print("LEFT: 1 beep | RIGHT: 2 beeps | ALIGNED / NO PATH: quiet")
        print("Obstacles: person / bicycle / motorcycle / kickboard / streetlight")
    print(
        f"Model: {args.model} | conf>={args.conf} | "
        f"obstacles: {args.obstacle_model} conf>={args.obstacle_conf} every {args.obstacle_every} | "
        f"device: {device}"
    )
    if not args.no_show:
        print("Press 'q' or Esc to quit.")

    still = None
    cap = None
    beeper = None
    start = time.perf_counter()
    frame_count = 0
    last_direction = None
    cached_obstacles: list[dict] = []
    try:
        if args.source is not None:
            if not args.source.is_file():
                parser.error(f"Source file does not exist: {args.source}")
            if cv2.haveImageReader(str(args.source)):
                still = cv2.imread(str(args.source))
            if still is None:
                cap = cv2.VideoCapture(str(args.source))
        else:
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            cap = cv2.VideoCapture(args.camera, backend)
            if backend == cv2.CAP_DSHOW and not cap.isOpened():
                cap.open(args.camera, cv2.CAP_MSMF)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if cap is not None and not cap.isOpened():
            raise RuntimeError(f"Could not open {args.source or f'camera {args.camera}'}.")

        if guidance is not None and not args.mute:
            beeper = DirectionBeeper(args.buzzer_pin, args.buzzer_active_low)

        while True:
            if still is None:
                ok, frame = cap.read()
                if not ok:
                    if args.source is None or not frame_count:
                        raise RuntimeError("Could not read a frame from the capture device.")
                    break
            else:
                frame = still

            height, width = frame.shape[:2]
            if max(height, width) > 1280:
                scale = 1280 / max(height, width)
                frame = cv2.resize(
                    frame,
                    (round(width * scale), round(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )
                height, width = frame.shape[:2]

            # Obstacle YOLO is heavier; reuse last result between frames for FPS.
            if frame_count % args.obstacle_every == 0:
                cached_obstacles = detect_yolo_focus(
                    obstacle_model.predict(
                        frame,
                        device=device,
                        conf=args.obstacle_conf,
                        classes=obstacle_classes,
                        verbose=False,
                        imgsz=640,
                    )[0],
                    args.obstacle_conf,
                )
                if not args.no_lamp:
                    cached_obstacles.extend(detect_street_lamp_candidates(frame))
            obstacles = list(cached_obstacles)

            if guidance is not None:
                result = model.predict(
                    frame,
                    device=device,
                    conf=args.conf,
                    classes=classes,
                    retina_masks=True,
                    verbose=False,
                    imgsz=640,
                )[0]
                guidance_dets = _guidance_dets(result, model.names, args.conf)
                # keep streetlights in the avoid list too
                obstacles.extend(d for d in guidance_dets if d["label"] == "streetlight")

                target = tactile_target(result, directional_class)
                braille = detect_braille_blocks(frame)
                if target is None and braille:
                    target = _polyline_target(braille[0]["polyline"], height)

                direction = guidance.update(target, frame.shape[1])
                if direction != last_direction:
                    print(f"Guidance: {direction}", flush=True)
                    last_direction = direction
                if beeper is not None:
                    try:
                        if still is None:
                            beeper.update(direction, time.perf_counter())
                        elif direction in {"LEFT", "RIGHT"}:
                            beeper.test(direction)
                    except (OSError, RuntimeError) as exc:
                        print(f"Audio playback unavailable: {exc}", file=sys.stderr)
                        beeper.close()
                        beeper = None
                annotated = result.plot(boxes=False, conf=False, labels=False)
                # explicit boxes/labels for tactile + crosswalk (masks alone are easy to miss)
                annotated = draw_detections(annotated, guidance_dets)
                annotated = draw_detections(annotated, braille)
                annotated = draw_detections(annotated, obstacles)
                note = _ahead_obstacle_note(obstacles, width, height)
                draw_guidance(annotated, direction, target, note)
            else:
                result = model.predict(
                    frame, device=device, conf=args.conf, classes=classes, verbose=False
                )[0]
                detections = detect_yolo_focus(result, args.conf)
                detections.extend(detect_braille_blocks(frame))
                detections.extend(obstacles)
                annotated = draw_detections(frame, detections)
                counts = Counter(detection["label"] for detection in detections)
                summary = " ".join(f"{label}:{count}" for label, count in sorted(counts.items())) or "none"
                fps = (frame_count + 1) / max(0.001, time.perf_counter() - start)
                cv2.putText(
                    annotated,
                    f"{summary} | FPS {fps:.1f}",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            frame_count += 1
            now = time.perf_counter()
            if not args.no_show:
                cv2.imshow(window, annotated)
                delay = 1 if still is None else (max(1, round(args.seconds * 1000)) if args.seconds else 0)
                if cv2.waitKey(delay) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            if still is not None or (args.seconds > 0 and now - start >= args.seconds):
                break
    finally:
        if cap is not None:
            cap.release()
        if beeper is not None:
            beeper.close()
        if not args.no_show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    print(f"Frames: {frame_count} | Duration: {elapsed:.2f}s | Avg FPS: {frame_count / elapsed:.2f}")


if __name__ == "__main__":
    main()
