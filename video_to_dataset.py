"""
Campus video → dataset frames + auto weak labels (YOLO + braille polyline).

Usage:
  1. Put videos in raw_videos/  (mp4/mov/avi/mkv)
  2. py -3.12 video_to_dataset.py
  3. Review labels under datasets/capstone_focus/ (auto = draft, not final)

Auto labels are a starting point. Braille false positives / missed kickboards
still need human (or Roboflow) correction before training.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from detect_focus import (
    YOLO_FOCUS,
    detect_braille_blocks,
    detect_street_lamp_candidates,
    detect_yolo_focus,
    draw_detections,
)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw_videos"
DATA = ROOT / "datasets" / "capstone_focus"
IMG_TRAIN = DATA / "images" / "train"
IMG_VAL = DATA / "images" / "val"
LBL_TRAIN = DATA / "labels" / "train"
LBL_VAL = DATA / "labels" / "val"
PREVIEWS = DATA / "auto_previews"
MANIFEST = DATA / "auto_label_manifest.jsonl"

CLASS_ID = {
    "braille_block": 0,
    "person": 1,
    "bicycle": 2,
    "motorcycle": 3,
    "kickboard": 4,
    "kickboard_proxy": 4,
    "street_lamp": 5,
    "street_lamp_candidate": 5,
}

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def ensure_dirs() -> None:
    for p in (RAW_DIR, IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL, PREVIEWS):
        p.mkdir(parents=True, exist_ok=True)


def polyline_to_strip_polygon(
    polyline: list[list[float]], width_px: float, w: int, h: int
) -> list[tuple[float, float]]:
    """Expand centerline into a thin polygon for YOLO-seg."""
    import numpy as np

    pts = np.array(polyline, dtype=np.float32)
    if len(pts) < 2:
        return []

    left, right = [], []
    for i in range(len(pts)):
        if i == 0:
            d = pts[1] - pts[0]
        elif i == len(pts) - 1:
            d = pts[-1] - pts[-2]
        else:
            d = pts[i + 1] - pts[i - 1]
        nrm = float(np.hypot(d[0], d[1])) + 1e-6
        nx, ny = -d[1] / nrm, d[0] / nrm  # normal
        hw = width_px / 2.0
        left.append((pts[i][0] + nx * hw, pts[i][1] + ny * hw))
        right.append((pts[i][0] - nx * hw, pts[i][1] - ny * hw))

    poly = left + right[::-1]
    clipped = []
    for x, y in poly:
        clipped.append((float(np.clip(x, 0, w - 1)), float(np.clip(y, 0, h - 1))))
    return clipped


def bbox_to_polygon(bbox: list[float]) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = bbox
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def to_yolo_seg_line(cls_id: int, polygon: list[tuple[float, float]], w: int, h: int) -> str:
    coords = []
    for x, y in polygon:
        coords.append(f"{x / w:.6f}")
        coords.append(f"{y / h:.6f}")
    return f"{cls_id} " + " ".join(coords)


def dets_to_label_text(dets: list[dict], w: int, h: int) -> str:
    lines: list[str] = []
    for d in dets:
        label = d["label"]
        if label not in CLASS_ID:
            continue
        cls_id = CLASS_ID[label]
        if d.get("geometry") == "polyline" and d.get("polyline"):
            poly = polyline_to_strip_polygon(d["polyline"], width_px=max(12.0, h * 0.02), w=w, h=h)
        elif "bbox" in d:
            poly = bbox_to_polygon(d["bbox"])
        else:
            continue
        if len(poly) < 3:
            continue
        lines.append(to_yolo_seg_line(cls_id, poly, w, h))
    return "\n".join(lines) + ("\n" if lines else "")


def extract_and_label(
    video_path: Path,
    model: YOLO,
    device,
    every_n: int,
    conf: float,
    val_ratio: float,
    save_preview: bool,
    no_lamp: bool,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[skip] cannot open {video_path.name}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"\n[{video_path.name}] fps≈{fps:.1f} frames≈{total} sample every {every_n}")

    saved = 0
    idx = 0
    stem = video_path.stem.replace(" ", "_")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every_n != 0:
            idx += 1
            continue

        h, w = frame.shape[:2]
        results = model.predict(
            frame,
            device=device,
            conf=conf,
            classes=list(YOLO_FOCUS.keys()),
            verbose=False,
        )[0]
        dets = detect_yolo_focus(results, conf)
        dets.extend(detect_braille_blocks(frame))
        if not no_lamp:
            dets.extend(detect_street_lamp_candidates(frame))

        split = "val" if random.random() < val_ratio else "train"
        img_dir = IMG_VAL if split == "val" else IMG_TRAIN
        lbl_dir = LBL_VAL if split == "val" else LBL_TRAIN

        name = f"{stem}_f{idx:06d}"
        img_path = img_dir / f"{name}.jpg"
        lbl_path = lbl_dir / f"{name}.txt"

        cv2.imwrite(str(img_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        lbl_path.write_text(dets_to_label_text(dets, w, h), encoding="utf-8")

        if save_preview and dets:
            prev = draw_detections(frame, dets)
            cv2.imwrite(str(PREVIEWS / f"{name}.jpg"), prev)

        with MANIFEST.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "image": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                        "split": split,
                        "video": video_path.name,
                        "frame_idx": idx,
                        "n_objects": len(dets),
                        "labels": [d["label"] for d in dets],
                        "auto": True,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        saved += 1
        if saved % 20 == 0:
            print(f"  saved {saved} frames...")
        idx += 1

    cap.release()
    print(f"  done → {saved} frames from {video_path.name}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Video → auto-labeled YOLO-seg dataset")
    parser.add_argument("--videos", type=Path, default=RAW_DIR, help="Folder of campus videos")
    parser.add_argument("--every", type=int, default=15, help="Keep 1 frame every N frames (~0.5s at 30fps)")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--no-lamp", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    videos = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in VIDEO_EXTS) if args.videos.exists() else []
    if not videos:
        print(f"No videos in {args.videos.resolve()}")
        print("Put campus mp4/mov files there, then re-run.")
        return

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    model.to(device)
    print(f"device={device} | videos={len(videos)} | every={args.every}")

    if MANIFEST.exists():
        MANIFEST.unlink()

    total = 0
    for vp in videos:
        total += extract_and_label(
            vp,
            model,
            device,
            every_n=max(1, args.every),
            conf=args.conf,
            val_ratio=args.val_ratio,
            save_preview=not args.no_preview,
            no_lamp=args.no_lamp,
        )

    print("\n=== Summary ===")
    print(f"Frames saved: {total}")
    print(f"Images: {DATA / 'images'}")
    print(f"Labels: {DATA / 'labels'}  (YOLO-seg, AUTO draft)")
    print(f"Previews: {PREVIEWS}")
    print(f"Manifest: {MANIFEST}")
    print("\nNext: review/fix wrong braille/lamp labels, then:")
    print("  yolo segment train data=datasets/capstone_focus/data.yaml model=yolo11n-seg.pt epochs=100")


if __name__ == "__main__":
    main()
