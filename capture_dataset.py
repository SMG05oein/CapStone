"""Capture webcam frames into datasets/capstone_focus/images/train for labeling."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2

OUT = Path(__file__).resolve().parent / "datasets" / "capstone_focus" / "images" / "train"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "val").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (Path(__file__).resolve().parent / "datasets" / "capstone_focus" / "labels" / split).mkdir(
            parents=True, exist_ok=True
        )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Webcam open failed")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    saved = 0
    print(f"Saving to {OUT}")
    print("s = save frame | q = quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        cv2.putText(
            view,
            f"saved {saved} | s=save q=quit",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow("dataset capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
            path = OUT / name
            cv2.imwrite(str(path), frame)
            saved += 1
            print(f"saved {path.name}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {saved} frames in {OUT}")


if __name__ == "__main__":
    main()
