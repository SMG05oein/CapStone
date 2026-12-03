"""Focus detectors: YOLO (person/bike/motorcycle) + braille centerline (polyline)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# COCO ids we care about from pretrained YOLO11
YOLO_FOCUS = {
    0: "person",
    1: "bicycle",
    3: "motorcycle",
    36: "skateboard",  # weak proxy for kickboard; often misses e-scooters
}

LABEL_ALIAS = {
    "skateboard": "kickboard_proxy",
}


def detect_yolo_focus(results, conf_th: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if results.boxes is None:
        return out
    for box in results.boxes:
        cls_id = int(box.cls.item())
        if cls_id not in YOLO_FOCUS:
            continue
        conf = float(box.conf.item())
        if conf < conf_th:
            continue
        name = YOLO_FOCUS[cls_id]
        label = LABEL_ALIAS.get(name, name)
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        out.append(
            {
                "label": label,
                "source": "yolo",
                "confidence": round(conf, 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )
    return out


def _lab_b_chroma(frame_bgr: np.ndarray) -> np.ndarray:
    """LAB b* channel — higher on true yellow pigment than sunlit gray sidewalk."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    return lab[:, :, 2].astype(np.float32)


def _yellow_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Weathered tactile yellow/beige (moderate S), NOT vivid roadway paint.
    Cap S so high-saturation lane paint is excluded from the mask.
    Keep vertical CLOSE mild so adjacent road yellow does not merge into one blob.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # dull/worn tactile blocks (S floor low enough for faded campus blocks)
    lower = np.array([8, 24, 40], dtype=np.uint8)
    upper = np.array([40, 175, 255], dtype=np.uint8)  # S<=175 drops vivid lane paint
    mask = cv2.inRange(hsv, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # light vertical bridge across grout gaps only
    vker = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, vker, iterations=1)
    return mask


def _row_yellow_segments(row_mask: np.ndarray) -> list[tuple[int, int, float]]:
    """Return (x0, x1, center) for each contiguous yellow run in a 1D row."""
    cols = np.flatnonzero(row_mask > 0)
    if cols.size == 0:
        return []
    segs: list[tuple[int, int, float]] = []
    start = int(cols[0])
    prev = int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c > prev + 1:
            segs.append((start, prev, 0.5 * (start + prev)))
            start = c
        prev = c
    segs.append((start, prev, 0.5 * (start + prev)))
    return segs


def _is_lane_paint_polyline(
    xs: list[float],
    ys: list[float],
    w: int,
    h: int,
    mean_sat: float | None = None,
    edge_frac: float | None = None,
    path_dens: float | None = None,
) -> bool:
    """
    Roadway yellow paint tends to be:
    - high HSV saturation (vivid paint), and/or
    - a wide sweep hugging the frame edge.
    Weathered tactile blocks are usually lower-saturation yellow and interior.
    """
    if mean_sat is not None and mean_sat >= 170.0:
        return True
    if len(xs) < 8:
        return False
    x = np.array(xs, dtype=np.float64)
    x_span = float(x.max() - x.min())
    if x_span >= w * 0.52:
        return True
    if edge_frac is not None and edge_frac >= 0.28:
        return True
    if edge_frac is not None and edge_frac >= 0.12 and x_span >= w * 0.36:
        return True
    if path_dens is not None and path_dens < 0.55:
        return True
    return False


def _follow_from_seed(
    mask: np.ndarray,
    seed_cx: float,
    seed_y: int,
    seed_w: float,
    step: int,
    max_strip_w: int,
    bump_w: int,
    max_jump: int,
    search_pad: int,
    chroma: np.ndarray | None = None,
    sat: np.ndarray | None = None,
) -> list[list[float]]:
    """
    Walk bottom→top with stickiness. Prefer higher HSV-S so the path stays on
    real tactile pigment, not pale sunlit sidewalk next to it.
    """
    h, w = mask.shape[:2]
    pts: list[list[float]] = [[round(seed_cx, 1), float(seed_y)]]
    prev_x = float(seed_cx)
    prev_w = float(seed_w)
    miss = 0

    for y in range(seed_y - step, int(h * 0.28), -step):
        gate = max(max_jump + 2, search_pad)
        x0 = max(0, int(prev_x - gate))
        x1 = min(w, int(prev_x + gate) + 1)
        local = np.zeros(w, dtype=np.uint8)
        local[x0:x1] = mask[y, x0:x1]
        segs = _row_yellow_segments(local)

        scored: list[tuple[float, float, float]] = []
        for a, b, c in segs:
            width = b - a + 1
            if width < 3:
                continue
            if width > max_strip_w:
                lo = max(a, int(round(prev_x - max_jump)))
                hi = min(b, int(round(prev_x + max_jump)))
                if hi < lo:
                    continue
                # blend local S-peak with S-centroid so path sits on block body, not wall lip
                xs_list: list[int] = []
                ws_list: list[float] = []
                best_x = int(np.clip(prev_x, lo, hi))
                best_v = -1e9
                for x in range(lo, hi + 1):
                    if mask[y, x] == 0:
                        continue
                    s_term = float(sat[y, x]) if sat is not None else 60.0
                    if s_term < 55.0:
                        continue
                    xs_list.append(x)
                    ws_list.append(max(1.0, s_term - 45.0))
                    v = s_term - 0.2 * abs(x - prev_x)
                    if v > best_v:
                        best_v = v
                        best_x = x
                if not xs_list:
                    continue
                centroid = float(
                    np.average(np.array(xs_list, dtype=np.float64), weights=np.array(ws_list))
                )
                c = 0.55 * float(best_x) + 0.45 * centroid
                width = float(max_strip_w)
            dist = abs(c - prev_x)
            if dist > max_jump:
                continue
            if width >= bump_w and width > prev_w * 1.8:
                continue
            ci = int(c)
            patch = mask[y, max(0, ci - 4) : min(w, ci + 5)]
            if patch.size == 0 or float(patch.mean()) < 40.0:
                continue
            if sat is not None:
                s_new = float(sat[y, ci])
                pi = int(np.clip(prev_x, 0, w - 1))
                s_prev = float(sat[y, pi]) if mask[y, pi] else s_new
                # don't slide onto much paler sidewalk wash
                if dist > max_jump * 0.4 and s_new + 6.0 < s_prev:
                    continue
            hw = max(4, int(width) // 2)
            y0 = max(0, y - 5 * step)
            col = mask[y0:y, max(0, ci - hw) : min(w, ci + hw + 1)]
            support = float(col.mean()) / 255.0 if col.size else 0.0
            if support < 0.12:
                continue
            width_pen = abs(width - prev_w) / max(prev_w, 1.0)
            s_bonus = -0.08 * (float(sat[y, ci]) - 55.0) if sat is not None else 0.0
            scored.append(
                (dist * 3.2 + 8.0 * width_pen + 18.0 * (1.0 - support) + s_bonus, c, width)
            )

        if not scored:
            miss += 1
            if miss <= 2:
                pts.append([round(prev_x, 1), float(y)])
                continue
            break

        scored.sort(key=lambda t: t[0])
        _, c, width = scored[0]
        miss = 0
        # allow perspective diagonal (tactile runs up-left/right in ego view)
        prev_x = 0.5 * prev_x + 0.5 * float(c)
        prev_w = 0.7 * prev_w + 0.3 * float(width)
        pts.append([round(prev_x, 1), float(y)])

    while len(pts) >= 6:
        x, y = pts[-1]
        xi, yi = int(x), int(y)
        tip = float(mask[max(0, yi - 2) : yi + 3, max(0, xi - 5) : xi + 6].mean()) / 255.0
        if tip >= 0.25:
            break
        pts.pop()

    if len(pts) < 6:
        return []
    arr = np.array(pts, dtype=np.float32)
    for _ in range(3):
        arr[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in arr]


def _seed_candidates_from_row(
    mask: np.ndarray,
    y: int,
    max_strip_w: int,
    chroma: np.ndarray | None = None,
    sat: np.ndarray | None = None,
) -> list[tuple[float, float, int, float]]:
    """Return (width, cx, y, rank). Prefer high-S pigment ridge over pale sidewalk."""
    h, w = mask.shape[:2]
    out: list[tuple[float, float, int, float]] = []
    for a, b, c in _row_yellow_segments(mask[y]):
        width = b - a + 1
        if width < 3:
            continue
        if width <= max_strip_w:
            cands = [(float(width), float(c))]
        else:
            # pale sidewalk fills left of the yellow mass; keep right/middle band
            left_cut = a + int(width * 0.42)
            half = max_strip_w // 2
            step_x = max(half, 24)
            start = max(a + half, left_cut)
            end = b - half
            cands = [
                (float(max_strip_w), float(cx))
                for cx in range(start, end + 1, step_x)
            ]
            # S-weighted center of pigment in the kept band = strip midline
            if sat is not None and end > start:
                xs_list: list[int] = []
                ws_list: list[float] = []
                for x in range(start, end + 1):
                    if mask[y, x] == 0:
                        continue
                    s = float(sat[y, x])
                    if s < 70.0 or s > 145.0:
                        continue
                    xs_list.append(x)
                    ws_list.append(s - 45.0)
                if len(xs_list) >= 6:
                    cx = float(np.average(np.array(xs_list, dtype=np.float64), weights=np.array(ws_list)))
                    cands.append((float(max_strip_w), cx))
        for sw, sc in cands:
            if sc < w * 0.06 or sc > w * 0.94:
                continue
            hw = max(4, int(sw) // 2)
            x0, x1 = max(0, int(sc - hw)), min(w, int(sc + hw) + 1)
            y0 = max(0, y - int(h * 0.22))
            support = float(np.mean(mask[y0:y, x0:x1])) / 255.0
            if support < 0.10:
                continue
            local_s = float(sat[y, int(sc)]) if sat is not None else 60.0
            # saturation dominates: real blocks >> washed sidewalk
            rank = support * 0.25 + (local_s / 120.0) * 1.15 + min(sw, max_strip_w) / max_strip_w * 0.25
            out.append((sw, sc, y, rank))
    return out


def _track_centerline(
    mask: np.ndarray,
    step: int = 3,
    chroma: np.ndarray | None = None,
    sat: np.ndarray | None = None,
) -> list[list[float]]:
    """Pick the sticky high-saturation track (real tactile, not sidewalk wash)."""
    h, w = mask.shape[:2]
    max_strip_w = max(70, int(w * 0.26))
    bump_w = max(120, int(w * 0.40))
    max_jump = max(18, int(w * 0.042))
    search_pad = max(28, int(w * 0.065))

    ranked: list[tuple[float, float, float, int]] = []
    for y in range(h - 1, int(h * 0.55), -max(2, step)):
        for sw, sc, sy, rank in _seed_candidates_from_row(
            mask, y, max_strip_w, chroma=chroma, sat=sat
        ):
            ranked.append((rank, sw, sc, sy))
        if len(ranked) >= 28:
            break

    # Force seeds at local S-maxima near the camera (strip centers, not wall glare).
    if sat is not None:
        y_seed = h - 1 - step
        row = sat[y_seed].copy()
        row[mask[y_seed] == 0] = 0.0
        blur = cv2.GaussianBlur(row.reshape(1, -1), (1, 61), 0).ravel()
        peaks: list[tuple[int, float]] = []
        for x in range(int(w * 0.18), int(w * 0.88)):
            if blur[x] < 68.0:
                continue
            if blur[x] >= blur[x - 2] and blur[x] >= blur[x + 2] and blur[x] >= blur[x - 1] and blur[x] >= blur[x + 1]:
                if peaks and x - peaks[-1][0] < 36:
                    if blur[x] > peaks[-1][1]:
                        peaks[-1] = (x, float(blur[x]))
                else:
                    peaks.append((x, float(blur[x])))
        for px, ps in peaks:
            # upward support in a narrow column — real tactile continues forward
            hw = max(6, max_strip_w // 8)
            y0 = max(0, y_seed - int(h * 0.22))
            support = float(np.mean(mask[y0:y_seed, max(0, px - hw) : min(w, px + hw + 1)])) / 255.0
            if support < 0.12:
                continue
            # near-camera directional pads usually sit toward the wall (right in ego view)
            side = (px / w) * 0.85
            rank = ps / 55.0 + support * 1.0 + side
            ranked.append((rank + 1.0, float(max_strip_w // 2), float(px), y_seed))

        # also seed on the right side of the widest near-field yellow pad
        widest = None
        for a, b, _c in _row_yellow_segments(mask[y_seed]):
            if widest is None or (b - a) > (widest[1] - widest[0]):
                widest = (a, b)
        if widest is not None and (widest[1] - widest[0]) > max_strip_w:
            xs = [
                x
                for x in range(widest[0], widest[1] + 1)
                if mask[y_seed, x] and 70.0 <= float(sat[y_seed, x]) <= 145.0
            ]
            if len(xs) >= 8:
                # ~85th percentile = right half of the pad (matches hand-drawn guidance)
                # ~75th pct: on the pad but not the wall-side outer lip
                px = xs[int((len(xs) - 1) * 0.75)]
                ranked.append((6.0, float(max_strip_w // 2), float(px), y_seed))

    ranked.sort(reverse=True)

    uniq: list[tuple[float, float, int]] = []
    used_x: list[float] = []
    for rank, sw, sc, sy in ranked:
        if any(abs(sc - ux) < w * 0.05 for ux in used_x):
            continue
        uniq.append((sw, sc, sy))
        used_x.append(sc)
        if len(uniq) >= 8:
            break
    if not uniq:
        return []

    best_poly: list[list[float]] = []
    best_score = -1.0
    for seed_w, seed_cx, seed_y in uniq:
        poly = _follow_from_seed(
            mask,
            seed_cx,
            seed_y,
            seed_w,
            step,
            max_strip_w,
            bump_w,
            max_jump,
            search_pad,
            chroma=chroma,
            sat=sat,
        )
        if len(poly) < 10:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x_span = max(xs) - min(xs)
        y_span = max(ys) - min(ys)
        if x_span > w * 0.50 or y_span < h * 0.18:
            continue
        # left frame edge ≈ roadway; right edge can still be valid sidewalk tactile
        left_edge = sum(1 for x in xs if x < w * 0.10) / len(xs)
        dens = []
        sats = []
        for x, y in poly[::4]:
            xi, yi = int(x), int(y)
            dens.append(
                float(mask[max(0, yi - 2) : yi + 3, max(0, xi - 5) : xi + 6].mean()) / 255.0
            )
            if sat is not None:
                sats.append(float(sat[yi, xi]))
        md = float(np.mean(dens)) if dens else 0.0
        mean_s = float(np.mean(sats)) if sats else 60.0
        # near-field S (bottom third of the polyline) — must look like real pigment
        n_bot = max(3, len(poly) // 3)
        bot_s = (
            float(np.mean([float(sat[int(y), int(x)]) for x, y in poly[:n_bot]]))
            if sat is not None
            else mean_s
        )
        if left_edge >= 0.30 or md < 0.55:
            continue
        if mean_s < 58.0 or bot_s < 55.0:
            continue
        # bottom x: prefer tracks that start on the near-field pad (often right side)
        bot_x = float(np.mean([p[0] for p in poly[:n_bot]]))
        score = (
            (mean_s / 100.0) * 2.8
            + (bot_s / 100.0) * 2.2
            + (y_span / h) * (mean_s / 75.0) * 1.3
            + md * 0.5
            + (bot_x / w) * 1.2
            + min(seed_w, max_strip_w) / max_strip_w * 0.5
            - (x_span / w) * 0.5
            - left_edge * 2.0
        )
        if score > best_score:
            best_score = score
            best_poly = poly
    return best_poly


def detect_braille_blocks(frame_bgr: np.ndarray) -> list[dict[str, Any]]:
    """
    Track yellow tactile strip centerline for guidance.
    Drops roadway yellow lane paint (wide straight sweep) and bump jumps.
    """
    h, w = frame_bgr.shape[:2]
    mask = _yellow_mask(frame_bgr)
    mask[: int(h * 0.28), :] = 0
    chroma = _lab_b_chroma(frame_bgr)
    sat = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)

    polyline = _track_centerline(mask, step=max(2, h // 180), chroma=chroma, sat=sat)
    if len(polyline) < 6:
        return []

    ys = [p[1] for p in polyline]
    xs = [p[0] for p in polyline]
    if max(ys) < h * 0.60:
        return []

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    sats = []
    dens = []
    for x, y in polyline[:: max(1, len(polyline) // 20)]:
        xi, yi = int(x), int(y)
        if 0 <= yi < h and 0 <= xi < w:
            sats.append(float(hsv[yi, xi, 1]))
            dens.append(float(mask[max(0, yi - 2) : yi + 3, max(0, xi - 5) : xi + 6].mean()) / 255.0)
    mean_sat = float(np.mean(sats)) if sats else 0.0
    path_dens = float(np.mean(dens)) if dens else 0.0
    # only left edge counts as roadway; right-side tactile near a wall is valid
    edge_frac = sum(1 for x in xs if x < w * 0.10) / max(1, len(xs))

    # reject 차도 황색선 (vivid paint / left-edge sweep)
    if _is_lane_paint_polyline(
        xs, ys, w, h, mean_sat=mean_sat, edge_frac=edge_frac, path_dens=path_dens
    ):
        return []

    plen = 0.0
    max_step_dx = 0.0
    for i in range(1, len(polyline)):
        dx = abs(polyline[i][0] - polyline[i - 1][0])
        dy = abs(polyline[i][1] - polyline[i - 1][1])
        plen += float(np.hypot(dx, dy))
        max_step_dx = max(max_step_dx, dx)
    if plen < h * 0.08:
        return []

    if max_step_dx > max(25, w * 0.06):
        return []

    conf = min(0.99, 0.55 + 0.25 * min(1.0, plen / h))
    x1, x2 = float(min(xs)), float(max(xs))
    y1, y2 = float(min(ys)), float(max(ys))
    return [
        {
            "label": "tactile_directional",
            "source": "hsv_track",
            "confidence": round(conf, 4),
            "geometry": "polyline",
            "polyline": polyline,
            "bbox": [x1, y1, x2, y2],
            "length_px": round(plen, 1),
            "y_mean": round(float(sum(ys) / len(ys)), 1),
        }
    ]


def detect_speed_bump_candidates(frame_bgr: np.ndarray) -> list[dict[str, Any]]:
    """Deprecated: speed bumps are out of scope — always empty."""
    return []


def detect_street_lamp_candidates(frame_bgr: np.ndarray) -> list[dict[str, Any]]:
    """Rough vertical-pole candidates until a custom lamp class is trained."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)
    roi = edges[0 : int(h * 0.75), :]
    lines = cv2.HoughLinesP(
        roi, 1, np.pi / 180, threshold=80, minLineLength=int(h * 0.18), maxLineGap=12
    )
    if lines is None:
        return []

    candidates: list[dict[str, Any]] = []
    flat = lines.reshape(-1, 4)
    for x1, y1, x2, y2 in flat:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if dy < 1 or dx / dy > 0.25:
            continue
        length = float(np.hypot(dx, dy))
        if length < h * 0.2:
            continue
        pad = 18
        bx1 = max(0, min(x1, x2) - pad)
        bx2 = min(w - 1, max(x1, x2) + pad)
        by1 = max(0, min(y1, y2))
        by2 = min(h - 1, max(y1, y2) + int(h * 0.05))
        conf = min(0.75, 0.35 + length / h)
        candidates.append(
            {
                "label": "street_lamp_candidate",
                "source": "hough",
                "confidence": round(conf, 4),
                "bbox": [float(bx1), float(by1), float(bx2), float(by2)],
            }
        )

    candidates.sort(key=lambda d: d["confidence"], reverse=True)
    kept: list[dict[str, Any]] = []
    for c in candidates:
        cx = (c["bbox"][0] + c["bbox"][2]) / 2
        if any(abs(cx - (k["bbox"][0] + k["bbox"][2]) / 2) < w * 0.05 for k in kept):
            continue
        kept.append(c)
        if len(kept) >= 3:
            break
    return kept


def draw_detections(frame_bgr: np.ndarray, dets: list[dict[str, Any]]) -> np.ndarray:
    colors = {
        "person": (0, 255, 0),
        "bicycle": (255, 128, 0),
        "motorcycle": (0, 128, 255),
        "kickboard_proxy": (255, 0, 255),
        "braille_block": (0, 255, 255),
        "tactile_directional": (0, 255, 255),
        "tactile_warning": (0, 165, 255),
        "speed_bump": (0, 0, 255),
        "street_lamp_candidate": (255, 255, 0),
        "streetlight": (255, 255, 0),
        "crosswalk": (0, 255, 0),
    }
    out = frame_bgr.copy()
    for d in dets:
        color = colors.get(d["label"], (200, 200, 200))
        if d.get("geometry") == "polyline" and d.get("polyline"):
            pts = np.array(d["polyline"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=4, lineType=cv2.LINE_AA)
            x0, y0 = map(int, d["polyline"][0])
            cv2.putText(
                out,
                f"{d['label']} {d['confidence']:.2f}",
                (x0, max(20, y0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            continue

        x1, y1, x2, y2 = map(int, d["bbox"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            f"{d['label']} {d['confidence']:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    return out
