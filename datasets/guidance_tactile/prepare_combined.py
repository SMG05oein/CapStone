from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics.data.utils import verify_image_label
import yaml


ROOT = Path(__file__).resolve().parent
NEW = ROOT / "new_data"
COMBINED = ROOT / "combined"
PLANTER_ID = 7

# Outlines are in percent of the EXIF-corrected image.
PLANTERS = {
    "20261126_132111": [
        [(37.5, 43.3), (53.8, 41.5), (59.8, 44.0), (58.5, 45.9),
         (62.8, 47.4), (61.8, 48.7), (66.4, 50.6), (61.3, 58.8),
         (50.2, 59.7), (45.1, 55.4), (40.5, 50.2)],
        [(28.7, 34.6), (32.2, 34.1), (39.7, 38.1), (38.5, 42.2),
         (33.5, 42.5), (29.7, 38.4)],
        [(33.4, 32.2), (38.4, 31.1), (42.0, 31.5), (38.1, 34.7),
         (34.6, 34.6)],
        [(96.7, 34.6), (100, 33.9), (100, 37.4), (97.1, 36.4)],
    ],
    "20261126_132113": [
        [(39.8, 39.5), (54.6, 38.0), (60.1, 40.7), (59.8, 42.7),
         (62.4, 44.5), (61.9, 46.3), (65.0, 48.9), (59.4, 55.8),
         (46.8, 56.5), (42.4, 50.0)],
        [(35.3, 30.1), (40.7, 29.7), (44.1, 30.2), (46.1, 34.4),
         (44.8, 37.7), (37.8, 37.8), (35.7, 35.4), (36.5, 32.4)],
    ],
    "20261126_132117": [
        [(9.8, 50.0), (26.9, 48.7), (44.6, 52.0), (42.5, 59.3),
         (38.5, 65.7), (30.3, 69.8), (13.3, 78.8), (7.1, 80.4),
         (0, 78.9), (0, 56.7), (10.3, 54.3)],
        [(56.5, 41.7), (66.5, 38.7), (73.2, 39.0), (71.2, 42.0),
         (65.0, 48.3), (59.2, 48.8), (57.4, 45.6)],
        [(84.2, 36.2), (91.9, 35.1), (96.6, 36.2), (94.6, 39.4),
         (85.4, 39.8)],
    ],
    "20261126_132118": [
        [(0, 50.7), (16.0, 52.0), (25.5, 52.3), (35.9, 53.0),
         (32.8, 61.4), (27.0, 66.2), (14.7, 72.0), (4.6, 77.1), (0, 78.0)],
        [(43.3, 42.9), (50.2, 39.6), (58.7, 39.6), (57.2, 42.0),
         (52.8, 48.3), (45.5, 48.8)],
        [(70.0, 36.2), (77.0, 35.9), (81.9, 35.9), (80.7, 37.0),
         (79.4, 39.4), (70.5, 39.8)],
    ],
    "20261126_132122": [
        [(21.8, 47.4), (28.9, 47.0), (36.7, 49.5), (36.0, 50.5),
         (35.7, 54.1), (30.0, 54.9), (23.2, 51.8), (22.8, 48.7)],
        [(50.3, 53.1), (55.8, 51.8), (85.3, 55.0), (84.9, 55.9),
         (81.5, 63.9), (78.5, 63.9), (54.0, 60.7), (52.9, 55.9)],
    ],
}

# Keep adjacent views together, including all six exact duplicate pairs.
NEW_VALIDATION = {5, 290}
for first, last in ((47, 55), (75, 82), (118, 131), (197, 207), (257, 277)):
    NEW_VALIDATION.update(range(first, last + 1))


def atomic_write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def update_planters(manifest):
    classes = manifest["classes"]
    if len(classes) == PLANTER_ID:
        classes.append("planter")
    if len(classes) != PLANTER_ID + 1 or classes[PLANTER_ID] != "planter":
        raise ValueError("Unexpected class IDs in new_data/annotations.json")
    changed = []
    for entry in manifest["images"]:
        polygons = PLANTERS.get(Path(entry["image"]).stem)
        if polygons is None:
            continue
        objects = [o for o in entry["objects"] if o["class_id"] != PLANTER_ID]
        new_objects = [
            {"class_id": PLANTER_ID, "polygon": [[x / 100, y / 100] for x, y in polygon]}
            for polygon in polygons
        ]
        label = NEW / entry["label"]
        lines = [line for line in label.read_text("ascii").splitlines()
                 if line.strip() and line.split()[0] != str(PLANTER_ID)]
        for obj in new_objects:
            coordinates = " ".join(f"{value:.6f}" for point in obj["polygon"] for value in point)
            lines.append(f"{PLANTER_ID} {coordinates}")
        atomic_write(label, ("\n".join(lines) + "\n").encode("ascii"))
        entry["objects"] = objects + new_objects
        changed.append(entry)
    if len(changed) != len(PLANTERS):
        raise ValueError("A planter source photograph is missing")
    atomic_write(NEW / "annotations.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    return changed


def build_review(entries, path):
    colors = ["#fa72e6", "#50e7ff", "#67fa81", "#ffbd59", "#ff727c", "#5cb6ff", "#ffe35a", "#ea87ff"]
    names = ["D  Tactile directional", "W  Tactile warning", "C  Crosswalk", "L  Streetlight",
             "S  Stairs", "K  Kickboard", "B  Bicycle", "P  Planter"]
    preview = len(entries) <= 5
    columns, width, height = (5, 274, 364) if preview else (6, 230, 308)
    header, footer = 35, 33
    rows = (len(entries) + columns - 1) // columns
    board = Image.new("RGB", (columns * width, header + rows * (height + footer)), "#182330")
    font = ImageFont.truetype("consola.ttf", 14)
    title = ImageFont.truetype("consolab.ttf", 15)
    draw = ImageDraw.Draw(board)
    left = 9
    for cls, name in enumerate(names):
        draw.text((left, 8), name, font=title, fill=colors[cls])
        left += round(draw.textlength(name, font=title)) + 20
    for i, entry in enumerate(entries):
        with Image.open(NEW / entry["image"]) as im:
            frame = ImageOps.contain(im, (width, height), Image.Resampling.LANCZOS).convert("RGBA")
        overlay = Image.new("RGBA", frame.size)
        strokes = ImageDraw.Draw(overlay)
        for obj in entry["objects"]:
            cls = obj["class_id"]
            if preview and cls != PLANTER_ID:
                continue
            color = colors[cls]
            points = [(round(x * (frame.width - 1)), round(y * (frame.height - 1))) for x, y in obj["polygon"]]
            strokes.polygon(points, fill=tuple(bytes.fromhex(color[1:])) + (69,))
            strokes.line(points + points[:1], fill=color, width=3 if preview else 2)
            if obj.get("centerline"):
                axis = [(round(x * (frame.width - 1)), round(y * (frame.height - 1))) for x, y in obj["centerline"]]
                strokes.line(axis, fill="#142134", width=4)
                strokes.line(axis, fill="white", width=2)
        x, y = (i % columns) * width, header + (i // columns) * (height + footer)
        board.paste(Image.alpha_composite(frame, overlay).convert("RGB"), (x + (width - frame.width) // 2, y + (height - frame.height) // 2))
        draw.text((x + 6, y + height + 7), f'{entry["index"]:03d}  {Path(entry["image"]).stem}', font=font, fill="white")
    board.save(path, quality=94, subsampling=0)


def copy_pair(image, label, split):
    target_image = COMBINED / "images" / split / image.name
    target_label = COMBINED / "labels" / split / label.name
    if not target_image.exists():
        try:
            os.link(image, target_image)
        except OSError:
            shutil.copyfile(image, target_image)
    elif not target_image.samefile(image):
        if target_image.stat().st_size != image.stat().st_size or file_hash(target_image) != file_hash(image):
            raise ValueError(f"Conflicting image already exists: {target_image}")
    shutil.copyfile(label, target_label)
    return target_image, target_label


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def assemble(manifest):
    sources = {split: [] for split in ("train", "val")}
    for split in sources:
        for folder in ("images", "labels"):
            (COMBINED / folder / split).mkdir(parents=True, exist_ok=True)
        for image in sorted((ROOT / "images" / split).glob("*.jpg")):
            sources[split].append((image, ROOT / "labels" / split / f"{image.stem}.txt"))
    for entry in manifest["images"]:
        split = "val" if entry["index"] in NEW_VALIDATION else "train"
        sources[split].append((NEW / entry["image"], NEW / entry["label"]))

    hashes = {}
    for split, files in sources.items():
        if len({image.name.casefold() for image, _ in files}) != len(files):
            raise ValueError(f"Image filenames conflict in {split}")
        for image, label in files:
            if not label.is_file():
                raise ValueError(f"Missing label: {label}")
            digest = file_hash(image)
            if hashes.setdefault(digest, split) != split:
                raise ValueError(f"Identical image crosses the split: {image.name}")

    classes = manifest["classes"]
    summary = {}
    for split, files in sources.items():
        with ThreadPoolExecutor(max_workers=6) as pool:
            pairs = list(pool.map(lambda pair: copy_pair(*pair, split), files))
            verify_args = [(str(image), str(label), "", False, len(classes), 0, 0, False)
                           for image, label in pairs]
            counts = Counter()
            for record, pair in zip(pool.map(verify_image_label, verify_args), pairs):
                if record[8] or record[-1] or len(record[1]) != len(record[3]):
                    raise ValueError(f"Invalid segmentation: {pair}, {record[-1]}")
                counts.update(int(box[0]) for box in record[1])
        for folder, files_on_disk in (("images", [p[0] for p in pairs]), ("labels", [p[1] for p in pairs])):
            actual = {p for p in (COMBINED / folder / split).iterdir() if p.is_file()}
            if actual != set(files_on_disk):
                raise ValueError(f"Unexpected files in {folder}/{split}")
        if set(counts) != set(range(len(classes))):
            raise ValueError(f"Missing classes in {split}: {counts}")
        summary[split] = {"images": len(pairs), "instances": {classes[i]: counts[i] for i in range(len(classes))}}
    data = {"path": COMBINED.as_posix(), "train": "images/train", "val": "images/val",
            "names": dict(enumerate(classes))}
    atomic_write(COMBINED / "data.yaml", yaml.safe_dump(data, sort_keys=False).encode())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    manifest = json.loads((NEW / "annotations.json").read_text("utf-8"))
    planters = update_planters(manifest)
    build_review(planters, NEW / "review" / "planter_001_005.jpg")
    build_review(manifest["images"][:18], NEW / "review" / "cases_001_018.jpg")
    assemble(manifest)
