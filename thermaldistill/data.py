"""Convert FLIR ADAS thermal frames and boxes from the Hugging Face parquet files to YOLO format.

Source: ``Maxim37/flir_adas_video_pairs`` (FLIR ADAS v2 video frames). Each row holds a thermal
JPEG and its COCO-style annotations (``bboxes`` as ``[x, y, w, h]`` in pixels and FLIR
``category_ids``).

Output layout (what Ultralytics expects)::

    out/images/{train,val,test}/<video>_<frame>.jpg
    out/labels/{train,val,test}/<video>_<frame>.txt   # "cls cx cy w h", normalised
    out/data.yaml

Videos, not frames, are assigned to splits so that near-duplicate neighbouring frames never
end up on both sides of the train/test boundary.
"""

from __future__ import annotations

import io
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image

# FLIR ADAS v2 category ids -> our classes. Other FLIR categories (bikes, signs, lights, trucks,
# ...) are dropped: in these 8 videos they are either too rare (113 bikes) or appear in only
# one or two videos, which makes a video-level split meaningless for them.
FLIR_TO_CLASS = {1: 0, 3: 1}  # person, car
CLASS_NAMES = ("person", "car")

_VIDEO_RE = re.compile(r"video-([A-Za-z0-9]+)-frame-(\d+)")
MIN_BOX_PIXELS = 4.0  # boxes thinner than this are annotation noise at 640x512


def parse_name(file_name: str) -> tuple[str, int]:
    m = _VIDEO_RE.search(file_name)
    if not m:
        return Path(file_name).stem, 0
    return m.group(1), int(m.group(2))


def to_yolo_lines(bboxes, category_ids, width: int, height: int,
                  class_map: dict[int, int] = FLIR_TO_CLASS) -> list[str]:
    """COCO ``[x, y, w, h]`` pixel boxes -> YOLO lines, clipped to the image, unknown classes dropped."""
    lines = []
    for (x, y, w, h), cat in zip(bboxes, category_ids):
        if cat not in class_map:
            continue
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(width), x + w), min(float(height), y + h)
        if x1 - x0 < MIN_BOX_PIXELS or y1 - y0 < MIN_BOX_PIXELS:
            continue
        cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
        bw, bh = (x1 - x0) / width, (y1 - y0) / height
        lines.append(f"{class_map[cat]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def assign_splits(videos: Iterable[str], val: int = 1, test: int = 2, seed: int = 0,
                  val_ids: Iterable[str] = (), test_ids: Iterable[str] = ()) -> dict[str, str]:
    """Map video id -> split. Explicit ``val_ids`` / ``test_ids`` win over the random choice."""
    ids = sorted(set(videos))
    val_ids, test_ids = list(val_ids), list(test_ids)
    if val_ids or test_ids:
        unknown = set(val_ids + test_ids) - set(ids)
        if unknown:
            raise ValueError(f"unknown video ids: {sorted(unknown)}")
        if set(val_ids) & set(test_ids):
            raise ValueError("a video cannot be in both val and test")
        split = {v: "train" for v in ids}
        split.update({v: "val" for v in val_ids})
        split.update({v: "test" for v in test_ids})
        return split
    if len(ids) < val + test + 1:
        raise ValueError(f"need at least {val + test + 1} videos, found {len(ids)}")
    random.Random(seed).shuffle(ids)
    split = {v: "val" for v in ids[:val]}
    split.update({v: "test" for v in ids[val : val + test]})
    split.update({v: "train" for v in ids[val + test :]})
    return split


def convert(parquet_files: Iterable[str | Path], out_dir: str | Path, val: int = 1, test: int = 2,
            seed: int = 0, val_ids: Iterable[str] = (), test_ids: Iterable[str] = (),
            train_stride: int = 1) -> dict:
    """Write the YOLO dataset and return a summary (frames, boxes per class and split).

    ``train_stride`` keeps every n-th frame of each training video. Neighbouring frames of a
    30 fps video are nearly identical, so this mostly saves training time.
    """
    import pyarrow.parquet as pq

    out = Path(out_dir)
    cols = ["thermal_image", "thermal_image_file_name", "thermal_annotations"]
    rows = []
    for f in parquet_files:
        rows += pq.read_table(f, columns=cols).to_pylist()
    split = assign_splits((parse_name(r["thermal_image_file_name"])[0] for r in rows), val, test, seed,
                          val_ids, test_ids)
    rows.sort(key=lambda r: parse_name(r["thermal_image_file_name"]))
    kept: dict[str, int] = defaultdict(int)

    frames: Counter = Counter()
    boxes: dict[str, Counter] = defaultdict(Counter)
    videos: dict[str, set] = defaultdict(set)
    for r in rows:
        vid, idx = parse_name(r["thermal_image_file_name"])
        part = split[vid]
        kept[vid] += 1
        if part == "train" and (kept[vid] - 1) % train_stride:
            continue
        stem = f"{vid}_{idx:06d}"
        with Image.open(io.BytesIO(r["thermal_image"]["bytes"])) as im:
            im = im.convert("RGB")  # 8-bit thermal stored as 3 identical channels, as YOLO expects
            w, h = im.size
            (out / "images" / part).mkdir(parents=True, exist_ok=True)
            im.save(out / "images" / part / f"{stem}.jpg", quality=95)
        ann = r["thermal_annotations"] or {"bboxes": [], "category_ids": []}
        lines = to_yolo_lines(ann["bboxes"], ann["category_ids"], w, h)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        frames[part] += 1
        videos[part].add(vid)
        for line in lines:
            boxes[part][CLASS_NAMES[int(line.split()[0])]] += 1

    yaml = [f"path: {out.resolve()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    return {
        part: {"videos": len(videos[part]), "frames": frames[part], "boxes": dict(boxes[part])}
        for part in ("train", "val", "test")
    }


def _link_or_copy(src: Path, dst: Path) -> None:
    import shutil

    if dst.exists():
        dst.unlink()
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def convert_coco(splits: dict[str, str | Path], out_dir: str | Path, test_from: str | Path | None = None) -> dict:
    """Build a YOLO dataset from FLIR ADAS v2 folders in the official layout.

    ``splits`` maps a split name to a folder holding ``coco.json`` and ``data/*.jpg``, for example
    ``{"train": ".../images_thermal_train", "val": ".../images_thermal_val"}``. Only person and car
    are kept (``FLIR_TO_CLASS``); images without either still get an (empty) label file, as background.

    ``test_from`` is an existing YOLO dataset (such as ``data/flir_thermal``) whose ``test`` split is
    reused as is, so that the new models are scored on exactly the same frames as the old ones.

    Images are hard-linked (copied if the file system can't), so the dataset takes almost no extra space.
    """
    import json

    out = Path(out_dir)
    frames: Counter = Counter()
    boxes: dict[str, Counter] = defaultdict(Counter)
    for part, folder in splits.items():
        folder = Path(folder)
        coco = json.loads((folder / "coco.json").read_text())
        anns: dict[int, list] = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
        for img in coco["images"]:
            src = folder / img["file_name"]
            stem = Path(img["file_name"]).stem
            a = anns.get(img["id"], [])
            lines = to_yolo_lines([x["bbox"] for x in a], [x["category_id"] for x in a], img["width"], img["height"])
            _link_or_copy(src, out / "images" / part / f"{stem}{src.suffix}")
            (out / "labels" / part / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            frames[part] += 1
            for line in lines:
                boxes[part][CLASS_NAMES[int(line.split()[0])]] += 1

    if test_from is not None:
        src = Path(test_from)
        for kind in ("images", "labels"):
            (out / kind / "test").mkdir(parents=True, exist_ok=True)
            for f in sorted((src / kind / "test").iterdir()):
                _link_or_copy(f, out / kind / "test" / f.name)
                if kind == "labels":
                    for line in f.read_text().splitlines():
                        boxes["test"][CLASS_NAMES[int(line.split()[0])]] += 1
                else:
                    frames["test"] += 1

    parts = list(splits) + (["test"] if test_from is not None else [])
    yaml = [f"path: {out.resolve()}"] + [f"{p}: images/{p}" for p in parts] + ["names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    return {p: {"frames": frames[p], "boxes": dict(boxes[p])} for p in parts}


COCO_IDS = {0: 0, 1: 2}  # our person/car -> COCO person/car


def coco_view(data_yaml: str | Path, out_dir: str | Path, splits: Iterable[str] = ("val", "test")) -> Path:
    """Copy of the dataset with COCO class ids, to score COCO-pretrained models without fine-tuning.

    Images are hard-linked (no extra disk space); labels are rewritten. Returns the new data.yaml.
    """
    import shutil

    src = Path(next(l.split(":", 1)[1].strip() for l in Path(data_yaml).read_text().splitlines()
                    if l.startswith("path:")))
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    for part in splits:
        (out / "images" / part).mkdir(parents=True)
        (out / "labels" / part).mkdir(parents=True)
        for img in (src / "images" / part).iterdir():
            dst = out / "images" / part / img.name
            try:
                dst.hardlink_to(img)
            except OSError:
                shutil.copy2(img, dst)
        for lab in (src / "labels" / part).glob("*.txt"):
            lines = []
            for line in lab.read_text().splitlines():
                c, *rest = line.split()
                lines.append(" ".join([str(COCO_IDS[int(c)]), *rest]))
            (out / "labels" / part / lab.name).write_text("\n".join(lines) + ("\n" if lines else ""))
    names = _coco_names()
    splits = list(splits)
    keys = {"train": splits[0], "val": splits[0], **{p: p for p in splits}}  # Ultralytics needs train and val
    yaml = [f"path: {out.resolve()}"] + [f"{k}: images/{v}" for k, v in keys.items()] + ["names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    return out / "data.yaml"


def _coco_names() -> list[str]:
    from ultralytics.utils import YAML, ROOT

    return [v for _, v in sorted(YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"].items())]
