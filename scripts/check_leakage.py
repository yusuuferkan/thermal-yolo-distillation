"""Check that no FLIR ADAS v2 train/val frame comes from the 8 videos of the video test set we use.

    python scripts/check_leakage.py --adas data/flir_adas_v2 --parquet data/parquet --out results/leakage_check.json

Three checks, from strict to loose:
1. video ids: the video id in each train/val file name (and in ``extra_info``, if present) against the
   ids of the 8 videos in the Hugging Face parquet files;
2. exact duplicates: MD5 of every train/val JPEG against MD5 of every frame in the parquet files;
3. near duplicates: a 16x16 average hash of every image. Re-encoded or resized copies of a frame would
   still be close (Hamming distance <= ``--max-dist``). This one can flag look-alike road scenes, so its
   matches are listed for a visual check rather than treated as proof.

Exits with status 1 if check 1 or 2 finds an overlap.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermaldistill.data import parse_name  # noqa: E402


def ahash(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        a = np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
    return (a > a.mean()).ravel()


def video_ids_in(img: dict) -> set[str]:
    ids = set()
    vid, _ = parse_name(img["file_name"])
    if "video-" in img["file_name"]:
        ids.add(vid)
    extra = img.get("extra_info") or {}
    for key in ("video_id", "videoId", "video_name", "video"):
        if isinstance(extra.get(key), str):
            ids.add(extra[key])
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adas", type=Path, default=Path("data/flir_adas_v2"))
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--splits", nargs="+", default=["images_thermal_train", "images_thermal_val"])
    ap.add_argument("--max-dist", type=int, default=8, help="Hamming distance (of 256 bits) for near duplicates")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    import pyarrow.parquet as pq

    test_ids, test_md5, test_hash, test_names = set(), {}, [], []
    for f in sorted(a.parquet.glob("*.parquet")):
        for r in pq.read_table(f, columns=["thermal_image", "thermal_image_file_name"]).to_pylist():
            b = r["thermal_image"]["bytes"]
            test_ids.add(parse_name(r["thermal_image_file_name"])[0])
            test_md5[hashlib.md5(b).hexdigest()] = r["thermal_image_file_name"]
            test_hash.append(ahash(b))
            test_names.append(r["thermal_image_file_name"])
    test_hash = np.packbits(np.array(test_hash), axis=1)

    report = {"test_videos": sorted(test_ids), "test_frames": len(test_names), "max_dist": a.max_dist, "splits": {}}
    failed = False
    for split in a.splits:
        coco = json.loads((a.adas / split / "coco.json").read_text())
        ids, md5_hits, near, hashes, names = set(), [], [], [], []
        for img in coco["images"]:
            ids |= video_ids_in(img)
            b = (a.adas / split / img["file_name"]).read_bytes()
            if hashlib.md5(b).hexdigest() in test_md5:
                md5_hits.append([img["file_name"], test_md5[hashlib.md5(b).hexdigest()]])
            hashes.append(ahash(b))
            names.append(img["file_name"])
        packed = np.packbits(np.array(hashes), axis=1)
        min_dist = 256
        for i in range(0, len(packed), 512):  # Hamming distances in blocks: (512, n_test)
            d = np.unpackbits(packed[i:i + 512, None, :] ^ test_hash[None], axis=2).sum(2)
            min_dist = min(min_dist, int(d.min()))
            for r, c in zip(*np.nonzero(d <= a.max_dist)):
                near.append([names[i + r], test_names[c], int(d[r, c])])
        shared = sorted(ids & test_ids)
        failed |= bool(shared or md5_hits)
        report["splits"][split] = {
            "images": len(coco["images"]), "video_ids_in_names": len(ids), "shared_video_ids": shared,
            "exact_duplicates": md5_hits, "min_hamming_distance": min_dist,
            "near_duplicates": len(near), "near_duplicate_examples": near[:20],
        }
        print(f"{split}: {len(coco['images'])} images, {len(ids)} video ids, shared ids {shared or 'none'}, "
              f"exact duplicates {len(md5_hits)}, near duplicates {len(near)} (min distance {min_dist})")
    report["passed"] = not failed
    print("PASSED" if not failed else "FAILED")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
