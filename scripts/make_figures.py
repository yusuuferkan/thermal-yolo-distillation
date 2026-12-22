"""Figures for the README: accuracy vs CPU latency, and detections on a test frame.

    python scripts/make_figures.py results/test_metrics.json --out results/figures
    python scripts/make_figures.py results/full_test_metrics.json --prefix full_   # -> results/figures/full_*.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "yolov8s_coco": "YOLOv8s, COCO (no fine-tuning)",
    "yolov8n_coco": "YOLOv8n, COCO (no fine-tuning)",
    "teacher": "YOLOv8s fine-tuned (teacher)",
    "student": "YOLOv8n fine-tuned",
    "distill": "YOLOv8n distilled",
    "student_s1": "YOLOv8n fine-tuned (seed 1)",
    "distill_s1": "YOLOv8n distilled (seed 1)",
    "small_teacher": "YOLOv8s, 6-video teacher",
    "distill_smallteacher": "YOLOv8n distilled from 6-video teacher",
}
COLORS = {"yolov8s_coco": "#9aa5b1", "yolov8n_coco": "#c7ced6", "teacher": "#1f5f99", "student": "#d98c1f",
          "distill": "#2e8b57", "student_s1": "#f0b357", "distill_s1": "#6fbf8e", "small_teacher": "#7fa7cf",
          "distill_smallteacher": "#a05195"}


def _key(name: str, prefix: str) -> str:
    """'full_teacher' -> 'teacher' when prefix is 'full_'; other names are kept."""
    return name[len(prefix):] if prefix and name.startswith(prefix) else name


def accuracy_vs_latency(results: dict, out: Path, prefix: str = "") -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, r in results.items():
        k = _key(name, prefix)
        ax.scatter(r["cpu_ms_per_image"], r["mAP50-95"], s=r["parameters"] / 4e4, color=COLORS.get(k, "k"),
                   alpha=0.85, edgecolor="k", linewidth=0.5, label=LABELS.get(k, name))
    ax.set_xlabel("CPU latency, 1 thread [ms / image]")
    ax.set_ylabel("test mAP50-95")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.set_title("Accuracy vs. speed (marker area ~ parameters)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"{prefix}accuracy_vs_latency.png", dpi=150)
    plt.close(fig)


def detections(results: dict, image: Path, out: Path, imgsz: int, prefix: str = "") -> None:
    import cv2
    from ultralytics import YOLO

    names = [prefix + n for n in ("teacher", "student", "distill") if prefix + n in results]
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4.2 * (len(names) + 1), 3.6))
    img = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    gt = img.copy()
    for line in Path(str(image).replace("/images/", "/labels/")).with_suffix(".txt").read_text().splitlines():
        c, x, y, bw, bh = map(float, line.split())
        p1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
        p2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
        cv2.rectangle(gt, p1, p2, (255, 60, 60) if c == 0 else (60, 200, 255), 1)
    panels = [("ground truth", gt)]
    for n in names:
        r = YOLO(results[n]["weights"]).predict(str(image), imgsz=imgsz, conf=0.25, verbose=False)[0]
        im = img.copy()
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.int().tolist(), r.boxes.cls.int().tolist()):
            cv2.rectangle(im, (x1, y1), (x2, y2), (255, 60, 60) if c == 0 else (60, 200, 255), 1)
        panels.append((f"{LABELS[_key(n, prefix)]}: {len(r.boxes)} boxes", im))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Test frame (red: person, blue: car, conf >= 0.25)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"{prefix}detections.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--image", type=Path, help="test image for the detection panel")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--prefix", default="", help="model-name prefix in the metrics file, also put on the figure names")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    results = json.loads(a.metrics.read_text())
    accuracy_vs_latency(results, a.out, a.prefix)
    if a.image:
        detections(results, a.image, a.out, a.imgsz, a.prefix)


if __name__ == "__main__":
    main()
