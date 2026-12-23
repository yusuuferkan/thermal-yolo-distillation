"""Command line interface.

    thermaldistill prepare  data/parquet/*.parquet --out data/flir_thermal
    thermaldistill prepare-coco --train <adas>/images_thermal_train --val <adas>/images_thermal_val --out data/flir_full
    thermaldistill train    --role teacher  --model yolov8s.pt
    thermaldistill train    --role student  --model yolov8n.pt
    thermaldistill train    --role distill  --model yolov8n.pt --teacher runs/teacher/weights/best.pt
    thermaldistill evaluate runs/*/weights/best.pt --out results/test_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_DATA = "data/flir_thermal/data.yaml"


def cmd_prepare(args) -> int:
    from .data import convert

    summary = convert(args.parquet, args.out, val=args.val_videos, test=args.test_videos, seed=args.seed,
                      val_ids=args.val_ids or (), test_ids=args.test_ids or (), train_stride=args.train_stride)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_prepare_coco(args) -> int:
    from .data import convert_coco

    splits = {"train": args.train, "val": args.val}
    summary = convert_coco(splits, args.out, test_from=args.test_from or None)
    print(json.dumps(summary, indent=2))
    return 0


def _train_args(args) -> dict:
    return dict(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
        project=str(Path(args.project).resolve()), name=args.name or args.role, exist_ok=True,
        seed=args.seed, deterministic=True, workers=args.workers, patience=args.patience,
        plots=True, verbose=False, amp=False, lr0=args.lr0, freeze=args.freeze or None,
        optimizer=args.optimizer, cos_lr=True,
    )


def cmd_train(args) -> int:
    from ultralytics import YOLO

    if args.role in ("teacher", "student"):
        YOLO(args.model).train(**_train_args(args))
        return 0

    from .distill import DistillationTrainer, KDConfig, register_teacher

    if not args.teacher:
        raise SystemExit("--teacher is required for --role distill")
    register_teacher("teacher", YOLO(args.teacher).model)
    kd = KDConfig(cls_weight=args.kd_cls, box_weight=args.kd_box, temperature=args.kd_temperature)
    trainer = DistillationTrainer(overrides={"model": args.model, **_train_args(args)}, teacher_key="teacher", kd=kd)
    trainer.train()
    for name in ("best.pt", "last.pt"):
        path = Path(trainer.save_dir) / "weights" / name
        if path.is_file():
            make_portable(path)
    return 0


def make_portable(path: Path) -> None:
    """Turn the saved ``DistillationModel`` into a plain ``DetectionModel`` in place.

    The checkpoint can then be loaded with stock Ultralytics, without this package.
    """
    import torch
    from ultralytics.nn.tasks import DetectionModel

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        m = ckpt.get(key)
        if m is not None and type(m) is not DetectionModel:
            m.__class__ = DetectionModel
            for attr in ("teacher_key", "kd"):
                m.__dict__.pop(attr, None)
    torch.save(ckpt, path)


def cmd_evaluate(args) -> int:
    import torch
    from ultralytics import YOLO

    from .data import COCO_IDS, coco_view

    results, coco_yaml = {}, None
    for w in args.weights:
        w = Path(w)
        model = YOLO(str(w))
        extra = {}
        if len(model.names) == 80:  # COCO-pretrained, not fine-tuned: score person and car zero-shot
            name = f"{w.stem}_coco"
            coco_yaml = coco_yaml or coco_view(args.data, Path(args.project) / "coco_view", (args.split,))
            data, extra = str(coco_yaml), {"classes": sorted(COCO_IDS.values())}
        else:
            name = w.parent.parent.name if w.parent.name == "weights" else w.stem
            data = args.data
        m = model.val(data=data, split=args.split, imgsz=args.imgsz, batch=8, device=args.device,
                      plots=False, verbose=False, project=str(Path(args.project).resolve()),
                      name=f"eval_{name}", exist_ok=True, **extra)
        per_class = {model.names[int(c)]: float(ap) for c, ap in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}
        n_params = sum(p.numel() for p in model.model.parameters())
        results[name] = {
            "weights": str(w), "split": args.split, "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
            "precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50-95_per_class": per_class,
            "parameters": n_params, "cpu_ms_per_image": cpu_latency(model.model, args.imgsz),
        }
        r = results[name]
        if args.gpu_latency:
            r["gpu_ms_per_image"] = gpu_latency(model.model, args.imgsz, args.device)
            r["gpu_name"] = torch.cuda.get_device_name(torch.device(_cuda_device(args.device)))
        print(f"{name:10s} mAP50 {r['mAP50']:.3f}  mAP50-95 {r['mAP50-95']:.3f}  "
              f"params {n_params / 1e6:.1f} M  CPU {r['cpu_ms_per_image']:.0f} ms"
              + (f"  GPU {r['gpu_ms_per_image']:.2f} ms" if args.gpu_latency else ""))
        torch.mps.empty_cache() if torch.backends.mps.is_available() else None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


def cpu_latency(model, imgsz: int, runs: int = 15) -> float:
    """Median CPU forward time in ms for one ``imgsz`` x ``imgsz`` image (fused, float32, 1 thread)."""
    import copy

    import torch

    m = copy.deepcopy(model).float().cpu().eval()
    m = m.fuse() if hasattr(m, "fuse") else m
    x = torch.rand(1, 3, imgsz, imgsz)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            for _ in range(3):
                m(x)
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                m(x)
                times.append((time.perf_counter() - t0) * 1000)
    finally:
        torch.set_num_threads(threads)
    return sorted(times)[len(times) // 2]


def _cuda_device(device: str) -> str:
    device = str(device)
    return device if device.startswith("cuda") else f"cuda:{device.split(',')[0]}" if device.isdigit() else "cuda:0"


def gpu_latency(model, imgsz: int, device: str = "0", runs: int = 100) -> float:
    """Median CUDA forward time in ms for one ``imgsz`` x ``imgsz`` image (fused, float32, batch 1, no NMS)."""
    import copy

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("--gpu-latency needs a CUDA device")
    dev = torch.device(_cuda_device(device))
    m = copy.deepcopy(model).float().to(dev).eval()
    m = m.fuse() if hasattr(m, "fuse") else m
    x = torch.rand(1, 3, imgsz, imgsz, device=dev)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    with torch.no_grad():
        for _ in range(20):
            m(x)
        for _ in range(runs):
            start.record()
            m(x)
            end.record()
            torch.cuda.synchronize(dev)
            times.append(start.elapsed_time(end))
    del m
    torch.cuda.empty_cache()
    return sorted(times)[len(times) // 2]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="thermaldistill", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("prepare", help="convert parquet files to a YOLO dataset")
    pr.add_argument("parquet", nargs="+")
    pr.add_argument("--out", default="data/flir_thermal")
    pr.add_argument("--val-videos", type=int, default=1)
    pr.add_argument("--test-videos", type=int, default=2)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--val-ids", nargs="+", help="explicit validation video ids")
    pr.add_argument("--test-ids", nargs="+", help="explicit test video ids")
    pr.add_argument("--train-stride", type=int, default=1, help="keep every n-th training frame")
    pr.set_defaults(func=cmd_prepare)

    pc = sub.add_parser("prepare-coco", help="convert FLIR ADAS v2 folders (coco.json + data/) to a YOLO dataset")
    pc.add_argument("--train", required=True, help="e.g. data/flir_adas_v2/images_thermal_train")
    pc.add_argument("--val", required=True, help="e.g. data/flir_adas_v2/images_thermal_val")
    pc.add_argument("--test-from", default="data/flir_thermal",
                    help="YOLO dataset whose test split is reused (the held-out video); '' to skip")
    pc.add_argument("--out", default="data/flir_full")
    pc.set_defaults(func=cmd_prepare_coco)

    t = sub.add_parser("train", help="train a teacher, a plain student or a distilled student")
    t.add_argument("--role", choices=["teacher", "student", "distill"], required=True)
    t.add_argument("--model", required=True, help="e.g. yolov8s.pt (teacher) or yolov8n.pt (student)")
    t.add_argument("--teacher", help="teacher weights, for --role distill")
    t.add_argument("--data", default=DEFAULT_DATA)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--device", default="mps")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--patience", type=int, default=100)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--project", default="runs")
    t.add_argument("--name")
    t.add_argument("--lr0", type=float, default=0.002, help="initial learning rate")
    t.add_argument("--optimizer", default="AdamW")
    t.add_argument("--freeze", type=int, default=0, help="freeze the first n layers (10 = the backbone)")
    t.add_argument("--kd-cls", type=float, default=1.0)
    t.add_argument("--kd-box", type=float, default=1.0)
    t.add_argument("--kd-temperature", type=float, default=2.0)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate weights on the test split")
    e.add_argument("weights", nargs="+")
    e.add_argument("--data", default=DEFAULT_DATA)
    e.add_argument("--split", default="test")
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--device", default="mps")
    e.add_argument("--project", default="runs")
    e.add_argument("--out")
    e.add_argument("--gpu-latency", action="store_true",
                   help="also time the forward pass on the CUDA device (median of 100, batch 1, float32)")
    e.set_defaults(func=cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
