import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from thermaldistill.data import CLASS_NAMES, assign_splits, convert, convert_coco, parse_name, to_yolo_lines
from thermaldistill.distill import KDConfig, kd_losses


# ------------------------------------------------------------------ data
def test_parse_name():
    assert parse_name("video-4FRnNpmSmwktFJKjg-frame-000745-AbC.jpg") == ("4FRnNpmSmwktFJKjg", 745)
    assert parse_name("x/other.jpg") == ("other", 0)


def test_to_yolo_lines_maps_clips_and_drops():
    lines = to_yolo_lines(
        bboxes=[[10, 20, 30, 40], [600, 500, 80, 30], [5, 5, 2, 50], [100, 100, 20, 20]],
        category_ids=[1, 3, 1, 99],
        width=640, height=512,
    )
    assert len(lines) == 2  # thin box and unknown class dropped
    cls, cx, cy, w, h = map(float, lines[0].split())
    assert cls == 0
    assert cx == pytest.approx(25 / 640, abs=1e-6) and cy == pytest.approx(40 / 512, abs=1e-6)
    assert w == pytest.approx(30 / 640, abs=1e-6) and h == pytest.approx(40 / 512, abs=1e-6)
    cls, cx, cy, w, h = map(float, lines[1].split())
    assert cls == 1  # car
    assert cx + w / 2 <= 1.0 + 1e-9 and cy + h / 2 <= 1.0 + 1e-9  # clipped to the image


def test_assign_splits():
    split = assign_splits([f"v{i}" for i in range(6)] * 3, val=1, test=2, seed=0)
    assert sorted(split.values()).count("train") == 3
    assert list(split.values()).count("val") == 1
    with pytest.raises(ValueError):
        assign_splits(["a", "b"], val=1, test=2)
    split = assign_splits(["a", "b", "c"], val_ids=["a"], test_ids=["c"])
    assert split == {"a": "val", "b": "train", "c": "test"}
    with pytest.raises(ValueError):
        assign_splits(["a", "b"], val_ids=["a"], test_ids=["a"])
    with pytest.raises(ValueError):
        assign_splits(["a", "b"], test_ids=["zzz"])


def _jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (64, 80), dtype=np.uint8)).convert("RGB").save(buf, "JPEG")
    return buf.getvalue()


def test_convert_writes_yolo_dataset(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows = []
    for v in range(4):
        for f in range(3):
            rows.append({
                "thermal_image": {"bytes": _jpeg(v * 10 + f), "path": None},
                "thermal_image_file_name": f"video-vid{v}-frame-{f:06d}-x.jpg",
                "thermal_annotations": {"bboxes": [[10.0, 10.0, 20.0, 30.0]], "category_ids": [3],
                                        "area": [600.0], "iscrowd": [0]},
            })
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "p.parquet")
    summary = convert([tmp_path / "p.parquet"], tmp_path / "ds", val=1, test=1)
    assert summary["train"]["frames"] == 6 and summary["val"]["frames"] == 3 and summary["test"]["frames"] == 3
    assert summary["train"]["boxes"] == {"car": 6}
    labels = sorted((tmp_path / "ds" / "labels" / "train").glob("*.txt"))
    assert len(labels) == 6
    assert labels[0].read_text().startswith("1 ")
    yaml = (tmp_path / "ds" / "data.yaml").read_text()
    assert "train: images/train" in yaml and f"1: {CLASS_NAMES[1]}" in yaml

    # Explicit split and a training stride of 2 (frames 0 and 2 of each training video).
    summary = convert([tmp_path / "p.parquet"], tmp_path / "ds2", val_ids=["vid0"], test_ids=["vid1"],
                      train_stride=2)
    assert summary["val"]["frames"] == 3 and summary["test"]["frames"] == 3
    assert summary["train"]["frames"] == 4
    assert sorted(p.name for p in (tmp_path / "ds2" / "images" / "train").glob("*.jpg"))[:2] == [
        "vid2_000000.jpg", "vid2_000002.jpg"]


def _coco_folder(root: Path, n_images: int, seed: int) -> Path:
    """A tiny folder in the FLIR ADAS v2 layout: coco.json + data/*.jpg."""
    import json

    (root / "data").mkdir(parents=True)
    images, anns = [], []
    for i in range(n_images):
        name = f"data/video-v{seed}-frame-{i:06d}-x.jpg"
        (root / name).write_bytes(_jpeg(seed * 100 + i))
        images.append({"id": i, "file_name": name, "width": 80, "height": 64})
    # image 0: a person, a car, a bike (dropped) and a too-thin person (dropped); image 1: one car; rest: empty
    anns += [{"id": 1, "image_id": 0, "category_id": 1, "bbox": [10, 10, 20, 30]},
             {"id": 2, "image_id": 0, "category_id": 3, "bbox": [70, 50, 20, 20]},
             {"id": 3, "image_id": 0, "category_id": 2, "bbox": [5, 5, 10, 10]},
             {"id": 4, "image_id": 0, "category_id": 1, "bbox": [5, 5, 2, 30]},
             {"id": 5, "image_id": 1, "category_id": 3, "bbox": [0, 0, 8, 8]}]
    (root / "coco.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": []}))
    return root


def test_convert_coco_writes_yolo_dataset(tmp_path):
    train = _coco_folder(tmp_path / "images_thermal_train", 3, seed=1)
    val = _coco_folder(tmp_path / "images_thermal_val", 2, seed=2)
    old = tmp_path / "old"
    (old / "images" / "test").mkdir(parents=True)
    (old / "labels" / "test").mkdir(parents=True)
    (old / "images" / "test" / "t_000001.jpg").write_bytes(_jpeg(7))
    (old / "labels" / "test" / "t_000001.txt").write_text("0 0.5 0.5 0.1 0.2\n1 0.2 0.2 0.1 0.1\n")

    summary = convert_coco({"train": train, "val": val}, tmp_path / "ds", test_from=old)
    assert summary["train"] == {"frames": 3, "boxes": {"person": 1, "car": 2}}
    assert summary["val"]["frames"] == 2 and summary["test"] == {"frames": 1, "boxes": {"person": 1, "car": 1}}

    lab = (tmp_path / "ds" / "labels" / "train" / "video-v1-frame-000000-x.txt").read_text().splitlines()
    assert [l.split()[0] for l in lab] == ["0", "1"]  # bike and thin box dropped
    cls, cx, cy, w, h = map(float, lab[1].split())  # car clipped to the 80x64 image
    assert cx == pytest.approx(75 / 80) and w == pytest.approx(10 / 80) and h == pytest.approx(14 / 64)
    assert (tmp_path / "ds" / "labels" / "train" / "video-v1-frame-000002-x.txt").read_text() == ""
    img = tmp_path / "ds" / "images" / "train" / "video-v1-frame-000000-x.jpg"
    assert img.read_bytes() == (train / "data" / img.name).read_bytes()
    assert (tmp_path / "ds" / "images" / "test" / "t_000001.jpg").is_file()
    yaml = (tmp_path / "ds" / "data.yaml").read_text()
    assert "train: images/train" in yaml and "val: images/val" in yaml and "test: images/test" in yaml



def test_evaluate_gpu_latency_flag():
    from thermaldistill.cli import _cuda_device, build_parser

    args = build_parser().parse_args(["evaluate", "a.pt", "--gpu-latency", "--device", "1"])
    assert args.gpu_latency and _cuda_device(args.device) == "cuda:1"
    assert not build_parser().parse_args(["evaluate", "a.pt"]).gpu_latency
    assert _cuda_device("cuda:2") == "cuda:2" and _cuda_device("0,1") == "cuda:0"


# -------------------------------------------------------------------- KD
def _head(b=2, nc=3, reg_max=16, a=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"scores": torch.randn(b, nc, a, generator=g), "boxes": torch.randn(b, 4 * reg_max, a, generator=g)}


def test_coco_view_remaps_classes(tmp_path):
    pytest.importorskip("ultralytics")
    from thermaldistill.data import coco_view

    root = tmp_path / "ds"
    (root / "images" / "test").mkdir(parents=True)
    (root / "labels" / "test").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(root / "images" / "test" / "a.jpg")
    (root / "labels" / "test" / "a.txt").write_text("0 0.5 0.5 0.1 0.2\n1 0.2 0.2 0.1 0.1\n")
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n")
    y = coco_view(root / "data.yaml", tmp_path / "coco", ("test",))
    assert (tmp_path / "coco" / "labels" / "test" / "a.txt").read_text().split("\n")[:2] == [
        "0 0.5 0.5 0.1 0.2", "2 0.2 0.2 0.1 0.1"]
    assert (tmp_path / "coco" / "images" / "test" / "a.jpg").is_file()
    text = y.read_text()
    assert "test: images/test" in text and "val: images/test" in text and "  2: car" in text and "  79: toothbrush" in text


def test_box_kd_is_zero_for_identical_heads():
    h = _head()
    cls_kd, box_kd = kd_losses(h, h, reg_max=16)
    assert float(box_kd) == pytest.approx(0.0, abs=1e-6)
    # BCE against its own probabilities equals the entropy, which is the minimum over student logits.
    other = _head(seed=1)
    cls_other, box_other = kd_losses({"scores": other["scores"], "boxes": other["boxes"]}, h, reg_max=16)
    assert float(cls_other) > float(cls_kd)
    assert float(box_other) > 0


def test_kd_gradients_pull_student_towards_teacher():
    teacher = _head(seed=0)
    student = {k: v.clone().requires_grad_(True) for k, v in _head(seed=1).items()}
    opt = torch.optim.Adam(student.values(), lr=0.05)
    first = None
    for _ in range(100):
        c, b = kd_losses(student, teacher, reg_max=16)
        loss = c + b
        first = float(loss.detach()) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.8 * first


def test_kd_rejects_mismatched_heads():
    with pytest.raises(ValueError):
        kd_losses(_head(nc=3), _head(nc=4), reg_max=16)


# ----------------------------------------------------- integration (slow)
@pytest.fixture()
def tiny_yolo_dataset(tmp_path):
    """Eight 64x64 images with one bright 'car' each."""
    root = tmp_path / "tiny"
    rng = np.random.default_rng(0)
    for part in ("train", "val"):
        (root / "images" / part).mkdir(parents=True)
        (root / "labels" / part).mkdir(parents=True)
        for i in range(4):
            img = rng.integers(0, 60, (64, 64), dtype=np.uint8)
            img[20:40, 16:48] = 220
            Image.fromarray(img).convert("RGB").save(root / "images" / part / f"{i}.jpg")
            (root / "labels" / part / f"{i}.txt").write_text("1 0.5 0.46875 0.5 0.3125\n")
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n  1: car\n")
    return yaml


@pytest.mark.slow
def test_distillation_trainer_runs_and_saves_portable_weights(tiny_yolo_dataset, tmp_path):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    from thermaldistill.cli import make_portable
    from thermaldistill.distill import DistillationModel, DistillationTrainer, register_teacher

    common = dict(data=str(tiny_yolo_dataset), epochs=1, imgsz=64, batch=4, device="cpu", workers=0,
                  project=str(tmp_path / "runs"), exist_ok=True, plots=False, verbose=False, amp=False,
                  val=True, pretrained=False)
    teacher = YOLO("yolov8s.yaml")
    teacher.train(name="teacher", **common)
    teacher_weights = tmp_path / "runs" / "teacher" / "weights" / "last.pt"
    register_teacher("t", YOLO(str(teacher_weights)).model)

    trainer = DistillationTrainer(overrides={"model": "yolov8n.yaml", "name": "kd", **common},
                                  teacher_key="t", kd=KDConfig())
    trainer.train()
    assert isinstance(trainer.model, DistillationModel)
    assert "kd_loss" in trainer.loss_names
    assert trainer.tloss["kd_loss"] > 0

    last = Path(trainer.save_dir) / "weights" / "last.pt"
    make_portable(last)
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    assert type(ckpt["model"]) is DetectionModel
    assert not hasattr(ckpt["model"], "teacher_key")
    YOLO(str(last)).predict(np.zeros((64, 64, 3), np.uint8), verbose=False)
