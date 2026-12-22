# thermal-yolo-distillation

[![CI](https://github.com/yusuuferkan/thermal-yolo-distillation/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuuferkan/thermal-yolo-distillation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-blue)

**Knowledge distillation for thermal object detection.** A YOLOv8s teacher (11 M parameters) is distilled into a YOLOv8n student (3 M parameters, about 2.3 times faster on CPU). The task is detecting people and cars in FLIR ADAS thermal video.

The distillation plugs into the stock [Ultralytics](https://github.com/ultralytics/ultralytics) trainer. The student keeps its normal YOLO loss and gets two extra terms: one matches the teacher's class scores, the other its box distributions. The saved weights are plain YOLOv8n checkpoints that load without this package.

Why it matters: a drone or a car can afford a nano-sized detector, not a small or medium one. Distillation is a way to get some of the bigger model's accuracy at no runtime cost.

<p align="center"><img src="results/figures/detections.png" width="100%" alt="detections on a test frame"></p>

## Results

The data is 8 thermal videos from FLIR ADAS (640×512), split **by video**:

| Split | Videos | Frames | Persons | Cars |
|---|---|---:|---:|---:|
| Train (every 3rd frame) | 6 | 1,040 | 3,387 | 8,493 |
| Validation | 1 | 208 | 206 | 208 |
| Test | 1 | 428 | 1,922 | 4,570 |

All results below are on the test video, at 512 px input. The fine-tuned models were trained for a fixed schedule:
- teacher: 20 epochs; students: 15 epochs
- AdamW, learning rate 0.002 with a cosine schedule, backbone frozen
- the final checkpoint is evaluated

| Model | Params | mAP50 | mAP50-95 | AP person | AP car | CPU ms / image |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s, COCO weights, no fine-tuning | 11.2 M | **0.537** | **0.295** | 0.307 | **0.282** | 97 |
| YOLOv8n, COCO weights, no fine-tuning | 3.2 M | 0.501 | 0.267 | 0.269 | 0.265 | 44 |
| YOLOv8s fine-tuned (**teacher**) | 11.1 M | 0.455 | 0.249 | **0.331** | 0.166 | 100 |
| YOLOv8n fine-tuned (seed 0 / seed 1) | 3.1 M | 0.391 / 0.379 | 0.201 / 0.190 | 0.258 / 0.244 | 0.144 / 0.135 | 43 |
| YOLOv8n **distilled** (seed 0 / seed 1) | 3.1 M | 0.418 / 0.399 | 0.213 / 0.208 | 0.273 / 0.266 | 0.153 / 0.151 | 43 |

Notes on the table:
- AP is mAP50-95 for each class.
- CPU latency is the median forward pass on one thread of an Apple M1, without NMS.
- The models without fine-tuning are scored on the COCO "person" and "car" classes only.

<p align="center"><img src="results/figures/accuracy_vs_latency.png" width="65%" alt="accuracy vs CPU latency"></p>

### What the results show

- **Distillation helps, by a small but consistent margin.** Same data, same schedule, same seed: the distilled YOLOv8n beats the plainly fine-tuned one by **+0.012 and +0.018 mAP50-95** (+0.02–0.03 mAP50) on both seeds. Both classes improve. Inference cost is unchanged: it is the same network.
- **The bigger lesson is about domain shift.** The test video is a city street lined with parked cars, and parked cars are *cold*. The training videos are mostly highways and open roads, with warm, moving cars far away. Fine-tuning on that data makes every model *worse* at cars than the COCO weights it started from (car AP 0.28 → 0.17 for YOLOv8s). For people, fine-tuning helps (0.307 → 0.331). With only 6 training videos, the fine-tuned models learn what a car looks like *in those videos*. In the detection panel above, the fine-tuned models miss the parked cars along the right kerb.
- **So for this data, the best nano model is the COCO one without fine-tuning (0.267).** Distillation narrows the gap between a fine-tuned student and its teacher. It can't fix a teacher that is wrong about the test domain. The fix is more varied thermal training data (the full FLIR ADAS set has thousands of frames from many scenes), not a better loss.
- **A first attempt overfit badly, and the validation split was the reason it went unnoticed.** That attempt used the Ultralytics defaults: the automatic optimizer choice (AdamW, learning rate ≈ 0.0017, linear schedule), all layers trained, and the checkpoint picked by validation mAP. The models scored 0.90+ mAP50 on validation but 0.14–0.20 mAP50-95 on test. The validation video has about one large person and one car per frame, so it can't tell good checkpoints from bad ones. The second run freezes the backbone, which keeps more of the pretrained features, and doesn't pick checkpoints on validation at all. Its numbers are in [`results/attempt1_test_metrics.json`](results/attempt1_test_metrics.json).

## How the distillation works

YOLOv8 models of every size have the same head layout. For a given input size, each anchor of the teacher (strides 8, 16, 32) lines up one-to-one with an anchor of the student. On every augmented training batch, a frozen teacher runs alongside the student. Two terms are added to the student's normal loss (box IoU + class BCE + DFL):

- **Class KD.** Binary cross-entropy between the student's class logits and the teacher's class probabilities, for every anchor and class. It is normalised the same way as YOLO's own class loss.
- **Box KD.** KL divergence between the teacher's and the student's DFL box distributions (16 bins per box side), with temperature T = 2. Each anchor is weighted by the teacher's highest class score, so the many background anchors add almost nothing.

Implementation details (in [`thermaldistill/distill.py`](thermaldistill/distill.py)):
- `DistillationTrainer` subclasses Ultralytics' `DetectionTrainer`. It builds a `DistillationModel`, which adds the KD terms to the loss and logs `kd_loss` next to the normal losses.
- The teacher lives in a registry outside the student module. This keeps it out of the optimizer, the EMA copy and the saved checkpoints.
- After training, the checkpoint is converted back to a plain `DetectionModel`. `YOLO("runs/distill/weights/last.pt")` then works in stock Ultralytics, and exports to ONNX or TensorRT as usual.

## Usage

```bash
git clone https://github.com/yusuuferkan/thermal-yolo-distillation.git
cd thermal-yolo-distillation
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures]"
scripts/download_data.sh          # ~1.6 GB from Hugging Face, then builds data/flir_thermal
```

Train the teacher, the plain student and the distilled student:

```bash
T="--imgsz 512 --lr0 0.002 --optimizer AdamW --freeze 10"
thermaldistill train --role teacher --model yolov8s.pt --epochs 20 $T
thermaldistill train --role student --model yolov8n.pt --epochs 15 $T
thermaldistill train --role distill --model yolov8n.pt --teacher runs/teacher/weights/last.pt --epochs 15 $T
```

Evaluate them on the test split, and draw the figures:

```bash
thermaldistill evaluate yolov8s.pt yolov8n.pt runs/{teacher,student,distill}/weights/last.pt \
    --imgsz 512 --out results/test_metrics.json
python scripts/make_figures.py results/test_metrics.json --image data/flir_thermal/images/test/SCiKdG3MqZfiE292B_007845.jpg
```

`evaluate` recognises COCO-pretrained weights (80 classes). It scores them on person and car through a relabelled copy of the dataset, which is hard-linked, so it uses no extra disk space.

On an Apple M1 (MPS), one epoch takes about 75 s for the teacher, 35 s for the plain student and 60 s for the distilled student (the teacher runs alongside it). The whole pipeline takes under an hour.

## Tests

```bash
pytest -q                 # includes a short CPU integration test
pytest -q -m "not slow"   # unit tests only
```

The tests cover:
- FLIR file-name parsing, label conversion (clipping, dropped classes) and the video-level split
- Dataset building from a generated parquet file, and the COCO relabelling
- The KD losses: zero for identical heads, gradients pull the student towards the teacher, mismatched heads are rejected
- An end-to-end run that trains a tiny teacher and a distilled student for one epoch and checks that `kd_loss` is logged. It also checks that the saved checkpoint loads and runs in plain Ultralytics.

## Limitations

- One test video, and only two seeds for the students. The distillation gain is consistent across those two seeds but small. Treat it as a direction, not a precise number.
- The teacher was fine-tuned on the same small training set. A teacher trained on the full FLIR ADAS dataset would probably transfer much better, and so would its student.
- Only logit-level KD is implemented. Feature-level distillation (matching neck features) is a natural next step.

## Data and license

The frames come from the FLIR ADAS thermal dataset through the Hugging Face mirror [`Maxim37/flir_adas_video_pairs`](https://huggingface.co/datasets/Maxim37/flir_adas_video_pairs). The repository holds no dataset files; the only thermal imagery in it is the frame in `results/figures`. Check FLIR's terms before redistributing frames.

This code builds on and subclasses Ultralytics YOLO, which is licensed AGPL-3.0, so this project is also released under **AGPL-3.0**.
