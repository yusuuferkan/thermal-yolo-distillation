# thermal-yolo-distillation

[![CI](https://github.com/yusuuferkan/thermal-yolo-distillation/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuuferkan/thermal-yolo-distillation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-blue)

**Knowledge distillation for thermal object detection.** A YOLOv8s teacher (11 M parameters) is distilled into a YOLOv8n student (3 M parameters, about 2.3 times faster on CPU). The task is detecting people and cars in FLIR ADAS thermal video.

The distillation plugs into the stock [Ultralytics](https://github.com/ultralytics/ultralytics) trainer. The student keeps its normal YOLO loss and gets two extra terms: one matches the teacher's class scores, the other its box distributions. The saved weights are plain YOLOv8n checkpoints that load without this package.

Why it matters: a drone or a car can afford a nano-sized detector, not a small or medium one. Distillation is a way to get some of the bigger model's accuracy at no runtime cost.

<p align="center"><img src="results/figures/detections.png" width="100%" alt="detections on a test frame"></p>

## Results

> **Update:** a second round trains the teacher and the students on the full FLIR ADAS v2 thermal set (10,742 frames instead of 1,040) and tests them on the same video. Fine-tuning now beats the COCO weights by a wide margin, but distillation no longer helps. See [Teacher trained on the full FLIR ADAS dataset](#teacher-trained-on-the-full-flir-adas-dataset) below. The first round is kept here unchanged.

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

## Teacher trained on the full FLIR ADAS dataset

The first round left one open question: with a teacher trained on diverse thermal data, does (a) fine-tuning beat the COCO weights without fine-tuning, and (b) does distillation give a bigger gain? This round answers it.

**Data.** Training uses the official FLIR ADAS v2 thermal image sets, `images_thermal_train` and `images_thermal_val`. They are converted with `thermaldistill prepare-coco`, which keeps person and car and drops boxes thinner than 4 px. The test split is the same 428-frame city video as above (`SCiKdG3MqZfiE292B`), so the two tables are comparable.

| Split | Source | Frames | Persons | Cars |
|---|---|---:|---:|---:|
| Train | ADAS v2 `images_thermal_train` (133 video sequences) | 10,742 | 48,653 | 72,915 |
| Validation | ADAS v2 `images_thermal_val` (17 video sequences) | 1,144 | 4,351 | 7,119 |
| Test | the held-out video from the first round | 428 | 1,922 | 4,570 |

**Leakage check.** [`scripts/check_leakage.py`](scripts/check_leakage.py) compares every train and validation image with the 3,749 frames of the 8 videos used in the first round (these are the ADAS `video_thermal_test` set). The result is in [`results/leakage_check.json`](results/leakage_check.json):
- no shared video ids;
- no byte-identical images;
- a loose perceptual-hash check (16×16 average hash, distance ≤ 8 of 256) flags 488 pairs. None of them involve the test video. The closest pairs, checked by eye, are different scenes with a similar dark-sky, bright-road layout.

**Training.** Every model is trained for 60 epochs at 512 px:
- AdamW, learning rate 0.002 with a cosine schedule, all layers trained;
- batch 16. The plan was 32, but the GPU is shared and batch 32 did not fit. Ultralytics accumulates gradients to a nominal batch of 64 in both cases.
- `best.pt` is chosen by validation fitness on the ADAS validation set, never on the test video. It came from epochs 49–60, and its validation mAP50-95 is within 0.003 of the last epoch's.
- The students use seeds 0 and 1. The distilled students use the full-data teacher and the same recipe.

Test results (the held-out video, 512 px):

| Model | Params | mAP50 | mAP50-95 | AP person | AP car | ADAS val mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8s, COCO weights, no fine-tuning | 11.2 M | 0.535 | 0.295 | 0.308 | 0.282 | 0.296 |
| YOLOv8n, COCO weights, no fine-tuning | 3.2 M | 0.499 | 0.267 | 0.268 | 0.265 | 0.229 |
| YOLOv8s fine-tuned on full ADAS (**teacher**) | 11.1 M | **0.736** | **0.487** | **0.530** | **0.443** | **0.515** |
| YOLOv8n fine-tuned on full ADAS (seed 0 / seed 1) | 3.1 M | 0.700 / 0.686 | 0.450 / 0.436 | 0.489 / 0.480 | 0.410 / 0.391 | 0.461 / 0.462 |
| YOLOv8n **distilled** from the full-ADAS teacher (seed 0 / seed 1) | 3.1 M | 0.680 / 0.678 | 0.432 / 0.427 | 0.475 / 0.468 | 0.390 / 0.386 | 0.461 / 0.462 |
| *Cross check:* YOLOv8n distilled from the 6-video teacher, on full ADAS | 3.1 M | 0.639 | 0.406 | 0.448 | 0.365 | 0.394 |
| *Reference:* the 6-video teacher, retrained | 11.1 M | 0.452 | 0.248 | 0.330 | 0.167 | 0.223 |

Notes on the table:
- The COCO rows are the same models as in the first table, re-scored here: 0.295 and 0.267, as before.
- The weights of the first round's teacher were not kept, so it was retrained with the same recipe (6 videos, 20 epochs, backbone frozen, batch 8, final checkpoint). It reproduces the first table (0.248 vs. 0.249 mAP50-95, car AP 0.167 vs. 0.166).
- Validation and test metrics for every model are in [`results/full_test_metrics.json`](results/full_test_metrics.json) and [`results/full_val_metrics.json`](results/full_val_metrics.json).

<p align="center"><img src="results/figures/full_detections.png" width="100%" alt="detections of the full-data models on a test frame"></p>

What this round shows:
- **(a) Yes: with diverse training data, fine-tuning clearly beats the COCO weights.**
  - The teacher goes from 0.295 to **0.487** mAP50-95 (+0.19). The nano student goes from 0.267 to 0.443 on average (+0.18).
  - Car AP, which fine-tuning on 6 videos made *worse* (0.28 → 0.17), now improves to 0.44. The parked cars along the right kerb, missed in the first round, are found (panel above).
  - The domain-shift explanation of the first round holds: the problem was the narrow training data, not fine-tuning itself.
- **(b) No: distillation gives no gain here; it is slightly negative.**
  - On the test video, the distilled students score **0.018 and 0.009 mAP50-95 below** the plain ones (seeds 0 and 1). On ADAS validation the two are equal (0.461 / 0.462 for both).
  - The teacher–student gap that distillation could close is about 0.04 mAP50-95 on test and 0.05 on validation.
  - The KD terms are active: `kd_loss` falls from 2.6 to 1.4 during training, and a weak teacher visibly pulls the student down (next bullet). They just don't add information the 10,742 labelled frames don't already give.
  - A likely reason is that, with ten times more data, the hard labels already carry most of the signal. The KD weights (1.0 / 1.0, T = 2) were not tuned, because there was no way to tune them without looking at the test video.
  - The first round's +0.01–0.02 gain came from a setting with very little data and a frozen backbone. It does not carry over.
- **The teacher matters.** Distilling from the 6-video teacher instead of the full-data one costs 0.044 mAP50-95 on test and 0.067 on validation (seed 0). A wrong teacher hurts more than a good one helps.
- **The best nano model is now the plainly fine-tuned YOLOv8n (0.450 / 0.436)**, not the COCO one (0.267) as in the first round.

**Speed.**
- These numbers were measured on the training server, not the M1 of the first table:
  - CPU: one thread of a shared x86 server. YOLOv8s takes 134–163 ms per image and YOLOv8n 44–55 ms, without NMS.
  - GPU: an RTX 4090, batch 1, float32, measured with `--gpu-latency`. Every model takes 1.3–1.7 ms.
- At batch 1 the GPU time is set by per-layer launch overhead, not by model size. The nano model's advantage shows on CPU and small edge devices, not on a desktop GPU.
- The server was shared with other jobs during the measurements (load average 7–9 on 32 cores), so treat the CPU numbers as ±10 %.

<p align="center"><img src="results/figures/full_accuracy_vs_latency.png" width="65%" alt="accuracy vs CPU latency, full-data models"></p>

Not run: the optional `--freeze 10` and 640 px variants.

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

To train on the full FLIR ADAS v2 thermal set, download it from Teledyne FLIR (see [Data and license](#data-and-license)), unpack `images_thermal_train` and `images_thermal_val` into `data/flir_adas_v2/`, and run:

```bash
thermaldistill prepare-coco --train data/flir_adas_v2/images_thermal_train \
    --val data/flir_adas_v2/images_thermal_val --test-from data/flir_thermal --out data/flir_full
python scripts/check_leakage.py --adas data/flir_adas_v2 --parquet data/parquet --out results/leakage_check.json
T="--data data/flir_full/data.yaml --imgsz 512 --batch 16 --lr0 0.002 --optimizer AdamW --device 0"
thermaldistill train --role teacher --model yolov8s.pt --epochs 60 --name full_teacher $T
thermaldistill train --role student --model yolov8n.pt --epochs 60 --name full_student $T
thermaldistill train --role distill --model yolov8n.pt --teacher runs/full_teacher/weights/best.pt \
    --epochs 60 --name full_distill $T
thermaldistill evaluate yolov8s.pt yolov8n.pt runs/full_{teacher,student,distill}/weights/best.pt \
    --data data/flir_full/data.yaml --split test --imgsz 512 --device 0 --gpu-latency --out results/full_test_metrics.json
```

On an RTX 4090 at batch 16, the teacher takes 30 min, a plain student 20–30 min and a distilled student 30–40 min. The GPU was shared, so these times vary.

On an Apple M1 (MPS), one epoch takes about 75 s for the teacher, 35 s for the plain student and 60 s for the distilled student (the teacher runs alongside it). The whole pipeline takes under an hour.

## Tests

```bash
pytest -q                 # includes a short CPU integration test
pytest -q -m "not slow"   # unit tests only
```

The tests cover:
- FLIR file-name parsing, label conversion (clipping, dropped classes) and the video-level split
- Converting a generated FLIR ADAS v2 `coco.json` folder (`prepare-coco`), and the `--gpu-latency` option
- Dataset building from a generated parquet file, and the COCO relabelling
- The KD losses: zero for identical heads, gradients pull the student towards the teacher, mismatched heads are rejected
- An end-to-end run that trains a tiny teacher and a distilled student for one epoch and checks that `kd_loss` is logged. It also checks that the saved checkpoint loads and runs in plain Ultralytics.

## Limitations

- One test video, and only two seeds for the students. In both rounds the difference between distilled and plain students (+0.01–0.02 with 6 videos, −0.01–0.02 with full ADAS) is about as large as the spread between seeds. Treat it as a direction, not a precise number.
- The full-data teacher does transfer much better (0.487 vs. 0.249), but distilling it into YOLOv8n did not help. The KD weights and temperature were not tuned. Tuning them on ADAS validation, or adding feature-level KD, may change this.
- The full-data runs use batch 16, because a shared GPU did not fit batch 32. They pick `best.pt` on ADAS validation; the first round used the final checkpoint.
- Only logit-level KD is implemented. Feature-level distillation (matching neck features) is a natural next step.

## Data and license

The second round uses the official **Teledyne FLIR ADAS Thermal Dataset v2** (`FLIR_ADAS_v2.zip`, 11.8 GB, from `adas-dataset-v2.flirconservator.com`; md5 `3150533d3a712c598aa110d5513a1671`). Its README says: "By downloading this data you agree to the following terms of service: https://www.flir.com/oem/adas/adas-dataset-agree/". That terms page did not load (HTTP 404) when this was written, so check it yourself before using or redistributing the data.

The first round's frames come from the FLIR ADAS thermal dataset through the Hugging Face mirror [`Maxim37/flir_adas_video_pairs`](https://huggingface.co/datasets/Maxim37/flir_adas_video_pairs). The repository holds no dataset files; the only thermal imagery in it is the frame in `results/figures`. Check FLIR's terms before redistributing frames.

This code builds on and subclasses Ultralytics YOLO, which is licensed AGPL-3.0, so this project is also released under **AGPL-3.0**.
