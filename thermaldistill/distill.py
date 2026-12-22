"""Logit-level knowledge distillation for Ultralytics YOLO detectors.

The student keeps its normal detection loss (box IoU, class BCE, DFL) and gets two extra
terms computed against a frozen teacher on the same augmented batch:

* **classification KD**: binary cross-entropy between the student's class logits and the
  teacher's class probabilities, for every anchor and class, normalised by the sum of the
  teacher's probabilities (the same normalisation YOLO uses for its own class loss);
* **box-distribution KD**: KL divergence between the teacher's and the student's DFL
  distributions (``reg_max`` bins per box side), with temperature ``T``. Each anchor is weighted by
  the teacher's highest class probability, so background anchors contribute almost nothing.

This works because YOLOv8 models of every size share the same head layout: for the same
input size the anchors (strides 8, 16, 32) line up one-to-one between teacher and student.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

# Teachers are kept outside the student module so they are neither trained, nor copied into
# the EMA model, nor pickled into checkpoints. The student only stores the registry key.
_TEACHERS: dict[str, torch.nn.Module] = {}


@dataclass
class KDConfig:
    cls_weight: float = 1.0
    box_weight: float = 1.0
    temperature: float = 2.0


def register_teacher(key: str, teacher: torch.nn.Module) -> None:
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    _TEACHERS[key] = teacher


def _head_outputs(preds) -> dict[str, torch.Tensor]:
    """Training-style head outputs (``boxes``, ``scores``, ``feats``) from any forward result."""
    return preds[1] if isinstance(preds, (tuple, list)) else preds


def kd_losses(student: dict, teacher: dict, reg_max: int, temperature: float = 2.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (classification KD, box-distribution KD) for one batch.

    ``student`` and ``teacher`` hold ``scores`` of shape (B, nc, A) with logits and ``boxes``
    of shape (B, 4 * reg_max, A) with DFL logits.
    """
    s_cls, t_cls = student["scores"], teacher["scores"].detach()
    if s_cls.shape != t_cls.shape:
        raise ValueError(f"teacher and student heads differ: {tuple(t_cls.shape)} vs {tuple(s_cls.shape)}")
    t_prob = t_cls.float().sigmoid()
    cls_kd = F.binary_cross_entropy_with_logits(s_cls.float(), t_prob, reduction="sum") / t_prob.sum().clamp(min=1.0)

    b, _, a = student["boxes"].shape
    s_box = student["boxes"].float().view(b, 4, reg_max, a)
    t_box = teacher["boxes"].detach().float().view(b, 4, reg_max, a)
    log_p_s = F.log_softmax(s_box / temperature, dim=2)
    p_t = F.softmax(t_box / temperature, dim=2)
    kl = (p_t * (p_t.clamp(min=1e-12).log() - log_p_s)).sum(dim=2).mean(dim=1)  # (B, A)
    weight = t_prob.max(dim=1).values  # (B, A): how sure the teacher is that this anchor holds an object
    box_kd = (kl * weight).sum() / weight.sum().clamp(min=1.0) * temperature**2
    return cls_kd, box_kd


class DistillationModel(DetectionModel):
    """A ``DetectionModel`` whose training loss adds the KD terms when a teacher is registered."""

    teacher_key: str | None = None
    kd: KDConfig = KDConfig()

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        loss, items = self.criterion(preds, batch)
        items = dict(items)
        teacher = _TEACHERS.get(self.teacher_key) if self.teacher_key else None
        if teacher is None or not self.training:
            items["kd_loss"] = torch.zeros((), device=loss.device)
            return loss, items

        img = batch["img"]
        if next(teacher.parameters()).device != img.device:
            teacher.to(img.device)
        with torch.no_grad():
            t_out = _head_outputs(teacher(img))
        s_out = _head_outputs(preds)
        cls_kd, box_kd = kd_losses(s_out, t_out, self.model[-1].reg_max, self.kd.temperature)
        kd = self.kd.cls_weight * cls_kd + self.kd.box_weight * box_kd
        batch_size = img.shape[0]
        # The criterion returns its (box, cls, dfl) terms multiplied by the batch size; scale KD the same way.
        loss = torch.cat([loss, (kd * batch_size).reshape(1).to(loss.dtype)])
        items["kd_loss"] = kd.detach()
        return loss, items


class DistillationTrainer(DetectionTrainer):
    """``DetectionTrainer`` that builds a ``DistillationModel`` tied to a registered teacher.

    Pass ``teacher_key`` and ``kd`` through the ``overrides``-independent attributes set
    in ``__init__``; Ultralytics validates ``overrides`` against its own config keys.
    """

    def __init__(self, *args, teacher_key: str | None = None, kd: KDConfig | None = None, **kwargs):
        self.teacher_key = teacher_key
        self.kd = kd or KDConfig()
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        model = self.set_model_names_for_load(
            DistillationModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)
        model.teacher_key = self.teacher_key
        model.kd = copy(self.kd)
        return model
