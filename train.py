"""Phase 2: custom anchor-free detector (CenterNet-style) trained from scratch.

* ``PCBNet`` - a hand-written residual encoder/decoder (no torchvision
  backbone) that predicts, at stride 4, a per-class centre heatmap, box
  size and sub-pixel centre offset.
* ``DetectionLoss`` - penalty-reduced focal loss on the heatmap plus masked
  L1 losses on size and offset.
* A manual training loop with AMP, gradient clipping, warm-up + cosine LR
  schedule, early stopping, checkpointing, TensorBoard logging (scalars,
  augmented samples, predictions, heatmaps) and a JSON-lines metrics log that
  the Phase 3 auditor ingests.

Example:
    python train.py --ann data/annotations.json --images data/images \
        --epochs 80 --batch-size 16 --run-name pcb_v1
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import (CocoDetectionDataset, GeometricTransform,
                     denormalize, detection_collate, draw_boxes, load_coco,
                     split_image_ids)

LOG = logging.getLogger("train")


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """All hyper-parameters; saved next to every run for reproducibility."""

    ann: str = "data/annotations.json"
    images: str = "data/images"
    out_dir: str = "runs"
    run_name: str = "pcb_centernet"
    input_size: int = 512
    stride: int = 4
    width: int = 32
    epochs: int = 80
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    grad_clip: float = 10.0
    patience: int = 12
    min_delta: float = 1e-3
    val_fraction: float = 0.2
    min_score: float = 0.0
    max_objects: int = 256
    wh_weight: float = 0.1
    offset_weight: float = 1.0
    num_workers: int = 2
    seed: int = 42
    amp: bool = True
    log_images: int = 8
    eval_score: float = 0.05


# --------------------------------------------------------------------------
# Reproducibility / device
# --------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch, and force deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 (DataLoader API)
    """Give every DataLoader worker its own deterministic seed."""
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def pick_device() -> torch.device:
    """CUDA > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and \
            torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Target encoding (CenterNet)
# --------------------------------------------------------------------------
def gaussian_radius(height: float, width: float, min_overlap: float = 0.7
                    ) -> float:
    """Largest centre shift that keeps IoU >= ``min_overlap`` (CornerNet)."""
    a1, b1 = 1, height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2 = 4, 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3 = 4 * min_overlap, -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """Splat a 2-D Gaussian peak (max-merge) centred on (cx, cy)."""
    diameter = 2 * radius + 1
    sigma = diameter / 6
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    region = heatmap[cy - top:cy + bottom, cx - left:cx + right]
    patch = g[radius - top:radius + bottom, radius - left:radius + right]
    if region.size and patch.size:
        np.maximum(region, patch, out=region)


class CenterNetEncoder:
    """Turns xyxy boxes (input pixels) into dense stride-``s`` targets."""

    def __init__(self, num_classes: int, input_size: int, stride: int,
                 max_objects: int):
        self.c = num_classes
        self.size = input_size // stride
        self.stride = stride
        self.max_objects = max_objects

    def __call__(self, boxes: np.ndarray, labels: np.ndarray
                 ) -> dict[str, np.ndarray]:
        heat = np.zeros((self.c, self.size, self.size), np.float32)
        wh = np.zeros((self.max_objects, 2), np.float32)
        offset = np.zeros((self.max_objects, 2), np.float32)
        index = np.zeros(self.max_objects, np.int64)
        mask = np.zeros(self.max_objects, np.float32)
        # Largest objects first so small ones are not crowded out at the cap.
        order = np.argsort(-(boxes[:, 2] - boxes[:, 0]) *
                           (boxes[:, 3] - boxes[:, 1])) if len(boxes) else []
        k = 0
        for i in order:
            if k >= self.max_objects:
                break
            box = boxes[i] / self.stride
            w, h = box[2] - box[0], box[3] - box[1]
            if w <= 0 or h <= 0:
                continue
            centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            ci = np.clip(np.floor(centre).astype(int), 0, self.size - 1)
            radius = max(0, int(gaussian_radius(h, w)))
            draw_gaussian(heat[labels[i]], ci[0], ci[1], radius)
            wh[k] = (w, h)
            offset[k] = centre - ci
            index[k] = ci[1] * self.size + ci[0]
            mask[k] = 1.0
            k += 1
        return {"heatmap": heat, "wh": wh, "offset": offset,
                "index": index, "reg_mask": mask}


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    """Conv -> BatchNorm -> SiLU."""

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1,
                 d: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, padding=d * (k - 1) // 2, dilation=d,
                      bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True))


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity (or 1x1 projection) skip path."""

    def __init__(self, cin: int, cout: int, stride: int = 1,
                 dilation: int = 1):
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride, dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(cout, cout, 3, 1, dilation, dilation=dilation,
                      bias=False),
            nn.BatchNorm2d(cout))
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                   nn.BatchNorm2d(cout)))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class Stage(nn.Sequential):
    """A down-sampling residual block followed by ``n - 1`` more."""

    def __init__(self, cin: int, cout: int, n: int, dilation: int = 1):
        blocks = [ResidualBlock(cin, cout, stride=2)]
        blocks += [ResidualBlock(cout, cout, dilation=dilation)
                   for _ in range(n - 1)]
        super().__init__(*blocks)


class UpFuse(nn.Module):
    """Upsample the deep feature x2 and fuse with a lateral skip feature."""

    def __init__(self, deep: int, lateral: int, cout: int):
        super().__init__()
        self.reduce = ConvBNAct(deep, cout, 1)
        self.lateral = ConvBNAct(lateral, cout, 1)
        self.fuse = ConvBNAct(cout, cout, 3)

    def forward(self, deep: torch.Tensor, lateral: torch.Tensor
                ) -> torch.Tensor:
        up = F.interpolate(self.reduce(deep), size=lateral.shape[-2:],
                           mode="bilinear", align_corners=False)
        return self.fuse(up + self.lateral(lateral))


class PCBNet(nn.Module):
    """Residual encoder (stride 32) + FPN-style decoder to stride 4.

    Encoder channels: w, 2w, 4w, 8w, 8w at strides 2/4/8/16/32. The last
    stage uses dilated convolutions to enlarge the receptive field (board
    context) cheaply. The decoder merges strides 32 -> 16 -> 8 -> 4 so that
    small parts (0402 resistors are only a few pixels) keep fine detail.
    """

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()
        w = width
        self.stem = nn.Sequential(ConvBNAct(3, w, 3, 2), ConvBNAct(w, w, 3))
        self.s4 = Stage(w, 2 * w, 2)          # stride 4
        self.s8 = Stage(2 * w, 4 * w, 2)      # stride 8
        self.s16 = Stage(4 * w, 8 * w, 3)     # stride 16
        self.s32 = Stage(8 * w, 8 * w, 2, dilation=2)  # stride 32
        self.up16 = UpFuse(8 * w, 8 * w, 4 * w)
        self.up8 = UpFuse(4 * w, 4 * w, 2 * w)
        self.up4 = UpFuse(2 * w, 2 * w, 2 * w)
        head_c = 2 * w
        self.heads = nn.ModuleDict({
            "heatmap": self._head(head_c, num_classes),
            "wh": self._head(head_c, 2),
            "offset": self._head(head_c, 2),
        })
        self._init_weights()

    @staticmethod
    def _head(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1),
                             nn.SiLU(inplace=True), nn.Conv2d(cin, cout, 1))

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Zero-init the last BN of each residual branch -> blocks start as
        # identity, which stabilises training from scratch.
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.zeros_(m.conv2[1].weight)
        # Output layers start near zero: Kaiming init on a 1x1 conv with only
        # C outputs gives huge initial logits and an exploding focal loss.
        for head in self.heads.values():
            nn.init.normal_(head[-1].weight, std=0.01)
            nn.init.zeros_(head[-1].bias)
        # Focal-loss prior: initial heatmap probability ~0.1.
        nn.init.constant_(self.heads["heatmap"][-1].bias, -2.19)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c2 = self.stem(x)
        c4 = self.s4(c2)
        c8 = self.s8(c4)
        c16 = self.s16(c8)
        c32 = self.s32(c16)
        p = self.up4(self.up8(self.up16(c32, c16), c8), c4)
        return {name: head(p) for name, head in self.heads.items()}


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def gather_feature(feat: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) + (B, K) flat indices -> (B, K, C)."""
    b, c = feat.shape[:2]
    feat = feat.view(b, c, -1).permute(0, 2, 1)
    return feat.gather(1, index.unsqueeze(-1).expand(-1, -1, c))


class DetectionLoss(nn.Module):
    """Penalty-reduced focal loss + masked L1 on size and offset."""

    def __init__(self, wh_weight: float = 0.1, offset_weight: float = 1.0,
                 alpha: float = 2.0, beta: float = 4.0):
        super().__init__()
        self.wh_weight = wh_weight
        self.offset_weight = offset_weight
        self.alpha = alpha
        self.beta = beta

    def focal(self, logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """CornerNet focal loss, normalised by the number of objects.

        Computed with ``logsigmoid`` for numerical stability (no clamping
        of probabilities needed, safe under AMP since inputs are fp32).
        """
        logits = logits.float()
        pos = gt.eq(1).float()
        neg = 1.0 - pos
        log_p = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
        prob = log_p.exp()
        pos_loss = log_p * (1 - prob) ** self.alpha * pos
        neg_loss = (log_1mp * prob ** self.alpha *
                    (1 - gt) ** self.beta * neg)
        num_pos = pos.sum().clamp(min=1.0)
        return -(pos_loss.sum() + neg_loss.sum()) / num_pos

    @staticmethod
    def masked_l1(pred: torch.Tensor, target: torch.Tensor,
                  index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean L1 over the valid (masked) object slots."""
        gathered = gather_feature(pred.float(), index)
        m = mask.unsqueeze(-1)
        return (F.l1_loss(gathered * m, target * m, reduction="sum")
                / (m.sum() * target.shape[-1]).clamp(min=1.0))

    def forward(self, out: dict[str, torch.Tensor],
                tgt: dict[str, torch.Tensor]
                ) -> tuple[torch.Tensor, dict[str, float]]:
        hm = self.focal(out["heatmap"], tgt["heatmap"])
        wh = self.masked_l1(out["wh"], tgt["wh"], tgt["index"],
                            tgt["reg_mask"])
        off = self.masked_l1(out["offset"], tgt["offset"], tgt["index"],
                             tgt["reg_mask"])
        total = hm + self.wh_weight * wh + self.offset_weight * off
        return total, {"loss": total.item(), "heatmap": hm.item(),
                       "wh": wh.item(), "offset": off.item()}


# --------------------------------------------------------------------------
# Decoding + evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def decode(out: dict[str, torch.Tensor], stride: int, k: int = 100
           ) -> list[dict[str, np.ndarray]]:
    """Peak-pick heatmaps (3x3 max-pool NMS) into xyxy input-pixel boxes."""
    heat = torch.sigmoid(out["heatmap"].float())
    peaks = F.max_pool2d(heat, 3, stride=1, padding=1)
    heat = heat * (peaks == heat).float()
    b, c, h, w = heat.shape
    scores, flat = heat.view(b, -1).topk(min(k, c * h * w))
    classes = flat // (h * w)
    pix = flat % (h * w)
    ys, xs = (pix // w).float(), (pix % w).float()
    wh = gather_feature(out["wh"].float(), pix)
    off = gather_feature(out["offset"].float(), pix)
    cx, cy = xs + off[..., 0], ys + off[..., 1]
    half_w, half_h = wh[..., 0].clamp(min=0) / 2, wh[..., 1].clamp(min=0) / 2
    boxes = torch.stack([cx - half_w, cy - half_h, cx + half_w,
                         cy + half_h], -1) * stride
    return [{"boxes": boxes[i].cpu().numpy(),
             "scores": scores[i].cpu().numpy(),
             "labels": classes[i].cpu().numpy()} for i in range(b)]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def mean_average_precision(preds: list[dict], gts: list[dict],
                           num_classes: int, iou_thr: float = 0.5
                           ) -> tuple[float, list[float | None]]:
    """VOC-style all-point interpolated AP per class, then the mean.

    Classes without ground truth in the split get ``None`` and are left out
    of the mean, so the returned list always has ``num_classes`` entries.
    """
    aps: list[float | None] = []
    for c in range(num_classes):
        records, n_gt = [], 0
        for p, g in zip(preds, gts):
            gt_boxes = g["boxes"][g["labels"] == c]
            n_gt += len(gt_boxes)
            sel = p["labels"] == c
            boxes, scores = p["boxes"][sel], p["scores"][sel]
            order = np.argsort(-scores)
            ious = box_iou(boxes[order], gt_boxes)
            matched = np.zeros(len(gt_boxes), bool)
            for row, idx in enumerate(order):
                tp = 0
                if ious.shape[1]:
                    j = int(ious[row].argmax())
                    if ious[row, j] >= iou_thr and not matched[j]:
                        matched[j] = True
                        tp = 1
                records.append((scores[idx], tp))
        if n_gt == 0:
            aps.append(None)
            continue
        records.sort(key=lambda r: -r[0])
        tps = np.array([r[1] for r in records], float)
        if not len(tps):
            aps.append(0.0)
            continue
        tp_cum, fp_cum = np.cumsum(tps), np.cumsum(1 - tps)
        recall = tp_cum / n_gt
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        mrec = np.concatenate([[0], recall, [1]])
        mpre = np.concatenate([[0], precision, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        steps = np.where(mrec[1:] != mrec[:-1])[0]
        aps.append(float(np.sum((mrec[steps + 1] - mrec[steps]) *
                                mpre[steps + 1])))
    valid = [a for a in aps if a is not None]
    return (float(np.mean(valid)) if valid else 0.0), aps


# --------------------------------------------------------------------------
# Training utilities
# --------------------------------------------------------------------------
class EarlyStopping:
    """Stop when the monitored value has not improved for ``patience``."""

    def __init__(self, patience: int, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = math.inf
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """Record a value; return True if this is a new best."""
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def warmup_cosine(total_steps: int, warmup_steps: int,
                  floor: float = 0.01):
    """LambdaLR factor: linear warm-up then cosine decay to ``floor``."""
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1)))
    return fn


def to_device(dense: dict[str, torch.Tensor], device: torch.device
              ) -> dict[str, torch.Tensor]:
    """Move every dense target tensor to ``device``."""
    return {k: v.to(device, non_blocking=True) for k, v in dense.items()}


def image_grid(images: list[np.ndarray], cols: int = 4) -> np.ndarray:
    """Tile equally sized HxWx3 images into one grid."""
    h, w = images[0].shape[:2]
    rows = math.ceil(len(images) / cols)
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
    return grid


# --------------------------------------------------------------------------
# Train / evaluate
# --------------------------------------------------------------------------
def build_loaders(cfg: TrainConfig):
    """Create train/val datasets and loaders with a deterministic split."""
    coco = load_coco(cfg.ann)
    train_ids, val_ids = split_image_ids(coco, cfg.val_fraction, cfg.seed)
    num_classes = len(coco["categories"])
    encoder = CenterNetEncoder(num_classes, cfg.input_size, cfg.stride,
                               cfg.max_objects)
    train_ds = CocoDetectionDataset(
        cfg.ann, cfg.images, GeometricTransform(cfg.input_size, train=True),
        train_ids, encoder, cfg.min_score)
    val_ds = CocoDetectionDataset(
        cfg.ann, cfg.images, GeometricTransform(cfg.input_size, train=False),
        val_ids, encoder, cfg.min_score)
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    common = {"batch_size": cfg.batch_size, "num_workers": cfg.num_workers,
              "collate_fn": detection_collate,
              "pin_memory": torch.cuda.is_available(),
              "worker_init_fn": seed_worker}
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True,
                          generator=gen, **common)
    val_dl = DataLoader(val_ds, shuffle=False, **common)
    return train_ds, val_ds, train_dl, val_dl


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler,
                    device, cfg, epoch, writer) -> dict[str, float]:
    """One pass over the training set; returns mean loss components."""
    model.train()
    sums: dict[str, float] = {}
    n_steps = 0
    use_amp = cfg.amp and device.type == "cuda"
    for step, (images, _targets, dense) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        dense = to_device(dense, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp):
            outputs = model(images)
        loss, parts = criterion(outputs, dense)   # loss computed in fp32
        if not torch.isfinite(loss):
            LOG.warning("non-finite loss at epoch %d step %d - skipped",
                        epoch, step)
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)               # clip true gradients
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()                         # per-iteration schedule
        global_step = epoch * len(loader) + step
        writer.add_scalar("train_step/loss", parts["loss"], global_step)
        writer.add_scalar("train_step/grad_norm", float(grad_norm),
                          global_step)
        writer.add_scalar("train_step/lr", optimizer.param_groups[0]["lr"],
                          global_step)
        for key, val in parts.items():
            sums[key] = sums.get(key, 0.0) + val
        n_steps += 1
    return {k: v / max(n_steps, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, device, cfg, num_classes
             ) -> tuple[dict[str, float], list, list]:
    """Validation loss + mAP@0.5 (in letterboxed input coordinates)."""
    model.eval()
    sums: dict[str, float] = {}
    preds, gts = [], []
    for images, targets, dense in loader:
        images = images.to(device, non_blocking=True)
        dense = to_device(dense, device)
        outputs = model(images)
        _, parts = criterion(outputs, dense)
        for key, val in parts.items():
            sums[key] = sums.get(key, 0.0) + val * len(images)
        for det, tgt in zip(decode(outputs, cfg.stride), targets):
            keep = det["scores"] >= cfg.eval_score
            preds.append({k: v[keep] for k, v in det.items()})
            gts.append({"boxes": tgt["boxes"].numpy(),
                        "labels": tgt["labels"].numpy()})
    n = len(loader.dataset)
    metrics = {k: v / max(n, 1) for k, v in sums.items()}
    metrics["mAP50"], per_class = mean_average_precision(preds, gts,
                                                         num_classes)
    metrics["per_class_AP50"] = per_class
    return metrics, preds, gts


def log_images(writer, model, train_ds, val_ds, device, cfg, epoch) -> None:
    """Log augmented training samples, val predictions and a heatmap."""
    n = min(cfg.log_images, len(train_ds))
    names = train_ds.class_names
    aug = []
    for i in range(n):
        img, tgt = train_ds[i]   # a fresh random augmentation every call
        aug.append(draw_boxes(denormalize(img), tgt["boxes"].numpy(),
                              tgt["labels"].numpy(), names))
    writer.add_image("samples/augmented_train", image_grid(aug), epoch,
                     dataformats="HWC")

    model.eval()
    n_val = min(cfg.log_images, len(val_ds))
    imgs = torch.stack([val_ds[i][0] for i in range(n_val)]).to(device)
    with torch.no_grad():
        out = model(imgs)
    vis = []
    for i, det in enumerate(decode(out, cfg.stride)):
        keep = det["scores"] >= 0.3
        vis.append(draw_boxes(denormalize(imgs[i]), det["boxes"][keep],
                              det["labels"][keep], names,
                              det["scores"][keep]))
    writer.add_image("samples/val_predictions", image_grid(vis), epoch,
                     dataformats="HWC")
    heat = torch.sigmoid(out["heatmap"][0].float()).max(0).values
    writer.add_image("samples/val_heatmap", heat.unsqueeze(0).cpu(), epoch)


def train(cfg: TrainConfig) -> Path:
    """Full training run; returns the run directory."""
    seed_everything(cfg.seed)
    device = pick_device()
    run_dir = Path(cfg.out_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    LOG.info("Device: %s | run dir: %s", device, run_dir)

    train_ds, val_ds, train_dl, val_dl = build_loaders(cfg)
    if len(train_dl) == 0:
        raise ValueError(f"{len(train_ds)} training images is fewer than "
                         f"batch_size={cfg.batch_size}; lower --batch-size")
    num_classes = len(train_ds.class_names)
    LOG.info("Train %d / val %d images, %d classes: %s", len(train_ds),
             len(val_ds), num_classes, train_ds.class_names)

    model = PCBNet(num_classes, cfg.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info("PCBNet parameters: %.2fM", n_params / 1e6)
    criterion = DetectionLoss(cfg.wh_weight, cfg.offset_weight)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else
         decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    total_steps = cfg.epochs * len(train_dl)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(total_steps,
                                 cfg.warmup_epochs * len(train_dl)))
    scaler = torch.amp.GradScaler(device.type,
                                  enabled=cfg.amp and device.type == "cuda")
    stopper = EarlyStopping(cfg.patience, cfg.min_delta)
    writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("")

    best_epoch = -1
    for epoch in range(cfg.epochs):
        t0 = time.time()
        train_m = train_one_epoch(model, train_dl, criterion, optimizer,
                                  scheduler, scaler, device, cfg, epoch,
                                  writer)
        val_m, _, _ = evaluate(model, val_dl, criterion, device, cfg,
                               num_classes)
        improved = stopper.step(val_m["loss"])
        for key, val in train_m.items():
            writer.add_scalar(f"train/{key}", val, epoch)
        for key, val in val_m.items():
            if key != "per_class_AP50":
                writer.add_scalar(f"val/{key}", val, epoch)
        for name, ap in zip(train_ds.class_names, val_m["per_class_AP50"]):
            if ap is not None:
                writer.add_scalar(f"val_AP50/{name}", ap, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        log_images(writer, model, train_ds, val_ds, device, cfg, epoch)

        state = {"model": model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch,
                 "config": asdict(cfg), "class_names": train_ds.class_names}
        torch.save(state, run_dir / "last.pt")
        if improved:
            best_epoch = epoch
            torch.save(state, run_dir / "best.pt")

        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                  "time_s": round(time.time() - t0, 1),
                  **{f"train_{k}": round(v, 5) for k, v in train_m.items()},
                  "val_loss": round(val_m["loss"], 5),
                  "val_heatmap": round(val_m["heatmap"], 5),
                  "val_wh": round(val_m["wh"], 5),
                  "val_offset": round(val_m["offset"], 5),
                  "val_mAP50": round(val_m["mAP50"], 5),
                  "val_AP50_per_class": dict(zip(
                      train_ds.class_names,
                      [None if a is None else round(a, 4)
                       for a in val_m["per_class_AP50"]])),
                  "is_best": improved}
        with metrics_path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        LOG.info("epoch %3d | train %.4f | val %.4f | mAP50 %.4f | lr %.2e "
                 "| %.0fs%s", epoch, train_m.get("loss", float("nan")),
                 val_m["loss"], val_m["mAP50"], record["lr"],
                 record["time_s"], " *" if improved else "")
        if stopper.should_stop:
            LOG.info("Early stopping: no val-loss improvement for %d epochs",
                     cfg.patience)
            break

    summary = {"best_epoch": best_epoch, "best_val_loss": stopper.best,
               "epochs_run": epoch + 1,
               "early_stopped": stopper.should_stop,
               "params_millions": round(n_params / 1e6, 3),
               "class_names": train_ds.class_names}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    writer.add_hparams(
        {k: v for k, v in asdict(cfg).items()
         if isinstance(v, (int, float, str, bool))},
        {"hparam/best_val_loss": stopper.best})
    writer.close()
    LOG.info("Done. Best epoch %d (val loss %.4f). Logs in %s", best_epoch,
             stopper.best, run_dir)
    return run_dir


def parse_args() -> TrainConfig:
    """Expose every TrainConfig field as a CLI flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainConfig()
    for key, val in asdict(defaults).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in
                                ("1", "true", "yes"), default=val)
        else:
            parser.add_argument(flag, type=type(val), default=val)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    train(parse_args())
