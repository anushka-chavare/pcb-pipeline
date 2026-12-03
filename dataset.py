"""COCO-JSON PyTorch dataset with an exact OpenCV geometry pipeline.

Coordinate convention
---------------------
All annotation geometry uses COCO's *continuous* convention: pixel
``(i, j)`` covers the square ``[i, i+1) x [j, j+1)``, so an image of width
``W`` spans ``x in [0, W]``. OpenCV's ``warpAffine`` instead treats integer
indices as pixel *centres*. A transform ``M`` written in continuous
coordinates must therefore be conjugated by a half-pixel shift before it is
handed to OpenCV::

    M_cv = T(-0.5) @ M @ T(+0.5)

Without this, every scaled image is misaligned with its boxes by up to
``(scale - 1) / 2`` pixels - small, but systematic.

Pipeline (single interpolation for the affine part)
---------------------------------------------------
1. Anti-aliased pre-resize with ``INTER_AREA`` (scale ``s`` so that the
   longest side equals the output size).
2. One ``warpAffine`` with the composed matrix
   ``Flip @ Affine(rotate, scale, shear, translate) @ Pad``.
3. Photometric jitter and normalisation (no geometric effect).

Polygons are pushed through the *same* composed matrix, clipped to the
canvas with Sutherland-Hodgman, and boxes are re-derived from the clipped
polygons. This gives tight boxes under rotation (instead of the inflated
"rotate the 4 box corners" box) and keeps boxes, masks and pixels
mutually consistent.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_VALUE = (114, 114, 114)


# --------------------------------------------------------------------------
# Pure geometry helpers (numpy only - unit-tested without torch)
# --------------------------------------------------------------------------
def to_h(m: np.ndarray) -> np.ndarray:
    """Promote a 2x3 affine matrix to 3x3 homogeneous form."""
    out = np.eye(3)
    out[:2] = m
    return out


def translation(tx: float, ty: float) -> np.ndarray:
    """3x3 translation matrix."""
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])


def cv2_matrix(m: np.ndarray) -> np.ndarray:
    """Convert a continuous-coordinate 3x3 affine into OpenCV's 2x3 form."""
    return (translation(-0.5, -0.5) @ m @ translation(0.5, 0.5))[:2]


def apply_affine(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine to an (N, 2) array of points."""
    if len(points) == 0:
        return points.reshape(0, 2)
    pts = np.asarray(points, dtype=np.float64)
    return pts @ m[:2, :2].T + m[:2, 2]


def polygon_area(poly: np.ndarray) -> float:
    """Absolute shoelace area of an (N, 2) polygon."""
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    cross = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return 0.5 * abs(float(cross))


def clip_polygon(poly: np.ndarray, width: float, height: float) -> np.ndarray:
    """Sutherland-Hodgman clip of a polygon to the box [0,W] x [0,H]."""
    def clip(points, inside, intersect):
        if len(points) == 0:
            return points
        out = []
        prev = points[-1]
        for cur in points:
            if inside(cur):
                if not inside(prev):
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(intersect(prev, cur))
            prev = cur
        return np.array(out).reshape(-1, 2)

    def x_edge(xv):
        def inter(p, q):
            t = (xv - p[0]) / (q[0] - p[0])
            return np.array([xv, p[1] + t * (q[1] - p[1])])
        return inter

    def y_edge(yv):
        def inter(p, q):
            t = (yv - p[1]) / (q[1] - p[1])
            return np.array([p[0] + t * (q[0] - p[0]), yv])
        return inter

    pts = np.asarray(poly, dtype=np.float64)
    pts = clip(pts, lambda p: p[0] >= 0.0, x_edge(0.0))
    pts = clip(pts, lambda p: p[0] <= width, x_edge(width))
    pts = clip(pts, lambda p: p[1] >= 0.0, y_edge(0.0))
    pts = clip(pts, lambda p: p[1] <= height, y_edge(height))
    return pts


def box_to_polygon(box_xyxy) -> np.ndarray:
    """Four corners of an axis-aligned box."""
    x1, y1, x2, y2 = box_xyxy
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def rasterize(polys: list[np.ndarray], height: int, width: int) -> np.ndarray:
    """Fill continuous-coordinate polygons into a uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    shift = 4
    scaled = [np.round((p - 0.5) * (1 << shift)).astype(np.int32)
              for p in polys if len(p) >= 3]
    if scaled:
        cv2.fillPoly(mask, scaled, 1, lineType=cv2.LINE_8, shift=shift)
    return mask


# --------------------------------------------------------------------------
# Transform
# --------------------------------------------------------------------------
@dataclass
class AugmentConfig:
    """Random augmentation parameters (all disabled when ``train=False``)."""

    degrees: float = 10.0
    translate: float = 0.08
    scale: tuple[float, float] = (0.8, 1.2)
    shear: float = 4.0
    hflip: float = 0.5
    vflip: float = 0.0
    hsv_gain: tuple[float, float, float] = (0.015, 0.5, 0.3)
    min_visibility: float = 0.3
    min_box_size: float = 2.0


class GeometricTransform:
    """Letterbox + random affine + normalisation with exact label geometry."""

    def __init__(self, size: int = 512, train: bool = True,
                 aug: AugmentConfig | None = None,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD,
                 return_masks: bool = False):
        self.size = size
        self.train = train
        self.aug = aug or AugmentConfig()
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.return_masks = return_masks

    # -- matrix construction ------------------------------------------------
    def random_affine(self, rng: np.random.Generator) -> np.ndarray:
        """Random 3x3 affine (about the canvas centre) incl. flips."""
        a, s = self.aug, self.size
        c = s / 2.0
        angle = np.deg2rad(rng.uniform(-a.degrees, a.degrees))
        scale = rng.uniform(*a.scale)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                        [np.sin(angle), np.cos(angle), 0.0],
                        [0.0, 0.0, 1.0]])
        rot[:2, :2] *= scale
        sh = np.eye(3)
        sh[0, 1] = np.tan(np.deg2rad(rng.uniform(-a.shear, a.shear)))
        sh[1, 0] = np.tan(np.deg2rad(rng.uniform(-a.shear, a.shear)))
        tx = rng.uniform(-a.translate, a.translate) * s
        ty = rng.uniform(-a.translate, a.translate) * s
        m = translation(c + tx, c + ty) @ sh @ rot @ translation(-c, -c)
        if rng.random() < a.hflip:
            m = np.array([[-1.0, 0, s], [0, 1.0, 0], [0, 0, 1.0]]) @ m
        if rng.random() < a.vflip:
            m = np.array([[1.0, 0, 0], [0, -1.0, s], [0, 0, 1.0]]) @ m
        return m

    def hsv_jitter(self, img: np.ndarray, rng: np.random.Generator
                   ) -> np.ndarray:
        """Random hue/saturation/value gains (photometric only)."""
        gains = rng.uniform(-1, 1, 3) * np.asarray(self.aug.hsv_gain) + 1
        hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
        x = np.arange(256, dtype=np.float32)
        lut_h = ((x * gains[0]) % 180).astype(np.uint8)
        lut_s = np.clip(x * gains[1], 0, 255).astype(np.uint8)
        lut_v = np.clip(x * gains[2], 0, 255).astype(np.uint8)
        hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s),
                         cv2.LUT(val, lut_v)))
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # -- main entry -----------------------------------------------------------
    def __call__(self, image: np.ndarray, polygons: list[list[np.ndarray]],
                 labels: np.ndarray, rng: np.random.Generator | None = None
                 ) -> dict[str, Any]:
        """Transform one sample.

        Args:
            image: RGB uint8 image (H, W, 3).
            polygons: per instance, a list of (K, 2) polygons in original
                continuous pixel coordinates (boxes may be passed as their
                4-corner polygon).
            labels: (N,) integer class ids.
            rng: numpy Generator for the random parameters.

        Returns:
            dict with ``image`` (3, S, S float32, normalised), ``boxes``
            (M, 4 xyxy), ``labels`` (M,), ``keep`` (indices of surviving
            instances), ``matrix`` (3x3 original->output map), optional
            ``masks`` (M, S, S uint8) and ``polygons``.
        """
        rng = rng or np.random.default_rng()
        s = self.size
        h, w = image.shape[:2]

        # 1) anti-aliased pre-resize; record the *exact* per-axis scale.
        r = s / max(h, w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        small = cv2.resize(image, (nw, nh),
                           interpolation=cv2.INTER_AREA if r < 1
                           else cv2.INTER_LINEAR)
        m_resize = np.diag([nw / w, nh / h, 1.0])

        # 2) letterbox padding (+ random affine when training).
        m_post = translation((s - nw) / 2.0, (s - nh) / 2.0)
        if self.train:
            m_post = self.random_affine(rng) @ m_post
        out = cv2.warpAffine(small, cv2_matrix(m_post), (s, s),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=PAD_VALUE)
        m_total = m_post @ m_resize

        # 3) geometry: polygons -> clip -> boxes.
        boxes, keep, out_polys = [], [], []
        for idx, inst in enumerate(polygons):
            # Affine maps preserve area ratios, so visible fraction =
            # clipped area / transformed area (= original area * |det M|).
            moved = [apply_affine(p, m_total) for p in inst]
            full = sum(polygon_area(p) for p in moved)
            clipped = [clip_polygon(p, s, s) for p in moved]
            clipped = [p for p in clipped if len(p) >= 3]
            area = sum(polygon_area(p) for p in clipped)
            if not clipped or full <= 0:
                continue
            if area / full < self.aug.min_visibility:
                continue
            pts = np.concatenate(clipped)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            if (x2 - x1) < self.aug.min_box_size or (
                    y2 - y1) < self.aug.min_box_size:
                continue
            boxes.append([x1, y1, x2, y2])
            keep.append(idx)
            out_polys.append(clipped)

        if self.train:
            out = self.hsv_jitter(out, rng)
        tensor = (out.astype(np.float32) / 255.0 - self.mean) / self.std
        result = {
            "image": np.ascontiguousarray(tensor.transpose(2, 0, 1)),
            "image_uint8": out,
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            "labels": np.asarray(labels, dtype=np.int64)[keep]
            if len(keep) else np.zeros(0, dtype=np.int64),
            "keep": np.asarray(keep, dtype=np.int64),
            "matrix": m_total.astype(np.float32),
            "polygons": out_polys,
        }
        if self.return_masks:
            result["masks"] = np.stack(
                [rasterize(p, s, s) for p in out_polys]
            ) if out_polys else np.zeros((0, s, s), dtype=np.uint8)
        return result


def boxes_to_original(boxes_xyxy: np.ndarray, matrix: np.ndarray
                      ) -> np.ndarray:
    """Map predicted output-space boxes back to original image pixels."""
    inv = np.linalg.inv(matrix.astype(np.float64))
    out = []
    for box in boxes_xyxy:
        pts = apply_affine(box_to_polygon(box), inv)
        out.append([*pts.min(axis=0), *pts.max(axis=0)])
    return np.asarray(out, dtype=np.float32).reshape(-1, 4)


def denormalize(image: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD
                ) -> np.ndarray:
    """(3, H, W) normalised tensor -> (H, W, 3) uint8 RGB."""
    img = image.detach().cpu().float().numpy().transpose(1, 2, 0)
    img = img * np.asarray(std) + np.asarray(mean)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def draw_boxes(image: np.ndarray, boxes: np.ndarray, labels: np.ndarray,
               class_names: list[str], scores: np.ndarray | None = None
               ) -> np.ndarray:
    """Draw xyxy boxes onto a copy of an RGB image."""
    palette = [(230, 57, 70), (42, 157, 143), (233, 196, 106),
               (69, 123, 157), (244, 162, 97), (131, 56, 236)]
    img = image.copy()
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        color = palette[int(lab) % len(palette)]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
        text = class_names[int(lab)]
        if scores is not None:
            text += f" {scores[i]:.2f}"
        cv2.putText(img, text, (x1, max(8, y1 - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def load_coco(path: str | Path) -> dict[str, Any]:
    """Read a COCO JSON file."""
    return json.loads(Path(path).read_text())


def split_image_ids(coco: dict[str, Any], val_fraction: float = 0.2,
                    seed: int = 42) -> tuple[list[int], list[int]]:
    """Deterministic train/val split by image id."""
    ids = sorted(img["id"] for img in coco["images"])
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


def compute_mean_std(image_dir: str | Path, file_names: list[str],
                     max_side: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel RGB mean/std of a set of images (in [0, 1])."""
    total = np.zeros(3)
    total_sq = np.zeros(3)
    count = 0
    for name in file_names:
        img = cv2.imread(str(Path(image_dir) / name))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        r = max_side / max(img.shape[:2])
        if r < 1:
            img = cv2.resize(img, None, fx=r, fy=r,
                             interpolation=cv2.INTER_AREA)
        px = img.reshape(-1, 3).astype(np.float64) / 255.0
        total += px.sum(0)
        total_sq += (px ** 2).sum(0)
        count += len(px)
    mean = total / count
    std = np.sqrt(total_sq / count - mean ** 2)
    return mean, std


class CocoDetectionDataset(Dataset):
    """Reads COCO JSON and yields (image tensor, target dict) samples.

    Category ids are remapped to contiguous ``0..C-1`` indices.
    ``target_encoder`` (optional) turns boxes/labels into model-specific
    dense targets (e.g. CenterNet heatmaps) inside the worker processes.
    """

    def __init__(self, ann_file: str | Path, image_dir: str | Path,
                 transform: GeometricTransform,
                 image_ids: list[int] | None = None,
                 target_encoder: Callable[[np.ndarray, np.ndarray],
                                          dict[str, np.ndarray]] | None = None,
                 min_score: float = 0.0):
        self.coco = load_coco(ann_file)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.target_encoder = target_encoder
        cats = sorted(self.coco["categories"], key=lambda c: c["id"])
        self.cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}
        self.class_names = [c["name"] for c in cats]
        self.images = {img["id"]: img for img in self.coco["images"]}
        self.ids = sorted(image_ids if image_ids is not None
                          else self.images.keys())
        self.anns: dict[int, list[dict]] = defaultdict(list)
        for ann in self.coco["annotations"]:
            if ann.get("iscrowd", 0) or ann.get("score", 1.0) < min_score:
                continue
            self.anns[ann["image_id"]].append(ann)
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def rng(self) -> np.random.Generator:
        """Per-process RNG seeded from torch (distinct in every worker)."""
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2 ** 32)
        return self._rng

    @staticmethod
    def instance_polygons(ann: dict) -> list[np.ndarray]:
        """Polygons of an annotation, falling back to its bbox."""
        seg = ann.get("segmentation")
        polys = []
        if isinstance(seg, list):
            polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2)
                     for p in seg if len(p) >= 6]
        if not polys:
            x, y, w, h = ann["bbox"]
            polys = [box_to_polygon((x, y, x + w, y + h))]
        return polys

    def load_raw(self, index: int):
        """Image (RGB) plus raw instance polygons/labels for ``index``."""
        info = self.images[self.ids[index]]
        bgr = cv2.imread(str(self.image_dir / info["file_name"]))
        if bgr is None:
            raise FileNotFoundError(self.image_dir / info["file_name"])
        anns = self.anns.get(info["id"], [])
        polygons = [self.instance_polygons(a) for a in anns]
        labels = np.array([self.cat_to_idx[a["category_id"]] for a in anns],
                          dtype=np.int64)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), polygons, labels, info

    def __getitem__(self, index: int):
        image, polygons, labels, info = self.load_raw(index)
        out = self.transform(image, polygons, labels, self.rng)
        target: dict[str, Any] = {
            "boxes": torch.from_numpy(out["boxes"]),
            "labels": torch.from_numpy(out["labels"]),
            "image_id": info["id"],
            "orig_size": (info["height"], info["width"]),
            "matrix": torch.from_numpy(out["matrix"]),
        }
        if "masks" in out:
            target["masks"] = torch.from_numpy(out["masks"])
        if self.target_encoder is not None:
            dense = self.target_encoder(out["boxes"], out["labels"])
            target.update({k: torch.from_numpy(v) for k, v in dense.items()})
        return torch.from_numpy(out["image"]), target


DENSE_KEYS = ("heatmap", "wh", "offset", "index", "reg_mask")


def detection_collate(batch):
    """Stack images and dense targets; keep variable-length ones as lists."""
    images = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    dense = {k: torch.stack([t.pop(k) for t in targets])
             for k in DENSE_KEYS if k in targets[0]}
    return images, targets, dense
