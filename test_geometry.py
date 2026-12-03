tests/
"""Geometry tests: boxes/masks must follow the pixels under every transform.

Run:  python tests/test_geometry.py      (or: pytest tests/)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import (AugmentConfig, GeometricTransform,  # noqa: E402
                     box_to_polygon, boxes_to_original, clip_polygon,
                     polygon_area)


def synthetic(h=400, w=600, box=(100.0, 50.0, 300.0, 250.0)):
    """White rectangle on black covering exactly the continuous ``box``."""
    img = np.zeros((h, w, 3), np.uint8)
    x1, y1, x2, y2 = (int(v) for v in box)
    img[y1:y2, x1:x2] = 255
    return img, box


def pixel_box(img):
    """Continuous-coordinate bounding box of bright pixels."""
    ys, xs = np.nonzero(img[..., 0] > 127)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def no_color(**kw):
    """Augmentations without photometric jitter (keeps the mask binary)."""
    return AugmentConfig(hsv_gain=(0, 0, 0), **kw)


def test_letterbox_exact():
    img, box = synthetic()
    t = GeometricTransform(512, train=False)
    out = t(img, [[box_to_polygon(box)]], np.array([0]))
    pred = out["boxes"][0]
    real = pixel_box(out["image_uint8"])
    assert np.abs(pred - real).max() <= 1.0, (pred, real)


def test_random_affine_boxes_and_masks():
    img, box = synthetic()
    t = GeometricTransform(512, train=True, return_masks=True,
                           aug=no_color(degrees=30, shear=8,
                                        min_visibility=0.0))
    worst, ious = 0.0, []
    for seed in range(200):
        out = t(img, [[box_to_polygon(box)]], np.array([0]),
                np.random.default_rng(seed))
        if not len(out["boxes"]):
            continue
        real = pixel_box(out["image_uint8"])
        worst = max(worst, float(np.abs(out["boxes"][0] - real).max()))
        pix = out["image_uint8"][..., 0] > 127
        msk = out["masks"][0].astype(bool)
        ious.append((pix & msk).sum() / max((pix | msk).sum(), 1))
    print(f"  max box error over 200 random affines: {worst:.2f}px, "
          f"min mask IoU: {min(ious):.4f}")
    assert worst <= 1.5
    assert min(ious) > 0.97


def test_roundtrip_to_original():
    img, box = synthetic()
    t = GeometricTransform(512, train=False)
    out = t(img, [[box_to_polygon(box)]], np.array([0]))
    back = boxes_to_original(out["boxes"], out["matrix"])[0]
    assert np.allclose(back, box, atol=1e-3), back


def test_clip_and_visibility():
    sq = box_to_polygon((-50, -50, 50, 50))
    clipped = clip_polygon(sq, 100, 100)
    assert abs(polygon_area(clipped) - 2500) < 1e-6
    img, _ = synthetic()
    # A box hanging mostly off the image is dropped by min_visibility.
    t = GeometricTransform(512, train=True,
                           aug=no_color(degrees=0, translate=0, shear=0,
                                        scale=(1, 1), hflip=0,
                                        min_visibility=0.3))
    poly = box_to_polygon((590, 390, 700, 500))   # only 10x10 inside
    out = t(img, [[poly]], np.array([0]), np.random.default_rng(0))
    assert len(out["boxes"]) == 0


def test_rotation_tighter_than_corner_box():
    """Polygon-derived boxes are tighter than rotating box corners."""
    img, box = synthetic()
    circle = np.array([[200 + 80 * np.cos(a), 150 + 80 * np.sin(a)]
                       for a in np.linspace(0, 2 * np.pi, 64,
                                            endpoint=False)])
    t = GeometricTransform(512, train=True,
                           aug=no_color(degrees=45, shear=0, translate=0,
                                        scale=(1, 1), hflip=0))
    rng_seed = 3
    out_poly = t(img, [[circle]], np.array([0]),
                 np.random.default_rng(rng_seed))
    x1, y1 = circle.min(0)
    x2, y2 = circle.max(0)
    out_box = t(img, [[box_to_polygon((x1, y1, x2, y2))]], np.array([0]),
                np.random.default_rng(rng_seed))
    a_poly = np.prod(out_poly["boxes"][0, 2:] - out_poly["boxes"][0, :2])
    a_box = np.prod(out_box["boxes"][0, 2:] - out_box["boxes"][0, :2])
    assert a_poly < a_box


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
