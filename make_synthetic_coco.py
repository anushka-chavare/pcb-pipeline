tests/
"""Generate a small synthetic "PCB" COCO dataset for smoke tests.

Draws coloured component-like shapes on green boards, writes a valid COCO
JSON (polygons + detector-style scores) and deliberately injects a few
anomalies (tiny boxes, a duplicate, a low-confidence label) so the Phase 3
auditor has something to find. Lets you test dataset.py / train.py /
llm_auditor.py end-to-end in a minute, before scraping real data.

    python tests/make_synthetic_coco.py --out data_synth --n 40
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["ic_chip", "capacitor", "resistor", "connector"]
COLORS = {"ic_chip": (30, 30, 30), "capacitor": (200, 160, 40),
          "resistor": (60, 60, 200), "connector": (220, 220, 220)}


def make(out: Path, n: int, seed: int = 0) -> Path:
    """Write ``n`` synthetic images plus ``annotations.json``."""
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    coco = {"info": {"description": "synthetic PCB smoke-test data",
                     "annotator": {"detector": "synthetic"}},
            "licenses": [{"id": 1, "name": "CC0", "url": ""}],
            "images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": c,
                            "supercategory": "pcb_component"}
                           for i, c in enumerate(CLASSES)]}
    aid = 1
    for img_id in range(1, n + 1):
        h, w = int(rng.integers(600, 900)), int(rng.integers(800, 1200))
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (40, 110 + int(rng.integers(-20, 20)), 50)
        weights = [0.25, 0.4, 0.3, 0.05]   # deliberately imbalanced
        for _ in range(int(rng.integers(6, 16))):
            cls = rng.choice(CLASSES, p=weights)
            bw = {"ic_chip": 90, "capacitor": 40, "resistor": 30,
                  "connector": 160}[cls] * rng.uniform(0.6, 1.4)
            bh = bw * rng.uniform(0.4, 1.0)
            x = rng.uniform(0, w - bw)
            y = rng.uniform(0, h - bh)
            if cls == "capacitor":
                centre = (x + bw / 2, y + bh / 2)
                r = min(bw, bh) / 2
                ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                poly = np.stack([centre[0] + r * np.cos(ang),
                                 centre[1] + r * np.sin(ang)], 1)
            else:
                poly = np.array([[x, y], [x + bw, y], [x + bw, y + bh],
                                 [x, y + bh]])
            cv2.fillPoly(img, [np.round(poly - 0.5).astype(np.int32)],
                         COLORS[cls][::-1])
            x1, y1 = poly.min(0)
            x2, y2 = poly.max(0)
            coco["annotations"].append({
                "id": aid, "image_id": img_id,
                "category_id": CLASSES.index(cls) + 1,
                "bbox": [round(float(x1), 2), round(float(y1), 2),
                         round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
                "area": round(float(cv2.contourArea(
                    poly.astype(np.float32))), 2),
                "segmentation": [[round(float(v), 2) for v in poly.ravel()]],
                "iscrowd": 0, "score": round(float(rng.uniform(0.4, 0.9)), 3)})
            aid += 1
        name = f"pcb_{img_id:05d}.jpg"
        cv2.imwrite(str(out / "images" / name), img)
        coco["images"].append({"id": img_id, "file_name": name, "width": w,
                               "height": h, "license": 1})

    # Injected anomalies for the auditor.
    first = coco["annotations"][0]
    coco["annotations"].append({**first, "id": aid})           # duplicate
    aid += 1
    for k in range(3):                                          # tiny boxes
        coco["annotations"].append({
            "id": aid, "image_id": 2 + k, "category_id": 3,
            "bbox": [100.0, 100.0, 2.5, 3.0], "area": 7.5,
            "segmentation": [[100, 100, 102.5, 100, 102.5, 103, 100, 103]],
            "iscrowd": 0, "score": 0.31})
        aid += 1
    path = out / "annotations.json"
    path.write_text(json.dumps(coco))

    # Fake metrics log in the exact format train.py writes.
    with (out / "metrics.jsonl").open("w") as fh:
        best = 1e9
        for ep in range(20):
            tr = 3.0 * np.exp(-ep / 6) + 0.4
            va = 3.0 * np.exp(-ep / 6) + 0.6 + max(0, ep - 12) * 0.05
            is_best = va < best
            best = min(best, va)
            fh.write(json.dumps({
                "epoch": ep, "lr": 2e-3, "train_loss": round(tr, 4),
                "val_loss": round(va, 4), "val_mAP50": round(
                    0.6 * (1 - np.exp(-ep / 5)), 4),
                "val_AP50_per_class": {"ic_chip": 0.7, "capacitor": 0.6,
                                       "resistor": 0.4, "connector": 0.1},
                "is_best": bool(is_best)}) + "\n")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data_synth"))
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    print("wrote", make(a.out, a.n))
