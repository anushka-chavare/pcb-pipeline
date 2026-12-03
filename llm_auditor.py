"""Phase 3: agentic RAG auditor over COCO annotations and training metrics.

1. **Ingestion** - the COCO JSON and ``metrics.jsonl`` are turned into
   self-describing text chunks (dataset overview, one chunk per category,
   groups of images, windows of epochs, run summary).
2. **Retrieval** - chunks are embedded (Gemini embeddings, with a local
   hashing embedder as automatic fallback) and stored in a
   small persistent cosine-similarity vector store (exact search; the corpus
   is a few hundred chunks, so an ANN index would add nothing).
3. **Agent** - every question is answered by a chat model (free Google
   Gemini API by default, via its OpenAI-compatible endpoint) that gets
   the top-k retrieved chunks as grounding context *and* a set of Python
   tools that parse the JSON and compute statistics exactly. The model is
   told to use tools for any number it reports, and to cite chunk ids for
   descriptive claims.

Usage:
    export GEMINI_API_KEY=...     # free key from https://aistudio.google.com
    # (or: --provider openai with OPENAI_API_KEY)
    python llm_auditor.py --coco data/annotations.json \
        --metrics runs/pcb_v1/metrics.jsonl demo
    python llm_auditor.py ... ask "Which classes are under-represented?"
    python llm_auditor.py ... chat
    python llm_auditor.py ... tools      # run the tools offline, no LLM
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOG = logging.getLogger("llm_auditor")

# Provider presets. Gemini's OpenAI-compatible endpoint lets the same
# ``openai`` client (and the same tool-calling code) talk to either API.
PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "chat_model": "gemini-flash-lite-latest",
        "embed_model": "gemini-embedding-001",
    },
    "openai": {
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "chat_model": "gpt-4.1-mini",
        "embed_model": "text-embedding-3-small",
    },
}
DEFAULT_PROVIDER = os.environ.get("AUDITOR_PROVIDER", "gemini")

DEMO_QUESTIONS = [
    # Scenario 1 - tool: find_small_boxes / bbox_area_stats
    "Are there suspiciously small bounding boxes in the dataset? Which "
    "classes and images are most affected, and should they be removed?",
    # Scenario 2 - tool: class_distribution (+ training metrics)
    "Is the dataset class-imbalanced? Relate the imbalance to the "
    "per-class AP the model reached during training.",
    # Scenario 3 - tool: find_annotation_anomalies
    "Run a full annotation health check: duplicates, boxes outside the "
    "image, extreme aspect ratios and low-confidence auto-labels.",
    # Scenario 4 - tool: training_summary
    "Did training overfit or stop early? Summarise the run.",
    # Scenario 5 - pure retrieval (no tool needed)
    "What does the auto-labelling configuration look like, and which "
    "models produced the annotations?",
]


# --------------------------------------------------------------------------
# Data access + tools
# --------------------------------------------------------------------------
def _percentiles(values: list[float], digits: int = 2
                 ) -> dict[str, float]:
    """Summary percentiles of a list of numbers."""
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    out = {f"p{q}": float(np.percentile(arr, q))
           for q in (1, 5, 25, 50, 75, 95, 99)}
    out |= {"min": float(arr.min()), "max": float(arr.max()),
            "mean": float(arr.mean())}
    return {k: round(v, digits) for k, v in out.items()}


def _iou_xywh(a: list[float], b: list[float]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class AuditTools:
    """Deterministic analytics over the COCO file and the metrics log.

    Every public method returns JSON-serialisable dicts and is exposed to
    the LLM as a function-calling tool.
    """

    def __init__(self, coco_path: str | Path,
                 metrics_path: str | Path | None = None):
        self.coco_path = Path(coco_path)
        self.coco = json.loads(self.coco_path.read_text())
        self.images = {im["id"]: im for im in self.coco["images"]}
        self.cats = {c["id"]: c["name"] for c in self.coco["categories"]}
        self.name_to_cat = {v: k for k, v in self.cats.items()}
        self.anns = self.coco["annotations"]
        self.by_image: dict[int, list[dict]] = defaultdict(list)
        for ann in self.anns:
            self.by_image[ann["image_id"]].append(ann)
        self.metrics: list[dict[str, Any]] = []
        if metrics_path and Path(metrics_path).exists():
            self.metrics = [json.loads(line) for line in
                            Path(metrics_path).read_text().splitlines()
                            if line.strip()]

    # -- helpers ----------------------------------------------------------
    def _filter(self, category: str | None) -> list[dict]:
        if not category:
            return self.anns
        if category not in self.name_to_cat:
            raise ValueError(f"unknown category '{category}'. Known: "
                             f"{sorted(self.name_to_cat)}")
        cid = self.name_to_cat[category]
        return [a for a in self.anns if a["category_id"] == cid]

    def _rel_area(self, ann: dict) -> float:
        img = self.images[ann["image_id"]]
        return ann["bbox"][2] * ann["bbox"][3] / (img["width"] *
                                                  img["height"])

    def _brief(self, ann: dict) -> dict[str, Any]:
        img = self.images[ann["image_id"]]
        return {"annotation_id": ann["id"], "image": img["file_name"],
                "category": self.cats[ann["category_id"]],
                "bbox_xywh": [round(v, 1) for v in ann["bbox"]],
                "bbox_area_px": round(ann["bbox"][2] * ann["bbox"][3], 1),
                "relative_area": round(self._rel_area(ann), 6),
                "score": ann.get("score")}

    # -- tools ------------------------------------------------------------
    def bbox_area_stats(self, category: str | None = None) -> dict[str, Any]:
        """Distribution of box areas (px^2, relative, side length)."""
        anns = self._filter(category)
        per_cat: dict[str, list[dict]] = defaultdict(list)
        for ann in anns:
            per_cat[self.cats[ann["category_id"]]].append(ann)

        def stats(group):
            return {
                "count": len(group),
                "area_px": _percentiles(
                    [a["bbox"][2] * a["bbox"][3] for a in group]),
                "relative_area": _percentiles(
                    [self._rel_area(a) for a in group], digits=7),
                "sqrt_area_px": _percentiles(
                    [math.sqrt(a["bbox"][2] * a["bbox"][3]) for a in group]),
            }
        return {"scope": category or "all", "overall": stats(anns),
                "per_category": {k: stats(v) for k, v in per_cat.items()},
                "coco_size_buckets": self._size_buckets(anns)}

    @staticmethod
    def _size_buckets(anns: list[dict]) -> dict[str, int]:
        buckets = Counter()
        for a in anns:
            area = a["bbox"][2] * a["bbox"][3]
            buckets["small(<32^2)" if area < 32 ** 2 else
                    "medium(<96^2)" if area < 96 ** 2 else
                    "large"] += 1
        return dict(buckets)

    def find_small_boxes(self, min_side_px: float = 8.0,
                         min_relative_area: float = 1e-4,
                         category: str | None = None,
                         limit: int = 25) -> dict[str, Any]:
        """Flag boxes with a side below ``min_side_px`` OR a relative area
        below ``min_relative_area`` (fraction of the image area). Also flags
        statistical outliers: area below class Q1 - 1.5 * IQR in log space."""
        anns = self._filter(category)
        flagged: dict[int, dict] = {}
        for ann in anns:
            reasons = []
            if min(ann["bbox"][2], ann["bbox"][3]) < min_side_px:
                reasons.append(f"side<{min_side_px}px")
            if self._rel_area(ann) < min_relative_area:
                reasons.append(f"relative_area<{min_relative_area}")
            if reasons:
                flagged[ann["id"]] = {**self._brief(ann), "reasons": reasons}
        per_cat: dict[int, list[dict]] = defaultdict(list)
        for ann in anns:
            per_cat[ann["category_id"]].append(ann)
        for group in per_cat.values():
            logs = np.log([max(a["bbox"][2] * a["bbox"][3], 1e-6)
                           for a in group])
            if len(logs) < 8:
                continue
            q1, q3 = np.percentile(logs, [25, 75])
            fence = q1 - 1.5 * (q3 - q1)
            for ann, la in zip(group, logs):
                if la < fence:
                    entry = flagged.setdefault(
                        ann["id"], {**self._brief(ann), "reasons": []})
                    entry["reasons"].append("log-area IQR outlier")
        items = sorted(flagged.values(), key=lambda e: e["bbox_area_px"])
        by_cat = Counter(e["category"] for e in items)
        by_img = Counter(e["image"] for e in items)
        return {"thresholds": {"min_side_px": min_side_px,
                               "min_relative_area": min_relative_area},
                "total_annotations_checked": len(anns),
                "flagged_count": len(items),
                "flagged_fraction": round(len(items) / max(len(anns), 1), 4),
                "flagged_by_category": dict(by_cat),
                "top_images": by_img.most_common(5),
                "smallest_examples": items[:limit]}

    def class_distribution(self) -> dict[str, Any]:
        """Instance and image counts per class with imbalance measures."""
        inst = Counter(self.cats[a["category_id"]] for a in self.anns)
        imgs: dict[str, set] = defaultdict(set)
        for a in self.anns:
            imgs[self.cats[a["category_id"]]].add(a["image_id"])
        counts = {name: inst.get(name, 0) for name in self.cats.values()}
        total = sum(counts.values())
        nonzero = [c for c in counts.values() if c]
        probs = np.array([c / total for c in nonzero]) if total else np.array(
            [])
        entropy = float(-(probs * np.log(probs)).sum()) if len(probs) else 0.
        max_c = max(counts.values()) if counts else 0
        return {
            "instances_per_class": counts,
            "share_per_class": {k: round(v / max(total, 1), 4)
                                for k, v in counts.items()},
            "images_containing_class": {k: len(imgs.get(k, ()))
                                        for k in counts},
            "imbalance_ratio_max_over_min": (
                round(max_c / min(nonzero), 2) if nonzero else None),
            "normalized_entropy": round(
                entropy / math.log(len(counts)), 4) if len(counts) > 1 else 1,
            "minority_classes(<20% of majority)": [
                k for k, v in counts.items() if v < 0.2 * max_c],
            "images_without_annotations": sum(
                1 for i in self.images if i not in self.by_image),
            "total_images": len(self.images), "total_annotations": total,
        }

    def find_annotation_anomalies(self, duplicate_iou: float = 0.9,
                                  max_aspect_ratio: float = 10.0,
                                  min_score: float = 0.35,
                                  large_fraction: float = 0.3,
                                  limit: int = 15) -> dict[str, Any]:
        """Duplicates, out-of-bounds, extreme aspect ratios, oversized
        boxes, mask/box disagreement and low-confidence auto-labels."""
        issues: dict[str, list] = defaultdict(list)
        for ann in self.anns:
            img = self.images.get(ann["image_id"])
            x, y, w, h = ann["bbox"]
            if img is None:
                issues["orphan_annotation"].append({"annotation_id":
                                                    ann["id"]})
                continue
            if (x < -0.5 or y < -0.5 or x + w > img["width"] + 0.5
                    or y + h > img["height"] + 0.5):
                issues["out_of_bounds"].append(self._brief(ann))
            if min(w, h) > 0 and max(w, h) / min(w, h) > max_aspect_ratio:
                issues["extreme_aspect_ratio"].append(
                    {**self._brief(ann),
                     "aspect": round(max(w, h) / min(w, h), 1)})
            if self._rel_area(ann) > large_fraction:
                issues["oversized_box"].append(self._brief(ann))
            if w * h > 0 and ann.get("area", w * h) / (w * h) < 0.15:
                issues["mask_much_smaller_than_box"].append(
                    {**self._brief(ann),
                     "mask_fill": round(ann["area"] / (w * h), 3)})
            if ann.get("score") is not None and ann["score"] < min_score:
                issues["low_confidence"].append(self._brief(ann))
        for img_id, anns in self.by_image.items():
            for i, a in enumerate(anns):
                for b in anns[i + 1:]:
                    iou = _iou_xywh(a["bbox"], b["bbox"])
                    if iou >= duplicate_iou:
                        kind = ("duplicate_same_class" if a["category_id"]
                                == b["category_id"] else
                                "conflicting_labels_same_box")
                        issues[kind].append({
                            "image": self.images[img_id]["file_name"],
                            "annotation_ids": [a["id"], b["id"]],
                            "classes": [self.cats[a["category_id"]],
                                        self.cats[b["category_id"]]],
                            "iou": round(iou, 3)})
        return {"thresholds": {"duplicate_iou": duplicate_iou,
                               "max_aspect_ratio": max_aspect_ratio,
                               "min_score": min_score,
                               "large_fraction": large_fraction},
                "counts": {k: len(v) for k, v in issues.items()},
                "examples": {k: v[:limit] for k, v in issues.items()}}

    def image_report(self, file_name: str) -> dict[str, Any]:
        """All annotations of one image with per-class counts."""
        match = [im for im in self.images.values()
                 if im["file_name"] == file_name]
        if not match:
            raise ValueError(f"image '{file_name}' not found")
        img = match[0]
        anns = self.by_image.get(img["id"], [])
        return {"image": img, "num_annotations": len(anns),
                "per_class": dict(Counter(self.cats[a["category_id"]]
                                          for a in anns)),
                "annotations": [self._brief(a) for a in anns[:50]]}

    def training_summary(self) -> dict[str, Any]:
        """Best epoch, early stopping, generalisation gap and AP per class."""
        if not self.metrics:
            return {"error": "no training metrics log was provided"}
        m = self.metrics
        best = min(m, key=lambda r: r["val_loss"])
        last = m[-1]
        gaps = [r["val_loss"] - r.get("train_loss", float("nan"))
                for r in m]
        tail = m[-5:]
        val_trend = (tail[-1]["val_loss"] - tail[0]["val_loss"]
                     if len(tail) > 1 else 0.0)
        train_trend = (tail[-1].get("train_loss", 0) -
                       tail[0].get("train_loss", 0) if len(tail) > 1 else 0.)
        return {
            "epochs_run": len(m),
            "best_epoch": best["epoch"], "best_val_loss": best["val_loss"],
            "best_val_mAP50": max(r.get("val_mAP50", 0) for r in m),
            "final": {k: last.get(k) for k in
                      ("epoch", "train_loss", "val_loss", "val_mAP50", "lr")},
            "epochs_since_best": last["epoch"] - best["epoch"],
            "generalization_gap_first_last": [round(gaps[0], 4),
                                              round(gaps[-1], 4)],
            "last5_trend": {"val_loss_change": round(val_trend, 4),
                            "train_loss_change": round(train_trend, 4)},
            "overfitting_signal": bool(val_trend > 0 and train_trend < 0),
            "per_class_AP50_at_best": best.get("val_AP50_per_class"),
        }

    # -- function-calling plumbing -------------------------------------------
    def registry(self) -> dict[str, Callable[..., dict]]:
        """Name -> callable map used by the agent."""
        return {"bbox_area_stats": self.bbox_area_stats,
                "find_small_boxes": self.find_small_boxes,
                "class_distribution": self.class_distribution,
                "find_annotation_anomalies": self.find_annotation_anomalies,
                "image_report": self.image_report,
                "training_summary": self.training_summary}

    def schemas(self) -> list[dict[str, Any]]:
        """OpenAI tool (function) JSON schemas."""
        cat = {"type": "string", "enum": sorted(self.name_to_cat),
               "description": "Restrict to one category (omit for all)."}

        def fn(name, desc, props=None, required=None):
            return {"type": "function", "function": {
                "name": name, "description": desc,
                "parameters": {"type": "object",
                               "properties": props or {},
                               "required": required or []}}}
        return [
            fn("bbox_area_stats",
               "Compute bounding-box area distributions (pixels^2, relative "
               "to image area, sqrt-area) overall and per category, plus "
               "COCO small/medium/large buckets.", {"category": cat}),
            fn("find_small_boxes",
               "Parse the COCO JSON and flag suspiciously small boxes by "
               "absolute side length, relative area, and per-class log-area "
               "IQR outliers. Returns counts and the smallest examples.",
               {"min_side_px": {"type": "number", "default": 8},
                "min_relative_area": {"type": "number", "default": 1e-4},
                "category": cat,
                "limit": {"type": "integer", "default": 25}}),
            fn("class_distribution",
               "Instances and images per class, shares, imbalance ratio, "
               "normalised entropy, minority classes, empty images."),
            fn("find_annotation_anomalies",
               "Detect duplicate/conflicting boxes, out-of-bounds boxes, "
               "extreme aspect ratios, oversized boxes, masks much smaller "
               "than their box and low-confidence auto-labels.",
               {"duplicate_iou": {"type": "number", "default": 0.9},
                "max_aspect_ratio": {"type": "number", "default": 10},
                "min_score": {"type": "number", "default": 0.35},
                "large_fraction": {"type": "number", "default": 0.3}}),
            fn("image_report", "List the annotations of one image.",
               {"file_name": {"type": "string"}}, ["file_name"]),
            fn("training_summary",
               "Summarise the training metrics log: best epoch, early "
               "stopping, generalisation gap, overfitting signal and "
               "per-class AP50."),
        ]

    def call(self, name: str, arguments: str | dict) -> dict[str, Any]:
        """Execute a tool call safely, returning errors as data."""
        try:
            args = (json.loads(arguments or "{}")
                    if isinstance(arguments, str) else dict(arguments))
            return self.registry()[name](**args)
        except Exception as exc:  # surface the error to the LLM
            return {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------
# Ingestion: documents/chunks
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    """A retrievable piece of text with provenance."""

    id: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


def build_chunks(tools: AuditTools, images_per_chunk: int = 6,
                 epochs_per_chunk: int = 5) -> list[Chunk]:
    """Convert the COCO file and metrics log into retrievable chunks."""
    coco, chunks = tools.coco, []
    dist = tools.class_distribution()
    info = coco.get("info", {})
    chunks.append(Chunk("dataset-overview", (
        f"DATASET OVERVIEW. Source file {tools.coco_path.name}. "
        f"Description: {info.get('description', '')}. Created "
        f"{info.get('date_created', '?')}. Annotator config: "
        f"{json.dumps(info.get('annotator', {}))}. "
        f"{dist['total_images']} images, {dist['total_annotations']} "
        f"annotations, {len(tools.cats)} categories "
        f"({', '.join(tools.cats.values())}). Instances per class: "
        f"{dist['instances_per_class']}. Images without annotations: "
        f"{dist['images_without_annotations']}. Licenses: "
        f"{[lic.get('name') for lic in coco.get('licenses', [])]}."),
        {"type": "overview"}))

    for cid, name in tools.cats.items():
        anns = [a for a in tools.anns if a["category_id"] == cid]
        areas = [a["bbox"][2] * a["bbox"][3] for a in anns]
        scores = [a["score"] for a in anns if "score" in a]
        chunks.append(Chunk(f"category-{name}", (
            f"CATEGORY '{name}' (id {cid}). {len(anns)} instances in "
            f"{len({a['image_id'] for a in anns})} images. Box area px^2 "
            f"percentiles: {_percentiles(areas)}. Detector confidence "
            f"percentiles: {_percentiles(scores)}. Size buckets: "
            f"{AuditTools._size_buckets(anns)}."),
            {"type": "category", "category": name}))

    images = sorted(coco["images"], key=lambda i: i["id"])
    for i in range(0, len(images), images_per_chunk):
        group = images[i:i + images_per_chunk]
        lines = []
        for im in group:
            anns = tools.by_image.get(im["id"], [])
            counts = Counter(tools.cats[a["category_id"]] for a in anns)
            areas = [a["bbox"][2] * a["bbox"][3] for a in anns]
            lines.append(
                f"- {im['file_name']} (id {im['id']}, {im['width']}x"
                f"{im['height']}): {len(anns)} objects {dict(counts)}; "
                f"min box area {min(areas) if areas else 0:.0f}px^2, median "
                f"{float(np.median(areas)) if areas else 0:.0f}px^2; "
                f"source {im.get('source_url', 'n/a')}")
        chunks.append(Chunk(f"images-{group[0]['id']}-{group[-1]['id']}",
                            "IMAGE ANNOTATION SUMMARY\n" + "\n".join(lines),
                            {"type": "images"}))

    m = tools.metrics
    for i in range(0, len(m), epochs_per_chunk):
        window = m[i:i + epochs_per_chunk]
        lines = [
            f"- epoch {r['epoch']}: train_loss {r.get('train_loss')}, "
            f"val_loss {r['val_loss']}, val_mAP50 {r.get('val_mAP50')}, "
            f"lr {r.get('lr', 0):.2e}, per-class AP50 "
            f"{r.get('val_AP50_per_class')}"
            f"{' (best so far)' if r.get('is_best') else ''}"
            for r in window]
        chunks.append(Chunk(
            f"metrics-epochs-{window[0]['epoch']}-{window[-1]['epoch']}",
            "TRAINING METRICS\n" + "\n".join(lines), {"type": "metrics"}))
    if m:
        chunks.append(Chunk("training-summary", "TRAINING RUN SUMMARY. " +
                            json.dumps(tools.training_summary()),
                            {"type": "metrics"}))
    return chunks


# --------------------------------------------------------------------------
# Embeddings + vector store
# --------------------------------------------------------------------------
class OpenAIEmbedder:
    """Batched embeddings through any OpenAI-compatible endpoint."""

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def __call__(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), 96):
            resp = self.client.embeddings.create(model=self.model,
                                                 input=texts[i:i + 96])
            vecs.extend(d.embedding for d in resp.data)
        return np.asarray(vecs, dtype=np.float32)


class HashingEmbedder:
    """Offline fallback: hashed words, word pairs and character 4-grams."""

    def __init__(self, dim: int = 4096):
        self.dim = dim
        self.model = f"hashing-{dim}"

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for row, text in enumerate(texts):
            toks = [t for t in "".join(
                c.lower() if c.isalnum() or c == "_" else " "
                for c in text).split() if len(t) > 1]
            grams = [f"#{t[i:i + 4]}" for t in toks
                     for i in range(max(1, len(t) - 3))]
            pairs = [a + " " + b for a, b in zip(toks, toks[1:])]
            for tok in toks + pairs + grams:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
        return np.log1p(out)


class VectorStore:
    """Exact cosine-similarity store persisted as ``.npz`` + JSON."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.clip(norms, 1e-12, None)

    def search(self, query_vec: np.ndarray, k: int = 6
               ) -> list[tuple[Chunk, float]]:
        """Top-k chunks by cosine similarity."""
        q = query_vec / max(np.linalg.norm(query_vec), 1e-12)
        sims = self.vectors @ q
        top = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in top]

    @classmethod
    def build(cls, chunks: list[Chunk], embedder, cache_dir: Path
              ) -> "VectorStore":
        """Embed chunks (re-using a content-hash cache when possible)."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(
            (embedder.model + "".join(c.id + c.text for c in chunks)
             ).encode()).hexdigest()[:16]
        path = cache_dir / f"index_{digest}.npz"
        if path.exists():
            LOG.info("Loaded cached index %s", path)
            return cls(chunks, np.load(path)["vectors"])
        LOG.info("Embedding %d chunks with %s", len(chunks), embedder.model)
        vectors = embedder([c.text for c in chunks])
        np.savez_compressed(path, vectors=vectors)
        (cache_dir / f"index_{digest}.json").write_text(json.dumps(
            [c.__dict__ for c in chunks], indent=1))
        return cls(chunks, vectors)


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a meticulous dataset auditor for a computer-vision \
project (PCB component detection, COCO annotations auto-labelled by \
Grounding DINO + SAM, detector trained from scratch).

Rules:
1. Ground descriptive statements in the RETRIEVED CONTEXT and cite chunk ids \
in square brackets, e.g. [category-resistor].
2. For any count, statistic, threshold check or ranking, CALL A TOOL - never \
estimate numbers yourself. Call several tools if the question needs it.
3. Explain *why* a finding matters for training (e.g. tiny boxes below the \
model's stride-4 resolution, class imbalance vs per-class AP).
4. End with concrete, prioritised recommendations. Be concise."""


@dataclass
class Answer:
    """Result of one agent turn."""

    question: str
    answer: str
    retrieved: list[tuple[str, float]]
    tool_calls: list[dict[str, Any]]


class AuditorAgent:
    """Retrieve -> reason -> call tools -> answer loop."""

    def __init__(self, client, store: VectorStore, embedder,
                 tools: AuditTools, model: str,
                 top_k: int = 6, max_rounds: int = 6):
        self.client = client
        self.store = store
        self.embedder = embedder
        self.tools = tools
        self.model = model
        self.top_k = top_k
        self.max_rounds = max_rounds

    def ask(self, question: str) -> Answer:
        """Answer one question with retrieval grounding and tool calls."""
        hits = self.store.search(self.embedder([question])[0], self.top_k)
        context = "\n\n".join(f"[{c.id}]\n{c.text}" for c, _ in hits)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
             f"RETRIEVED CONTEXT:\n{context}\n\nQUESTION: {question}"}]
        trace: list[dict[str, Any]] = []
        for _ in range(self.max_rounds):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages,
                tools=self.tools.schemas(), tool_choice="auto",
                temperature=0)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return Answer(question, msg.content or "",
                              [(c.id, round(s, 3)) for c, s in hits], trace)
            # model_dump keeps provider-specific extras (e.g. Gemini's
            # thought signatures), which some APIs require on the next turn.
            messages.append(msg.model_dump(exclude_none=True))
            for tc in msg.tool_calls:
                result = self.tools.call(tc.function.name,
                                         tc.function.arguments)
                payload = json.dumps(result, default=str)
                if len(payload) > 12_000:
                    payload = payload[:12_000] + "...(truncated)"
                trace.append({"tool": tc.function.name,
                              "arguments": tc.function.arguments,
                              "result_preview": payload[:400]})
                LOG.info("tool call: %s(%s)", tc.function.name,
                         tc.function.arguments)
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": payload})
        return Answer(question, "Stopped: too many tool-call rounds.",
                      [(c.id, round(s, 3)) for c, s in hits], trace)


def format_markdown(ans: Answer) -> str:
    """Render one Q/A with its retrieval and tool trace."""
    lines = [f"### Q: {ans.question}", "",
             "**Retrieved chunks:** " + ", ".join(
                 f"`{cid}` ({score})" for cid, score in ans.retrieved), ""]
    if ans.tool_calls:
        lines.append("**Tool calls:**")
        for tc in ans.tool_calls:
            lines.append(f"- `{tc['tool']}({tc['arguments']})`")
        lines.append("")
    lines += ["**Answer:**", "", ans.answer, "", "---", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_agent(args) -> AuditorAgent:
    """Wire tools, chunks, embeddings, vector store and the LLM client."""
    from openai import OpenAI

    preset = PROVIDERS[args.provider]
    api_key = os.environ.get(preset["key_env"])
    if not api_key:
        raise SystemExit(f"Set {preset['key_env']} (provider "
                         f"'{args.provider}') before running the auditor.")
    # max_retries gives exponential back-off on free-tier rate limits (429).
    client = OpenAI(api_key=api_key, base_url=preset["base_url"],
                    max_retries=6)
    args.model = args.model or preset["chat_model"]
    tools = AuditTools(args.coco, args.metrics)
    chunks = build_chunks(tools)
    embedder = HashingEmbedder()
    if not args.offline_embeddings:
        remote = OpenAIEmbedder(client,
                                args.embed_model or preset["embed_model"])
        try:
            remote(["connectivity check"])
            embedder = remote
        except Exception as exc:  # fall back rather than fail the demo
            LOG.warning("Remote embeddings unavailable (%s); using the "
                        "local hashing embedder instead.", exc)
    store = VectorStore.build(chunks, embedder, Path(args.cache_dir))
    LOG.info("Vector store ready: %d chunks | chat model %s via %s",
             len(chunks), args.model, args.provider)
    return AuditorAgent(client, store, embedder, tools, args.model,
                        args.top_k)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.
                                RawDescriptionHelpFormatter)
    p.add_argument("--coco", default="data/annotations.json")
    p.add_argument("--metrics", default=None,
                   help="metrics.jsonl written by train.py")
    p.add_argument("--provider", default=DEFAULT_PROVIDER,
                   choices=sorted(PROVIDERS),
                   help="LLM API (default: free Gemini API)")
    p.add_argument("--model", default=None,
                   help="chat model (default depends on --provider)")
    p.add_argument("--embed-model", default=None)
    p.add_argument("--offline-embeddings", action="store_true",
                   help="use the local hashing embedder (no API calls)")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--cache-dir", default=".auditor_cache")
    sub = p.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="run the scripted demo questions")
    demo.add_argument("--out", default="audit_demo.md")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    sub.add_parser("chat")
    sub.add_parser("tools", help="run every tool offline (no LLM)")
    sub.add_parser("chunks", help="print the ingested chunks")
    args = p.parse_args(argv)

    if args.cmd in ("tools", "chunks"):
        tools = AuditTools(args.coco, args.metrics)
        if args.cmd == "chunks":
            for c in build_chunks(tools):
                print(f"[{c.id}]\n{c.text}\n")
            return 0
        for name in tools.registry():
            if name == "image_report":
                result = tools.call(name, {"file_name":
                                           tools.coco["images"][0][
                                               "file_name"]})
            else:
                result = tools.call(name, {})
            print(f"=== {name} ===\n{json.dumps(result, indent=1)[:3000]}\n")
        return 0

    agent = build_agent(args)
    if args.cmd == "ask":
        print(format_markdown(agent.ask(args.question)))
    elif args.cmd == "demo":
        report = ["# LLM Auditor demo run", "",
                  f"Provider `{args.provider}`, model `{args.model}`, "
                  "embeddings "
                  f"`{agent.embedder.model}`, {len(agent.store.chunks)} "
                  "chunks.", ""]
        for q in DEMO_QUESTIONS:
            ans = agent.ask(q)
            md = format_markdown(ans)
            print(md)
            report.append(md)
        Path(args.out).write_text("\n".join(report))
        LOG.info("Demo transcript written to %s", args.out)
    else:
        print("Ask about the dataset (empty line to quit).")
        while True:
            try:
                q = input("\n> ").strip()
            except EOFError:
                break
            if not q:
                break
            print(format_markdown(agent.ask(q)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
