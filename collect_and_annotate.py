"""Phase 1: Playwright image collection + zero-shot annotation into COCO JSON.

Sub-commands
------------
scrape    Crawl Wikimedia Commons categories (and optionally Bing Images) with
          Playwright, download high-resolution PCB photos, de-duplicate them
          and write ``manifest.json``.
annotate  Run Grounding DINO (open-vocabulary detection) and SAM (box-prompted
          segmentation) over the scraped images and write COCO JSON.
validate  Check a COCO JSON file for schema and geometry errors.
all       scrape -> annotate -> validate.

Example
-------
    python collect_and_annotate.py all --out data --target 160
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote, unquote

import cv2
import numpy as np

LOG = logging.getLogger("collect_and_annotate")

USER_AGENT = (
    "PCBDatasetResearchBot/1.0 (educational AI internship project; "
    "contact: anushkachavare25@gmail.com)"
)

# Canonical class name -> Grounding DINO text prompt(s).
CLASS_PROMPTS: dict[str, list[str]] = {
    "ic_chip": ["integrated circuit chip", "microchip"],
    "capacitor": ["capacitor"],
    "resistor": ["resistor"],
    "connector": ["connector", "header pins"],
}

DEFAULT_COMMONS_CATEGORIES = [
    "Printed_circuit_boards",
    "Motherboards",
    "Printed_circuit_board_assembly",
]
DEFAULT_BING_QUERIES = [
    "printed circuit board close up high resolution",
    "pcb components macro photo",
    "electronics circuit board smd components",
]


# --------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------
def dhash(image_bgr: np.ndarray, size: int = 8) -> int:
    """Return a 64-bit difference hash used for near-duplicate detection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two hashes."""
    return bin(a ^ b).count("1")


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode raw bytes into a BGR image, or None if undecodable."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def limit_size(img: np.ndarray, max_side: int) -> np.ndarray:
    """Down-scale so that the longest side is at most ``max_side``."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    new_size = (round(w * scale), round(h * scale))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------
# Scraping
# --------------------------------------------------------------------------
RETRY_STATUSES = (429, 500, 502, 503, 504)


def with_backoff(call, what: str, retries: int = 6, base_s: float = 5.0):
    """Run ``call()`` (returning a Playwright response) with back-off.

    Wikimedia answers bursts - especially from shared cloud IPs such as
    Colab - with HTTP 429. We honour ``Retry-After`` when present and
    otherwise wait 5, 10, 20, 40 ... seconds before trying again.
    """
    resp = None
    for attempt in range(retries + 1):
        resp = call()
        status = None if resp is None else resp.status
        if status not in RETRY_STATUSES:
            return resp
        if attempt == retries:
            break
        header = (resp.headers or {}).get("retry-after", "")
        wait = (float(header) if header.replace(".", "", 1).isdigit()
                else base_s * 2 ** attempt)
        wait = min(wait, 120.0)
        LOG.warning("%s -> HTTP %s, retrying in %.0fs (%d/%d)", what,
                    status, wait, attempt + 1, retries)
        time.sleep(wait)
    return resp
@dataclass
class Candidate:
    """An image URL discovered by a scraper, plus provenance metadata."""

    url: str
    source: str
    page_url: str = ""
    license: str = "unknown"
    author: str = ""
    width: int = 0
    height: int = 0


@dataclass
class ScrapeConfig:
    """Settings for the scraping stage."""

    out_dir: Path
    target: int = 160
    min_side: int = 800
    max_side: int = 2048
    dedup_bits: int = 6
    sources: tuple[str, ...] = ("commons",)
    commons_categories: list[str] = field(
        default_factory=lambda: list(DEFAULT_COMMONS_CATEGORIES))
    bing_queries: list[str] = field(
        default_factory=lambda: list(DEFAULT_BING_QUERIES))
    max_category_depth: int = 1
    delay_s: float = 1.5
    headless: bool = True


class CommonsScraper:
    """Browse Wikimedia Commons category pages with Playwright.

    Category pages are navigated in a real browser (including pagination
    and sub-categories). Resolution / license metadata for the discovered
    files is then fetched in batches through Playwright's request context
    from the MediaWiki ``imageinfo`` API, which is far more robust than
    parsing each file page.
    """

    BASE = "https://commons.wikimedia.org"

    def __init__(self, page, request, cfg: ScrapeConfig):
        self.page = page
        self.request = request
        self.cfg = cfg

    def _category_files(self, category: str) -> tuple[list[str], list[str]]:
        """Return (file titles, sub-category names) for one category."""
        files: list[str] = []
        subcats: list[str] = []
        url = f"{self.BASE}/wiki/Category:{quote(category)}"
        pages_seen = 0
        while url and pages_seen < 20:
            LOG.info("Visiting %s", url)
            resp = with_backoff(
                lambda: self.page.goto(url, wait_until="domcontentloaded",
                                       timeout=60_000),
                f"category page {category}")
            if resp is None or resp.status >= 400:
                LOG.warning("Category %s not reachable (%s)", category,
                            None if resp is None else resp.status)
                break
            hrefs = self.page.eval_on_selector_all(
                "#mw-category-media a.mw-file-description, "
                "li.gallerybox a.mw-file-description",
                "els => els.map(e => e.getAttribute('href'))")
            for href in hrefs:
                if href and "/wiki/File:" in href:
                    files.append(unquote(href.split("/wiki/")[1]))
            if pages_seen == 0:
                cats = self.page.eval_on_selector_all(
                    "#mw-subcategories a[href*='/wiki/Category:']",
                    "els => els.map(e => e.getAttribute('href'))")
                subcats = [unquote(c.split("Category:")[1]) for c in cats]
            nxt = self.page.query_selector(
                "#mw-category-media a:text('next page')")
            url = (self.BASE + nxt.get_attribute("href")) if nxt else None
            pages_seen += 1
            time.sleep(self.cfg.delay_s)
        return files, subcats

    def _image_info(self, titles: list[str]) -> list[Candidate]:
        """Query the MediaWiki API for original URL, size and license."""
        out: list[Candidate] = []
        for i in range(0, len(titles), 40):
            batch = titles[i:i + 40]
            params = {
                "action": "query", "format": "json", "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "titles": "|".join(batch),
            }
            resp = with_backoff(
                lambda: self.request.get(f"{self.BASE}/w/api.php",
                                         params=params, timeout=60_000),
                "imageinfo API")
            if not resp.ok:
                LOG.warning("imageinfo request failed: %s", resp.status)
                continue
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                if info.get("mime") not in ("image/jpeg", "image/png"):
                    continue
                meta = info.get("extmetadata", {})
                artist = re.sub(r"<[^>]+>", "",
                                meta.get("Artist", {}).get("value", ""))
                out.append(Candidate(
                    url=info.get("url", ""),
                    source="wikimedia_commons",
                    page_url=info.get("descriptionurl", ""),
                    license=meta.get("LicenseShortName", {}).get(
                        "value", "unknown"),
                    author=artist.strip()[:200],
                    width=int(info.get("width", 0)),
                    height=int(info.get("height", 0)),
                ))
            time.sleep(self.cfg.delay_s)
        return out

    def candidates(self) -> Iterable[Candidate]:
        """Breadth-first crawl of the configured categories."""
        queue = [(c, 0) for c in self.cfg.commons_categories]
        seen: set[str] = set()
        while queue:
            category, depth = queue.pop(0)
            if category in seen:
                continue
            seen.add(category)
            files, subcats = self._category_files(category)
            LOG.info("Category %s: %d files, %d sub-categories",
                     category, len(files), len(subcats))
            for cand in self._image_info(files):
                if min(cand.width, cand.height) >= self.cfg.min_side:
                    yield cand
            if depth < self.cfg.max_category_depth:
                queue.extend((s, depth + 1) for s in subcats)


class BingScraper:
    """Fallback source: Bing Images result pages (metadata in ``m`` attr)."""

    def __init__(self, page, cfg: ScrapeConfig):
        self.page = page
        self.cfg = cfg

    def candidates(self) -> Iterable[Candidate]:
        """Yield candidates for every configured query."""
        for query in self.cfg.bing_queries:
            url = ("https://www.bing.com/images/search?q="
                   f"{quote(query)}&qft=+filterui:imagesize-large&form=IRFLTR")
            self.page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            for _ in range(8):  # infinite scroll
                self.page.mouse.wheel(0, 6000)
                time.sleep(1.0)
            metas = self.page.eval_on_selector_all(
                "a.iusc", "els => els.map(e => e.getAttribute('m'))")
            LOG.info("Bing '%s': %d results", query, len(metas))
            for raw in metas:
                try:
                    meta = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    continue
                if meta.get("murl"):
                    yield Candidate(url=meta["murl"], source="bing",
                                    page_url=meta.get("purl", ""))


def scrape(cfg: ScrapeConfig) -> Path:
    """Run the scraping stage and return the manifest path."""
    from playwright.sync_api import sync_playwright  # heavy import

    img_dir = cfg.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cfg.out_dir / "manifest.json"
    manifest: list[dict[str, Any]] = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    hashes = [int(m["dhash"], 16) for m in manifest]
    seen_urls = {m["url"] for m in manifest}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=cfg.headless)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        sources = []
        if "commons" in cfg.sources:
            sources.append(CommonsScraper(page, context.request, cfg))
        if "bing" in cfg.sources:
            sources.append(BingScraper(page, cfg))

        for scraper in sources:
            for cand in scraper.candidates():
                if len(manifest) >= cfg.target:
                    break
                if not cand.url or cand.url in seen_urls:
                    continue
                seen_urls.add(cand.url)
                record = _download(context.request, cand, cfg, img_dir,
                                   hashes, len(manifest))
                if record:
                    manifest.append(record)
                    manifest_path.write_text(json.dumps(manifest, indent=2))
                    LOG.info("[%d/%d] saved %s", len(manifest), cfg.target,
                             record["file_name"])
                time.sleep(cfg.delay_s)
        browser.close()

    LOG.info("Scraping finished with %d images", len(manifest))
    if len(manifest) < cfg.target:
        LOG.warning("Only %d/%d images - add categories/queries or the "
                    "'bing' source.", len(manifest), cfg.target)
    return manifest_path


def _download(request, cand: Candidate, cfg: ScrapeConfig, img_dir: Path,
              hashes: list[int], index: int) -> dict[str, Any] | None:
    """Download, verify, de-duplicate and store a single candidate."""
    try:
        resp = with_backoff(lambda: request.get(cand.url, timeout=60_000),
                            f"download {cand.url[-60:]}", retries=4)
    except Exception as exc:  # network errors are expected; skip them
        LOG.debug("download failed %s: %s", cand.url, exc)
        return None
    if not resp.ok:
        return None
    img = decode_image(resp.body())
    if img is None:
        return None
    h, w = img.shape[:2]
    if min(h, w) < cfg.min_side:
        return None
    hsh = dhash(img)
    if any(hamming(hsh, other) <= cfg.dedup_bits for other in hashes):
        LOG.debug("near-duplicate skipped: %s", cand.url)
        return None
    hashes.append(hsh)
    img = limit_size(img, cfg.max_side)
    file_name = f"pcb_{index + 1:05d}.jpg"
    cv2.imwrite(str(img_dir / file_name), img,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {
        "file_name": file_name, "url": cand.url, "page_url": cand.page_url,
        "source": cand.source, "license": cand.license,
        "author": cand.author, "orig_width": w, "orig_height": h,
        "width": img.shape[1], "height": img.shape[0],
        "dhash": f"{hsh:016x}",
    }


# --------------------------------------------------------------------------
# Zero-shot annotation
# --------------------------------------------------------------------------
@dataclass
class AnnotateConfig:
    """Settings for Grounding DINO + SAM auto-labelling."""

    data_dir: Path
    dino_model: str = "IDEA-Research/grounding-dino-base"
    sam_model: str = "facebook/sam-vit-base"
    box_threshold: float = 0.25
    text_threshold: float = 0.20
    nms_iou: float = 0.5
    cross_class_iou: float = 0.7  # same box, two classes -> keep the best
    max_box_frac: float = 0.15   # a single component never covers > 15%
    min_box_px: float = 4.0
    max_dets: int = 200
    tile: int = 1024             # 0 disables tiling
    tile_overlap: float = 0.25
    use_sam: bool = True
    sam_batch: int = 32
    device: str | None = None


def tile_windows(h: int, w: int, tile: int, overlap: float
                 ) -> list[tuple[int, int, int, int]]:
    """Overlapping ``tile`` x ``tile`` windows covering an image (x0,y0,x1,y1).

    The full image is always included as well, so that components larger
    than the overlap are still seen whole at least once.
    """
    windows = [(0, 0, w, h)]
    if tile <= 0 or max(h, w) <= tile * 1.2:
        return windows
    step = max(1, int(tile * (1 - overlap)))

    def starts(size):
        if size <= tile:
            return [0]
        pos = list(range(0, size - tile, step)) + [size - tile]
        return sorted(set(pos))
    for y0 in starts(h):
        for x0 in starts(w):
            windows.append((x0, y0, min(x0 + tile, w), min(y0 + tile, h)))
    return windows


def map_label(text: str) -> str | None:
    """Map a free-text Grounding DINO phrase to a canonical class name."""
    text = text.lower().strip()
    best, best_score = None, 0
    for cls, prompts in CLASS_PROMPTS.items():
        for prompt in prompts:
            if prompt in text or text in prompt and text:
                score = len(prompt)
            else:
                overlap = set(prompt.split()) & set(text.split())
                score = sum(len(t) for t in overlap) * 0.5
            if score > best_score:
                best, best_score = cls, score
    return best


def mask_to_polygons(mask: np.ndarray, min_area: float = 4.0
                     ) -> list[list[float]]:
    """Convert a binary mask into COCO polygon lists (x1,y1,x2,y2,...).

    OpenCV contours use pixel indices; we add 0.5 to express them in
    COCO's continuous system (pixel (i, j) covers [i, i+1] x [j, j+1]).
    The polygon then traces the *centres* of the boundary pixels, i.e. it
    sits up to half a pixel inside the true mask edge, which is why the
    annotation ``area`` is taken from the exact mask pixel count instead.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for cnt in contours:
        if len(cnt) < 3 or cv2.contourArea(cnt) < min_area:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64) + 0.5
        polys.append([round(float(v), 2) for v in pts.flatten()])
    return polys


class ZeroShotAnnotator:
    """Grounding DINO detections refined into masks with SAM."""

    def __init__(self, cfg: AnnotateConfig):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor, SamModel, SamProcessor)

        self.torch = torch
        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available()
                                     else "cpu")
        LOG.info("Loading %s on %s", cfg.dino_model, self.device)
        self.dino_proc = AutoProcessor.from_pretrained(cfg.dino_model)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(
            cfg.dino_model).to(self.device).eval()
        self.prompt = " ".join(
            f"{p}." for prompts in CLASS_PROMPTS.values() for p in prompts)
        if cfg.use_sam:
            LOG.info("Loading %s", cfg.sam_model)
            self.sam_proc = SamProcessor.from_pretrained(cfg.sam_model)
            self.sam = SamModel.from_pretrained(cfg.sam_model).to(
                self.device).eval()

    def _postprocess(self, outputs, inputs, size_hw):
        """Call the HF post-processor across transformers API versions."""
        fn = self.dino_proc.post_process_grounded_object_detection
        params = inspect.signature(fn).parameters
        kwargs = {"text_threshold": self.cfg.text_threshold,
                  "target_sizes": [size_hw]}
        key = "threshold" if "threshold" in params else "box_threshold"
        kwargs[key] = self.cfg.box_threshold
        res = fn(outputs, inputs["input_ids"], **kwargs)[0]
        labels = res.get("text_labels", res.get("labels"))
        return res["boxes"], res["scores"], labels

    def _detect_window(self, crop: np.ndarray, prompt: str):
        """Run Grounding DINO for one prompt on one crop."""
        inputs = self.dino_proc(images=crop, text=prompt,
                                return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.dino(**inputs)
        boxes, scores, _ = self._postprocess(outputs, inputs,
                                             crop.shape[:2])
        return boxes.cpu(), scores.cpu()

    def detect(self, image_rgb: np.ndarray):
        """Return (boxes_xyxy [N,4], scores [N], class_names [N]).

        Small-object strategy: every class is prompted separately (no
        phrase mixing between classes) on the full image *and* on
        overlapping tiles, so 0402/0603 parts are not shrunk to a few
        pixels by the 800 px model input. Detections cut by an inner tile
        border are discarded (the neighbouring tile sees them whole); the
        rest are merged with per-class NMS and then cross-class NMS.
        """
        torch = self.torch
        from torchvision.ops import batched_nms, nms

        h, w = image_rgb.shape[:2]
        windows = tile_windows(h, w, self.cfg.tile, self.cfg.tile_overlap)
        all_boxes, all_scores, all_cls = [], [], []
        for cls_idx, prompts in enumerate(CLASS_PROMPTS.values()):
            prompt = " ".join(f"{p}." for p in prompts)
            for (x0, y0, x1, y1) in windows:
                boxes, scores = self._detect_window(
                    image_rgb[y0:y1, x0:x1], prompt)
                if not len(boxes):
                    continue
                full = (x0, y0, x1, y1) == (0, 0, w, h)
                if not full:
                    m = 2.0  # px tolerance for "touches an inner border"
                    cut = torch.zeros(len(boxes), dtype=torch.bool)
                    if x0 > 0:
                        cut |= boxes[:, 0] < m
                    if y0 > 0:
                        cut |= boxes[:, 1] < m
                    if x1 < w:
                        cut |= boxes[:, 2] > (x1 - x0) - m
                    if y1 < h:
                        cut |= boxes[:, 3] > (y1 - y0) - m
                    boxes, scores = boxes[~cut], scores[~cut]
                boxes = boxes + torch.tensor([x0, y0, x0, y0],
                                             dtype=boxes.dtype)
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_cls.append(torch.full((len(boxes),), cls_idx))
        if not all_boxes:
            return np.zeros((0, 4)), np.zeros(0), []
        boxes = torch.cat(all_boxes)
        scores = torch.cat(all_scores)
        cls = torch.cat(all_cls)
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)

        bw = boxes[:, 2] - boxes[:, 0]
        bh = boxes[:, 3] - boxes[:, 1]
        ok = ((bw >= self.cfg.min_box_px) & (bh >= self.cfg.min_box_px)
              & (bw * bh <= self.cfg.max_box_frac * w * h))
        boxes, scores, cls = boxes[ok], scores[ok], cls[ok]
        if not len(boxes):
            return np.zeros((0, 4)), np.zeros(0), []
        keep = batched_nms(boxes, scores, cls, self.cfg.nms_iou)
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        keep = nms(boxes, scores, self.cfg.cross_class_iou)
        keep = keep[: self.cfg.max_dets]
        names = list(CLASS_PROMPTS)
        return (boxes[keep].numpy(), scores[keep].numpy(),
                [names[int(c)] for c in cls[keep]])

    def segment(self, image_rgb: np.ndarray, boxes: np.ndarray
                ) -> list[np.ndarray]:
        """Box-prompted SAM masks (one boolean HxW mask per box)."""
        torch = self.torch
        if len(boxes) == 0:
            return []
        inputs = self.sam_proc(images=image_rgb, return_tensors="pt").to(
            self.device)
        with torch.no_grad():
            embeddings = self.sam.get_image_embeddings(inputs["pixel_values"])
        masks: list[np.ndarray] = []
        for i in range(0, len(boxes), self.cfg.sam_batch):
            chunk = boxes[i:i + self.cfg.sam_batch].tolist()
            box_inputs = self.sam_proc(images=image_rgb, input_boxes=[chunk],
                                       return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.sam(image_embeddings=embeddings,
                               input_boxes=box_inputs["input_boxes"],
                               multimask_output=False)
            processed = self.sam_proc.image_processor.post_process_masks(
                out.pred_masks.cpu(), box_inputs["original_sizes"].cpu(),
                box_inputs["reshaped_input_sizes"].cpu())[0]
            masks.extend(m[0].numpy().astype(bool) for m in processed)
        return masks


def annotate(cfg: AnnotateConfig) -> Path:
    """Annotate every image in the manifest and write COCO JSON."""
    manifest = json.loads((cfg.data_dir / "manifest.json").read_text())
    annotator = ZeroShotAnnotator(cfg)
    licenses: dict[str, int] = {}
    coco: dict[str, Any] = {
        "info": {
            "description": "PCB components - zero-shot auto-labelled",
            "version": "1.0", "year": datetime.now().year,
            "contributor": "Grounding DINO + SAM auto-labeller",
            "date_created": datetime.now(timezone.utc).isoformat(),
            "annotator": {"detector": cfg.dino_model,
                          "segmenter": cfg.sam_model if cfg.use_sam else None,
                          "box_threshold": cfg.box_threshold,
                          "text_threshold": cfg.text_threshold},
        },
        "licenses": [], "images": [], "annotations": [],
        "categories": [
            {"id": i + 1, "name": name, "supercategory": "pcb_component"}
            for i, name in enumerate(CLASS_PROMPTS)],
    }
    cat_id = {c["name"]: c["id"] for c in coco["categories"]}
    ann_id = 1
    for img_id, rec in enumerate(manifest, start=1):
        path = cfg.data_dir / "images" / rec["file_name"]
        bgr = cv2.imread(str(path))
        if bgr is None:
            LOG.warning("unreadable image %s - skipped", path)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        lic = rec.get("license", "unknown")
        if lic not in licenses:
            licenses[lic] = len(licenses) + 1
            coco["licenses"].append({"id": licenses[lic], "name": lic,
                                     "url": ""})
        coco["images"].append({
            "id": img_id, "file_name": rec["file_name"], "width": w,
            "height": h, "license": licenses[lic],
            "source_url": rec.get("page_url") or rec.get("url", ""),
        })

        boxes, scores, names = annotator.detect(rgb)
        masks = (annotator.segment(rgb, boxes) if cfg.use_sam
                 else [None] * len(boxes))
        for box, score, name, mask in zip(boxes, scores, names, masks):
            x1, y1, x2, y2 = (float(v) for v in box)
            bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2),
                    round(y2 - y1, 2)]
            ann = {
                "id": ann_id, "image_id": img_id,
                "category_id": cat_id[name], "bbox": bbox,
                "area": round(bbox[2] * bbox[3], 2), "iscrowd": 0,
                "segmentation": [], "score": round(float(score), 4),
            }
            if mask is not None:
                # Restrict the mask to its prompt box so that the mask, the
                # polygon and the bbox stay geometrically consistent.
                clip = np.zeros_like(mask)
                clip[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = 1
                mask = mask & clip.astype(bool)
                polys = mask_to_polygons(mask)
                if polys:
                    ann["segmentation"] = polys
                    ann["area"] = float(mask.sum())
            if not ann["segmentation"]:
                # Fall back to the box itself so every annotation has a shape.
                ann["segmentation"] = [[x1, y1, x2, y1, x2, y2, x1, y2]]
            coco["annotations"].append(ann)
            ann_id += 1
        LOG.info("[%d/%d] %s: %d objects", img_id, len(manifest),
                 rec["file_name"], len(boxes))

    out_path = cfg.data_dir / "annotations.json"
    out_path.write_text(json.dumps(coco))
    LOG.info("Wrote %s (%d images, %d annotations)", out_path,
             len(coco["images"]), len(coco["annotations"]))
    return out_path


# --------------------------------------------------------------------------
# COCO validation
# --------------------------------------------------------------------------
def validate_coco(coco: dict[str, Any] | str | Path,
                  image_dir: str | Path | None = None,
                  tol: float = 1.0) -> list[str]:
    """Return a list of human-readable schema/geometry errors (empty = OK)."""
    if not isinstance(coco, dict):
        coco = json.loads(Path(coco).read_text())
    errors: list[str] = []
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            errors.append(f"top-level '{key}' must be a list")
    if errors:
        return errors

    def unique_ids(items, name):
        ids = [it.get("id") for it in items]
        if any(not isinstance(i, int) for i in ids):
            errors.append(f"{name}: every id must be an int")
        if len(ids) != len(set(ids)):
            errors.append(f"{name}: duplicate ids")
        return set(ids)

    cat_ids = unique_ids(coco["categories"], "categories")
    for cat in coco["categories"]:
        if not isinstance(cat.get("name"), str) or not cat["name"]:
            errors.append(f"category {cat.get('id')}: missing name")

    img_ids = unique_ids(coco["images"], "images")
    sizes: dict[int, tuple[int, int]] = {}
    for img in coco["images"]:
        for key, typ in (("file_name", str), ("width", int), ("height", int)):
            if not isinstance(img.get(key), typ):
                errors.append(f"image {img.get('id')}: '{key}' must be "
                              f"{typ.__name__}")
        if isinstance(img.get("width"), int) and isinstance(
                img.get("height"), int):
            sizes[img["id"]] = (img["width"], img["height"])
        if image_dir is not None and isinstance(img.get("file_name"), str):
            path = Path(image_dir) / img["file_name"]
            if not path.exists():
                errors.append(f"image {img['id']}: file not found {path}")
            else:
                real = cv2.imread(str(path))
                if real is not None and (real.shape[1], real.shape[0]) != (
                        img.get("width"), img.get("height")):
                    errors.append(f"image {img['id']}: width/height do not "
                                  "match the file on disk")

    unique_ids(coco["annotations"], "annotations")
    for ann in coco["annotations"]:
        aid = ann.get("id")
        if ann.get("image_id") not in img_ids:
            errors.append(f"ann {aid}: unknown image_id {ann.get('image_id')}")
        if ann.get("category_id") not in cat_ids:
            errors.append(f"ann {aid}: unknown category_id "
                          f"{ann.get('category_id')}")
        if ann.get("iscrowd", 0) not in (0, 1):
            errors.append(f"ann {aid}: iscrowd must be 0 or 1")
        bbox = ann.get("bbox")
        if (not isinstance(bbox, list) or len(bbox) != 4
                or not all(isinstance(v, (int, float)) for v in bbox)):
            errors.append(f"ann {aid}: bbox must be [x, y, w, h] numbers")
            continue
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            errors.append(f"ann {aid}: non-positive bbox size {bbox}")
        size = sizes.get(ann.get("image_id"))
        if size and (x < -tol or y < -tol or x + w > size[0] + tol
                     or y + h > size[1] + tol):
            errors.append(f"ann {aid}: bbox {bbox} outside image {size}")
        area = ann.get("area")
        if not isinstance(area, (int, float)) or area <= 0:
            errors.append(f"ann {aid}: area must be a positive number")
        elif area > w * h * 1.05 + tol:
            errors.append(f"ann {aid}: area {area} larger than bbox area")
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            for poly in seg:
                if (not isinstance(poly, list) or len(poly) < 6
                        or len(poly) % 2):
                    errors.append(f"ann {aid}: polygon needs an even number "
                                  ">= 6 of coordinates")
                    continue
                xs, ys = poly[0::2], poly[1::2]
                if (min(xs) < x - tol or max(xs) > x + w + tol
                        or min(ys) < y - tol or max(ys) > y + h + tol):
                    errors.append(f"ann {aid}: polygon exceeds its bbox")
        elif isinstance(seg, dict):
            if "counts" not in seg or "size" not in seg:
                errors.append(f"ann {aid}: RLE needs 'counts' and 'size'")
        elif seg is not None:
            errors.append(f"ann {aid}: bad segmentation type")
    return errors


def pycocotools_check(path: Path) -> None:
    """Optionally load the file with pycocotools as a second opinion."""
    try:
        from pycocotools.coco import COCO
    except ImportError:
        LOG.info("pycocotools not installed - skipping secondary check")
        return
    coco = COCO(str(path))
    LOG.info("pycocotools loaded %d images / %d annotations",
             len(coco.getImgIds()), len(coco.getAnnIds()))


def run_validate(ann_path: Path, image_dir: Path | None) -> bool:
    """Validate and log a summary; return True if the file is valid."""
    errors = validate_coco(ann_path, image_dir)
    if errors:
        for err in errors[:50]:
            LOG.error(err)
        LOG.error("%d schema errors in %s", len(errors), ann_path)
        return False
    pycocotools_check(ann_path)
    LOG.info("COCO schema OK: %s", ann_path)
    return True


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.
                                     RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("scrape", "annotate", "validate", "all"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=Path("data"),
                       help="data directory (images/, manifest, COCO JSON)")
        if name in ("scrape", "all"):
            p.add_argument("--target", type=int, default=160)
            p.add_argument("--min-side", type=int, default=800)
            p.add_argument("--sources", nargs="+", default=["commons"],
                           choices=["commons", "bing"])
            p.add_argument("--categories", nargs="+",
                           default=DEFAULT_COMMONS_CATEGORIES)
            p.add_argument("--headful", action="store_true")
        if name in ("annotate", "all"):
            p.add_argument("--box-threshold", type=float, default=0.25)
            p.add_argument("--text-threshold", type=float, default=0.20)
            p.add_argument("--tile", type=int, default=1024,
                           help="tile size for small parts (0 = off)")
            p.add_argument("--no-sam", action="store_true")
            p.add_argument("--dino-model",
                           default="IDEA-Research/grounding-dino-base")
            p.add_argument("--sam-model", default="facebook/sam-vit-base")
        if name == "validate":
            p.add_argument("--ann", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.cmd in ("scrape", "all"):
        scrape(ScrapeConfig(out_dir=args.out, target=args.target,
                            min_side=args.min_side,
                            sources=tuple(args.sources),
                            commons_categories=args.categories,
                            headless=not args.headful))
    if args.cmd in ("annotate", "all"):
        annotate(AnnotateConfig(data_dir=args.out,
                                dino_model=args.dino_model,
                                sam_model=args.sam_model,
                                box_threshold=args.box_threshold,
                                text_threshold=args.text_threshold,
                                tile=args.tile,
                                use_sam=not args.no_sam))
    if args.cmd in ("validate", "all", "annotate"):
        ann = getattr(args, "ann", None) or args.out / "annotations.json"
        return 0 if run_validate(ann, args.out / "images") else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
