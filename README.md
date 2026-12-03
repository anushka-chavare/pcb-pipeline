# PCB Component Pipeline: Curation → Training from Scratch → LLM Auditing

An end-to-end pipeline that **scrapes** PCB photos with Playwright, **auto-labels** components with Grounding DINO + SAM into COCO JSON, **trains a custom anchor-free detector from scratch** in PyTorch, and **audits** the dataset and training run with an **agentic RAG** system that calls Python tools.

Target classes: `ic_chip`, `capacitor`, `resistor`, `connector`.

```
Playwright ──► images/ + manifest.json ──► Grounding DINO ──► SAM ──► annotations.json (COCO, validated)
                                                                             │
                     OpenCV geometry pipeline (dataset.py) ◄─────────────────┤
                                   │                                         │
                    PCBNet + manual loop (train.py) ──► metrics.jsonl, TensorBoard
                                                                             │
          chunks ─► embeddings ─► vector store ─► LLM + tools (llm_auditor.py) ◄┘
```

| File | Purpose |
|---|---|
| `collect_and_annotate.py` | Playwright scraper, zero-shot annotator, COCO validator |
| `dataset.py` | COCO `Dataset`, OpenCV letterbox / affine / photometric pipeline, collate |
| `train.py` | `PCBNet` CNN, CenterNet targets, custom loss, training loop, LR schedule, early stopping, TensorBoard |
| `llm_auditor.py` | Ingestion, chunking, embeddings, vector store, tool-calling agent, demo |
| `tests/` | Geometry unit tests and a synthetic COCO generator for smoke tests |
| `run_colab.ipynb` | One-click end-to-end run on a Colab T4 |

---

## 1. Setup

**Colab (recommended):** open `run_colab.ipynb`, select a T4 GPU and run every cell.

**Local:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install --with-deps chromium
export GEMINI_API_KEY=...               # Phase 3 only - free key from aistudio.google.com
python -m pytest -q tests/              # geometry tests
```

**Reproducibility:** every direct dependency has an exact pin. The train/val split is seeded and deterministic. Python, NumPy and torch are seeded, each DataLoader worker gets its own seed, and cuDNN runs in deterministic mode. Each run saves `config.json` next to its outputs. Two caveats: bilinear upsampling has a non-deterministic CUDA backward pass, so GPU runs can differ in the last decimals, and the web scrape depends on what Wikimedia serves on the day you run it. `data/manifest.json` records the exact URLs, licenses and authors.

---

## 2. Run

```bash
# Phase 1
python collect_and_annotate.py scrape   --out data --target 160      # add --sources commons bing if needed
python collect_and_annotate.py annotate --out data                   # validates automatically
python collect_and_annotate.py validate --out data                   # exit code 1 on schema errors

# Phase 2
python train.py --ann data/annotations.json --images data/images --epochs 80 --run-name pcb_v1
tensorboard --logdir runs/pcb_v1/tensorboard

# Phase 3
python llm_auditor.py --coco data/annotations.json --metrics runs/pcb_v1/metrics.jsonl demo
python llm_auditor.py --coco data/annotations.json --metrics runs/pcb_v1/metrics.jsonl chat
python llm_auditor.py --coco data/annotations.json --metrics runs/pcb_v1/metrics.jsonl tools   # offline, no LLM
```

**Smoke test without scraping** (about 2 min):
```bash
python tests/make_synthetic_coco.py --out data_synth --n 40
python train.py --ann data_synth/annotations.json --images data_synth/images --epochs 2 --batch-size 8
python llm_auditor.py --coco data_synth/annotations.json --metrics data_synth/metrics.jsonl tools
```

---

## 3. Phase 1: Collection and zero-shot annotation

**Scraping.** Playwright drives Chromium through Wikimedia Commons category pages (`Printed_circuit_boards`, `Motherboards`, …). It follows pagination and does a breadth-first crawl of sub-categories. For the files it finds, it fetches the original URL, resolution and license in batches from the MediaWiki `imageinfo` API, using Playwright's request context. Commons is the default source because its licensing is clear. Bing Images is available as an optional fallback (`--sources bing`).

Wikimedia answers bursts of requests from shared cloud IPs such as Colab with **HTTP 429**. Every request therefore goes through `with_backoff`, which honours `Retry-After` and otherwise waits 5 → 10 → 20 → 40 s, with a polite 1.5 s pause between requests. In the final run all 160 images came from Wikimedia Commons.

Filters applied to every image:
- shortest side of at least 800 px
- JPEG or PNG only, and the bytes must decode
- 64-bit dHash de-duplication (Hamming distance ≤ 6 counts as a duplicate)
- longest side capped at 2048 px

Every image is recorded with its provenance in `manifest.json`.

**Auto-labelling.** The first version (Grounding DINO *tiny*, one prompt for all classes, box threshold 0.30) produced only **91 boxes for 160 images**. A diagnostic showed three causes: the model resizes each photo to ~800 px, so small parts shrink to a few pixels; top scores were only 0.25–0.46; and a combined prompt produces merged phrases such as `"integrated circuit chip capacitor resistor"`. The final labeller fixes all three:
- **Grounding DINO *base***, with box threshold 0.25 and text threshold 0.20.
- **One prompt per class**, so labels cannot mix between classes.
- **Tiled inference** (SAHI-style). Each image is run as a whole *and* as overlapping 1024 px tiles with 25% overlap. Detections cut by an inner tile border are discarded, because the neighbouring tile sees them whole.
- Clean-up: boxes covering more than 15% of the image are dropped (whole boards are not components), then per-class NMS at IoU 0.5, then cross-class NMS at IoU 0.7.
- SAM (`sam-vit-base`) is prompted with each box. The image embedding is computed once per image, and boxes are sent in batches of 32.
- Each mask is clipped to its prompt box and converted to COCO polygons.

The result: **1,330 annotations**, 15× more than the first version.

The annotation `area` is the exact mask pixel count. The detector confidence is kept as `score`, and the auditor uses it.

**Validation.** `validate_coco` checks:
- required keys and types
- unique ids and valid image/category references
- `iscrowd` is 0 or 1
- bbox has 4 positive numbers and lies inside the image (±1 px)
- area is positive and no larger than the bbox area
- polygons have an even number of coordinates (at least 6) and stay inside their bbox
- RLE masks have both `counts` and `size`
- image width/height match the file on disk

If pycocotools is installed, it loads the file as a second check. `annotate` refuses to continue if validation fails.

**OpenCV preprocessing (`dataset.py`).**
- *Continuous coordinates.* COCO geometry treats pixel *i* as spanning [*i*, *i*+1). OpenCV's `warpAffine` treats integer indices as pixel centres. Every matrix is therefore conjugated before warping: `M_cv = T(-½)·M·T(+½)`. Otherwise scaled images drift relative to their labels.
- *One interpolation.* The image is first resized with `INTER_AREA` to avoid aliasing. Letterbox padding, rotation, scale, shear, translation and flips are then combined into a single matrix and applied with one `warpAffine` call. Labels go through the same matrix.
- *Boxes come from transformed polygons.* Polygons are clipped to the canvas with Sutherland–Hodgman, and the boxes are recomputed from the clipped polygons. This keeps boxes tight under rotation, where rotating a box's corners would inflate it. Visibility is clipped area ÷ transformed area (affine maps preserve area ratios). Instances below 30% visibility or 2 px are dropped.
- Masks are rasterised from the same polygons with sub-pixel `fillPoly`. `boxes_to_original` inverts the transform to map predictions back to the original image.
- Normalisation uses ImageNet mean/std by default. `compute_mean_std` can compute dataset-specific statistics instead.

`tests/test_geometry.py` draws a known rectangle, applies 200 random affines (±30° rotation, shear, scale, flip) and compares the predicted labels with the warped pixels. Results: **max box error 0.94 px, min mask IoU 0.98, letterbox round-trip error < 1e-3 px**. The test also checks that polygon-derived boxes are tighter than corner-rotated boxes.

---

## 4. Phase 2: Custom CNN and training

**Task design.** The model is a CenterNet-style anchor-free detector. It predicts a centre heatmap per class, the box size and a sub-pixel offset, all at stride 4. Anchor-free fits this data well: PCB parts vary hugely in size (0402 resistors vs. connectors), and there are only ~150 images, too few to tune anchors.

**PCBNet architecture (about 7M parameters, no pre-built backbone).**

| Stage | Output stride | Channels | Blocks |
|---|---|---|---|
| Stem (3×3 s2 + 3×3) | 2 | 32 | – |
| s4 | 4 | 64 | 2 residual |
| s8 | 8 | 128 | 2 residual |
| s16 | 16 | 256 | 3 residual |
| s32 (dilation 2) | 32 | 256 | 2 residual |
| Decoder: 32→16→8→4 | 4 | 64 | upsample + 1×1 lateral + 3×3 fuse |
| Heads | 4 | C / 2 / 2 | 3×3 → SiLU → 1×1 |

Design choices:
- **Depth and stride.** Five downsamplings give a receptive field large enough to see board context (pad layouts, silkscreen), which helps tell resistors from capacitors. The decoder brings the output back to stride 4, because many parts are only 8–20 px wide after letterboxing. A stride-16 output would put several parts in one cell.
- **3×3 kernels.** Stacked 3×3 kernels grow the receptive field with fewer parameters than larger kernels. The last stage uses dilation 2 to widen context at no extra cost. 1×1 convolutions are used only for projections and laterals.
- **Skip connections.** Residual identity paths make a 20-layer network trainable from scratch. The last BatchNorm of each residual branch is initialised to zero, so every block starts as an identity function. FPN-style lateral skips restore the spatial detail lost in the encoder.
- **Initialisation.** Kaiming init throughout. The heatmap head's bias is set to −2.19 (an initial probability of 0.1), so early focal-loss gradients aren't swamped by background pixels.

**Custom loss.**
- *Heatmap:* penalty-reduced focal loss (α = 2, β = 4) on Gaussian-splatted centres. The Gaussian radius comes from the CornerNet IoU-0.7 rule. The loss is computed with `logsigmoid` for numerical stability.
- *Size and offset:* masked L1 at the centre cells only, weighted 0.1 and 1.0.

**Training loop** (written by hand, no Trainer):
- AdamW, with no weight decay on norms and biases
- linear warm-up for 3 epochs, then per-iteration cosine decay through `LambdaLR`
- AMP autocast on CUDA, with the loss always computed in fp32
- `GradScaler` → `unscale_` → gradient-norm clipping at 10 → `step`
- non-finite losses are skipped
- early stopping on validation loss (patience 12, min Δ 1e-3)
- `best.pt` and `last.pt` saved with optimizer, scheduler and scaler state

Device placement: the model is moved once. Batches and targets are moved per step with `non_blocking=True` and pinned memory. `model.train()` and `model.eval()` are switched correctly, validation runs under `torch.no_grad()`, and gradients are reset with `zero_grad(set_to_none=True)`.

**Tracking (TensorBoard).**
- per step: loss, gradient norm, learning rate
- per epoch: train and val loss components, val mAP@0.5 overall and per class
- images every epoch: a grid of freshly augmented training samples with GT boxes, val predictions, and a val heatmap
- hyper-parameters
- `metrics.jsonl` gets one JSON record per epoch, and Phase 3 ingests it

**Evaluation.** mAP@0.5 is computed VOC-style (all-point interpolation, per class). Detections are decoded with 3×3 max-pool NMS and top-100 peaks.

---

## 5. Phase 3: Agentic RAG data auditor

**Ingestion and chunking.** The COCO JSON and `metrics.jsonl` become self-describing text chunks:
- one dataset overview, including the annotator configuration
- one chunk per category, with area and confidence percentiles
- one chunk per group of 6 images, with per-image counts and box sizes
- one chunk per 5-epoch window of metrics
- one run summary

Chunks are embedded with `gemini-embedding-001` and stored in an exact cosine-similarity vector store. The index is cached to disk under a content hash. The corpus is only a few hundred chunks, so an approximate index such as FAISS would add a dependency and no speed. If the embedding endpoint is unavailable, the auditor automatically falls back to a local hashing embedder (words, word pairs and character 4-grams). `--offline-embeddings` forces the fallback.

**Agent loop.** For each question:
1. Retrieve the top-6 chunks and put them in the prompt as grounding context.
2. The chat model may call tools repeatedly, up to 6 rounds. By default this is `gemini-flash-lite-latest` on the **free Gemini API**, reached through Google's OpenAI-compatible endpoint, so the same `openai` client and tool-calling code work unchanged. `--provider openai` switches to OpenAI, and `--model` overrides the model. The client retries with exponential back-off when the free tier rate-limits a request. During the final run, `gemini-4-hydrogen` returned 503 ("high demand") and `gemini-pro-latest` returned 429 (quota), so the demo used `gemini-flash-lite-latest`. Switching models is a single `--model` flag.
3. Tool results go back as `tool` messages.

The system prompt has three rules: cite chunk ids for descriptive claims, **use tools for every number**, and explain why each finding matters for training.

**Tools.** Each tool parses the JSON itself and returns structured results:

| Tool | What it computes |
|---|---|
| `find_small_boxes` | boxes with a side under N px or relative area under ε, plus per-class log-area IQR outliers |
| `bbox_area_stats` | area percentiles (px², relative, √area), overall and per class, plus COCO S/M/L buckets |
| `class_distribution` | instances and images per class, imbalance ratio, normalised entropy, minority classes |
| `find_annotation_anomalies` | duplicates, conflicting labels, out-of-bounds or oversized boxes, extreme aspect ratios, mask much smaller than box, low confidence |
| `image_report` | all annotations of one image |
| `training_summary` | best epoch, early stopping, generalisation gap, overfitting signal, per-class AP |

**Demo scenarios** (`demo`, transcript saved to `logs/audit_demo.md`):
1. Suspiciously small boxes → `find_small_boxes`
2. Class imbalance vs. per-class AP → `class_distribution` + `training_summary`
3. Full annotation health check → `find_annotation_anomalies`
4. Overfitting / early stopping → `training_summary`
5. Annotator configuration → retrieval only, no tool needed

On the synthetic dataset the offline `tools` command finds every injected defect: 3 tiny boxes (all three rules fire), 1 duplicate, 3 low-confidence labels, a 6.3× imbalance with `connector` as the minority class, and an overfitting signal (val loss +0.08 while train loss falls).

---

## 6. End-to-end demo run

The full run on a Colab T4 (Python 3.13). The complete logs are in `logs/`.

### Phase 1: collection and annotation
```
INFO Scraping finished with 160 images             # all from Wikimedia Commons
INFO Wrote data/annotations.json (160 images, 1330 annotations)
INFO pycocotools loaded 160 images / 1330 annotations
INFO COCO schema OK: data/annotations.json
```
| Class | Instances | Share |
|---|---|---|
| ic_chip | 709 | 53.3% |
| connector | 406 | 30.5% |
| resistor | 191 | 14.4% |
| capacitor | 24 | 1.8% |

16 images have no detections (bare boards and extreme close-ups). Sample labels are in `logs/annotation_samples.jpg`.

### Phase 2: training (`logs/phase2_train.log`)
```
INFO Device: cuda | run dir: runs/pcb_v1
INFO PCBNet parameters: 6.80M
...
INFO epoch  55 | train 2.7193 | val 4.0320 | mAP50 0.0123 | lr 4.58e-04 | 14s *
INFO epoch  67 | train 2.6738 | val 4.0728 | mAP50 0.0190 | lr 1.36e-04 | 14s
INFO Early stopping: no val-loss improvement for 12 epochs
INFO Done. Best epoch 55 (val loss 4.0320). Logs in runs/pcb_v1
```
![Training curves](logs/training_curves.png)

![Augmented training samples (epoch 67)](logs/augmented_train_epoch67.png)

Validation predictions and the centre heatmap are in `logs/val_predictions_epoch67.png` and `logs/val_heatmap_epoch67.png`.

**What the run shows:**
- Both losses drop sharply in the first 5 epochs. After that, val loss levels off around 4.0 while train loss keeps falling, which is mild overfitting on 128 training images.
- Early stopping (patience 12) ended the run at epoch 67, and the weights from epoch 55 were kept.
- mAP@0.5 is low in absolute terms (peak 0.019), but it was **still rising** when training stopped. Early stopping watched val loss, which had flattened, while detection quality kept improving.
- Per-class AP50 at the best epoch: ic_chip 0.047, connector 0.002, resistor 0.0001, capacitor 0.0. This ordering follows the class counts closely, which the auditor confirms below.

### Phase 3: auditor (`logs/audit_demo.md`, model `gemini-flash-lite-latest`)
Tool calls made during the demo:
- `find_small_boxes`
- `bbox_area_stats`
- `find_annotation_anomalies`
- `class_distribution`

Excerpts from the answers:
> **Class imbalance:** ic_chip has 709 instances (53.3%), capacitor only 24 (1.8%). The max/min imbalance ratio is **29.54** [class_distribution]. Per-class AP50 follows the imbalance: ic_chip 0.047, connector 0.0016, resistor 0.0001, and capacitor stayed at 0.0 for the whole run [training-summary].

> **Annotation health:** **1,091 of 1,330** auto-labels have confidence below 0.35, and 9 SAM masks cover only a small fraction of their box [find_annotation_anomalies]. Only 2 boxes fall into the COCO "small" bucket, so removing small boxes would not help much; filtering or re-labelling low-confidence boxes would [bbox_area_stats].

The full transcript, including the retrieved chunk ids for each question, is in `logs/audit_demo.md`.

---

## 7. Limitations and next steps

- **Label quality is the bottleneck.** The labels are zero-shot pseudo-labels: 82% have confidence below 0.35, and there are visible false positives such as a toy car on a board and copper vias on a bare PCB. Training on human-verified labels, or on only the confident ones, would be the biggest improvement. The auditor's anomaly report is the review list for that.
- **Capacitors are under-detected** (24 instances), even though many electrolytic capacitors are visible. More specific prompts (`electrolytic capacitor`, `ceramic capacitor`, `SMD capacitor`) or a class-balanced sampler and loss weights would address this.
- **Early stopping should monitor mAP, or use a longer patience.** mAP was still rising when val loss stopped improving.
- **The dataset is small for training from scratch.** Mosaic or copy-paste augmentation, longer schedules, or self-training on high-confidence predictions would help.
- SAM masks are only used for geometry (tight boxes under rotation). Adding a mask head would turn this into instance segmentation.

**Reproducibility notes**
- Colab now runs Python 3.13, which removed the `imghdr` module that TensorBoard 2.19 still imports. `standard-imghdr` is pinned in `requirements.txt` to restore it.
- A few environment issues came up during the run and are fixed in the code: Wikimedia 429s (handled with back-off) and Gemini 503s (handled by the `--model` flag).
