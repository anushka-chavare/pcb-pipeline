# LLM Auditor demo run

Provider `gemini`, model `gemini-flash-lite-latest`, embeddings `gemini-embedding-001`, 47 chunks.

### Q: Are there suspiciously small bounding boxes in the dataset? Which classes and images are most affected, and should they be removed?

**Retrieved chunks:** `category-ic_chip` (0.729), `images-151-156` (0.723), `images-97-102` (0.722), `images-13-18` (0.722), `images-7-12` (0.722), `images-109-114` (0.72)

**Tool calls:**
- `find_small_boxes({"limit":25,"min_side_px":8,"min_relative_area":0.0001})`
- `bbox_area_stats({})`
- `find_annotation_anomalies({})`

**Answer:**

Based on the dataset audit tools and retrieved context, here are the findings regarding suspiciously small bounding boxes:

### 1. Findings & Statistics
- **Are there suspiciously small boxes?** 
  - Only **2 instances** out of 1,330 total annotations fall into the COCO "small" bucket ($\text{area} < 32^2 = 1024\text{ px}^2$) [bbox_area_stats]. Specifically, these are one `ic_chip` (area $823.31\text{ px}^2$, $\sqrt{\text{area}} \approx 28.69\text{ px}$) [category-ic_chip] and one `connector` (area $849.83\text{ px}^2$, $\sqrt{\text{area}} \approx 29.15\text{ px}$) [bbox_area_stats]. 
  - Using absolute pixel thresholds ($\text{side} < 8\text{ px}$ or relative area $< 0.01\%$), **0 boxes** are flagged [find_small_boxes].
  - Overall, boxes are large: the median box area is $23,081.29\text{ px}^2$ (mean $57,390.18\text{ px}^2$) with 977 objects classified as large [bbox_area_stats].

- **Affected Classes and Images:**
  - The tiny instances belong to `ic_chip` and `connector` categories [bbox_area_stats]. 
  - Examples include images like `pcb_00011.jpg` (which contains 12 objects with a minimum box area of $823\text{ px}^2$) [images-7-12].

---

### 2. Why This Matters for Training
- **Model Resolution & Stride:** Bounding boxes around $28\text{–}29\text{ pixels wide}$ approach the downsampling limits of standard feature-extractor backbones (e.g., stride-32 or stride-16 feature maps). If objects are too small, high-level feature maps lose spatial localization, leading to missed detections or poor bounding-box regression.
- **Auto-Label Noise:** The dataset was auto-labelled via Grounding DINO + SAM, and confidence scores are uniformly low (mean score $\approx 0.32$, with 1,091 annotations below typical confidence thresholds) [find_annotation_anomalies]. Tiny boxes combined with low auto-label confidence strongly correlate with false positives or sloppy bounding boxes.

---

### 3. Recommendations (Prioritised)
1. **Do Not Broadly Remove Small Boxes Yet:** Since there are only 2 boxes below $32^2\text{ px}^2$, outright deletion won't noticeably improve performance. Instead, inspect `pcb_00011.jpg` and `pcb_00007.jpg` manually to verify if those tiny annotations are legitimate components or background noise/spurious SAM masks.
2. **Filter Low-Confidence Auto-Labels:** 1,091 out of 1,330 annotations have low confidence scores ($< 0.35$) [find_annotation_anomalies]. Prioritise cleaning or re-annotating these low-confidence boxes rather than focusing solely on absolute size.
3. **Address Mask/Box Discrepancies:** Audit the 9 instances flagged where the SAM segmentation mask covers a tiny fraction of the bounding box (`mask_much_smaller_than_box`), as loose bounding boxes will degrade localization accuracy [find_annotation_anomalies].

---

### Q: Is the dataset class-imbalanced? Relate the imbalance to the per-class AP the model reached during training.

**Retrieved chunks:** `metrics-epochs-10-14` (0.721), `metrics-epochs-40-44` (0.721), `training-summary` (0.72), `metrics-epochs-35-39` (0.719), `metrics-epochs-0-4` (0.718), `metrics-epochs-20-24` (0.717)

**Tool calls:**
- `class_distribution({})`

**Answer:**

Based on the dataset audit and training metrics, here is the analysis of class imbalance and its effect on per-class AP:

### 1. Class Imbalance Analysis
Calling the class distribution tool reveals severe class imbalance across the dataset:
- **`ic_chip`** is the majority class with **709 instances** (53.31% share across 123 images) [class_distribution].
- **`connector`** has **406 instances** (30.53% share) [class_distribution].
- **`resistor`** has **191 instances** (14.36% share) [class_distribution].
- **`capacitor`** is heavily underrepresented as the minority class with only **24 instances** (1.80% share across just 13 images) [class_distribution].
- The maximum-to-minimum imbalance ratio is **29.54** [class_distribution].

### 2. Relationship to Per-Class AP
The training metrics reflect this severe imbalance directly in the per-class AP50 scores:
- **`ic_chip`** (majority class) managed to reach a modest AP50 of **0.0474** at the best epoch (epoch 55) [training-summary].
- **`connector`** achieved an AP50 of **0.0016** [training-summary].
- **`resistor`** barely registered at **0.0001** [training-summary].
- **`capacitor`** completely failed to learn, remaining stagnant at **0.0** AP50 throughout the entire training run [training-summary].

### Why This Matters for Training
1. **Zero-Signal Collapse for Minority Classes:** With only 24 instances of capacitors in the dataset, the model lacks sufficient positive gradients and visual variety to learn discriminative features, resulting in 0.0 AP.
2. **Loss Dominance:** Because training from scratch without balanced loss weighting or sampling causes the model to optimize for the dominant class (`ic_chip`), minority classes are effectively treated as background noise.
3. **Overall Poor Performance:** The extremely low mAP50 overall (peaking at ~0.019) [training-summary] shows that the detector struggles fundamentally, exacerbated by the lack of representation in classes like capacitors and resistors.

### Prioritised Recommendations
1. **Data Augmentation & Resampling:** Apply heavy class-specific augmentations (copy-paste, rotation, scaling) or oversample images containing minority classes (`capacitor`, `resistor`) to bridge the representation gap.
2. **Loss Re-weighting / Focal Loss:** Introduce class-weighted cross-entropy or focal loss to penalize misclassifications on rare categories more heavily during training from scratch.
3. **Targeted Data Collection:** Actively harvest or auto-label more PCB crops specifically containing capacitors and resistors to bring their instance counts closer to `ic_chip` and `connector`.

---

### Q: Run a full annotation health check: duplicates, boxes outside the image, extreme aspect ratios and low-confidence auto-labels.

**Retrieved chunks:** `images-91-96` (0.701), `images-79-84` (0.697), `images-73-78` (0.697), `images-97-102` (0.697), `images-7-12` (0.697), `category-ic_chip` (0.696)

**Tool calls:**
- `find_annotation_anomalies({})`

**Answer:**

Based on the dataset audit tools and retrieved context, here is the annotation health check:

### 1. Low-Confidence Auto-Labels
- **Finding:** There are **1,091 low-confidence annotations** ($\text{score} < 0.35$), as seen across multiple images (e.g., `pcb_00001.jpg` with scores like 0.26–0.28, and overall `ic_chip` confidence averages around 0.32) [category-ic_chip].
- **Impact:** Since these labels were auto-generated by Grounding DINO + SAM, low confidence scores indicate weak classifier alignment. Retraining from scratch on noisy pseudo-labels will propagate false positives and imprecise boundary definitions into the detector.

### 2. Extreme Aspect Ratios
- **Finding:** **11 annotations** exhibit extreme aspect ratios ($\ge 10:1$, maxing out near $17.8:1$, e.g., annotation 1059 on `pcb_00122.jpg` or annotation 12 on `pcb_00003.jpg`) [find_annotation_anomalies]. Almost all of these are categorized as `connector`.
- **Impact:** Extremely elongated boxes create anchor-matching challenges and degenerate regression targets for standard convolutional detectors.

### 3. Masks Much Smaller Than Their Bounding Box
- **Finding:** **9 annotations** have SAM masks whose pixel fill is drastically smaller than their bounding box area (e.g., mask fill $\le 8\%$ of the box area, such as annotations 137, 141, 201, and 530) [find_annotation_anomalies].
- **Impact:** This typically indicates SAM segmenting only a sparse sub-component or background bleed instead of the true object footprint, introducing segmentation noise if mask loss is used.

---

### Prioritised Recommendations
1. **Filter/Threshold Pseudo-Labels:** Raise the confidence threshold (e.g., $\ge 0.40$ or $0.45$) to purge the 1,091 low-confidence auto-labels, or manually clean them before training.
2. **Audit Elongated Connectors:** Inspect the 11 extreme-aspect-ratio bounding boxes to ensure they are valid linear connectors rather than erroneous multi-component groupings.
3. **Clean SAM Mask Overlaps:** Review the 9 outlier masks where mask fill is under 10% of box area to prevent corrupted mask supervision during training.

---

### Q: Did training overfit or stop early? Summarise the run.

**Retrieved chunks:** `training-summary` (0.766), `metrics-epochs-40-44` (0.677), `metrics-epochs-55-59` (0.676), `metrics-epochs-50-54` (0.674), `metrics-epochs-20-24` (0.672), `metrics-epochs-0-4` (0.67)

**Tool calls:**
- `training_summary({})`

**Answer:**

Based on the training run summary and logs, here is the analysis of whether the model overfitted or stopped early, along with a summary of the run:

### **Training Run Summary**
* **Duration & Best Epoch:** The model ran for **68 epochs** (epochs 0–67) and achieved its best validation loss ($4.03199$) and best validation mAP50 ($0.01896$) at **epoch 55** [training-summary].
* **Per-Class Performance at Best Epoch:** Performance is catastrophically low across almost all categories:
  * `ic_chip`: $0.0474$ AP50 [training-summary]
  * `connector`: $0.0016$ AP50 [training-summary]
  * `resistor`: $0.0001$ AP50 [training-summary]
  * `capacitor`: $0.0$ AP50 [training-summary]

### **Did it Overfit?**
* **No.** The training summary explicitly flags `overfitting_signal: false` [training-summary]. 
* The generalization gap decreased from $5.0537$ to $1.3989$ by the end of training, and the final epochs show training and validation losses continuing to move stably downward or plateauing rather than diverging (train loss finished at $2.67$, val loss at $4.07$) [training-summary]. 

### **Did it Stop Early?**
* **Yes, effectively.** Although training ran to 67 epochs, there were **12 epochs since the best epoch** (epoch 55) without any improvement in validation mAP50 or loss [training-summary]. 
* Because the overall mAP50 remains near zero (~0.019), the lack of early stopping callback termination allowed the model to plateau in a state of near-total failure to learn meaningful representations.

### **Why This Matters for Training**
1. **Catastrophic Failure / Underfitting:** An mAP50 of $< 0.02$ indicates that the detector is failing to learn features from the auto-labelled dataset (Grounding DINO + SAM). 
2. **Class Imbalance & Label Noise:** Categories like `capacitor` ($0.0$ AP) and `resistor` ($0.0001$ AP) receive virtually zero gradients or are drowned out, likely due to extreme label noise from automated bounding boxes or tiny component scales below effective stride resolutions.

### **Concrete, Prioritised Recommendations**
1. **Audit Dataset Annotations:** Inspect auto-generated bounding boxes for `capacitor` and `resistor` to check for severe misalignments, background confusion, or tiny boxes below detection limits.
2. **Check Image Resolution & Feature Strides:** Ensure small PCB components aren't falling below the model's stride-4 or stride-8 feature map receptive fields.
3. **Implement Correct Early Stopping & LR Scheduling:** Reconfigure training to halt much earlier (e.g., patience of 5–10 epochs) once validation metrics plateau, and adjust the learning rate schedule or warmup phase to escape the zero-detection local minimum.

---

### Q: What does the auto-labelling configuration look like, and which models produced the annotations?

**Retrieved chunks:** `dataset-overview` (0.67), `images-157-160` (0.632), `images-1-6` (0.63), `images-79-84` (0.629), `images-109-114` (0.629), `images-91-96` (0.629)

**Tool calls:**
- `class_distribution({})`

**Answer:**

Based on the dataset overview and annotations configuration [dataset-overview]:

- **Detector Model**: Grounding DINO (`IDEA-Research/grounding-dino-base`) with a box threshold of `0.25` and a text threshold of `0.2`.
- **Segmenter Model**: Segment Anything Model (`facebook/sam-vit-base`).

### Why this matters for training:
Using zero-shot foundation models (Grounding DINO + SAM) to auto-label PCB components introduces label noise, particularly false positives or loose bounding boxes around fine-grained parts like capacitors and resistors. Combined with the severe class imbalance (e.g., capacitors account for only 1.8% of instances with an imbalance ratio of 29.54:1 against `ic_chip`), training a detector from scratch on these auto-labels risks poor convergence and high false-negative rates on minority classes.

### Prioritised Recommendations:
1. **Manual Inspection of Minority Classes**: Audit all instances of `capacitor` (only 24 instances) and low-count images to correct potential false positives from Grounding DINO.
2. **Handle Empty Images**: Review the 16 images without annotations [dataset-overview] to determine if they are truly background or failed auto-label crops that should be removed or annotated.
3. **Data Augmentation & Balancing**: Apply class-specific oversampling or heavy augmentations for underrepresented classes (`capacitor`, `resistor`) to mitigate the extreme imbalance ratio during training from scratch.

---
