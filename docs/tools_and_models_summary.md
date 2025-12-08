# Tools and Models Used — Summary

Paper: *"Zero-Shot Segmentation and Transformer-Based Recognition of Elamite
Cuneiform Symbols from Degraded Tablet Images"*, IEEE Signal Processing
Letters (2026). Full text: [docs/paper.pdf](paper.pdf).

## 1. Dataset & source

| Item | Detail |
|---|---|
| **Corpus** | Persepolis Fortification Archive (PFA), Achaemenid administrative tablets in Elamite cuneiform, Oriental Institute, University of Chicago |
| **Annotation source** | [OCHRE](https://pi.lib.uchicago.edu/1001/org/ochre/a3f05985-9cf4-4a39-a4ab-cf51a7ea2d3d) (Online Cultural and Historical Research Environment) — bounding-box labels for sign transliterations |
| **Scale** | 1,239 annotated tablet images → 141 sign classes → filtered to **132 classes** (≥10 samples/class) → ≈18,400 sign crops |
| **Split** | 70% / 15% / 15% stratified train / val / test |

## 2. Preprocessing tool: brightness-adaptive morphology

Classical image-processing (OpenCV), not a learned model:

- Binary thresholding, then **morphological opening** (erosion→dilation) to suppress surface noise, and **closing** (dilation→erosion) to fill gaps in sign impressions.
- Each tablet assigned to a brightness group by mean pixel intensity, each with its own threshold `T_g` and structuring-element size:

| Group | Threshold `T_g` | Kernel |
|---|---|---|
| Light | 180 | 3×3 |
| Moderate | 127 | 5×5 |
| Dark | 85 | 7×7 |

Implemented in [`epigraphnet/preprocessing/morphology.py`](../epigraphnet/preprocessing/morphology.py).

## 3. Segmentation model: SAM2-Large (zero-shot)

- **Model**: [SAM2 (Segment Anything 2)](https://arxiv.org/abs/2408.00714), Meta AI, "Large" variant (312M params) — chosen over Tiny/Small/Base+ for superior mask quality on low-contrast, degraded surfaces.
- **Usage**: *frozen*, pretrained, no fine-tuning. Prompted with the OCHRE bounding box per sign; the highest-IoU candidate mask is kept.
- **Post-processing** (classical, not learned): binarize at logit threshold `τ=0.0` → `scipy.ndimage.binary_fill_holes` → remove connected components `<A_min=100 px` → morphological closing.
- **Fallback**: if the resulting mask's centroid deviates `>δ=20 px` from the bbox center (common on heavily eroded tablets), fall back to the raw bounding-box crop rather than dropping the sample.
- Implemented in [`epigraphnet/segmentation/sam2_segmenter.py`](../epigraphnet/segmentation/sam2_segmenter.py). The `sam2` package itself (external dependency, Apache-2.0) is not vendored — see README for install instructions.

## 4. Classification model: ViT-B/16 ("EpigraphNet")

- **Backbone**: Vision Transformer, `ViT-B/16` ([Dosovitskiy et al., ICLR 2021](https://arxiv.org/abs/2010.11929)), pretrained on **ImageNet-21k** (timm weight tag `vit_base_patch16_224.augreg_in21k` — pure 21k supervised weights, *not* the 21k→1k fine-tuned tag; the paper identifies 21k supervised pretraining as the critical differentiator vs. DeiT), all layers fine-tuned end-to-end.
- **Input domain**: the classifier consumes **binary symbol masks** (white wedge pattern on black, from SAM2 + refinement), not raw RGB crops — the paper notes early ViT layers "adapt to the binary-mask domain during training" (Section II-C). Centroid-fallback signs use the raw bounding-box crop instead.
- **Architecture**: 224×224 input → 14×14 grid of 16×16 patches → 196 tokens (d=768) + `[CLS]` token → 12 self-attention blocks × 12 heads → linear head over 132 classes.
- **"Slice Voting"**: the `[CLS]` token's attention over all 196 patch tokens is the mechanism by which the model aggregates evidence from wedge-stroke patterns distributed across the whole symbol (paper Fig. 2). Exposed via `EpigraphNetViT.slice_voting_attention()`.
- **Params**: 86M. Implemented via [`timm`](https://github.com/huggingface/pytorch-image-models) in [`epigraphnet/models/vit_classifier.py`](../epigraphnet/models/vit_classifier.py).

## 5. Class-imbalance handling

- **Loss**: inverse-frequency-weighted cross-entropy — `weight_c = N / (num_classes * count_c)` ([`epigraphnet/losses.py`](../epigraphnet/losses.py)).
- **Augmentation** (all classes): random horizontal flip, random rotation (±15°), color jitter (brightness/contrast ±20%).
- **Synthetic oversampling** (classes with <50 training samples): extra copies via random affine transform (shear ±10°, scale 0.9–1.1) up to a floor of 50 samples/class.
- Implemented in [`epigraphnet/data/`](../epigraphnet/data/).

## 6. Baseline models (for comparison, Table I)

All trained under identical conditions (same split/optimizer/schedule/batch size), with and without the SAM2 segmentation stage:

| Model | Family | Params | Source |
|---|---|---|---|
| DeepScribe (ResNet-18/50/101) | CNN | 11.7M / 25.6M / 44.5M | `torchvision.models` |
| YOLOv7 | CNN detector→classifier | 36.9M | external repo (WongKinYiu/yolov7), see `epigraphnet/models/baselines.py::YOLOV7_NOTES` |
| EfficientNet-B4 | CNN | 19.3M | `timm` |
| ConvNeXt-B | CNN | 88.6M | `timm` |
| Swin-B | Transformer (windowed) | 87.8M | `timm` |
| DeiT-B/16 | Transformer | 86.0M | `timm` |
| **ViT-B/16 (EpigraphNet)** | **Transformer** | **86.0M** | `timm` |

Implemented in [`epigraphnet/models/baselines.py`](../epigraphnet/models/baselines.py).

## 7. Evaluation tooling

- **Macro top-1/3/5 accuracy** (per-class accuracy averaged across classes, avoiding bias toward frequent signs).
- **Spearman ρ** (scipy) between sign frequency and per-class precision/recall — lower ρ ⇒ more frequency-independent (balanced) recognition.
- **Confusion matrix** (scikit-learn) and top-confused-pair extraction for error analysis (e.g. MA/NA, KU/GU confusions).
- Implemented in [`epigraphnet/metrics.py`](../epigraphnet/metrics.py).

## 8. Training stack

- **Framework**: PyTorch 2.1 (+ CUDA 12.1 in the paper's setup), FP16 mixed precision.
- **Optimizer**: AdamW, `lr=1e-4`, `weight_decay=0.01`, cosine-annealed, 5 warmup epochs of 50 total, batch size 32.
- **Reported hardware**: single NVIDIA A100 80GB (SAM2 preprocessing on CPU, ≈2.1s/tablet).
- **Reported latency**: ViT-B/16 ≈12ms/sign; full pipeline ≈18ms/sign amortized.

## 9. Reported headline results (paper Table I / II)

| Metric | Value |
|---|---|
| EpigraphNet top-1 / top-3 / top-5 | 86.41% / 89.62% / 90.90% |
| vs. best CNN baseline (ResNet-101) | +17.21 pp top-1 |
| vs. best modern transformer baseline (DeiT-B/16) | +5.31 pp top-1 |
| Spearman ρ (recall vs. frequency), EpigraphNet vs. DeepScribe-101 | 0.492 vs. 0.763 |
