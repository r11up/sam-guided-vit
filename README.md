# EpigraphNet

EpigraphNet is a segmentation-guided transformer pipeline for automated
recognition of Elamite cuneiform signs from photographs of degraded clay
tablets (Persepolis Fortification Archive). It reaches **86.41% top-1
accuracy** on a 132-class benchmark, a 17.21pp gain over the strongest CNN
baseline and 5.31–12.91pp over four modern backbones, at ≈18ms/sign on an
A100 GPU.

![EpigraphNet architecture](architecture.png)

*Pipeline (paper Fig. 2): (1) brightness-adaptive morphological enhancement →
(2) SAM2-Large zero-shot segmentation from a bounding-box prompt →
(3) morphological mask refinement (hole-fill, remove <100 px components,
closing, centroid fallback δ=20 px) → (4) background-suppressed binary
symbol extraction → (5) ViT-B/16 classification, where the `[CLS]` token
aggregates evidence from all 196 patch tokens ("Slice Voting").*

## Repository layout

```
epigraphnet/
  config.py                  # dataclass configs (mirrors paper hyperparameters)
  preprocessing/morphology.py  # Section II-B: brightness-adaptive morphology
  segmentation/sam2_segmenter.py  # Section III-B: SAM2-Large wrapper + fallback
  data/dataset.py, augmentation.py  # Section II-C: splits, class balancing
  models/vit_classifier.py, baselines.py  # Section III-C/D: ViT-B/16 + baselines
  losses.py                  # inverse-frequency weighted cross-entropy
  metrics.py                 # macro top-k accuracy, Spearman rho, confusion pairs
  engine.py                  # train/eval loops, AdamW + warmup-cosine schedule
  pipeline.py                 # end-to-end inference (steps 1-5 above)
scripts/
  prepare_dataset.py         # raw OCHRE annotations -> segmented crop manifest
  train.py                   # train ViT-B/16 or any baseline
  evaluate.py                 # Table I/II-style metrics + confusion analysis
  infer.py                    # run the full pipeline on one tablet image
tests/                        # unit tests (no GPU/SAM2/network required)
configs/default.yaml          # paper-matching default hyperparameters
docs/                         # paper PDF + tools/models summary
```

## Installation

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Optional, only needed for scripts/prepare_dataset.py and the full
# pipeline/infer.py (zero-shot segmentation stage):
pip install "sam2 @ git+https://github.com/facebookresearch/sam2.git"
# then download a SAM2-Large checkpoint per the sam2 repo's instructions
# and place it at checkpoints/sam2_hiera_large.pt
```

Everything else (preprocessing, dataset/augmentation, ViT/baseline models,
losses, metrics, training engine) has no SAM2 dependency and runs with just
`requirements.txt`.

## Dataset

The PFA/OCHRE data itself is not redistributed here. The paper (its
reference [27]) uses the publicly available
[**DeepScribe public files**](https://pi.lib.uchicago.edu/1001/org/ochre/a3f05985-9cf4-4a39-a4ab-cf51a7ea2d3d)
record on OCHRE (Online Cultural and Historical Research Environment,
University of Chicago) — M. Prosser, Nov. 2023. The persistent link above
redirects to the OCHRE record and starts an ≈815 MB download containing the
Persepolis Fortification Archive tablet images with bounding-box sign
annotations. From it, build a raw annotations CSV:

```
tablet_id,tablet_image_path,label,x1,y1,x2,y2
P-1234,data/raw/tablets/P-1234.jpg,SILA,102,340,168,402
...
```

Then run:

```bash
python scripts/prepare_dataset.py \
    --annotations data/raw/annotations.csv \
    --output-dir data/processed \
    --sam2-checkpoint checkpoints/sam2_hiera_large.pt
```

This applies brightness-adaptive enhancement + SAM2 segmentation + mask
refinement to every annotated sign, drops classes with fewer than 10
samples (paper: 141→132 classes), and writes
`data/processed/{crops/,manifest.csv}`.

For a quick smoke test without SAM2 (raw bbox crops only):
`python scripts/prepare_dataset.py ... --skip-sam2`.

## Training

```bash
# Full EpigraphNet (ViT-B/16 on SAM2-segmented crops), paper defaults
python scripts/train.py --manifest data/processed/manifest.csv --backbone vit

# Modern-backbone baseline (Table I)
python scripts/train.py --manifest data/processed/manifest.csv --backbone swin_base

# Ablation: crop-only, no SAM2 (Section IV-D) -- point at a manifest built
# with --skip-sam2
python scripts/train.py --manifest data/processed_cropsonly/manifest.csv --backbone vit

# Ablation: uniform loss instead of inverse-frequency class weighting
python scripts/train.py --manifest data/processed/manifest.csv --backbone vit --no-class-weighting
```

Available `--backbone` values: `vit` (EpigraphNet), `deepscribe_resnet18/50/101`,
`efficientnet_b4`, `convnext_base`, `swin_base`, `deit_base`,
`deit_base_distilled`. (YOLOv7 is an external detection framework, not a
classifier factory — see `epigraphnet/models/baselines.py::YOLOV7_NOTES`.)

Reproduces the paper's protocol: AdamW (`lr=1e-4`, `weight_decay=0.01`),
cosine-annealed over 50 epochs with 5 warmup epochs, batch size 32, FP16
mixed precision, 70/15/15 stratified split.

## Evaluation

```bash
python scripts/evaluate.py --checkpoint outputs/run/best.pt \
    --manifest data/processed/manifest.csv --output-dir outputs/run/eval
```

Reports macro top-1/3/5 accuracy, mean precision/recall, Spearman ρ between
sign frequency and per-class precision/recall (Table II), and the top-10
most confused sign pairs (Fig. 3).

## Inference on a single tablet

```bash
python scripts/infer.py --image tablet.jpg --bbox 102 340 168 402 \
    --checkpoint outputs/run/best.pt --sam2-checkpoint checkpoints/sam2_hiera_large.pt
```

## Tests

```bash
pytest tests/ -v
```

Covers brightness-group classification/morphology, macro top-k accuracy,
Spearman correlation, confused-pair extraction, stratified splitting, rare-
class oversampling, and inverse-frequency class weighting — all runnable on
CPU with no external data, SAM2, or GPU.

- All morphology thresholds/kernels, SAM2 hyperparameters (`τ=0.0`,
  `A_min=100`, `δ=20`), augmentation policy, oversampling floor (50
  samples/class), optimizer/schedule, and split ratios match the paper's
  reported values exactly (see `epigraphnet/config.py`).
- The ViT is initialized from **pure ImageNet-21k supervised** weights
  (timm tag `vit_base_patch16_224.augreg_in21k`), which the paper singles
  out as the critical differentiator vs. DeiT's CNN-teacher distillation.
- The classifier input is the **binary symbol mask** (white-on-black), per
  the paper's "binary-mask domain" description and Figs. 1–2; signs hitting
  the centroid fallback use the raw bounding-box crop instead
  (`extract_symbol(..., mode=...)`).
- `scripts/train.py --seed N` seeds python/numpy/torch for the paper's
  3-run mean±std protocol; `scripts/evaluate.py` additionally emits the
  Fig. 3-style confusion heatmap (`confusion_top10.png`).
- The brightness-group *boundaries* (which mean-intensity ranges map to
  light/moderate/dark) are not given a numeric cutoff in the paper beyond
  the three group names and their thresholds; this repo uses `[170,256)`,
  `[85,170)`, `[0,85)` as a reasonable partition centered on the groups'
  own thresholds (170/2+85≈, etc.) — adjust `MorphologyConfig` if your
  tablet corpus's brightness distribution differs.
- YOLOv7 is referenced but not vendored (see `YOLOV7_NOTES`) since it's a
  full external detection-training framework, not a drop-in classifier.

## Authors

- **Utsav Poudel**  
  School of Computer Science and Engineering, Vellore Institute of Technology (VIT), Vellore, India  
  Technology Innovation Hub, Indian Institute of Technology Mandi, India E: utsav.poudel2021@vitalum.ac.in

- **Rasik Bhattarai**  
  College of Technology and Engineering, Westcliff University, USA E: rasik.bhattarai@westcliff.edu

- **Siddhartha Pathak**  
  School of Science & Technology, York St John University, London, UK  E: siddhartha.pathak@yorksj.ac.uk

- **Raghavendra Ramachandra**  
  Department of Information Security & Communication Technology, Norwegian University of Science & Technology, Norway E: raghavendra.ramachandra@ntnu.no

- **Gaurav Jaswal**  
  Technology Innovation Hub, Indian Institute of Technology Mandi, India  E: gaurav@tih.iitmandi.ac.in

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

**Note:** The Persepolis Fortification Archive (PFA)/OCHRE dataset and the pretrained **SAM2** and **timm** model weights are distributed under their own respective licenses and terms of use. Users are responsible for complying with those licenses when using these resources.
