#!/usr/bin/env python
"""Build the EpigraphNet training manifest from raw OCHRE-style annotations.

Input (raw annotations CSV, e.g. exported from OCHRE/PFA, one row per sign):

    tablet_id,tablet_image_path,label,x1,y1,x2,y2
    P-1234,data/raw/tablets/P-1234.jpg,SILA,102,340,168,402
    ...

For each row this script:
  1. loads the tablet image,
  2. applies brightness-adaptive morphological enhancement (Section II-B),
  3. runs SAM2-Large zero-shot segmentation from the (x1,y1,x2,y2) box prompt
     (Section III-B), with centroid-fallback to the raw crop,
  4. extracts a background-suppressed symbol crop (Section III-A step 4),
  5. writes it to `--output-dir/crops/` and records it in `manifest.csv`.

Classes with fewer than `--min-samples` (default 10) annotated signs are
dropped, matching the paper's 141 -> 132 class filtering (Section II-A).

Usage:
    python scripts/prepare_dataset.py \\
        --annotations data/raw/annotations.csv \\
        --output-dir data/processed \\
        --sam2-checkpoint checkpoints/sam2_hiera_large.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without `pip install -e .`

from epigraphnet.config import SAM2Config
from epigraphnet.preprocessing.morphology import enhance_rgb_for_sam2
from epigraphnet.segmentation.sam2_segmenter import SAM2Segmenter, extract_symbol


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", required=True, help="Raw OCHRE-style annotations CSV.")
    p.add_argument("--output-dir", default="data/processed", help="Output directory for crops + manifest.csv.")
    p.add_argument("--sam2-checkpoint", default="checkpoints/sam2_hiera_large.pt")
    p.add_argument("--sam2-model-cfg", default="sam2_hiera_l.yaml")
    p.add_argument("--min-samples", type=int, default=10, help="Drop classes with fewer annotated signs.")
    p.add_argument("--skip-sam2", action="store_true", help="Use raw bbox crops only (no SAM2; for smoke-testing).")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # keep_default_na=False: sign transliterations such as "NA" are literal
    # labels, not missing-value sentinels.
    df = pd.read_csv(args.annotations, keep_default_na=False, na_values=[])
    required_cols = {"tablet_id", "tablet_image_path", "label", "x1", "y1", "x2", "y2"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Annotations CSV is missing required columns: {missing}")

    segmenter = None
    if not args.skip_sam2:
        sam2_cfg = SAM2Config(
            model_cfg=args.sam2_model_cfg, checkpoint=args.sam2_checkpoint, device=args.device
        )
        segmenter = SAM2Segmenter(sam2_cfg)

    records = []
    fallback_count = 0
    for i, row in enumerate(tqdm(df.itertuples(), total=len(df), desc="segmenting")):
        image = np.array(Image.open(row.tablet_image_path).convert("RGB"))
        bbox = (float(row.x1), float(row.y1), float(row.x2), float(row.y2))

        if segmenter is not None:
            enhanced = enhance_rgb_for_sam2(image)
            seg_result = segmenter.segment(enhanced, bbox)
            # Binary symbol mask for the classifier; raw crop on fallback.
            mode = "raw" if seg_result.used_fallback else "binary"
            crop = extract_symbol(image, seg_result.mask, bbox, mode=mode)
            fallback_count += int(seg_result.used_fallback)
        else:
            h, w = image.shape[:2]
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        crop_path = crops_dir / f"{row.tablet_id}_{i:06d}.png"
        Image.fromarray(crop).save(crop_path)
        records.append({"crop_path": str(crop_path), "label": row.label, "tablet_id": row.tablet_id})

    manifest = pd.DataFrame(records)
    counts = manifest["label"].value_counts()
    keep = counts[counts >= args.min_samples].index
    dropped = sorted(set(counts.index) - set(keep))
    manifest = manifest[manifest["label"].isin(keep)].reset_index(drop=True)

    manifest_path = out_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"Wrote {len(manifest)} crops across {manifest['label'].nunique()} classes to {manifest_path}")
    if dropped:
        print(f"Dropped {len(dropped)} classes with < {args.min_samples} samples: {dropped}")
    if segmenter is not None:
        print(f"SAM2 centroid-fallback triggered on {fallback_count}/{len(df)} signs ({100*fallback_count/len(df):.1f}%)")


if __name__ == "__main__":
    main()
