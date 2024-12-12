"""Baseline architectures evaluated under identical experimental conditions
(Section III-D, Table I).

- DeepScribe (ResNet-18/50/101): ResNet backbone + softmax head on
  segmentation-prepared crops.
- EfficientNet-B4, ConvNeXt-B, Swin-B, DeiT-B/16: modern crop-only
  classifiers, fine-tuned from ImageNet pretrained weights with the same
  training protocol as ViT-B/16, with and without the SAM2 segmentation
  stage (see scripts/train.py --backbone / --no-sam2).
- YOLOv7: detection-then-classification baseline. YOLOv7 is a full
  detection framework (not a torchvision/timm model), so it is not
  reimplemented here; `YOLOV7_NOTES` documents how to reproduce that row
  using the official repository.
"""
from __future__ import annotations

from typing import Callable, Dict

import timm
import torch.nn as nn
import torchvision.models as tv_models

BaselineFactory = Callable[[int, bool], nn.Module]


def _deepscribe_resnet(depth: int) -> BaselineFactory:
    def factory(num_classes: int, pretrained: bool = True) -> nn.Module:
        ctor = {18: tv_models.resnet18, 50: tv_models.resnet50, 101: tv_models.resnet101}[depth]
        weights = "DEFAULT" if pretrained else None
        model = ctor(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    return factory


def _timm_factory(model_name: str) -> BaselineFactory:
    def factory(num_classes: int, pretrained: bool = True) -> nn.Module:
        return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    return factory


BASELINE_REGISTRY: Dict[str, BaselineFactory] = {
    "deepscribe_resnet18": _deepscribe_resnet(18),
    "deepscribe_resnet50": _deepscribe_resnet(50),
    "deepscribe_resnet101": _deepscribe_resnet(101),
    "efficientnet_b4": _timm_factory("efficientnet_b4"),
    "convnext_base": _timm_factory("convnext_base"),
    "swin_base": _timm_factory("swin_base_patch4_window7_224"),
    # Table I lists DeiT-B/16 at 86.0M and "architecturally identical to
    # ViT-B/16", which matches the non-distilled deit_base variant; the
    # paper's discussion of its "CNN-teacher distillation" bias refers to
    # the DeiT training recipe. The distilled-token variant (87M) is also
    # registered for completeness.
    "deit_base": _timm_factory("deit_base_patch16_224"),
    "deit_base_distilled": _timm_factory("deit_base_distilled_patch16_224"),
}


def build_baseline(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name not in BASELINE_REGISTRY:
        raise ValueError(
            f"Unknown baseline '{name}'. Available: {sorted(BASELINE_REGISTRY)} "
            "(YOLOv7 is external -- see YOLOV7_NOTES)."
        )
    return BASELINE_REGISTRY[name](num_classes, pretrained)


YOLOV7_NOTES = """
YOLOv7 (Table I) follows a detection-then-classification approach applied to
full tablet images, using the official WongKinYiu/yolov7 repository:

  1. git clone https://github.com/WongKinYiu/yolov7
  2. Convert `manifest.csv` bounding boxes to YOLO-format labels
     (scripts/prepare_dataset.py --format yolo).
  3. Train a detector with the 132 sign classes as detection categories:
     python train.py --data pfa.yaml --cfg cfg/training/yolov7.yaml \\
         --weights yolov7.pt --img 640
  4. At inference, run the trained detector over full tablet images and
     take the top-scoring box's predicted class as the recognition output
     (matching the paper's "detection-then-classification" baseline).

This is intentionally kept out of the `epigraphnet` package because YOLOv7
is a standalone training/inference framework, not a torchvision/timm model.
"""
