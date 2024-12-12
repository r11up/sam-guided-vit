"""ViT-B/16 classification head with Slice-Voting aggregation (Section III-C).

ViT-B/16 partitions a 224x224 input into a 14x14 grid of 16x16
non-overlapping patches (196 tokens, d=768) plus a learnable [CLS] token,
processed jointly through 12 self-attention blocks (12 heads each). The
[CLS] token aggregates global context from all 196 spatial patch slices
("Slice Voting" in Fig. 2) and is projected to the class output via a
linear head. All layers are fine-tuned end-to-end from ImageNet-21k
pretrained weights. Total parameter count: 86M.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from ..config import ViTConfig


class EpigraphNetViT(nn.Module):
    """Wraps a timm ViT-B/16 to additionally expose CLS-token attention
    weights ("Slice Voting") for interpretability, matching Fig. 2.
    """

    def __init__(self, config: ViTConfig | None = None):
        super().__init__()
        self.config = config or ViTConfig()
        self.backbone = timm.create_model(
            self.config.model_name,
            pretrained=self.config.pretrained,
            num_classes=self.config.num_classes,
            drop_path_rate=self.config.drop_path_rate,
            img_size=self.config.image_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @torch.no_grad()
    def slice_voting_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Return the last-block CLS-to-patch attention map, i.e. how much
        each of the 196 patch "slices" contributes to the [CLS] decision
        (the Slice Voting mechanism described in Fig. 2 / Section III-C).

        Returns a tensor of shape (B, num_heads, 196).
        """
        attn_maps = []
        last_block = self.backbone.blocks[-1].attn
        handle = last_block.register_forward_hook(_make_qkv_hook(attn_maps))
        try:
            self.backbone.forward_features(x)
        finally:
            handle.remove()

        if not attn_maps:
            raise RuntimeError("Failed to capture attention from the final ViT block.")
        attn = attn_maps[-1]  # (B, heads, tokens, tokens)
        cls_to_patch = attn[:, :, 0, 1:]  # CLS query attending to 196 patch keys
        return cls_to_patch


def _make_qkv_hook(store: list):
    """timm's Attention module doesn't return attention weights by default;
    this hook recomputes them from the module's own qkv/softmax path so we
    can visualise Slice Voting without modifying timm internals.
    """

    def hook(module, inputs, _output):
        x = inputs[0]
        B, N, C = x.shape
        qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
        q, k, _v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * module.scale
        attn = attn.softmax(dim=-1)
        store.append(attn.detach())

    return hook


def build_vit_classifier(config: ViTConfig | None = None) -> EpigraphNetViT:
    return EpigraphNetViT(config)
