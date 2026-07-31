# =============================================================================
# 
#
# Copyright (c) 2026 Futurewei Technologies, Inc.
#
# All rights reserved.
# Licensed under the MIT License (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#      https://opensource.org/licenses/MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A 
# PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT 
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION 
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE 
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =============================================================================

from __future__ import annotations

from src.morphology_vqa_teacher.store import OPTIONS, QUESTIONS


def build_student(
    *,
    backbone: str,
    pretrained: bool = True,
    linear_probe: bool = False,
    side_network_bottleneck: int = 0,
    side_network_scale: float = 1.0,
    zoobot_v1_encoder: str = "hf_hub:mwalmsley/zoobot-encoder-efficientnet_b0",
):
    """Build the ZooBot student used by the public main method.

    The side network is a residual bottleneck adapter on top of the frozen
    encoder features during distillation:

        h' = h + scale * Adapter(h)

    Its final linear layer is zero initialized, so the initial function matches
    the base ZooBot encoder exactly.
    """

    import timm
    import torch.nn as nn

    if backbone in {"zoobot", "zoobot_v2"}:
        encoder = timm.create_model(
            "hf_hub:mwalmsley/zoobot-encoder-convnext_nano",
            pretrained=True,
            num_classes=0,
        )
    elif backbone == "zoobot_v1":
        encoder = timm.create_model(
            zoobot_v1_encoder,
            pretrained=True,
            num_classes=0,
        )
    else:
        timm_name = {"convnext": "convnext_nano", "vit": "vit_base_patch16_224"}[backbone]
        encoder = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)

    feature_dim = encoder.num_features

    class MultiTaskStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = encoder
            self.freeze_backbone_features = bool(linear_probe)
            self.side_network = None
            self.side_network_scale = 0.0
            if linear_probe:
                self.freeze_backbone()
            if side_network_bottleneck and int(side_network_bottleneck) > 0:
                self.side_network = nn.Sequential(
                    nn.LayerNorm(feature_dim),
                    nn.Linear(feature_dim, int(side_network_bottleneck)),
                    nn.GELU(),
                    nn.Linear(int(side_network_bottleneck), feature_dim),
                )
                nn.init.zeros_(self.side_network[-1].weight)
                nn.init.zeros_(self.side_network[-1].bias)
                self.side_network_scale = float(side_network_scale)
            self.heads = nn.ModuleDict(
                {
                    question: nn.Linear(feature_dim, len(OPTIONS[question]))
                    for question in QUESTIONS
                }
            )

        def freeze_backbone(self) -> None:
            self.freeze_backbone_features = True
            self.backbone.eval()
            for param in self.backbone.parameters():
                param.requires_grad_(False)

        def unfreeze_backbone(self) -> None:
            self.freeze_backbone_features = False
            for param in self.backbone.parameters():
                param.requires_grad_(True)

        def encode_features(self, x):
            import torch

            if self.freeze_backbone_features:
                self.backbone.eval()
                with torch.no_grad():
                    features = self.backbone(x)
            else:
                features = self.backbone(x)
            if self.side_network is not None:
                features = features + self.side_network_scale * self.side_network(features)
            return features

        def forward(self, x, *, return_features: bool = False):
            features = self.encode_features(x)
            logits = {question: self.heads[question](features) for question in QUESTIONS}
            if return_features:
                return logits, features
            return logits

    return MultiTaskStudent()


def configure_side_network_distill(model) -> None:
    """Freeze the encoder while training the residual side network and heads."""

    if getattr(model, "side_network", None) is None:
        raise RuntimeError("side-network distillation requires side_network_bottleneck > 0")
    model.freeze_backbone()
