# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xiangyu Qi
"""Add regional interaction and patch pooling to torchvision Vision Transformers."""

import torch
from torch import nn

from roif import ROIFormer


class ROIFViT(nn.Module):
    """Use global blocks at 'g' positions and ROIFormer at 'r' positions."""

    def __init__(self, model, layer_modes, roi_args=None):
        super().__init__()
        self.model = model
        self.layer_modes = tuple(layer_modes)
        layers = model.encoder.layers
        if len(self.layer_modes) != len(layers):
            raise ValueError("layer_modes must contain one entry per ViT encoder block.")
        if set(self.layer_modes) - {"g", "r"}:
            raise ValueError("layer_modes accepts only 'g' and 'r'.")
        self.roi_refiners = nn.ModuleDict()
        options = {
            "roi_mode": "topk", "roi_size": 7, "dim_feedforward": 512,
            "use_peg": True,
            **dict(roi_args or {}),
        }
        if options["roi_mode"] == "topk":
            options["roi_kwargs"] = {"topk_k": 1, **dict(options.get("roi_kwargs") or {})}
        for index, mode in enumerate(self.layer_modes):
            if mode == "r":
                layer_options = {"nhead": layers[index].self_attention.num_heads, **options}
                self.roi_refiners[str(index)] = ROIFormer(
                    d_model=model.hidden_dim, **layer_options,
                )
        for index, mode in enumerate(self.layer_modes):
            if mode == "r":
                layers[index] = nn.Identity()

    def forward(self, x):
        h, w = x.shape[-2] // self.model.patch_size, x.shape[-1] // self.model.patch_size
        patches = self.model._process_input(x)
        cls = self.model.class_token.expand(x.shape[0], -1, -1)
        seq = torch.cat([cls, patches], dim=1)
        seq = self.model.encoder.dropout(seq + self.model.encoder.pos_embedding)
        for index, (mode, block) in enumerate(zip(
            self.layer_modes, self.model.encoder.layers,
        )):
            if mode == "g":
                seq = block(seq)
            else:
                feature = seq[:, 1:].transpose(1, 2).reshape(x.shape[0], -1, h, w)
                feature = self.roi_refiners[str(index)](feature, size=(h, w))
                seq = torch.cat([seq[:, :1], feature.flatten(2).transpose(1, 2)], dim=1)
        seq = self.model.encoder.ln(seq)
        features = seq[:, 1:].mean(dim=1)
        return self.model.heads(features)
