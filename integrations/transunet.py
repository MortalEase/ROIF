# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xiangyu Qi
"""Adapt the TransUNet P4 bottleneck without changing its encoder or decoder.

Requires Hybrid.TransUnet from U-Bench. The original ViT pathway is omitted.
"""

from torch import nn

from Hybrid.TransUnet.vit_seg_modeling_resnet_skip import ResNetV2
from Hybrid.TransUnet.vit_seg_modeling import DecoderCup, SegmentationHead
from Hybrid.TransUnet import vit_seg_configs

from roif import ROIFormer


class TransUnetROIF(nn.Module):
    """Use stage 3 (P4) by default or no stages for DirectProjection.

    Stages 0, 1, and 2 are the H/2, H/4, and H/8 skip features.
    """

    def __init__(
        self, num_classes=9, hidden_size=768, num_layers=1, nhead=8,
        roi_stages=(3,), roi_mode="topk", roi_size=3, roi_scale=0.35,
        use_peg=False, dropout=0.1, roi_kwargs=None, dim_feedforward=2048,
    ):
        super().__init__()
        config = vit_seg_configs.get_r50_b16_config()
        config.n_classes = num_classes
        config.hidden_size = hidden_size
        config.n_skip = 3
        self.cnn_encoder = ResNetV2(
            block_units=config.resnet.num_layers,
            width_factor=config.resnet.width_factor,
        )
        channels = {0: 64, 1: 256, 2: 512, 3: hidden_size}
        self.roi_formers = nn.ModuleDict()
        for stage in roi_stages:
            self.roi_formers[str(stage)] = ROIFormer(
                d_model=channels[stage],
                nhead=nhead, num_encoder_layers=num_layers, dropout=dropout,
                roi_mode=roi_mode, roi_size=roi_size, roi_scale=roi_scale,
                use_peg=use_peg, roi_kwargs=roi_kwargs, dim_feedforward=dim_feedforward,
            )
        self.proj = nn.Conv2d(1024, hidden_size, 1)
        self.decoder = DecoderCup(config)
        self.segmentation_head = SegmentationHead(
            in_channels=config.decoder_channels[-1],
            out_channels=num_classes, kernel_size=3,
        )

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x, features = self.cnn_encoder(x)
        refined = []
        for index, feature in enumerate(features):
            stage = str(2 - index)
            if stage in self.roi_formers:
                feature = self.roi_formers[stage](feature)
            refined.append(feature)
        x = self.proj(x)
        if "3" in self.roi_formers:
            x = self.roi_formers["3"](x)
        x = self.decoder(x.flatten(2).transpose(1, 2), refined)
        return self.segmentation_head(x)
