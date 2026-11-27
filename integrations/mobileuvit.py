# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xiangyu Qi
"""Replace the MobileUViT P4 bottleneck using the U-Bench host."""

from functools import partial

import torch
from torch import nn

from Hybrid.MobileUViT.MobileUViT import Embeddings, LGLBlock, conv_block, up_conv

from roif import ROIFormer


class MobileUViTROIF(nn.Module):
    """Use the MobileUViT-L host or zero ROI layers for DirectBottleneck."""

    def __init__(
        self, input_channel=3, num_classes=1, dims=(32, 64, 128, 256),
        depths=(1, 1, 3, 3, 4), kernels=(3, 3, 7), embed_dim=512,
        roi_layers=1, roi_nhead=8, roi_args=None,
    ):
        super().__init__()
        self.patch_embeddings = Embeddings(
            inch=input_channel, dims=list(dims), depths=list(depths),
            kernels=list(kernels),
        )
        self.adaptive_lgl_bottleneck = nn.ModuleList([
            LGLBlock(
                dim=dims[2], num_heads=embed_dim // 64, mlp_ratio=4.,
                qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                drop_path=0.1, norm_layer=partial(nn.LayerNorm, eps=1e-6),
                sr_ratio=2,
            )
            for _ in range(depths[3])
        ])
        if roi_layers < 0:
            raise ValueError("roi_layers must be non-negative.")
        if roi_layers == 0:
            self.roi_bottleneck = nn.Identity()
        else:
            options = {
                "roi_mode": "heatmap",
                "roi_size": 5,
                "use_peg": True,
                "dim_feedforward": 1024,
            }
            options.update(roi_args or {})
            self.roi_bottleneck = ROIFormer(
                d_model=dims[3], nhead=roi_nhead, num_encoder_layers=roi_layers,
                **options,
            )
        self.down = nn.MaxPool2d(2, 2)
        self.expend_dims = conv_block(ch_in=dims[2], ch_out=dims[3])
        self.reduce_dims = conv_block(ch_in=dims[3], ch_out=dims[2])
        self.Up_conv4 = conv_block(ch_in=dims[2] * 2, ch_out=dims[2])
        self.Up3 = up_conv(ch_in=dims[2], ch_out=dims[1])
        self.Up_conv3 = conv_block(ch_in=dims[1] * 2, ch_out=dims[1])
        self.Up2 = up_conv(ch_in=dims[1], ch_out=dims[0])
        self.Up_conv2 = conv_block(ch_in=dims[0] * 2, ch_out=dims[0])
        self.Up1 = up_conv(ch_in=dims[0], ch_out=dims[0])
        self.head = nn.Conv2d(dims[0], num_classes, 1)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x, skip = self.patch_embeddings(x)
        x = self.down(x)
        for block in self.adaptive_lgl_bottleneck:
            x = block(x)
        x = self.expend_dims(x)
        x = self.reduce_dims(self.roi_bottleneck(x))
        x = self.Up_conv4(torch.cat([x, self.down(skip[2])], dim=1))
        x = self.Up_conv3(torch.cat([self.Up3(x), self.down(skip[1])], dim=1))
        x = self.Up_conv2(torch.cat([self.Up2(x), self.down(skip[0])], dim=1))
        return self.head(self.Up1(x))
