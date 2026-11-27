# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xiangyu Qi
"""Replace the P5 C2PSA block in YOLO26n with ROIF."""

from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer

from roif import ROIFormer


class YOLOP5ROIF(nn.Module):
    """Apply ROIFormer between the input and output channel projections."""

    def __init__(self, channels, d_model=48, nhead=4, roi_size=7, use_peg=False):
        super().__init__()
        self._proj_in = (
            nn.Conv2d(channels, d_model, 1) if channels != d_model else None
        )
        self._proj_out = (
            nn.Conv2d(d_model, channels, 1) if channels != d_model else None
        )
        self._bridge = ROIFormer(
            d_model=d_model, nhead=nhead, num_encoder_layers=1,
            roi_mode="topk", roi_size=roi_size, roi_scale=0.35,
            use_peg=use_peg,
            roi_kwargs={"topk_k": 2},
        )

    def forward(self, x):
        if self._proj_in is not None:
            x = self._proj_in(x)
        x = self._bridge(x)
        return self._proj_out(x) if self._proj_out is not None else x


def replace_p5(model, **roi_args):
    """Replace the single C2PSA block in an Ultralytics detection model."""
    matches = [
        index for index, layer in enumerate(model.model)
        if type(layer).__name__ == "C2PSA"
    ]
    if len(matches) != 1:
        raise ValueError("The model must contain exactly one P5 C2PSA block.")
    index = matches[0]
    original = model.model[index]
    channels = original.cv1.conv.in_channels
    replacement = YOLOP5ROIF(channels, **roi_args)
    parameter = next(original.parameters())
    replacement.to(device=parameter.device, dtype=parameter.dtype)
    replacement.train(original.training)
    for name in ("i", "f"):
        setattr(replacement, name, getattr(original, name))
    replacement.type = "YOLOP5ROIF"
    replacement.np = sum(parameter.numel() for parameter in replacement.parameters())
    model.model[index] = replacement
    return model


class ROIFTrainer(DetectionTrainer):
    """Replace the P5 block before the optimizer is created."""

    roi_args = {"d_model": 48, "nhead": 4, "roi_size": 7, "use_peg": False}

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.args.resume:
            raise ValueError("Checkpoint resume is not supported by ROIFTrainer; initialize from base weights.")
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        return replace_p5(model, **self.roi_args)
