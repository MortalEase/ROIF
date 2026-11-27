# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xiangyu Qi
# Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
# Copyright (c) 2024 D-FINE Authors. All Rights Reserved.
"""ROIF and matched attention operators for the DEIM hybrid encoder."""

from importlib.util import module_from_spec, spec_from_file_location
from os import environ
from pathlib import Path
from runpy import run_module
from sys import modules

import torch
from torch import nn
from torch.nn import functional as F

from engine.core import register
from engine.deim.hybrid_encoder import HybridEncoder
from engine.solver import TASKS, DetSolver

from roif import MatchedInteractionBlock


class _ExternalInteraction(nn.Module):
    def __init__(self, transformer, kind):
        super().__init__()
        self.transformer = transformer
        self.kind = kind

    def forward(self, x):
        if self.kind == "bra":
            return self.transformer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.transformer(x)[0]


def _build_comparison(kind, d_model, nhead, args):
    if kind == "bra":
        env_var, source, commit = "ROIF_BIFORMER_ROOT", "ops/bra_legacy.py", "1697bbbe"
        url = "https://github.com/rayleizhu/BiFormer"
        dependencies = "einops"
    elif kind == "dat":
        env_var, source, commit = "ROIF_DAT_ROOT", "models/dat_blocks.py", "32173fc"
        url = "https://github.com/LeapLabTHU/DAT"
        dependencies = "einops timm"
    else:
        raise ValueError(f"Unsupported comparison operator: {kind}")
    root = environ.get(env_var)
    if not root:
        raise ImportError(
            f"Set {env_var} to a local checkout of {url} at {commit} "
            f"and install its Python dependencies with `pip install {dependencies}`."
        )

    path = (Path(root) / source).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{env_var} must point to a checkout containing {source}: {path}")
    module_name = f"_roif_{kind}"
    module = modules.get(module_name)
    if module is None:
        module_spec = spec_from_file_location(module_name, path)
        module = module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except ModuleNotFoundError as error:
            if error.name not in dependencies.split():
                raise
            raise ImportError(f"Install `{dependencies}` for the {kind.upper()} comparison.") from error
        modules[module_name] = module
    elif Path(module.__file__) != path:
        raise RuntimeError(f"Cannot change {env_var} after loading the comparison operator.")
    options = dict(args)
    if kind == "bra":
        options.update(dim=d_model, num_heads=nhead)
        options.setdefault("auto_pad", True)
        operator = module.BiLevelRoutingAttention(**options)
    else:
        options.pop("channel", None)
        options["q_size"] = tuple(options.get("q_size", (20, 20)))
        options.setdefault("n_heads", nhead)
        defaults = dict(
            kv_size=None, n_head_channels=d_model // options["n_heads"],
            n_groups=4, attn_drop=0.0, proj_drop=0.0, stride=1,
            offset_range_factor=4, use_pe=True, dwc_pe=True, no_off=False,
            fixed_pe=False, ksize=3, log_cpb=False,
        )
        operator = module.DAttentionBaseline(**{**defaults, **options})
    return _ExternalInteraction(operator, kind)


@register()
class ROIFHybridEncoder(HybridEncoder):
    """Replace interaction at selected scales while retaining projection and FPN/PAN."""

    def __init__(
        self, in_channels=(512, 1024), feat_strides=(16, 32),
        hidden_dim=128, nhead=8, dim_feedforward=512, dropout=0,
        enc_act="gelu", use_encoder_idx=(1,), num_encoder_layers=1,
        pe_temperature=10000, expansion=0.34, depth_mult=0.5,
        act="silu", eval_spatial_size=None, version="dfine",
        interaction_type="roif", roi_args=None, interaction_args=None,
    ):
        super().__init__(
            in_channels=list(in_channels), feat_strides=list(feat_strides),
            hidden_dim=hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, enc_act=enc_act, use_encoder_idx=list(use_encoder_idx),
            num_encoder_layers=num_encoder_layers, pe_temperature=pe_temperature,
            expansion=expansion, depth_mult=depth_mult, act=act,
            eval_spatial_size=eval_spatial_size, version=version,
        )
        options = roi_args if interaction_args is None else interaction_args
        self.encoder = nn.ModuleList([
            MatchedInteractionBlock(
                d_model=hidden_dim, nhead=nhead, num_layers=num_encoder_layers,
                dim_feedforward=dim_feedforward, dropout=dropout,
                activation=enc_act,
                spec={"type": interaction_type, "args": dict(options or {})},
                transformer_factory=_build_comparison,
            )
            for _ in use_encoder_idx
        ])

    def forward(self, feats):
        proj_feats = [layer(feat) for layer, feat in zip(self.input_proj, feats)]
        if self.num_encoder_layers > 0:
            for index, level in enumerate(self.use_encoder_idx):
                h, w = proj_feats[level].shape[-2:]
                position = self.build_2d_sincos_position_embedding(
                    w, h, self.hidden_dim, self.pe_temperature,
                ).to(proj_feats[level].device)
                proj_feats[level] = self.encoder[index](
                    proj_feats[level], pos_embed=position,
                )
        inner_outs = [proj_feats[-1]]
        for index in range(len(self.in_channels) - 1, 0, -1):
            stage = len(self.in_channels) - 1 - index
            high = self.lateral_convs[stage](inner_outs[0])
            inner_outs[0] = high
            up = F.interpolate(high, scale_factor=2, mode="nearest")
            inner_outs.insert(0, self.fpn_blocks[stage](
                torch.cat([up, proj_feats[index - 1]], dim=1),
            ))
        outs = [inner_outs[0]]
        for index in range(len(self.in_channels) - 1):
            down = self.downsample_convs[index](outs[-1])
            outs.append(self.pan_blocks[index](
                torch.cat([down, inner_outs[index + 1]], dim=1),
            ))
        return outs


class _FlatCosineDetSolver(DetSolver):
    """Initialize optimizer rates before DEIM constructs its flat-cosine scheduler."""

    def train(self):
        super().train()
        if self.cfg.lrsheduler == "flatcosine" and self.lr_scheduler is None:
            for group in self.optimizer.param_groups:
                if "initial_lr" not in group:
                    group["initial_lr"] = group["lr"]
                    if not self.cfg.resume:
                        # The first optimizer update precedes the flat-cosine scheduler step.
                        group["lr"] *= 1.0 / 500


if __name__ == "__main__":
    # Keep DEIM's native CLI even when the upstream parser is inline.
    TASKS["detection"] = _FlatCosineDetSolver
    run_module("train", run_name="__main__")
