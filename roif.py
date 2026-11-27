# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xiangyu Qi
"""Region-priority interaction and feature reinjection for 2D feature maps."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["ROIFAttention", "ROIFormer", "ROIFormerEncoderLayer", "MatchedInteractionBlock"]


@dataclass
class PatchContext:
    """Source coordinates for reinjecting axis-aligned patches."""

    boxes: Sequence[Dict[str, int]]
    spatial_shape: Tuple[int, int]
    batch_size: int


@dataclass
class AffineContext:
    """Sampling transforms for reinjecting affine patches."""

    theta_left: torch.Tensor
    theta_right: torch.Tensor
    spatial_shape: Tuple[int, int]


class ROIGenerator(nn.Module):
    """Select axis-aligned patches from a spatial response map."""

    def __init__(
        self,
        roi_scale: float = 0.35,
        roi_size: Optional[int] = None,
        roi_tau: float = 0.2,
        smooth_k: int = 5,
    ) -> None:
        super().__init__()
        self.roi_scale = float(roi_scale)
        self.roi_size_fixed = roi_size
        self.roi_tau = float(roi_tau)
        self.smooth_k = smooth_k if smooth_k % 2 == 1 else smooth_k + 1

    def _heatmap(self, x: torch.Tensor) -> torch.Tensor:
        h = (x.pow(2)).mean(dim=1, keepdim=True)
        if self.smooth_k > 1:
            pad = self.smooth_k // 2
            h = F.avg_pool2d(F.pad(h, (pad, pad, pad, pad), mode="reflect"), kernel_size=self.smooth_k, stride=1)
        h_min = h.amin(dim=(-2, -1), keepdim=True)
        h_max = h.amax(dim=(-2, -1), keepdim=True)
        return (h - h_min) / (h_max - h_min + 1e-6)

    def _pick_centers(self, hm_half: torch.Tensor) -> torch.Tensor:
        b, _, h, w = hm_half.shape
        idx = hm_half.reshape(b, -1).argmax(dim=1)
        cy = idx // w
        cx = idx % w

        vmax = hm_half.reshape(b, -1).max(dim=1).values
        centers = []
        for i in range(b):
            if vmax[i] < self.roi_tau:
                centers.append((h // 2, w // 2))
            else:
                centers.append((int(cy[i].item()), int(cx[i].item())))
        return torch.tensor(centers, device=hm_half.device, dtype=torch.long)

    def _roi_size(self, h: int, w: int) -> int:
        if self.roi_size_fixed is not None:
            return self.roi_size_fixed

        base = int(round(self.roi_scale * min(h, w))) if self.roi_scale <= 1.0 else int(round(self.roi_scale))
        size = max(3, min(base, min(h, w)))
        return size if size % 2 != 0 else size + 1

    def _build_boxes(self, centers_left, centers_right, roi_size, width_offset) -> List[Dict[str, int]]:
        span = roi_size
        half = span // 2

        boxes: List[Dict[str, int]] = []
        for batch_idx, (cy, cx) in enumerate(centers_left):
            boxes.append({"batch": batch_idx, "y0": cy - half, "y1": cy - half + span, "x0": cx - half, "x1": cx - half + span})
        for batch_idx, (cy, cx) in enumerate(centers_right):
            boxes.append({"batch": batch_idx, "y0": cy - half, "y1": cy - half + span, "x0": cx + width_offset - half, "x1": cx + width_offset - half + span})
        return boxes

    def sample(self, x: torch.Tensor) -> Tuple[torch.Tensor, PatchContext]:
        b, c, h, w = x.shape
        roi_size = self._roi_size(h, w)
        hm = self._heatmap(x)
        w_half = w // 2
        left = self._pick_centers(hm[:, :, :, :w_half])
        right = self._pick_centers(hm[:, :, :, w_half:])
        boxes = self._build_boxes(left, right, roi_size, w_half)

        # Replicate borders so every patch has the same shape.
        span = roi_size
        pad = span
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")

        patches = []
        for meta in boxes:
            b_idx = meta["batch"]
            y0 = meta["y0"] + pad
            y1 = meta["y1"] + pad
            x0 = meta["x0"] + pad
            x1 = meta["x1"] + pad
            patches.append(x_pad[b_idx:b_idx + 1, :, y0:y1, x0:x1])
        patches_tensor = torch.cat(patches, dim=0)
        context = PatchContext(boxes=boxes, spatial_shape=(h, w), batch_size=b)
        return patches_tensor, context

    def scatter(self, patches: torch.Tensor, context: PatchContext) -> torch.Tensor:
        b = context.batch_size
        h, w = context.spatial_shape
        c = patches.shape[1]
        device = patches.device

        span = patches.shape[2]
        pad = span
        out_pad = torch.zeros(b, c, h + 2*pad, w + 2*pad, device=device, dtype=patches.dtype)
        cnt_pad = torch.zeros(b, 1, h + 2*pad, w + 2*pad, device=device, dtype=patches.dtype)

        for idx, meta in enumerate(context.boxes):
            b_idx = meta["batch"]
            y0 = meta["y0"] + pad
            y1 = meta["y1"] + pad
            x0 = meta["x0"] + pad
            x1 = meta["x1"] + pad

            out_pad[b_idx, :, y0:y1, x0:x1] += patches[idx]
            cnt_pad[b_idx, :, y0:y1, x0:x1] += 1.0

        output = out_pad[:, :, pad:pad+h, pad:pad+w]
        counter = cnt_pad[:, :, pad:pad+h, pad:pad+w]

        return output / counter.clamp_min(1.0)


class SoftAffineGenerator(nn.Module):
    """Sample affine patches using the response map's covariance."""

    def __init__(self, in_channels: int, roi_size: int = 7, roi_scale: float = 0.3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.roi_size = roi_size
        self.roi_scale = float(roi_scale)

    def _compute_covariance_geometry(self, heatmap: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Estimate orientation and scale from response-weighted moments."""
        B, _, H, W = heatmap.shape

        y_grid, x_grid = torch.meshgrid(
            torch.arange(H, device=heatmap.device, dtype=torch.float32),
            torch.arange(W, device=heatmap.device, dtype=torch.float32),
            indexing='ij'
        )

        mass = heatmap.sum(dim=(2, 3), keepdim=True) + 1e-6
        mu_y = (heatmap * y_grid).sum(dim=(2, 3), keepdim=True) / mass
        mu_x = (heatmap * x_grid).sum(dim=(2, 3), keepdim=True) / mass

        y_centered = y_grid - mu_y
        x_centered = x_grid - mu_x

        # Keep per-image denominators aligned with the three moments.
        mass_flat = mass.squeeze()
        mass_flat = mass_flat.unsqueeze(-1)
        u20 = (heatmap * x_centered**2).sum(dim=(2, 3)) / mass_flat
        u02 = (heatmap * y_centered**2).sum(dim=(2, 3)) / mass_flat
        u11 = (heatmap * x_centered * y_centered).sum(dim=(2, 3)) / mass_flat

        u20 = u20.squeeze(-1)
        u02 = u02.squeeze(-1)
        u11 = u11.squeeze(-1)

        # Eigenvalues of the 2D covariance matrix, in descending order.
        delta = torch.sqrt(4 * u11**2 + (u20 - u02)**2 + 1e-6)
        lambda1 = (u20 + u02 + delta) / 2
        lambda2 = (u20 + u02 - delta) / 2
        theta = 0.5 * torch.atan2(2 * u11, u20 - u02)

        # Convert pixel scales to normalized sampling coordinates.
        std_x = torch.sqrt(lambda1.clamp(min=1e-6))
        std_y = torch.sqrt(lambda2.clamp(min=1e-6))
        norm_x = 2.0 / float(max(W - 1, 1))
        norm_y = 2.0 / float(max(H - 1, 1))
        scale_x = std_x * self.roi_scale * norm_x
        scale_y = std_y * self.roi_scale * norm_y

        return theta, scale_y, scale_x

    def _compute_theta_from_geometry(self, center_y: torch.Tensor, center_x: torch.Tensor,
                                      scale_y: torch.Tensor, scale_x: torch.Tensor,
                                      angle: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Construct an affine matrix from the center, scales, and angle."""
        B = angle.shape[0]
        device = angle.device

        # Map pixel coordinates to the normalized sampling domain.
        norm_center_y = 2 * center_y / float(max(h - 1, 1)) - 1
        norm_center_x = 2 * center_x / float(max(w - 1, 1)) - 1

        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)

        theta = torch.zeros(B, 2, 3, device=device, dtype=angle.dtype)
        theta[:, 0, 0] = scale_x * cos_a
        theta[:, 0, 1] = -scale_y * sin_a
        theta[:, 0, 2] = norm_center_x
        theta[:, 1, 0] = scale_x * sin_a
        theta[:, 1, 1] = scale_y * cos_a
        theta[:, 1, 2] = norm_center_y

        return theta

    def sample(self, x: torch.Tensor) -> Tuple[torch.Tensor, AffineContext]:
        """Sample two patches sharing the response map's affine geometry."""
        b, c, h, w = x.shape

        hm = (x.pow(2)).mean(dim=1, keepdim=True)
        h_min = hm.amin(dim=(2, 3), keepdim=True)
        h_max = hm.amax(dim=(2, 3), keepdim=True)
        hm = (hm - h_min) / (h_max - h_min + 1e-6)

        angle, scale_y, scale_x = self._compute_covariance_geometry(hm)

        w_half = w // 2
        hm_left = hm[:, :, :, :w_half]
        hm_right = hm[:, :, :, w_half:]

        hm_left_2d = hm_left.squeeze(1)
        idx_left = hm_left_2d.reshape(b, -1).argmax(dim=1)
        cy_left = idx_left // w_half
        cx_left = idx_left % w_half

        hm_right_2d = hm_right.squeeze(1)
        idx_right = hm_right_2d.reshape(b, -1).argmax(dim=1)
        cy_right = idx_right // w_half
        cx_right = idx_right % w_half + w_half

        theta_left = self._compute_theta_from_geometry(
            cy_left.float(), cx_left.float(),
            scale_y, scale_x, angle,
            h, w
        )
        theta_right = self._compute_theta_from_geometry(
            cy_right.float(), cx_right.float(),
            scale_y, scale_x, angle,
            h, w
        )

        grid_left = F.affine_grid(theta_left, torch.Size((b, c, self.roi_size, self.roi_size)), align_corners=False)
        grid_right = F.affine_grid(theta_right, torch.Size((b, c, self.roi_size, self.roi_size)), align_corners=False)
        roi_left = F.grid_sample(x, grid_left, align_corners=False, mode="bilinear", padding_mode="border")
        roi_right = F.grid_sample(x, grid_right, align_corners=False, mode="bilinear", padding_mode="border")

        patches = torch.cat([roi_left, roi_right], dim=0)
        context = AffineContext(theta_left=theta_left.detach(), theta_right=theta_right.detach(), spatial_shape=(h, w))
        return patches, context

    def scatter(self, patches: torch.Tensor, context: AffineContext) -> torch.Tensor:
        """Reinject and sum the inverse-warped patches."""
        b = context.theta_left.shape[0]
        c = patches.shape[1]
        h, w = context.spatial_shape
        left, right = patches.split(b, dim=0)
        out_left = self._inverse_warp(left, context.theta_left, (b, c, h, w))
        out_right = self._inverse_warp(right, context.theta_right, (b, c, h, w))
        return out_left + out_right

    def _inverse_warp(self, patch: torch.Tensor, theta: torch.Tensor, out_shape: Tuple[int, int, int, int]) -> torch.Tensor:
        """Map a patch back to the source feature grid."""
        b, c, h, w = out_shape
        theta_ex = torch.zeros(b, 3, 3, device=patch.device, dtype=patch.dtype)
        theta_ex[:, :2, :] = theta
        theta_ex[:, 2, 2] = 1
        linear = theta_ex[:, :2, :2]
        det = linear[:, 0, 0] * linear[:, 1, 1] - linear[:, 0, 1] * linear[:, 1, 0]
        bad_mask = det.abs() < 1e-6
        if bool(torch.any(bad_mask)):
            # Perturb only near-singular transforms.
            theta_ex = theta_ex.clone()
            theta_ex[bad_mask, 0, 0] += 1e-4
            theta_ex[bad_mask, 1, 1] += 1e-4
        try:
            theta_inv = torch.inverse(theta_ex)[:, :2, :]
        except RuntimeError:
            # Use a pseudoinverse if direct inversion fails.
            theta_inv = torch.linalg.pinv(theta_ex)[:, :2, :]
        grid = F.affine_grid(theta_inv, torch.Size(out_shape), align_corners=False)
        return F.grid_sample(patch, grid, align_corners=False, mode="bilinear", padding_mode="zeros")


class TopKGenerator(nn.Module):
    """Sample patches around selected centers using energy, gradients, or random selection."""

    def __init__(self, in_channels: int, roi_size: int = 7, k: int = 1, mode: str = "topk") -> None:
        super().__init__()
        self.in_channels = in_channels
        self.roi_size = roi_size
        self.k = int(k)
        self.mode = mode

    def _heatmap(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "gradient":
            dx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
            dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
            hm = (dx.abs() + dy.abs()).mean(dim=1, keepdim=True)
        else:
            hm = (x.pow(2)).mean(dim=1, keepdim=True)
        h_min = hm.amin(dim=(-2, -1), keepdim=True)
        h_max = hm.amax(dim=(-2, -1), keepdim=True)
        return (hm - h_min) / (h_max - h_min + 1e-6)

    def _select_indices(self, heatmap: torch.Tensor) -> torch.Tensor:
        b, _, h, w = heatmap.shape
        total = h * w
        if self.mode == "random":
            return torch.randint(total, (b, self.k), device=heatmap.device)
        hm_flat = heatmap.view(b, -1)
        _, indices = torch.topk(hm_flat, self.k, dim=1)
        return indices

    def sample(self, x: torch.Tensor) -> Tuple[torch.Tensor, PatchContext]:
        """Select centers and extract the corresponding patches."""
        b, c, h, w = x.shape
        hm_norm = self._heatmap(x)
        indices = self._select_indices(hm_norm)

        cy = indices // w
        cx = indices % w

        span = self.roi_size
        half = span // 2

        boxes: List[Dict[str, int]] = []
        for i in range(b):
            for j in range(self.k):
                y = cy[i, j].item()
                x_coord = cx[i, j].item()
                boxes.append({
                    "batch": i,
                    "y0": y - half,
                    "y1": y - half + span,
                    "x0": x_coord - half,
                    "x1": x_coord - half + span
                })

        pad = span
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")

        patches = []
        for meta in boxes:
            b_idx = meta["batch"]
            y0 = meta["y0"] + pad
            y1 = meta["y1"] + pad
            x0 = meta["x0"] + pad
            x1 = meta["x1"] + pad
            patches.append(x_pad[b_idx:b_idx + 1, :, y0:y1, x0:x1])

        patches_tensor = torch.cat(patches, dim=0)
        context = PatchContext(boxes=boxes, spatial_shape=(h, w), batch_size=b)
        return patches_tensor, context

    def scatter(self, patches: torch.Tensor, context: PatchContext) -> torch.Tensor:
        """Reinject patches and average overlapping updates."""
        b = context.batch_size
        h, w = context.spatial_shape
        c = patches.shape[1]
        device = patches.device

        span = self.roi_size
        pad = span

        out_pad = torch.zeros(b, c, h + 2*pad, w + 2*pad, device=device, dtype=patches.dtype)
        cnt_pad = torch.zeros(b, 1, h + 2*pad, w + 2*pad, device=device, dtype=patches.dtype)

        for idx, meta in enumerate(context.boxes):
            b_idx = meta["batch"]
            y0 = meta["y0"] + pad
            y1 = meta["y1"] + pad
            x0 = meta["x0"] + pad
            x1 = meta["x1"] + pad

            out_pad[b_idx, :, y0:y1, x0:x1] += patches[idx]
            cnt_pad[b_idx, :, y0:y1, x0:x1] += 1.0

        output = out_pad[:, :, pad:pad+h, pad:pad+w]
        counter = cnt_pad[:, :, pad:pad+h, pad:pad+w]

        return output / counter.clamp_min(1.0)


class FixedBilateralGenerator(TopKGenerator):
    """Choose the geometric center of each half of the feature map."""

    def _select_indices(self, heatmap: torch.Tensor) -> torch.Tensor:
        b, _, h, w = heatmap.shape
        centers = torch.tensor(
            [(h // 2) * w + w // 4, (h // 2) * w + 3 * w // 4],
            dtype=torch.long, device=heatmap.device,
        )
        return centers.unsqueeze(0).expand(b, -1)


class UniformWindowGenerator(nn.Module):
    """Cover the feature map with fixed windows on a regular grid."""

    def __init__(self, in_channels: int, roi_size: int = 7) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.roi_size = int(roi_size)
        if self.roi_size <= 0:
            raise ValueError("Uniform window size must be a positive integer.")

    def _centers(self, h: int, w: int) -> list[tuple[int, int]]:
        rows = max(1, math.ceil(h / self.roi_size))
        cols = max(1, math.ceil(w / self.roi_size))
        ys = [self.roi_size // 2 + i * self.roi_size for i in range(rows)]
        xs = [self.roi_size // 2 + i * self.roi_size for i in range(cols)]
        return [(int(y), int(x)) for y in ys for x in xs]

    def sample(self, x: torch.Tensor) -> tuple[torch.Tensor, PatchContext]:
        b, _, h, w = x.shape
        span = self.roi_size
        half = span // 2
        pad = span
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        boxes: list[dict[str, int]] = []
        patches = []
        for batch_idx in range(b):
            for cy, cx in self._centers(h, w):
                y0, x0 = cy - half, cx - half
                boxes.append({
                    "batch": batch_idx, "y0": y0, "y1": y0 + span,
                    "x0": x0, "x1": x0 + span,
                })
                patches.append(x_pad[
                    batch_idx:batch_idx + 1, :,
                    y0 + pad:y0 + pad + span, x0 + pad:x0 + pad + span,
                ])
        context = PatchContext(boxes=boxes, spatial_shape=(h, w), batch_size=b)
        return torch.cat(patches, dim=0), context

    def scatter(self, patches: torch.Tensor, context: PatchContext) -> torch.Tensor:
        b, c = context.batch_size, patches.shape[1]
        h, w = context.spatial_shape
        span = self.roi_size
        pad = span
        out = patches.new_zeros(b, c, h + 2 * pad, w + 2 * pad)
        count = patches.new_zeros(b, 1, h + 2 * pad, w + 2 * pad)
        for idx, box in enumerate(context.boxes):
            batch_idx = box["batch"]
            y0, x0 = box["y0"] + pad, box["x0"] + pad
            out[batch_idx, :, y0:y0 + span, x0:x0 + span] += patches[idx]
            count[batch_idx, :, y0:y0 + span, x0:x0 + span] += 1
        return (out / count.clamp_min(1))[:, :, pad:pad + h, pad:pad + w]


class ROIFAttention(nn.Module):
    """Extract patches, apply local interaction, and reinject updates into BCHW features."""

    def __init__(
        self, in_channels: int, attn_dim: int = 64, num_heads: int = 4,
        roi_mode: str = "heatmap", roi_size: int = 7, roi_scale: float = 0.35,
        use_peg: bool = False, dropout: float = 0.0,
        interaction_mode: str = "encoder", **roi_kwargs,
    ) -> None:
        super().__init__()
        if interaction_mode not in {"encoder", "scatter_only"}:
            raise ValueError("interaction_mode must be 'encoder' or 'scatter_only'.")
        self.in_channels = in_channels
        self.interaction_mode = interaction_mode
        self.in_proj = nn.Conv2d(in_channels, attn_dim, 1, bias=False)
        self.out_proj = nn.Conv2d(attn_dim, in_channels, 1, bias=False)
        self.use_peg = use_peg
        if use_peg:
            self.peg = nn.Conv2d(attn_dim, attn_dim, 3, padding=1, groups=attn_dim)
        # Each region is an independent sequence of spatial tokens.
        self.attention = nn.MultiheadAttention(attn_dim, num_heads, batch_first=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        k = int(roi_kwargs.pop("topk_k", 2))
        if roi_mode in {"topk", "random", "gradient"}:
            self.generator = TopKGenerator(in_channels, roi_size, k, mode=roi_mode)
        elif roi_mode == "fixed_bilateral":
            if k != 2:
                raise ValueError("Fixed bilateral selection requires topk_k=2.")
            self.generator = FixedBilateralGenerator(in_channels, roi_size, k=2)
        elif roi_mode == "uniform_window":
            self.generator = UniformWindowGenerator(in_channels, roi_size)
        elif roi_mode == "soft_affine":
            self.generator = SoftAffineGenerator(in_channels, roi_size, roi_scale)
        elif roi_mode == "heatmap":
            self.generator = ROIGenerator(
                roi_scale=roi_scale, roi_size=roi_size,
                roi_tau=roi_kwargs.pop("roi_tau", 0.2),
                smooth_k=roi_kwargs.pop("smooth_k", 5),
            )
        else:
            raise ValueError(f"Unsupported ROI mode: {roi_mode!r}.")
        if roi_kwargs:
            raise TypeError(f"Unexpected ROI arguments: {', '.join(sorted(roi_kwargs))}.")

    def forward(self, x: torch.Tensor, *, return_delta: bool = False) -> torch.Tensor:
        patches, context = self.generator.sample(x)
        out = self.in_proj(patches)
        if self.interaction_mode == "encoder":
            if self.use_peg:
                out = self.peg(out)
            seq = out.flatten(2).transpose(1, 2)
            seq, _ = self.attention(seq, seq, seq)
            out = seq.transpose(1, 2).reshape_as(out)
        out = self.out_proj(out)
        delta = self.dropout(self.generator.scatter(out, context))
        return delta if return_delta else x + delta


class ROIFormerEncoderLayer(nn.Module):
    """Apply regional interaction, normalization, and a feed-forward network."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
        roi_mode: str = "heatmap",
        roi_size: int = 7,
        roi_scale: float = 0.35,
        use_peg: bool = False,
        interaction_mode: str = "encoder",
        roi_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.normalize_before = normalize_before
        self.d_model = d_model
        roi_options = dict(roi_kwargs or {})

        self.self_attn = ROIFAttention(
            in_channels=d_model,
            attn_dim=d_model,
            num_heads=nhead,
            roi_mode=roi_mode,
            roi_size=roi_size,
            roi_scale=roi_scale,
            use_peg=use_peg,
            dropout=dropout,
            interaction_mode=interaction_mode,
            **roi_options,
        )

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)

        if activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "silu":
            self.activation = nn.SiLU(inplace=True)
        else:
            self.activation = nn.ReLU(inplace=True)

    def forward(self, src: torch.Tensor, size=None) -> torch.Tensor:
        b, c, h, w = src.shape
        if size is not None:
            h, w = size

        residual = src
        if self.normalize_before:
            src_seq = src.flatten(2).transpose(1, 2)
            src_seq = self.norm1(src_seq)
            src = src_seq.transpose(1, 2).view(b, c, h, w)

        update = self.self_attn(src, return_delta=True)
        src = residual + self.dropout1(update)

        if not self.normalize_before:
            src_seq = src.flatten(2).transpose(1, 2)
            src_seq = self.norm1(src_seq)
            src = src_seq.transpose(1, 2).view(b, c, h, w)

        residual = src
        src_seq = src.flatten(2).transpose(1, 2)
        if self.normalize_before:
            src_seq = self.norm2(src_seq)
            src = src_seq.transpose(1, 2).view(b, c, h, w)

        src_seq = self.linear2(self.ffn_dropout(self.activation(self.linear1(src_seq))))
        src = src_seq.transpose(1, 2).view(b, c, h, w)

        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src_seq = src.flatten(2).transpose(1, 2)
            src_seq = self.norm2(src_seq)
            src = src_seq.transpose(1, 2).view(b, c, h, w)

        return src


class ROIFormer(nn.Module):
    """Stack ROIFormer encoder layers."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 4,
        num_encoder_layers: int = 1,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
        roi_mode: str = "heatmap",
        roi_size: int = 7,
        roi_scale: float = 0.35,
        use_peg: bool = False,
        interaction_mode: str = "encoder",
        roi_kwargs: Optional[dict] = None,
    ) -> None:
        super().__init__()
        encoder_layer = ROIFormerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            normalize_before=normalize_before,
            roi_mode=roi_mode,
            roi_size=roi_size,
            roi_scale=roi_scale,
            use_peg=use_peg,
            interaction_mode=interaction_mode,
            roi_kwargs=roi_kwargs,
        )
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_encoder_layers)])
        self.num_layers = num_encoder_layers

    def forward(self, src: torch.Tensor, size=None) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, size=size)
        return output


class MatchedROIInteraction(nn.Module):
    """Return the regional update for a matched interaction block."""

    def __init__(self, channels: int, nhead: int, dropout: float, args: dict) -> None:
        super().__init__()
        options = dict(args)
        roi_mode = options.pop("roi_mode", "topk")
        attn_dim = options.pop("attn_dim", channels)
        if isinstance(attn_dim, bool) or not isinstance(attn_dim, int) or attn_dim <= 0 or attn_dim % nhead:
            raise ValueError("attn_dim must be a positive integer divisible by nhead.")
        self.roi = ROIFAttention(
            in_channels=channels, attn_dim=attn_dim, num_heads=nhead,
            roi_mode=roi_mode,
            dropout=dropout, **options,
        )

    def _sample_position(
        self, position: torch.Tensor, patches: torch.Tensor, context: Any,
    ) -> torch.Tensor:
        """Sample positional features using the same regions as the input."""
        if isinstance(context, AffineContext):
            b = context.theta_left.shape[0]
            shape = (b, position.shape[1], patches.shape[2], patches.shape[3])
            return torch.cat([
                F.grid_sample(
                    position, F.affine_grid(theta, shape, align_corners=False),
                    align_corners=False, mode="bilinear", padding_mode="border",
                )
                for theta in (context.theta_left, context.theta_right)
            ])
        pad = patches.shape[2]
        padded = F.pad(position, (pad, pad, pad, pad), mode="replicate")
        return torch.cat([
            padded[box["batch"]:box["batch"] + 1, :,
                   box["y0"] + pad:box["y1"] + pad,
                   box["x0"] + pad:box["x1"] + pad]
            for box in context.boxes
        ])

    def forward(self, x: torch.Tensor, pos_embed: Optional[torch.Tensor] = None) -> torch.Tensor:
        patches, context = self.roi.generator.sample(x)
        projected = self.roi.in_proj(patches)
        if self.roi.interaction_mode == "scatter_only":
            return self.roi.generator.scatter(self.roi.out_proj(projected), context)
        if self.roi.use_peg:
            projected = self.roi.peg(projected)
        seq = projected.flatten(2).transpose(1, 2)
        q = k = seq
        if pos_embed is not None:
            position = pos_embed.transpose(1, 2).reshape(
                1, x.shape[1], *x.shape[-2:],
            ).expand(x.shape[0], -1, -1, -1)
            position = self.roi.in_proj(self._sample_position(position, patches, context))
            q = k = seq + position.flatten(2).transpose(1, 2)
        out, _ = self.roi.attention(q, k, seq)
        out = out.transpose(1, 2).reshape_as(projected)
        return self.roi.generator.scatter(self.roi.out_proj(out), context)


class MatchedInteractionLayer(nn.Module):
    """Share residual, normalization, and feed-forward layers across operators."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int,
        dropout: float, activation: str, spec: Dict[str, Any],
        transformer_factory: Optional[Callable[[str, int, int, Dict[str, Any]], nn.Module]] = None,
    ) -> None:
        super().__init__()
        kind = str(spec.get("type", "mha")).lower()
        args = dict(spec.get("args") or {})
        self.kind = kind
        if kind == "mha":
            self.self_attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True,
            )
        elif kind == "roif":
            self.self_attn = MatchedROIInteraction(d_model, nhead, dropout, args)
        elif kind in {"bra", "dat"}:
            if transformer_factory is None:
                raise ValueError(f"{kind.upper()} requires an external interaction factory.")
            self.self_attn = transformer_factory(kind, d_model, nhead, args)
        else:
            raise ValueError(f"Unsupported interaction operator: {kind!r}.")

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        if activation not in {"gelu", "relu"}:
            raise ValueError(f"Unsupported activation: {activation!r}.")
        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU(inplace=True)

    def _delta(self, src: torch.Tensor, pos_embed: Optional[torch.Tensor]) -> torch.Tensor:
        if self.kind == "roif":
            return self.self_attn(src, pos_embed=pos_embed)
        return self.self_attn(src)

    def forward(self, src: torch.Tensor, pos_embed: Optional[torch.Tensor] = None) -> torch.Tensor:
        seq = src.flatten(2).transpose(1, 2)
        residual = seq
        if self.kind == "mha":
            q = k = seq if pos_embed is None else seq + pos_embed
            delta, _ = self.self_attn(q, k, seq)
        else:
            delta = self._delta(src, pos_embed).flatten(2).transpose(1, 2)
        seq = self.norm1(residual + self.dropout1(delta))
        residual = seq
        seq = self.linear2(self.dropout(self.activation(self.linear1(seq))))
        seq = self.norm2(residual + self.dropout2(seq))
        return seq.transpose(1, 2).reshape_as(src).contiguous()


class MatchedInteractionBlock(nn.Module):
    """Stack one or more matched interaction layers."""

    def __init__(
        self, d_model: int, nhead: int, num_layers: int,
        dim_feedforward: int, dropout: float, activation: str, spec: Dict[str, Any],
        transformer_factory: Optional[Callable[[str, int, int, Dict[str, Any]], nn.Module]] = None,
    ) -> None:
        super().__init__()
        layer = MatchedInteractionLayer(
            d_model, nhead, dim_feedforward, dropout, activation, spec, transformer_factory,
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(self, src: torch.Tensor, pos_embed: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            src = layer(src, pos_embed=pos_embed)
        return src
