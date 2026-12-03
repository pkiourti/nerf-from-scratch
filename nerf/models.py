"""Scene representations: an explicit voxel grid and the NeRF MLP.

Both are "fields": `field(x, d) -> (rgb, sigma)`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelGrid(nn.Module):
    """Explicit RGB + density grid, trilinearly interpolated.

    The simplest differentiable scene representation: every voxel stores 4 learnable
    numbers. It has no view dependence and its resolution caps the level of detail,
    which motivates the NeRF MLP below.
    """

    def __init__(self, resolution: int = 128, bound: float = 1.5):
        super().__init__()
        self.bound = bound
        self.grid = nn.Parameter(torch.zeros(1, 4, resolution, resolution, resolution))

    def forward(self, x: torch.Tensor, d: torch.Tensor | None = None):
        g = (x / self.bound).view(1, -1, 1, 1, 3)  # grid_sample wants coords in [-1, 1]
        feats = F.grid_sample(self.grid, g, mode="bilinear", align_corners=True)
        feats = feats.view(4, -1).T  # (N, 4)
        inside = (x.abs() <= self.bound).all(dim=-1).float()
        sigma = F.softplus(feats[:, 0] - 1.0) * inside
        rgb = torch.sigmoid(feats[:, 1:])
        return rgb, sigma


class PositionalEncoding(nn.Module):
    """gamma(p) = (p, sin(2^0 p), cos(2^0 p), ..., sin(2^{L-1} p), cos(2^{L-1} p)).

    MLPs are biased towards low-frequency functions; mapping inputs to sinusoids of
    increasing frequency lets the network represent fine detail.
    """

    def __init__(self, n_freqs: int, include_input: bool = True):
        super().__init__()
        self.include_input = include_input
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freqs, dtype=torch.float32))
        self.out_dim = 3 * (int(include_input) + 2 * n_freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x[..., None, :] * self.freqs[:, None]  # (N, L, 3)
        enc = torch.cat([torch.sin(xf), torch.cos(xf)], dim=-1).flatten(-2)
        return torch.cat([x, enc], dim=-1) if self.include_input else enc


class NeRF(nn.Module):
    """The MLP from Mildenhall et al. (2020).

    Density depends on position only; colour depends on position and viewing direction,
    which lets the model capture view-dependent effects such as specular highlights.
    """

    def __init__(self, depth: int = 8, width: int = 256, skips=(4,), n_freqs_xyz: int = 10, n_freqs_dir: int = 4):
        super().__init__()
        self.enc_x = PositionalEncoding(n_freqs_xyz)
        self.enc_d = PositionalEncoding(n_freqs_dir)
        self.skips = set(skips)

        layers, in_dim = [], self.enc_x.out_dim
        for i in range(depth):
            if i in self.skips:
                in_dim += self.enc_x.out_dim
            layers.append(nn.Linear(in_dim, width))
            in_dim = width
        self.layers = nn.ModuleList(layers)

        self.sigma_head = nn.Linear(width, 1)
        self.feature = nn.Linear(width, width)
        self.dir_layer = nn.Linear(width + self.enc_d.out_dim, width // 2)
        self.rgb_head = nn.Linear(width // 2, 3)

    def forward(self, x: torch.Tensor, d: torch.Tensor):
        ex = self.enc_x(x)
        h = ex
        for i, layer in enumerate(self.layers):
            if i in self.skips:
                h = torch.cat([h, ex], dim=-1)  # skip connection re-injects the input
            h = F.relu(layer(h))
        sigma = F.relu(self.sigma_head(h)).squeeze(-1)
        h = torch.cat([self.feature(h), self.enc_d(d)], dim=-1)
        h = F.relu(self.dir_layer(h))
        rgb = torch.sigmoid(self.rgb_head(h))
        return rgb, sigma


def build_model(kind: str, **kw) -> nn.Module:
    if kind == "nerf":
        return NeRF(**{k: v for k, v in kw.items() if k in ("depth", "width", "n_freqs_xyz", "n_freqs_dir")})
    if kind == "voxels":
        return VoxelGrid(**{k: v for k, v in kw.items() if k in ("resolution", "bound")})
    raise ValueError(f"unknown model {kind!r}")
