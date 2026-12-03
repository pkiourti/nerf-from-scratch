from __future__ import annotations

from pathlib import Path

import torch

from .models import build_model


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def psnr(mse: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse)


def load_checkpoint(path: str | Path, device: torch.device):
    """Returns (coarse, fine, cfg, meta). `fine` is None for single-model runs."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    coarse = build_model(cfg["model"], **cfg).to(device).eval()
    coarse.load_state_dict(ckpt["coarse"])
    fine = None
    if ckpt.get("fine") is not None:
        fine = build_model(cfg["model"], **cfg).to(device).eval()
        fine.load_state_dict(ckpt["fine"])
    return coarse, fine, cfg, ckpt["meta"]


def render_kwargs(coarse, fine, cfg, meta) -> dict:
    return dict(
        coarse=coarse,
        fine=fine,
        near=cfg["near"],
        far=cfg["far"],
        n_coarse=cfg["n_coarse"],
        n_fine=cfg["n_fine"] if fine is not None else 0,
        white_bkgd=meta["white_bkgd"],
    )
