"""Differentiable volume rendering.

Along a ray r(t) = o + t d, the expected colour is

    C(r) = sum_i T_i * (1 - exp(-sigma_i * delta_i)) * c_i,   T_i = exp(-sum_{j<i} sigma_j * delta_j)

where delta_i is the distance between consecutive samples. Every step is differentiable,
so the scene representation (voxel grid or MLP) can be fitted by gradient descent on a
photometric loss.

A "field" here is any callable `field(x, d) -> (rgb, sigma)` with x, d of shape (N, 3),
rgb of shape (N, 3) in [0, 1] and sigma of shape (N,) >= 0.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def stratified_samples(
    near: float, far: float, n_samples: int, n_rays: int, perturb: bool, device
) -> torch.Tensor:
    """Sample depths in [near, far]: evenly spaced bins, one uniform random sample per bin."""
    t = torch.linspace(0.0, 1.0, n_samples, device=device)
    z = (near * (1 - t) + far * t).expand(n_rays, n_samples)
    if perturb:
        mids = 0.5 * (z[:, 1:] + z[:, :-1])
        upper = torch.cat([mids, z[:, -1:]], dim=-1)
        lower = torch.cat([z[:, :1], mids], dim=-1)
        z = lower + (upper - lower) * torch.rand_like(z)
    return z


def volume_render(
    rgb: torch.Tensor, sigma: torch.Tensor, z: torch.Tensor, rays_d: torch.Tensor, white_bkgd: bool
) -> dict[str, torch.Tensor]:
    """Composite samples along each ray.

    Args:
        rgb: (R, S, 3), sigma: (R, S), z: (R, S) sample depths, rays_d: (R, 3).
    """
    deltas = z[:, 1:] - z[:, :-1]
    deltas = torch.cat([deltas, torch.full_like(deltas[:, :1], 1e10)], dim=-1)
    deltas = deltas * rays_d.norm(dim=-1, keepdim=True)  # depths -> world distances

    alpha = 1.0 - torch.exp(-sigma * deltas)
    # Transmittance: probability the ray reaches sample i without being absorbed.
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[:, :-1]
    weights = alpha * T

    rgb_map = (weights[..., None] * rgb).sum(dim=-2)
    acc = weights.sum(dim=-1)
    depth = (weights * z).sum(dim=-1)
    if white_bkgd:
        rgb_map = rgb_map + (1.0 - acc[..., None])
    return {"rgb": rgb_map, "depth": depth, "acc": acc, "weights": weights}


def sample_pdf(bins: torch.Tensor, weights: torch.Tensor, n_samples: int, deterministic: bool) -> torch.Tensor:
    """Inverse-transform sampling from the piecewise-constant PDF defined by `weights` over `bins`.

    Used for hierarchical sampling: the fine network gets more samples where the coarse
    network found the surface.
    """
    weights = weights + 1e-5
    pdf = weights / weights.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)  # (R, B)

    if deterministic:
        u = torch.linspace(0.0, 1.0, n_samples, device=bins.device).expand(cdf.shape[0], n_samples)
    else:
        u = torch.rand(cdf.shape[0], n_samples, device=bins.device)
    u = u.contiguous()

    idx = torch.searchsorted(cdf, u, right=True)
    below = (idx - 1).clamp(min=0)
    above = idx.clamp(max=cdf.shape[-1] - 1)

    cdf_lo, cdf_hi = cdf.gather(-1, below), cdf.gather(-1, above)
    bin_lo, bin_hi = bins.gather(-1, below), bins.gather(-1, above)
    denom = cdf_hi - cdf_lo
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_lo) / denom
    return bin_lo + t * (bin_hi - bin_lo)


def _query(field, rays_o, rays_d, z):
    pts = rays_o[:, None, :] + rays_d[:, None, :] * z[..., None]  # (R, S, 3)
    dirs = F.normalize(rays_d, dim=-1)[:, None, :].expand_as(pts)
    rgb, sigma = field(pts.reshape(-1, 3), dirs.reshape(-1, 3))
    return rgb.view(*z.shape, 3), sigma.view(z.shape)


def render_rays(
    coarse,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    n_coarse: int = 64,
    fine=None,
    n_fine: int = 0,
    perturb: bool = True,
    white_bkgd: bool = False,
) -> dict[str, dict[str, torch.Tensor]]:
    """Render a batch of rays with a coarse field and (optionally) a hierarchical fine field."""
    z = stratified_samples(near, far, n_coarse, rays_o.shape[0], perturb, rays_o.device)
    rgb, sigma = _query(coarse, rays_o, rays_d, z)
    out = {"coarse": volume_render(rgb, sigma, z, rays_d, white_bkgd)}

    if fine is not None and n_fine > 0:
        z_mid = 0.5 * (z[:, 1:] + z[:, :-1])
        w = out["coarse"]["weights"][:, 1:-1].detach()
        z_new = sample_pdf(z_mid, w, n_fine, deterministic=not perturb)
        z_all, _ = torch.sort(torch.cat([z, z_new.detach()], dim=-1), dim=-1)
        rgb, sigma = _query(fine, rays_o, rays_d, z_all)
        out["fine"] = volume_render(rgb, sigma, z_all, rays_d, white_bkgd)
    return out


@torch.no_grad()
def render_image(rays_o: torch.Tensor, rays_d: torch.Tensor, chunk: int = 4096, **kwargs) -> dict[str, torch.Tensor]:
    """Render a full (H, W) image in chunks of rays. kwargs are passed to `render_rays`."""
    H, W = rays_o.shape[:2]
    rays_o, rays_d = rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)
    parts: dict[str, list] = {}
    for i in range(0, rays_o.shape[0], chunk):
        out = render_rays(rays_o=rays_o[i : i + chunk], rays_d=rays_d[i : i + chunk], perturb=False, **kwargs)
        best = out.get("fine", out["coarse"])
        for k in ("rgb", "depth", "acc"):
            parts.setdefault(k, []).append(best[k])
    return {k: torch.cat(v).view(H, W, -1).squeeze(-1) for k, v in parts.items()}
