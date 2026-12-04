"""Novel view synthesis: render a trained model along a camera path that orbits the scene.

    python -m nerf.render_views --ckpt runs/lego/checkpoint.pt --frames 120
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from tqdm import tqdm

from .camera import get_rays, orbit_poses
from .rendering import render_image
from .utils import get_device, load_checkpoint, render_kwargs


def camera_path(
    train_poses: torch.Tensor, n_frames: int, scale: float = 1.0, elevation_deg: float | None = None, min_elevation_deg: float = 25.0
) -> torch.Tensor:
    """Orbit at the training cameras' mean distance and elevation, spanning their azimuths.

    The elevation is at least `min_elevation_deg` (looking slightly down at the scene reads better than
    a side-on view when cameras surround the object from all sides), unless `elevation_deg` is given.
    """
    centers = train_poses[:, :3, 3]
    up = train_poses[:, :3, 1].mean(0)  # average camera "up" axis
    up = up / up.norm()
    radius = centers.norm(dim=-1).mean().item() * scale
    elevation = torch.asin((centers @ up) / centers.norm(dim=-1)).mean().item()
    if elevation_deg is not None:
        elevation = math.radians(elevation_deg)
    else:
        elevation = max(elevation, math.radians(min_elevation_deg))

    horiz = centers - (centers @ up)[:, None] * up
    mean_dir = horiz.mean(0)
    if mean_dir.norm() < 0.3 * horiz.norm(dim=-1).mean():
        # Cameras all around the object: full circle.
        forward = horiz[0]
        return orbit_poses(n_frames, radius, elevation, up, forward)
    # Cameras on one side (e.g. a handheld capture): sweep across their azimuth range.
    forward = mean_dir / mean_dir.norm()
    side = torch.linalg.cross(up, forward)
    az = torch.atan2(horiz @ side, horiz @ forward)
    return orbit_poses(n_frames, radius, elevation, up, forward, (az.min().item(), az.max().item()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--radius_scale", type=float, default=1.0, help="move the camera closer (<1) or further (>1)")
    p.add_argument("--elevation", type=float, default=None, help="camera elevation in degrees (default: auto, >= 25)")
    p.add_argument("--out", default=None, help="default: <run>/video.mp4")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = get_device(args.device)
    coarse, fine, cfg, meta = load_checkpoint(args.ckpt, device)
    kw = render_kwargs(coarse, fine, cfg, meta)
    poses = camera_path(meta["poses"].cpu(), args.frames, args.radius_scale, args.elevation)

    rgb_frames, depth_frames = [], []
    for c2w in tqdm(poses):
        o, d = get_rays(meta["H"], meta["W"], meta["K"], c2w.to(device))
        r = render_image(o, d, **kw)
        rgb_frames.append((r["rgb"].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        depth = ((r["depth"] - cfg["near"]) / (cfg["far"] - cfg["near"])).clamp(0, 1)
        depth_frames.append((depth.cpu().numpy() * 255).astype(np.uint8))

    out = Path(args.out) if args.out else Path(args.ckpt).parent / "video.mp4"
    H2, W2 = meta["H"] // 2 * 2, meta["W"] // 2 * 2  # H.264 / yuv420p needs even sizes
    iio.imwrite(out, np.stack(rgb_frames)[:, :H2, :W2], fps=args.fps, macro_block_size=1)
    iio.imwrite(
        out.with_name(out.stem + "_depth.mp4"), np.stack(depth_frames)[:, :H2, :W2], fps=args.fps, macro_block_size=1
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
