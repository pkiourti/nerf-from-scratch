"""Loading posed images.

Two formats are supported:
  * `transforms.json` (Blender synthetic scenes and instant-ngp / COLMAP scenes such as the fox),
  * `tiny_nerf_data.npz` (the 100x100 Lego scene from the original NeRF repo).

Poses are re-centred and re-scaled so that the cameras look at the origin from a mean
distance of `target_radius`. This lets every scene use the same near/far bounds.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image


@dataclass
class Scene:
    images: torch.Tensor  # (N, H, W, 3) float32 in [0, 1]
    poses: torch.Tensor  # (N, 4, 4) camera-to-world
    K: tuple[float, float, float, float]  # fx, fy, cx, cy
    H: int
    W: int
    white_bkgd: bool

    def split(self, val_every: int = 8):
        """Hold out every `val_every`-th view for validation."""
        idx = torch.arange(len(self.images))
        val = idx % val_every == 0
        return self._subset(~val), self._subset(val)

    def _subset(self, mask):
        return Scene(self.images[mask], self.poses[mask], self.K, self.H, self.W, self.white_bkgd)

    @property
    def camera_centers(self) -> torch.Tensor:
        return self.poses[:, :3, 3]


def focus_point(poses: torch.Tensor) -> torch.Tensor:
    """Point closest (least squares) to all camera optical axes."""
    o = poses[:, :3, 3]
    d = -poses[:, :3, 2]
    d = d / d.norm(dim=-1, keepdim=True)
    P = torch.eye(3) - d[:, :, None] * d[:, None, :]  # projectors orthogonal to each axis
    A = P.sum(0)
    b = (P @ o[:, :, None]).sum(0)
    return torch.linalg.solve(A, b).squeeze(-1)


def normalize_poses(poses: torch.Tensor, target_radius: float = 4.0) -> torch.Tensor:
    poses = poses.clone()
    poses[:, :3, 3] -= focus_point(poses)
    scale = target_radius / poses[:, :3, 3].norm(dim=-1).mean()
    poses[:, :3, 3] *= scale
    return poses


def _composite(img: np.ndarray, white_bkgd: bool) -> np.ndarray:
    img = img.astype(np.float32) / 255.0
    if img.shape[-1] == 4:
        rgb, a = img[..., :3], img[..., 3:]
        bg = 1.0 if white_bkgd else 0.0
        img = rgb * a + bg * (1 - a)
    return img[..., :3]


def load_transforms(path: str | Path, downscale: int = 1, white_bkgd: bool = True) -> Scene:
    path = Path(path)
    json_path = path if path.suffix == ".json" else next(
        p for p in (path / "transforms.json", path / "transforms_train.json") if p.exists()
    )
    root = json_path.parent
    meta = json.loads(json_path.read_text())

    images, poses = [], []
    for frame in meta["frames"]:
        fp = root / frame["file_path"]
        if not fp.suffix:
            fp = fp.with_suffix(".png")
        if not fp.exists():  # e.g. instant-ngp's fox lists more frames than it ships
            continue
        img = Image.open(fp)
        W0, H0 = img.size
        if downscale > 1:
            img = img.resize((W0 // downscale, H0 // downscale), Image.LANCZOS)
        images.append(_composite(np.asarray(img), white_bkgd))
        poses.append(np.array(frame["transform_matrix"], dtype=np.float32))

    # Intrinsics: either explicit focal lengths or a horizontal field of view.
    if "fl_x" in meta:
        fx = meta["fl_x"]
        fy = meta.get("fl_y", fx)
    else:
        fx = fy = 0.5 * W0 / math.tan(0.5 * meta["camera_angle_x"])
    cx = meta.get("cx", W0 / 2)
    cy = meta.get("cy", H0 / 2)
    s = 1.0 / downscale
    K = (fx * s, fy * s, cx * s, cy * s)

    images = torch.from_numpy(np.stack(images))
    poses = normalize_poses(torch.from_numpy(np.stack(poses)))
    return Scene(images, poses, K, images.shape[1], images.shape[2], white_bkgd)


def load_npz(path: str | Path, white_bkgd: bool = False) -> Scene:
    data = np.load(path)
    images = torch.from_numpy(data["images"].astype(np.float32))
    poses = normalize_poses(torch.from_numpy(data["poses"].astype(np.float32)))
    f = float(data["focal"])
    H, W = images.shape[1:3]
    return Scene(images, poses, (f, f, W / 2, H / 2), H, W, white_bkgd)


def load_scene(path: str | Path, downscale: int = 1, white_bkgd: bool = False) -> Scene:
    path = Path(path)
    if path.suffix == ".npz":
        return load_npz(path, white_bkgd)
    return load_transforms(path, downscale, white_bkgd)


def save_image(path: str | Path, img: torch.Tensor | np.ndarray):
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    iio.imwrite(path, (np.clip(img, 0, 1) * 255).astype(np.uint8))
