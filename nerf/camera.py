"""Pinhole camera model and ray generation.

Conventions (same as the original NeRF / Blender / OpenGL):
  * camera-to-world matrices `c2w` are 4x4 (or 3x4),
  * in camera space the camera looks down -z, +y is up and +x is right,
  * image pixel (i, j) = (column, row), row 0 at the top of the image.
"""

from __future__ import annotations

import math

import torch


def get_rays(H: int, W: int, K: tuple[float, float, float, float], c2w: torch.Tensor):
    """Generate one ray per pixel.

    Args:
        H, W: image size in pixels.
        K: intrinsics (fx, fy, cx, cy).
        c2w: (3, 4) or (4, 4) camera-to-world matrix.

    Returns:
        rays_o, rays_d: (H, W, 3) ray origins and (unnormalised) directions in world space.
    """
    fx, fy, cx, cy = K
    device = c2w.device
    j, i = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    # Direction through the pixel centre, in camera space (z = -1 plane).
    dirs = torch.stack(
        [(i + 0.5 - cx) / fx, -(j + 0.5 - cy) / fy, -torch.ones_like(i)], dim=-1
    )
    # Rotate into world space: d_world = R @ d_cam.
    rays_d = dirs @ c2w[:3, :3].T
    rays_o = c2w[:3, 3].expand_as(rays_d)
    return rays_o, rays_d


def look_at(eye: torch.Tensor, target: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Build a camera-to-world matrix for a camera at `eye` looking at `target`."""
    z = eye - target  # camera looks down -z, so +z points from target to eye
    z = z / z.norm()
    x = torch.linalg.cross(up, z)
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    c2w = torch.eye(4, dtype=eye.dtype)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def orbit_poses(
    n_frames: int,
    radius: float,
    elevation: float,
    up: torch.Tensor,
    forward: torch.Tensor,
    azimuth_range: tuple[float, float] = (-math.pi, math.pi),
) -> torch.Tensor:
    """Camera path circling the origin, used to render novel views.

    Args:
        radius: distance of the camera to the origin.
        elevation: angle (radians) above the plane orthogonal to `up`.
        up: world up vector.
        forward: unit vector in the horizontal plane that defines azimuth 0.
        azimuth_range: start/end azimuth in radians. A full circle loops; a partial
            arc goes there and back so the video loops smoothly.
    """
    up = up / up.norm()
    a = forward - (forward @ up) * up
    a = a / a.norm()
    b = torch.linalg.cross(up, a)

    lo, hi = azimuth_range
    full_circle = (hi - lo) >= 2 * math.pi - 1e-3
    if full_circle:
        azimuths = torch.linspace(lo, hi, n_frames + 1)[:-1]
    else:
        t = torch.linspace(0, 2 * math.pi, n_frames + 1)[:-1]
        azimuths = lo + (hi - lo) * 0.5 * (1 - torch.cos(t))  # ease in/out, back and forth

    poses = []
    for az in azimuths:
        horiz = math.cos(az) * a + math.sin(az) * b
        eye = radius * (math.cos(elevation) * horiz + math.sin(elevation) * up)
        poses.append(look_at(eye, torch.zeros(3), up))
    return torch.stack(poses)
