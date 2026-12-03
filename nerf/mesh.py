"""Extract a coloured triangle mesh from a trained density field.

1. Sample the density on a regular 3D grid.
2. Run marching cubes on that grid at a density threshold -> triangle mesh.
3. Colour each vertex, with one of two methods:
     * `--color nerf`:    ask the radiance field for the colour seen when looking at the
                          vertex along its inward normal,
     * `--color project`: project the vertex into the training images and average the
                          pixel colours of the cameras that face it.

    python -m nerf.mesh --ckpt runs/lego/checkpoint.pt --threshold 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from skimage import measure

from .dataset import load_scene
from .utils import get_device, load_checkpoint


@torch.no_grad()
def density_grid(field, bound: float, res: int, device, chunk: int = 2**18) -> np.ndarray:
    xs = torch.linspace(-bound, bound, res, device=device)
    pts = torch.stack(torch.meshgrid(xs, xs, xs, indexing="ij"), dim=-1).reshape(-1, 3)
    dirs = torch.zeros_like(pts[:chunk])
    dirs[:, 2] = 1.0
    sig = [field(pts[i : i + chunk], dirs[: len(pts[i : i + chunk])])[1] for i in range(0, len(pts), chunk)]
    return torch.cat(sig).view(res, res, res).cpu().numpy()


@torch.no_grad()
def colour_from_field(field, verts, normals, device, chunk=2**16) -> np.ndarray:
    v = torch.from_numpy(verts).float().to(device)
    n = torch.from_numpy(normals).float().to(device)
    cols = [field(v[i : i + chunk], -n[i : i + chunk])[0] for i in range(0, len(v), chunk)]
    return torch.cat(cols).cpu().numpy()


def colour_from_images(scene, verts, normals) -> np.ndarray:
    """Average the colour of each vertex over the training views that see its front side.

    There is no occlusion test, so views are weighted by how head-on they see the surface.
    """
    fx, fy, cx, cy = scene.K
    v = torch.from_numpy(verts).float()
    n = torch.from_numpy(normals).float()
    acc = torch.zeros(len(v), 3)
    wsum = torch.zeros(len(v))
    for img, c2w in zip(scene.images, scene.poses):
        to_cam = c2w[:3, 3] - v
        cos = (to_cam / to_cam.norm(dim=-1, keepdim=True) * n).sum(-1)
        p = (v - c2w[:3, 3]) @ c2w[:3, :3]  # world -> camera
        z = -p[:, 2]
        u = fx * p[:, 0] / z + cx
        w = -fy * p[:, 1] / z + cy
        ok = (cos > 0.2) & (z > 0) & (u >= 0) & (u < scene.W - 1) & (w >= 0) & (w < scene.H - 1)
        weight = ok.float() * cos.clamp(min=0) ** 4
        px = img[w.clamp(0, scene.H - 1).long(), u.clamp(0, scene.W - 1).long()]
        acc += weight[:, None] * px
        wsum += weight
    return (acc / wsum.clamp(min=1e-6)[:, None]).numpy()


def write_ply(path, verts, faces, colours):
    colours = (np.clip(colours, 0, 1) * 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        for p, c in zip(verts, colours):
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]}\n")
        for t in faces:
            f.write(f"3 {t[0]} {t[1]} {t[2]}\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--threshold", type=float, default=10.0, help="density level of the surface")
    p.add_argument("--bound", type=float, default=None, help="half-size of the box (default: training --bound)")
    p.add_argument("--color", choices=["nerf", "project"], default="nerf")
    p.add_argument("--out", default=None, help="default: <run>/mesh_<color>.ply")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = get_device(args.device)
    coarse, fine, cfg, meta = load_checkpoint(args.ckpt, device)
    field = fine or coarse
    bound = args.bound or cfg["bound"]

    sigma = density_grid(field, bound, args.res, device)
    print(f"density: max {sigma.max():.1f}, {100 * (sigma > args.threshold).mean():.2f}% of voxels above threshold")
    spacing = (2 * bound / (args.res - 1),) * 3
    verts, faces, normals, _ = measure.marching_cubes(sigma, args.threshold, spacing=spacing)
    verts = np.ascontiguousarray(verts - bound)  # grid index space -> world space
    normals = np.ascontiguousarray(normals)
    print(f"{len(verts)} vertices, {len(faces)} faces")

    if args.color == "nerf":
        colours = colour_from_field(field, verts, normals, device)
    else:
        scene = load_scene(meta["data"], cfg["downscale"], meta["white_bkgd"])
        colours = colour_from_images(scene, verts, normals)

    out = Path(args.out) if args.out else Path(args.ckpt).parent / f"mesh_{args.color}.ply"
    write_ply(out, verts, faces, colours)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
