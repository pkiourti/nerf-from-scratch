"""Fit a voxel grid or a NeRF to posed images.

    python -m nerf.train --data data/tiny_nerf_data.npz --out runs/lego
    python -m nerf.train --data data/fox --downscale 4 --out runs/fox
    python -m nerf.train --data data/tiny_nerf_data.npz --model voxels --out runs/lego_voxels
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import trange

from .camera import get_rays
from .dataset import load_scene, save_image
from .models import build_model
from .rendering import render_image, render_rays
from .utils import get_device, psnr, render_kwargs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="transforms.json folder or tiny_nerf_data.npz")
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--model", choices=["nerf", "voxels"], default="nerf")
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024, help="rays per step")
    p.add_argument("--lr", type=float, default=None, help="default: 5e-4 (nerf), 2e-2 (voxels)")
    p.add_argument("--lr_decay", type=float, default=0.1, help="lr multiplier reached at the last iteration")
    p.add_argument("--near", type=float, default=2.0)
    p.add_argument("--far", type=float, default=6.0)
    p.add_argument("--n_coarse", type=int, default=64)
    p.add_argument("--n_fine", type=int, default=128, help="hierarchical samples (nerf only, 0 to disable)")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--n_freqs_xyz", type=int, default=10)
    p.add_argument("--n_freqs_dir", type=int, default=4)
    p.add_argument("--resolution", type=int, default=128, help="voxel grid resolution")
    p.add_argument("--bound", type=float, default=1.5, help="half-size of the voxel grid / mesh box")
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--white_bkgd", action="store_true", help="composite onto white (synthetic scenes)")
    p.add_argument("--precrop_iters", type=int, default=0, help="train on the image centre first")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.lr is None:
        args.lr = 5e-4 if args.model == "nerf" else 2e-2
    if args.model == "voxels":
        args.n_fine = 0
    return args


def build_rays(scene, device):
    """All training rays, flattened: origins, directions, target colours and a centre-crop mask."""
    os, ds = [], []
    for c2w in scene.poses:
        o, d = get_rays(scene.H, scene.W, scene.K, c2w)
        os.append(o)
        ds.append(d)
    rays_o = torch.stack(os).reshape(-1, 3)
    rays_d = torch.stack(ds).reshape(-1, 3)
    rgb = scene.images.reshape(-1, 3)

    H, W = scene.H, scene.W
    centre = torch.zeros(H, W, dtype=torch.bool)
    centre[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = True
    centre_idx = centre.flatten().repeat(len(scene.images)).nonzero().squeeze(-1)
    return rays_o.to(device), rays_d.to(device), rgb.to(device), centre_idx.to(device)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    out = Path(args.out)
    (out / "val").mkdir(parents=True, exist_ok=True)

    scene = load_scene(args.data, args.downscale, args.white_bkgd)
    train, val = scene.split()
    print(f"{len(train.images)} train / {len(val.images)} val views at {scene.W}x{scene.H}, device={device}")
    rays_o, rays_d, rgb_gt, centre_idx = build_rays(train, device)

    cfg = vars(args)
    coarse = build_model(args.model, **cfg).to(device)
    fine = build_model(args.model, **cfg).to(device) if args.n_fine > 0 else None
    params = list(coarse.parameters()) + (list(fine.parameters()) if fine else [])
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: args.lr_decay ** (it / args.iters))

    meta = {
        "K": scene.K, "H": scene.H, "W": scene.W, "white_bkgd": scene.white_bkgd,
        "poses": train.poses, "data": str(args.data),
    }
    log = []
    val_pose = val.poses[0].to(device)
    val_img = val.images[0].to(device)
    t0 = time.time()

    pbar = trange(1, args.iters + 1)
    for it in pbar:
        if it <= args.precrop_iters:
            idx = centre_idx[torch.randint(len(centre_idx), (args.batch,), device=device)]
        else:
            idx = torch.randint(rays_o.shape[0], (args.batch,), device=device)
        out_r = render_rays(
            coarse, rays_o[idx], rays_d[idx], args.near, args.far, args.n_coarse,
            fine=fine, n_fine=args.n_fine, perturb=True, white_bkgd=scene.white_bkgd,
        )
        target = rgb_gt[idx]
        loss = sum(F.mse_loss(o["rgb"], target) for o in out_r.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if it % 100 == 0:
            best = out_r.get("fine", out_r["coarse"])
            train_psnr = psnr(F.mse_loss(best["rgb"], target)).item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", psnr=f"{train_psnr:.2f}")

        if it % args.val_every == 0 or it == args.iters:
            coarse.eval()
            fine and fine.eval()
            o, d = get_rays(scene.H, scene.W, scene.K, val_pose)
            r = render_image(o, d, **render_kwargs(coarse, fine, cfg, meta))
            val_psnr = psnr(F.mse_loss(r["rgb"], val_img)).item()
            depth = (r["depth"] - args.near) / (args.far - args.near)
            panel = torch.cat([val_img, r["rgb"], depth[..., None].expand(-1, -1, 3)], dim=1)
            save_image(out / "val" / f"{it:06d}.png", panel)
            log.append({"iter": it, "val_psnr": val_psnr, "minutes": (time.time() - t0) / 60})
            tqdm_msg = f"iter {it}: val PSNR {val_psnr:.2f} dB"
            pbar.write(tqdm_msg)
            coarse.train()
            fine and fine.train()
            torch.save(
                {"cfg": cfg, "meta": meta, "coarse": coarse.state_dict(),
                 "fine": fine.state_dict() if fine else None},
                out / "checkpoint.pt",
            )
            (out / "log.json").write_text(json.dumps(log, indent=1))

    print(f"done: {out / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
