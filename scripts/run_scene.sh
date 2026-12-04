#!/usr/bin/env bash
# Train a Blender scene, then render its orbit video and extract a coloured mesh.
#   ./scripts/run_scene.sh hotdog [iters]
set -euo pipefail
scene=$1
iters=${2:-12000}
py=${PYTHON:-python}
$py -m nerf.train --data "data/nerf_synthetic/$scene" --white_bkgd --downscale 4 --out "runs/$scene" \
    --iters "$iters" --width 128 --n_fine 64 --precrop_iters 500 --val_every 1000
$py -m nerf.render_views --ckpt "runs/$scene/checkpoint.pt" --frames 120
$py -m nerf.mesh --ckpt "runs/$scene/checkpoint.pt" --res 256 --bound 1.5 --color project
