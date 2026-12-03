#!/usr/bin/env bash
# Download the two example scenes into ./data
#   tiny_nerf_data.npz : 106 views of the Blender Lego scene at 100x100 (from the original NeRF repo)
#   fox/               : 50 real photos of a fox figurine with COLMAP poses (from NVIDIA instant-ngp)
set -euo pipefail
mkdir -p data
cd data

if [ ! -f tiny_nerf_data.npz ]; then
  curl -L -o tiny_nerf_data.npz http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz
fi

if [ ! -d fox ]; then
  tmp=$(mktemp -d)
  git clone --depth 1 --filter=blob:none --sparse https://github.com/NVlabs/instant-ngp.git "$tmp/ngp"
  git -C "$tmp/ngp" sparse-checkout set data/nerf/fox
  mv "$tmp/ngp/data/nerf/fox" fox
  rm -rf "$tmp"
fi

ls -la
