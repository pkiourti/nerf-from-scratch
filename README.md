# NeRF from scratch

A compact PyTorch implementation of **Neural Radiance Fields** and the pieces leading up to it:
the pinhole camera, differentiable volume rendering, an explicit voxel-grid baseline, the NeRF
MLP with positional encoding and hierarchical sampling, novel-view synthesis, and mesh
extraction with marching cubes.

I wrote it after taking the Udemy course
[Neural Radiance Fields (NeRF)](https://www.udemy.com/course/neural-radiance-fields-nerf/), and the repo follows
the same progression. The code is my own; the course materials are not included.

## Results

All runs were on an Apple-silicon laptop (MPS).

### Gallery: novel views of four Blender scenes

Each scene was trained on 100 photos at 200×200; the views below come from camera positions
that were not in the training set.

| Hotdog: 30.2 dB | Lego: 28.5 dB |
| :---: | :---: |
| <img src="assets/hotdog.gif" width="300"> | <img src="assets/lego_full.gif" width="400"> |
| **Materials: 25.6 dB** | **Ship: 25.5 dB** |
| <img src="assets/materials.gif" width="300"> | <img src="assets/ship.gif" width="300"> |

Each was trained with one command (12k iterations, about 70 min each; Lego 20k, 2 h):

```bash
./scripts/run_scene.sh hotdog       # train, then render the orbit video and extract the mesh
```

* **Materials** shows view-dependent colour: the reflections slide across the spheres as the camera
  moves, which needs the viewing-direction input of the NeRF MLP. A voxel grid cannot do this.
* **Ship** shows the limits of this resolution: the thin masts and rigging are only a pixel or
  two wide in the 200×200 training images, so they come out faint and broken.

### Blender Lego (100 views at 200×200, transparent background)

```bash
python -m nerf.train --data data/nerf_synthetic/lego --white_bkgd --downscale 4 --out runs/lego_full \
    --iters 20000 --width 128 --n_fine 64 --precrop_iters 500
```

20k iterations, 2 h 3 min, **val PSNR 28.5 dB**. Novel views (RGB | depth):

<img src="assets/lego_full.gif" width="400">

Held-out view: ground truth | render | depth

<img src="assets/lego_full_val.png" width="600">

Mesh (marching cubes at σ = 10, 256³ grid, colours projected from the training photos):

<img src="assets/lego_full_mesh.png" width="600">

With a transparent background the empty space is supervised, so the mesh is much cleaner than
the tiny-Lego one below. Only a thin fringe remains under the base, which no camera sees.

### Tiny Lego (100×100, black background)

Small settings from the Quick start. **Novel views (NeRF, 5k iterations, 26 min): RGB and expected depth**

<img src="assets/lego.gif" width="200"> <img src="assets/lego_depth.gif" width="200">

**Held-out view: ground truth | render | depth**

| Model | Training | Val PSNR | |
| --- | --- | --- | --- |
| Voxel grid 128³ | 3k iters, 1 min | 20.2 dB | <img src="assets/lego_voxels_val.png" width="300"> |
| NeRF (coarse + fine, width 128) | 5k iters, 26 min | 27.3 dB | <img src="assets/lego_val.png" width="300"> |

The voxel grid trains fast but is blurry and caps out early. The MLP with positional encoding
recovers much finer detail.

**Mesh extraction (marching cubes at σ = 10): colour from the field (left pair) and projected from the photos (right pair)**

<img src="assets/lego_mesh_nerf.png" width="400"> <img src="assets/lego_mesh_project.png" width="400">

Projecting from the photos gives sharper colour; for example, the red lights on the cab show up.
The dark sheet under the base is density the model put in places no camera sees. The tiny Lego
images have a black background and no alpha channel, so empty space is never penalised there.

**Real capture (instant-ngp fox, 40 photos at 135×240, 5k iterations, 29 min, val PSNR 22.8 dB)**

<img src="assets/fox_val.png" width="400"><br>
<img src="assets/fox.gif" width="270">

The fox comes out recognisable but soft. Possible improvements: more iterations, full resolution,
and modelling lens distortion, which this code ignores.

## Layout

| File | What it does |
| --- | --- |
| [`nerf/camera.py`](nerf/camera.py) | Pinhole camera, one ray per pixel, `look_at`, orbit camera paths |
| [`nerf/dataset.py`](nerf/dataset.py) | Loads `transforms.json` scenes (Blender, instant-ngp/COLMAP) and `tiny_nerf_data.npz`; re-centres and re-scales poses |
| [`nerf/rendering.py`](nerf/rendering.py) | Stratified sampling, volume rendering, hierarchical (inverse-CDF) sampling |
| [`nerf/models.py`](nerf/models.py) | `VoxelGrid` (explicit RGB + density) and `NeRF` (MLP + positional encoding) |
| [`nerf/train.py`](nerf/train.py) | Training loop: random ray batches, photometric MSE, validation renders, checkpoints |
| [`nerf/render_views.py`](nerf/render_views.py) | Novel-view synthesis along an orbit; RGB and depth videos |
| [`nerf/mesh.py`](nerf/mesh.py) | Density grid → marching cubes → coloured `.ply` mesh |
| [`scripts/run_scene.sh`](scripts/run_scene.sh) | Train a Blender scene, render its orbit video and extract its mesh |
| [`tests/`](tests) | Unit tests for cameras, rendering, sampling and models |

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"     # or: pip install -e ".[dev]"
./scripts/download_data.sh                 # tiny Lego (12 MB) + instant-ngp fox (50 photos)
pytest -q

# Train (Apple-silicon MPS, CUDA and CPU are picked automatically)
python -m nerf.train --data data/tiny_nerf_data.npz --out runs/lego --iters 5000 --width 128 --n_fine 64
python -m nerf.train --data data/tiny_nerf_data.npz --out runs/lego_voxels --model voxels --iters 3000
python -m nerf.train --data data/fox --downscale 8 --near 1 --far 7 --out runs/fox --iters 5000 --width 128 --n_fine 64

# Novel views and meshes from a checkpoint
python -m nerf.render_views --ckpt runs/lego/checkpoint.pt
python -m nerf.mesh --ckpt runs/lego/checkpoint.pt --color nerf
python -m nerf.mesh --ckpt runs/lego/checkpoint.pt --color project
```

The defaults (`--width 256 --n_fine 128 --iters 20000+`) are the paper's settings; the smaller
settings above train in well under an hour on a laptop.

## How it works

### 1. Cameras and rays
A pinhole camera with focal lengths `fx, fy` and principal point `cx, cy` maps pixel `(i, j)` to the
camera-space direction `((i - cx)/fx, -(j - cy)/fy, -1)`. The camera-to-world matrix rotates that
direction into the world and gives the ray origin, the camera centre. Each training pixel becomes
a ray `r(t) = o + t·d` with a known colour.

Poses are re-centred on the point closest to every camera's optical axis and scaled so the cameras
sit at an average distance of 4. Every scene can then use the same `near = 2`, `far = 6` bounds.

### 2. Volume rendering
The scene is a field that gives a density σ(x) and a colour c(x, d) at every point. Along a ray we take
samples `t_1 < … < t_N` and composite:

```
alpha_i = 1 - exp(-σ_i · δ_i)                  δ_i = t_{i+1} - t_i
T_i     = Π_{j<i} (1 - alpha_j)               (transmittance: light that survives to sample i)
C(r)    = Σ_i T_i · alpha_i · c_i
```

Every step is differentiable, so the field can be fitted by minimising `‖C(r) − C_gt(r)‖²` with
gradient descent. The same weights `T_i · alpha_i` give an expected depth and an opacity, which is
used to composite synthetic scenes onto a white background.

### 3. A voxel grid first
`VoxelGrid` stores 4 numbers (density + RGB) per voxel and interpolates them trilinearly with
`grid_sample`. It is the most direct differentiable scene representation and trains quickly.
It has two limits: its resolution caps the level of detail, and it has no view dependence.

### 4. NeRF
NeRF replaces the grid with an MLP `F(γ(x), γ(d)) → (c, σ)`:
* **Positional encoding** `γ(p) = (p, sin(2^k p), cos(2^k p))_{k<L}`. Without it, the MLP only
  learns blurry, low-frequency scenes (spectral bias).
* **Architecture**: 8 layers of width 256 with a skip connection that re-injects `γ(x)` at layer 5.
  Density depends on position only; colour also depends on the viewing direction, through a
  smaller branch.
* **Hierarchical sampling**: a coarse network is evaluated at stratified samples. Its compositing
  weights define a piecewise-constant PDF along the ray, and the fine network gets extra samples
  drawn from that PDF (inverse-transform sampling). Most samples then land near surfaces.

### 5. Novel view synthesis
`render_views.py` places cameras on an orbit at the training cameras' mean distance and elevation.
For scenes captured from one side, such as the fox, it sweeps only the azimuth range the training
views cover. It saves an RGB video and an expected-depth video.

### 6. Mesh extraction
`mesh.py` samples σ on a `res³` grid and runs marching cubes at a density threshold. It colours
vertices in one of two ways:
1. **`--color nerf`**: query the radiance field at the vertex, looking along the inward normal.
2. **`--color project`**: project the vertex into every training image and average the pixel colours
   of the cameras that face the surface, weighted by `cos⁴` of the viewing angle.

## Data

* `tiny_nerf_data.npz`: 106 views of the Blender Lego scene at 100×100, from the
  [original NeRF repository](https://github.com/bmild/nerf).
* `fox/`: 50 photos of a fox figurine with COLMAP poses, from
  [NVIDIA instant-ngp](https://github.com/NVlabs/instant-ngp). Lens distortion is ignored.
* `nerf_synthetic/`: the full Blender scenes (lego, chair, drums, ficus, hotdog, materials, mic, ship),
  over 1 GB, from the Google Drive link in the [NeRF README](https://github.com/bmild/nerf). Unzip into
  `data/` and train with `--white_bkgd --downscale 4`. Any other Blender-format scene works with
  `--white_bkgd`.

## References

* Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, ECCV 2020.
* Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*, NeurIPS 2020.
* Fridovich-Keil et al., *Plenoxels: Radiance Fields without Neural Networks*, CVPR 2022.
* Müller et al., *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*, SIGGRAPH 2022.
