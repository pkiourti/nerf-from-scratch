import math

import torch

from nerf.camera import get_rays, look_at, orbit_poses
from nerf.dataset import focus_point
from nerf.models import NeRF, PositionalEncoding, VoxelGrid
from nerf.rendering import render_rays, sample_pdf, stratified_samples, volume_render


def test_centre_ray_points_down_minus_z():
    o, d = get_rays(4, 4, (2.0, 2.0, 2.0, 2.0), torch.eye(4))
    centre = (d[1, 1] + d[2, 2]) / 2  # pixels around the principal point
    assert torch.allclose(centre, torch.tensor([0.0, 0.0, -1.0]))
    assert torch.allclose(o, torch.zeros_like(o))
    assert d[0, 0, 1] > 0 and d[0, 0, 0] < 0  # top-left pixel: up and to the left


def test_look_at_points_camera_at_target():
    eye = torch.tensor([3.0, 1.0, 2.0])
    c2w = look_at(eye, torch.zeros(3), torch.tensor([0.0, 0.0, 1.0]))
    viewing = -c2w[:3, 2]
    assert torch.allclose(viewing, -eye / eye.norm(), atol=1e-6)
    assert torch.allclose(c2w[:3, :3] @ c2w[:3, :3].T, torch.eye(3), atol=1e-6)


def test_focus_point_recovers_look_at_target():
    up = torch.tensor([0.0, 0.0, 1.0])
    poses = orbit_poses(8, 4.0, 0.3, up, torch.tensor([1.0, 0.0, 0.0]))
    poses[:, :3, 3] += torch.tensor([1.0, -2.0, 0.5])
    assert torch.allclose(focus_point(poses), torch.tensor([1.0, -2.0, 0.5]), atol=1e-4)


def test_volume_render_constant_density():
    sigma_val, n = 0.5, 64
    z = torch.linspace(0, 4, n)[None]
    sigma = torch.full((1, n), sigma_val)
    rgb = torch.ones(1, n, 3)
    out = volume_render(rgb, sigma, z, torch.tensor([[0.0, 0.0, 1.0]]), white_bkgd=False)
    # Last delta is "infinite", so the ray is fully absorbed.
    assert torch.allclose(out["acc"], torch.ones(1), atol=1e-5)
    # Expected depth of an exponential distribution truncated by the last sample.
    expected_alpha_first = 1 - math.exp(-sigma_val * 4 / (n - 1))
    assert torch.allclose(out["weights"][0, 0], torch.tensor(expected_alpha_first), atol=1e-6)


def test_white_background_for_empty_space():
    z = torch.linspace(2, 6, 16)[None]
    out = volume_render(torch.zeros(1, 16, 3), torch.zeros(1, 16), z, torch.ones(1, 3), white_bkgd=True)
    assert torch.allclose(out["rgb"], torch.ones(1, 3))


def test_sample_pdf_concentrates_on_heavy_bin():
    bins = torch.linspace(0, 1, 11)[None]
    w = torch.zeros(1, 10)
    w[0, 7] = 1.0
    s = sample_pdf(bins, w, 100, deterministic=True)
    assert ((s >= 0.7) & (s <= 0.8)).float().mean() > 0.9


def test_stratified_samples_sorted_and_in_range():
    z = stratified_samples(2.0, 6.0, 32, 5, perturb=True, device="cpu")
    assert z.shape == (5, 32)
    assert (z[:, 1:] >= z[:, :-1]).all() and z.min() >= 2.0 and z.max() <= 6.0


def test_models_shapes():
    x, d = torch.randn(10, 3), torch.nn.functional.normalize(torch.randn(10, 3), dim=-1)
    assert PositionalEncoding(10).out_dim == 63
    for m in (NeRF(depth=4, width=32, skips=(2,)), VoxelGrid(16)):
        rgb, sigma = m(x, d)
        assert rgb.shape == (10, 3) and sigma.shape == (10,)
        assert (sigma >= 0).all() and (rgb >= 0).all() and (rgb <= 1).all()


def test_render_rays_hierarchical():
    m = NeRF(depth=2, width=16, skips=())
    o = torch.zeros(4, 3)
    d = torch.tensor([[0.0, 0.0, 1.0]]).expand(4, 3)
    out = render_rays(m, o, d, 2.0, 6.0, 8, fine=m, n_fine=16)
    assert out["fine"]["weights"].shape == (4, 24)
    out["fine"]["rgb"].sum().backward()
