import torch

from src.compress import dequantize, prune, quantize, size_kb
from src.gaussians import init_params, render_torch
from src.metrics import chamfer, chamfer_matrix, mmd_cov
from src.scene import intrinsics, look_at


def test_cov():
    line = lambda real, gen: torch.tensor([[abs(a - b) for b in gen] for a in real], dtype=torch.float32)
    assert mmd_cov(line([0, 10, 20, 30], [0, 10, 20, 30])) == (0.0, 1.0)
    assert mmd_cov(line([0, 10, 20, 30], [.1, .2, .3, .4]))[1] == 0.25          # effondrement
    assert mmd_cov(line([0, 10, 20, 30], [.1, .2, 10.1, 10.2, 10.3, .3]))[1] == 0.5


def test_chamfer_matrix_matches_batched_chamfer():
    a, b = torch.rand(3, 200, 3), torch.rand(4, 200, 3)
    D = chamfer_matrix(a, b, workers=1).float()
    for i in range(3):
        assert torch.allclose(D[i], chamfer(a[i:i + 1].expand(4, -1, -1), b), atol=1e-6)


def _g(pts, col):
    g = init_params(torch.tensor(pts), torch.tensor(col), "cpu")
    g["scales"][:] = -2.0
    g["opacities"][:] = 6.0
    return g


def test_projection_occlusion_and_background():
    """La gaussienne la plus proche cache l'autre ; le fond reste blanc."""
    pts = [[0.0, 0, 0], [1.0, 0, 0], [0, 0, 50.0], [0, 50.0, 0]]
    g = _g(pts, [[0.0, 0, 1], [1.0, 0, 0], [0, 1.0, 0], [0, 1.0, 0]])
    im = render_torch(g, look_at((4.0, 0, 0), (0.0, 0, 0)), intrinsics(65), 65, 65)
    assert im[32, 32, 0] > 0.9 and im[32, 32, 2] < 0.1
    assert torch.allclose(im[0, 0], torch.ones(3), atol=1e-3)


def test_crop_equals_full():
    g = _g(torch.rand(50, 3).tolist(), torch.rand(50, 3).tolist())
    V, K = look_at((3.0, 1, 1)), intrinsics(64)
    full = render_torch(g, V, K, 64, 64)
    assert torch.allclose(render_torch(g, V, K, 20, 24, x0=30, y0=10), full[10:30, 30:54], atol=0.02)


def test_quantize_roundtrip():
    g = init_params(torch.rand(100, 3), torch.rand(100, 3), "cpu")
    q = quantize(g)
    assert size_kb(q) < 0.4 * size_kb(g)
    assert (dequantize(q)["means"] - g["means"]).abs().max() < 1e-4
    assert len(prune(g, 0.25)["means"]) == 25


def test_upright_keeps_projection():
    """Redresser la scène ne change pas les images, et place les caméras au-dessus du sol."""
    import numpy as np
    from src.colmap import upright
    from src.scene import orbit
    V = orbit(12).double().numpy()
    Q = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    Q *= np.sign(np.linalg.det(Q))
    R = V[:, :3, :3] @ Q.T                                  # même scène, orientation quelconque
    W = upright(R)
    assert np.isclose(np.linalg.det(W), 1)
    p = np.random.default_rng(1).normal(size=(5, 3)) @ Q.T
    assert np.allclose((p @ W.T) @ (R @ W.T).transpose(0, 2, 1), p @ R.transpose(0, 2, 1))
    centers = -((R @ W.T).transpose(0, 2, 1) @ V[:, :3, 3:])[..., 0]
    assert (centers[:, 2] > 0.5).all()
