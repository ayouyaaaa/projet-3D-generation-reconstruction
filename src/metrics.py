"""Métriques pour les nuages de points (Chamfer, MMD, COV) et pour les images (PSNR, SSIM)."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


def chamfer(a, b):
    """a, b : (B, N, 3). Renvoie la distance de Chamfer (au carré) de chaque paire."""
    with torch.no_grad():                      # les plus proches voisins ne demandent pas de gradient
        dist = torch.cdist(a, b)
        i, j = dist.argmin(2), dist.argmin(1)
    near = lambda t, k: t.gather(1, k[..., None].expand(-1, -1, 3))
    return ((a - near(b, i)) ** 2).sum(-1).mean(1) + ((b - near(a, j)) ** 2).sum(-1).mean(1)


def chamfer_matrix(ref, gen, workers=8):
    """Matrice (len(ref), len(gen)) des distances de Chamfer, calcul exact par arbres k-d (CPU)."""
    ref, gen = (np.asarray(t.cpu(), dtype=np.float64) for t in (ref, gen))
    tr, tg = [cKDTree(p) for p in ref], [cKDTree(p) for p in gen]
    n = ref.shape[1]
    every_gen, every_ref = gen.reshape(-1, 3), ref.reshape(-1, 3)
    D = np.empty((len(ref), len(gen)))
    for i, t in enumerate(tr):
        D[i] = (t.query(every_gen, workers=workers)[0] ** 2).reshape(len(gen), -1).mean(1)
    for j, t in enumerate(tg):
        D[:, j] += (t.query(every_ref, workers=workers)[0] ** 2).reshape(len(ref), n).mean(1)
    return torch.from_numpy(D)


def mmd_cov(D):
    """D : matrice réels x générés.
    MMD : distance moyenne de chaque objet réel à la forme générée la plus proche (plus bas = mieux).
    COV : part des objets réels qui sont le plus proche voisin d'au moins une forme générée."""
    mmd = D.min(1)[0].mean().item()
    cov = len(set(D.argmin(0).tolist())) / D.shape[0]
    return mmd, cov


def psnr(a, b):
    return (-10 * torch.log10(F.mse_loss(a, b).clamp_min(1e-10))).item()


def ssim(a, b, window=11, sigma=1.5):
    """a, b : (H, W, 3) dans [0, 1]. Fenêtre gaussienne, différentiable."""
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    x = torch.arange(window, device=a.device, dtype=a.dtype) - window // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None]).expand(3, 1, window, window)
    f = lambda t: F.conv2d(t, k, groups=3)
    ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return s.mean()
