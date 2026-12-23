"""Réduction de la taille d'un modèle de gaussiennes : élagage puis quantification."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from .gaussians import KEYS, render_image

BITS = {"means": 16, "scales": 8, "quats": 8, "opacities": 8, "colors": 8}


def prune(g, fraction):
    """Garde les gaussiennes les plus importantes (opacité x surface des deux plus grands axes)."""
    area = g["scales"].exp().sort(dim=1, descending=True)[0][:, :2].prod(1)
    score = torch.sigmoid(g["opacities"]) * area
    keep = score.topk(max(1, round(fraction * len(score))))[1]
    return {k: v[keep].clone() for k, v in g.items()}


def quantize(g):
    """Chaque attribut est codé en entiers entre son minimum et son maximum."""
    out = {}
    for k in KEYS:
        v = (F.normalize(g[k], dim=-1) if k == "quats" else g[k]).cpu().numpy().astype(np.float64)
        lo, hi = v.min(0), v.max(0)
        top = 2 ** BITS[k] - 1
        q = np.round((v - lo) / np.maximum(hi - lo, 1e-9) * top)
        out[k] = q.astype(np.uint16 if BITS[k] == 16 else np.uint8)
        out[k + "_lo"], out[k + "_hi"] = np.float32(lo), np.float32(hi)
    return out


def dequantize(q, device="cpu"):
    g = {}
    for k in KEYS:
        lo, hi = q[k + "_lo"], q[k + "_hi"]
        v = lo + q[k].astype(np.float32) / (2 ** BITS[k] - 1) * (hi - lo)
        g[k] = torch.tensor(v, dtype=torch.float32, device=device)
    return g


def size_kb(arrays):
    return sum(a.nbytes for a in arrays.values()) / 1024


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def measure_fps(g, data, ids, device, backend="torch", repeats=30):
    """Images par seconde, sur le temps médian (après une vue d'échauffement par caméra)."""
    H, W = data["images"].shape[1:3]
    times = []
    cams = [(data["views"][i].to(device), data["K"][i].to(device)) for i in ids]
    for v, K in cams:
        render_image(g, v, K, H, W, backend)
    for r in range(repeats):
        v, K = cams[r % len(cams)]
        _sync(device)
        t = time.perf_counter()
        render_image(g, v, K, H, W, backend)
        _sync(device)
        times.append(time.perf_counter() - t)
    return 1 / float(np.median(times))
