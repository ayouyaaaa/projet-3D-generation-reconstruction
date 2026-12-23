"""Reconstruit une scène, puis mesure l'effet de la compression.

    python -m src.reconstruct --out results/gs_synthese                    # scène de synthèse
    python -m src.reconstruct --scene data/processed/scene/scene.npz \\
                              --out results/gs_photos --backend gsplat     # vos photographies
"""
import argparse
import json
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from .colmap import load_scene
from .compress import dequantize, measure_fps, prune, quantize, size_kb
from .data import get_device
from .gaussians import RENDERERS, evaluate, fit, init_params, render_image, split_views
from .scene import make_dataset


def camera_path(data, n):
    """Trajectoire circulaire autour de la scène, déduite des caméras réelles."""
    V = data["views"]
    c = -(V[:, :3, :3].transpose(1, 2) @ V[:, :3, 3:])[..., 0]
    up = -V[:, 1, :3].mean(0)
    up = up / up.norm()
    # point le plus proche de tous les axes optiques
    d = V[:, 2, :3]
    P = torch.eye(3) - d[:, :, None] * d[:, None]
    target = torch.linalg.lstsq(P.sum(0), (P @ c[..., None]).sum(0)).solution[:, 0]
    rel = c - target
    h = (rel @ up).mean()
    radius = (rel - (rel @ up)[:, None] * up).norm(dim=1).mean()
    a = torch.linalg.cross(up, torch.tensor([1.0, 0, 0]) if up[0].abs() < 0.9 else torch.tensor([0, 1.0, 0]))
    a = a / a.norm()
    b = torch.linalg.cross(up, a)
    out = []
    for t in torch.linspace(0, 2 * np.pi, n + 1)[:-1]:
        eye = target + h * up + radius * (t.cos() * a + t.sin() * b)
        f = (target - eye) / (target - eye).norm()
        r = torch.linalg.cross(f, up)
        r = r / r.norm()
        M = torch.eye(4)
        M[:3, :3] = torch.stack([r, torch.linalg.cross(f, r), f])
        M[:3, 3] = -M[:3, :3] @ eye
        out.append(M)
    return torch.stack(out)


@torch.no_grad()
def save_video(g, data, path, device, backend, n=90, scale=1, real_path=False):
    """real_path : suit les caméras des photos au lieu d'un cercle, pour rester là où la scène a été vue."""
    import imageio
    H, W = (s * scale // 2 * 2 for s in data["images"].shape[1:3])
    K = data["K"][0].clone()
    K[:2] *= scale
    frames = [(render_image(g, v.to(device), K.to(device), H, W, backend).cpu().numpy() * 255).astype(np.uint8)
              for v in (data["views"] if real_path else camera_path(data, n))]
    imageio.mimsave(path, frames, fps=12 if real_path else 30, macro_block_size=2)


def save_cameras(data, out):
    """Caméras des photos, pour que la démo suive le même trajet."""
    np.savez(f"{out}/cameras.npz", views=data["views"].numpy(), K=data["K"].numpy(),
             size=np.array(data["images"].shape[1:3]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/gaussians.yaml")
    p.add_argument("--scene", help="fichier .npz de src.colmap ; sans lui, scène de synthèse")
    p.add_argument("--out", default="results/gs_synthese")
    p.add_argument("--backend", default="torch", choices=list(RENDERERS))
    p.add_argument("--iterations", type=int)
    p.add_argument("--max-gaussians", type=int)
    p.add_argument("--clean-floaters", action="store_true", help="conseillé pour de vraies photos")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg["iterations"] = a.iterations or cfg["iterations"]
    cfg["max_gaussians"] = a.max_gaussians or cfg["max_gaussians"]
    cfg["clean_floaters"] = a.clean_floaters
    matplotlib.use("Agg")
    os.makedirs(a.out, exist_ok=True)
    device = get_device()
    log = lambda s: print(s, flush=True)

    if a.scene:
        data = load_scene(a.scene)
        pts, col = data["points"], data["colors"]
    else:
        data = make_dataset(60, cfg["size"])
        pts, col = data["points"], data["colors"]
    if len(pts) > cfg["max_gaussians"] // 2:
        sel = torch.randperm(len(pts), generator=torch.Generator().manual_seed(0))[:cfg["max_gaussians"] // 2]
        pts, col = pts[sel], col[sel]
    train_ids, test_ids = split_views(len(data["images"]), cfg["test_every"])

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    full = fit(init_params(pts, col, device), data, train_ids, cfg, device, a.backend, log=log)
    seconds = time.time() - t

    rows, models = [], {}
    for frac in cfg["keep_fractions"]:
        g = full if frac == 1 else fit(prune(full, frac), data, train_ids, cfg, device, a.backend,
                                       iterations=cfg["finetune_iterations"], densify=False)
        for coded in (False, True):
            m = g if not coded else quantize(g)
            size = size_kb(m)
            m = dequantize(m, device) if coded else m
            rows.append({"gardé": frac, "quantifié": coded, "gaussiennes": len(m["means"]),
                         "taille_ko": round(size, 1), **evaluate(m, data, test_ids, device, a.backend),
                         "fps": round(measure_fps(m, data, test_ids, device, a.backend), 1)})
            log(rows[-1])
        models[frac] = g
        np.savez_compressed(f"{a.out}/scene_{int(frac * 100)}.npz", **quantize(g))

    H, W = data["images"].shape[1:3]
    json.dump({"device": device, "backend": a.backend, "image": [H, W], "vues_train": len(train_ids),
               "vues_test": len(test_ids), "iterations": cfg["iterations"], "secondes": round(seconds, 1),
               "vram_max_go": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device == "cuda" else None,
               "resultats": rows}, open(f"{a.out}/metrics.json", "w"), indent=2, ensure_ascii=False)

    cols = ["photo"] + cfg["keep_fractions"]
    fig, ax = plt.subplots(3, len(cols), figsize=(2.6 * len(cols), 8 * max(1, H / W)))
    for r, i in enumerate(test_ids[1:4]):
        for c, k in enumerate(cols):
            if k == "photo":
                im = data["images"][i]
            else:
                im = render_image(models[k], data["views"][i].to(device), data["K"][i].to(device),
                                  H, W, a.backend).cpu()
            ax[r, c].imshow(im)
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title("vue de test" if k == "photo" else f"{k:.0%} des gaussiennes")
    plt.tight_layout()
    plt.savefig(f"{a.out}/comparaison.png", dpi=120)
    save_video(full, data, f"{a.out}/orbite.mp4", device, a.backend, scale=max(1, 400 // max(H, W)),
               real_path=a.clean_floaters)
    if a.clean_floaters:
        save_cameras(data, a.out)


if __name__ == "__main__":
    main()
