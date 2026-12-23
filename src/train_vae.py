"""Entraîne et évalue le VAE pour chaque beta et chaque graine.

    python -m src.train_vae --config configs/vae.yaml
"""
import argparse
import json
import os
import time

import torch
import yaml

from .data import get_device, load_modelnet
from .metrics import chamfer, chamfer_matrix, mmd_cov
from .models import PointNetVAE, kl_div


@torch.no_grad()
def encode_mu(m, X, device):
    m.eval()
    return torch.cat([m.encode(X[i:i + 64].to(device))[0] for i in range(0, len(X), 64)])


@torch.no_grad()
def recon_chamfer(m, X, device):
    m.eval()
    tot = 0.0
    for i in range(0, len(X), 64):
        b = X[i:i + 64].to(device)
        tot += chamfer(m.decode(m.encode(b)[0]), b).sum().item()
    return tot / len(X)


def train(cfg, beta_max, seed, X, device):
    torch.manual_seed(seed)
    m = PointNetVAE(cfg["latent"], cfg["n_points"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
    Xtr = X["train"].to(device)
    best, state = 1e9, None
    for ep in range(1, cfg["epochs"] + 1):
        beta = beta_max * min(1.0, ep / cfg["warmup"])
        m.train()
        for idx in torch.randperm(len(Xtr)).split(cfg["batch_size"]):
            b = Xtr[idx.to(device)]
            out, mu, lv = m(b)
            loss = chamfer(out, b).mean() + beta * kl_div(mu, lv)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = recon_chamfer(m, X["val"], device)
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state)
    m.eval()
    return m, best


@torch.no_grad()
def sample(m, n, device, stats=None, seed=1):
    """stats=None : z ~ N(0, I). Sinon stats=(moyenne, écart-type) des codes d'entraînement."""
    z = torch.randn(n, m.latent, generator=torch.Generator().manual_seed(seed)).to(device)
    if stats is not None:
        z = stats[0].to(device) + stats[1].to(device) * z
    return m.decode(z)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/vae.yaml")
    p.add_argument("--out", default="results/vae_runs.json")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    device = get_device()
    X, _ = load_modelnet(cfg["data"])
    ref = X["test"].to(device)
    os.makedirs("checkpoints", exist_ok=True)

    # Repère : de vrais objets d'entraînement à la place des formes générées
    pick = torch.randperm(len(X["train"]), generator=torch.Generator().manual_seed(0))[:cfg["n_gen"]]
    mmd, cov = mmd_cov(chamfer_matrix(ref, X["train"][pick].to(device)))
    res = {"device": device, "reference_train": {"MMD": mmd, "COV": cov}, "runs": []}
    print("repère", res["reference_train"], flush=True)

    for seed in cfg["seeds"]:
        for beta in cfg["betas"]:
            t = time.time()
            m, best = train(cfg, beta, seed, X, device)
            mus = encode_mu(m, X["train"], device)
            stats = (mus.mean(0), mus.std(0))
            r = {"beta": beta, "seed": seed, "val_best": best,
                 "test_recon_mu": recon_chamfer(m, X["test"], device)}
            for name, s in (("prior", None), ("fitted", stats)):
                gen = sample(m, cfg["n_gen"], device, s)
                r[f"MMD_{name}"], r[f"COV_{name}"] = mmd_cov(chamfer_matrix(ref, gen))
            r["seconds"] = round(time.time() - t, 1)
            res["runs"].append(r)
            torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()},
                        "mean": stats[0].cpu(), "std": stats[1].cpu(), "beta": beta},
                       f"checkpoints/vae_beta{beta:g}_seed{seed}.pth")
            json.dump(res, open(a.out, "w"), indent=2)
            print(r, flush=True)


if __name__ == "__main__":
    main()
