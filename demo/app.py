"""Démo interactive : formes générées par le VAE et visite de la scène reconstruite.

    python -m demo.app
"""
import math
from pathlib import Path

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import torch

from src.compress import dequantize
from src.data import get_device
from src.gaussians import render_image
from src.models import PointNetVAE
from src.scene import intrinsics, look_at

DEVICE = get_device()
CKPT = {p.stem: p for p in sorted(Path("checkpoints").glob("vae_*.pth"))}
SCENES = {f"{p.parent.name} / {p.stem.split('_')[1]} % des gaussiennes": p
          for p in sorted(Path("results").glob("gs_*/scene_*.npz"),
                          key=lambda p: (p.parent.name, -int(p.stem.split("_")[1])))}
_cache = {}


def load_vae(name):
    if name not in _cache:
        c = torch.load(CKPT[name], map_location="cpu", weights_only=True)
        m = PointNetVAE()
        m.load_state_dict(c["state"])
        _cache[name] = (m.eval(), c["mean"], c["std"])
    return _cache[name]


def load_gs(name):
    if name not in _cache:
        with np.load(SCENES[name]) as f:
            _cache[name] = dequantize({k: f[k] for k in f.files}, DEVICE)
    return _cache[name]


@torch.no_grad()
def generate(name, seed_a, seed_b, mix):
    """Tire deux codes et décode un mélange des deux."""
    m, mean, std = load_vae(name)
    z = [torch.randn(1, m.latent, generator=torch.Generator().manual_seed(int(s))) for s in (seed_a, seed_b)]
    # rotation entre les deux codes : garde la norme attendue d'un tirage gaussien
    t = mix * math.pi / 2
    p = m.decode(mean + std * (math.cos(t) * z[0] + math.sin(t) * z[1]))[0].numpy()
    fig = go.Figure(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers",
                                 marker=dict(size=2.5, color=p[:, 2], colorscale="Viridis")))
    fig.update_layout(scene=dict(aspectmode="data"), height=520, margin=dict(l=0, r=0, t=0, b=0))
    return fig


@torch.no_grad()
def visit(name, angle, height, distance):
    g = load_gs(name)
    backend = "gsplat" if DEVICE == "cuda" else "torch"
    cams = SCENES[name].parent / "cameras.npz"
    if cams.exists():                       # vraies photos : on suit le trajet de l'appareil
        with np.load(cams) as c:
            i = min(int(angle / 360 * len(c["views"])), len(c["views"]) - 1)
            view, K, (H, W) = torch.tensor(c["views"][i]), torch.tensor(c["K"][i]), c["size"] * 2
        K[:2] *= 2
        im = render_image(g, view.to(DEVICE), K.to(DEVICE), int(H), int(W), backend)
        return (im.cpu().numpy() * 255).astype(np.uint8), f"{len(g['means'])} gaussiennes (caméra {i + 1}, trajet réel)"
    a, h = math.radians(angle), math.radians(height)
    eye = (distance * math.cos(h) * math.cos(a), distance * math.cos(h) * math.sin(a), distance * math.sin(h))
    size = 384
    im = render_image(g, look_at(eye).to(DEVICE), intrinsics(size).to(DEVICE), size, size, backend)
    return (im.cpu().numpy() * 255).astype(np.uint8), f"{len(g['means'])} gaussiennes"


def build():
    with gr.Blocks(title="Génération et reconstruction 3D") as app:
        gr.Markdown("# Génération et reconstruction 3D")
        with gr.Tab("Formes générées"):
            if CKPT:
                name = gr.Dropdown(list(CKPT), value=list(CKPT)[0], label="Modèle")
                with gr.Row():
                    a = gr.Number(0, label="Forme A (graine)", precision=0)
                    b = gr.Number(1, label="Forme B (graine)", precision=0)
                    mix = gr.Slider(0, 1, 0, step=0.05, label="Mélange de A vers B")
                plot = gr.Plot()
                for c in (name, a, b, mix):
                    c.change(generate, [name, a, b, mix], plot)
                app.load(generate, [name, a, b, mix], plot)
            else:
                gr.Markdown("Aucun modèle trouvé. Lancez d'abord `python -m src.train_vae`.")
        with gr.Tab("Scène reconstruite"):
            if SCENES:
                scene = gr.Dropdown(list(SCENES), value=list(SCENES)[0], label="Scène")
                with gr.Row():
                    with gr.Column():
                        ang = gr.Slider(0, 360, 30, step=5, label="Angle (degrés)")
                        hei = gr.Slider(10, 60, 28, step=2, label="Hauteur (degrés)")
                        dis = gr.Slider(1.5, 5, 3, step=0.1, label="Distance")
                        info = gr.Textbox(label="Taille du modèle", interactive=False)
                    img = gr.Image(label="Rendu", height=480)
                for c in (scene, ang, hei, dis):
                    c.change(visit, [scene, ang, hei, dis], [img, info])
                app.load(visit, [scene, ang, hei, dis], [img, info])
            else:
                gr.Markdown("Aucune scène trouvée. Lancez d'abord `python -m src.reconstruct`.")
    return app


if __name__ == "__main__":
    build().launch()
