"""Gaussian Splatting compact.

Deux moteurs de rendu, mêmes paramètres :
- "torch"  : écrit ici en PyTorch pur, lisible, fonctionne partout (petites images) ;
- "gsplat" : bibliothèque CUDA, pour les vraies photographies sur Colab.
Couleur constante par gaussienne (pas d'harmoniques sphériques).
"""
import math

import torch
import torch.nn.functional as F

from .metrics import psnr, ssim

NEAR = 0.3        # rien n'est dessiné à moins de 0,3 de la caméra (la scène est à une distance d'environ 3)
KEYS = ("means", "scales", "quats", "opacities", "colors")


def quat_to_rot(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def knn_scale(pts, k=3):
    """Taille initiale : distance moyenne aux 3 plus proches voisins."""
    out = [torch.cdist(p, pts).topk(k + 1, largest=False)[0][:, 1:].mean(1) for p in pts.split(2000)]
    return torch.cat(out).clamp_min(1e-4)


def init_params(points, colors, device):
    n = len(points)
    q = torch.zeros(n, 4)
    q[:, 0] = 1
    g = {"means": points.clone(),
         "scales": knn_scale(points).log()[:, None].repeat(1, 3),
         "quats": q,
         "opacities": torch.full((n,), math.log(0.1 / 0.9)),
         "colors": torch.logit(colors.clamp(0.02, 0.98))}
    return {k: v.float().to(device) for k, v in g.items()}


def render_torch(g, view, K, H, W, bg=1.0, x0=0, y0=0):
    """Rendu (H, W, 3) de la fenêtre commençant au pixel (x0, y0)."""
    R, t = view[:3, :3], view[:3, 3]
    pc = g["means"] @ R.T + t
    order = pc[:, 2].detach().argsort()                      # du plus proche au plus loin
    x, y, z = pc[order].unbind(-1)
    front = z.detach() > NEAR                                # devant la caméra
    z = z.clamp_min(NEAR)
    fx, fy = K[0, 0], K[1, 1]
    u, v = fx * x / z + K[0, 2] - x0, fy * y / z + K[1, 2] - y0
    # covariance 3D -> 2D : Sigma' = J R Sigma R^T J^T
    M = R @ quat_to_rot(g["quats"][order]) * g["scales"][order].exp()[:, None, :]
    j0 = (fx / z)[:, None] * M[:, 0] - (fx * x / z ** 2)[:, None] * M[:, 2]
    j1 = (fy / z)[:, None] * M[:, 1] - (fy * y / z ** 2)[:, None] * M[:, 2]
    a, b, c = (j0 ** 2).sum(-1) + 0.1, (j0 * j1).sum(-1), (j1 ** 2).sum(-1) + 0.1
    det = (a * c - b * b).clamp_min(1e-8)
    # on ignore les gaussiennes entièrement hors de la fenêtre
    rx, ry = 3 * a.detach().sqrt(), 3 * c.detach().sqrt()
    inside = front & (u + rx > 0) & (u - rx < W) & (v + ry > 0) & (v - ry < H)
    # nombre arrondi à un multiple de 512 : des tailles stables évitent des recompilations sur GPU Apple
    n = min(len(order), max(512, 512 * math.ceil(int(inside.sum()) / 512)))
    vis = inside.float().topk(n)[1].sort()[0]
    front = front[vis]
    u, v, a, b, c, det, order = (s[vis] for s in (u, v, a, b, c, det, order))
    dx = torch.arange(W, device=u.device)[:, None] + 0.5 - u           # (W, N)
    dy = torch.arange(H, device=u.device)[:, None] + 0.5 - v           # (H, N)
    e = -0.5 * ((c / det * dx ** 2)[None] - 2 * (b / det * dx)[None] * dy[:, None]
                + (a / det * dy ** 2)[:, None])                        # (H, W, N)
    alpha = (torch.sigmoid(g["opacities"][order]) * e.exp() * front).clamp(max=0.999)
    logt = torch.log1p(-alpha)
    cum = logt.cumsum(-1)
    w = alpha * (cum - logt).exp()                                     # alpha_i * prod_{j<i}(1 - alpha_j)
    return w @ torch.sigmoid(g["colors"][order]) + bg * cum[..., -1:].exp()


def render_gsplat(g, view, K, H, W, bg=1.0, x0=0, y0=0):
    from gsplat import rasterization
    K = K.clone()
    K[0, 2] -= x0
    K[1, 2] -= y0
    img, alpha, _ = rasterization(
        g["means"], F.normalize(g["quats"], dim=-1), g["scales"].exp(), torch.sigmoid(g["opacities"]),
        torch.sigmoid(g["colors"]), view[None], K[None], W, H, near_plane=NEAR)
    return img[0] + bg * (1 - alpha[0])


RENDERERS = {"torch": render_torch, "gsplat": render_gsplat}


@torch.no_grad()
def render_image(g, view, K, H, W, backend="torch"):
    """Image complète, sans gradient. Le moteur "torch" la calcule par bandes si elle est trop lourde."""
    if backend == "gsplat":
        return render_gsplat(g, view, K, H, W).clamp(0, 1)
    strip = max(8, 128 * 128 * 4000 // (W * max(512, len(g["means"]))))
    parts = [render_torch(g, view, K, min(strip, H - y), W, y0=y) for y in range(0, H, strip)]
    return torch.cat(parts).clamp(0, 1)


def _optimizer(g, extent):
    lr = {"means": 2e-3 * extent, "scales": 1e-2, "quats": 2e-3, "opacities": 5e-2, "colors": 2e-2}
    return torch.optim.Adam([{"params": [g[k]], "lr": lr[k], "name": k} for k in KEYS], eps=1e-15)


def _densify(g, grad, max_n, extent, min_opacity=0.02):
    """Supprime les gaussiennes transparentes ou géantes, duplique celles au plus fort gradient."""
    g = {k: v.detach() for k, v in g.items()}
    size = g["scales"].exp().max(1)[0]
    dist = g["means"].norm(dim=1).clamp_min(extent)          # l'arrière-plan lointain peut être plus gros
    keep = (torch.sigmoid(g["opacities"]) > min_opacity) & (size < 0.5 * dist)
    g, grad = {k: v[keep] for k, v in g.items()}, grad[keep]
    n = min(max_n - len(grad), len(grad) // 3)
    if n > 0:
        top = grad.topk(n)[1]
        new = {k: v[top].clone() for k, v in g.items()}
        s = new["scales"].exp()
        noise = torch.randn(n, 3).to(s.device) * s
        new["means"] = new["means"] + (quat_to_rot(new["quats"]) @ noise[..., None])[..., 0]
        new["scales"] = new["scales"] - math.log(1.6)
        g["scales"][top] -= math.log(1.6)
        g = {k: torch.cat([g[k], new[k]]) for k in KEYS}
    return g


def fit(g, data, train_ids, cfg, device, backend="torch", iterations=None, densify=True, log=None):
    """Optimise les gaussiennes. data : images (V,H,W,3), views (V,4,4), K (V,3,3)."""
    render = RENDERERS[backend]
    torch.manual_seed(cfg["seed"])
    iterations = iterations or cfg["iterations"]
    images, views, Ks = (data[k].to(device) for k in ("images", "views", "K"))
    H, W = images.shape[1:3]
    ch, cw = (H, W) if backend == "gsplat" else (min(cfg["crop"], H), min(cfg["crop"], W))
    centers = -(views[:, :3, :3].transpose(1, 2) @ views[:, :3, 3:])[..., 0]
    extent = (centers - centers.mean(0)).norm(dim=1).max().item()
    g = {k: v.detach().clone().requires_grad_() for k, v in g.items()}
    opt = _optimizer(g, extent)
    acc = torch.zeros(len(g["means"]), device=device)
    for it in range(1, iterations + 1):
        decay = 0.01 ** (it / iterations)
        opt.param_groups[0]["lr"] = 2e-3 * extent * decay
        i = train_ids[torch.randint(len(train_ids), (1,)).item()]
        y0 = torch.randint(H - ch + 1, (1,)).item()
        x0 = torch.randint(W - cw + 1, (1,)).item()
        pred = render(g, views[i], Ks[i], ch, cw, x0=x0, y0=y0)
        gt = images[i, y0:y0 + ch, x0:x0 + cw]
        lam = cfg["lambda_ssim"]
        loss = (1 - lam) * (pred - gt).abs().mean() + lam * (1 - ssim(pred, gt))
        opt.zero_grad()
        loss.backward()
        acc += g["means"].grad.norm(dim=1)
        opt.step()
        if densify and it % cfg["densify_every"] == 0 and it <= cfg["densify_until"]:
            g = {k: v.requires_grad_() for k, v in _densify(g, acc, cfg["max_gaussians"], extent).items()}
            opt = _optimizer(g, extent)
            acc = torch.zeros(len(g["means"]), device=device)
        if cfg.get("clean_floaters") and it % cfg["densify_every"] == 0:
            # photos réelles : enlève les taches qui flottent devant une caméra et voilent l'image
            with torch.no_grad():
                d = torch.cdist(g["means"], centers).min(1)[0]
                keep = (d > 0.8) & (g["scales"].exp().max(1)[0] < 0.3 * d)
            g = {k: v.detach()[keep].requires_grad_() for k, v in g.items()}
            opt, acc = _optimizer(g, extent), acc[keep]
        if log and (it % 500 == 0 or it == iterations):
            log(f"itération {it:5d} | perte {loss.item():.4f} | {len(g['means'])} gaussiennes")
    return {k: v.detach() for k, v in g.items()}


@torch.no_grad()
def evaluate(g, data, ids, device, backend="torch"):
    H, W = data["images"].shape[1:3]
    p, s = [], []
    for i in ids:
        img = render_image(g, data["views"][i].to(device), data["K"][i].to(device), H, W, backend)
        gt = data["images"][i].to(device)
        p.append(psnr(img, gt))
        s.append(ssim(img, gt).item())
    return {"PSNR": sum(p) / len(p), "SSIM": sum(s) / len(s)}


def split_views(n, every=8):
    test = list(range(0, n, every))
    return [i for i in range(n) if i not in test], test
