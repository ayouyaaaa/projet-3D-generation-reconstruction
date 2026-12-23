"""Scène de synthèse (caméras connues) : sert à valider le code sans photographies.

Un cube, une sphère et un cylindre texturés sur un sol, rendus par lancer de rayons.
"""
import math

import torch


def look_at(eye, target=(0.0, 0.0, 0.35)):
    """Matrice monde -> caméra (convention OpenCV : x droite, y bas, z avant)."""
    eye = torch.as_tensor(eye, dtype=torch.float32)
    f = torch.as_tensor(target, dtype=torch.float32) - eye
    f = f / f.norm()
    r = torch.linalg.cross(f, torch.tensor([0.0, 0.0, 1.0]))
    r = r / r.norm()
    R = torch.stack([r, torch.linalg.cross(f, r), f])
    V = torch.eye(4)
    V[:3, :3], V[:3, 3] = R, -R @ eye
    return V


def orbit(n, radius=3.0, heights=(0.8, 1.4, 2.0), turns=None):
    """Caméras réparties sur plusieurs hauteurs, comme pour une prise de vue au smartphone."""
    views = []
    for i in range(n):
        h = heights[i % len(heights)]
        a = 2 * math.pi * i / n * (turns or 1)
        r = math.sqrt(max(radius ** 2 - h ** 2, 0.1))
        views.append(look_at((r * math.cos(a), r * math.sin(a), h)))
    return torch.stack(views)


def intrinsics(size, fov=45.0):
    f = 0.5 * size / math.tan(math.radians(fov) / 2)
    return torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])


def _hash(c):
    v = torch.sin((c * torch.tensor([12.9898, 78.233, 37.719], dtype=c.dtype)).sum(-1)) * 43758.5453
    return v - v.floor()


def _texture(p, base, alt, freq):
    """Damier + taches pseudo-aléatoires : donne des points d'intérêt à COLMAP."""
    p = p + 1e-4
    chk = (torch.floor(p * freq).sum(-1) % 2 == 0).to(p.dtype)[..., None]
    col = chk * torch.tensor(base, dtype=p.dtype) + (1 - chk) * torch.tensor(alt, dtype=p.dtype)
    return col * (0.65 + 0.35 * _hash(torch.floor(p * freq * 3))[..., None])


def render_scene(view, K, size, ss=3):
    """Image (size, size, 3) sur fond blanc, avec suréchantillonnage ss x ss."""
    n, dt = size * ss, torch.float64
    u = (torch.arange(n, dtype=dt) + 0.5) / ss
    y, x = torch.meshgrid(u, u, indexing="ij")
    K, view = K.to(dt), view.to(dt)
    d = torch.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], torch.ones_like(x)], -1)
    d = d @ view[:3, :3]
    d = (d / d.norm(dim=-1, keepdim=True)).reshape(-1, 3)
    o = -view[:3, :3].T @ view[:3, 3]
    tbest = torch.full((len(d),), 1e9, dtype=dt)
    col = torch.ones(len(d), 3, dtype=dt)
    light = torch.tensor([0.4, 0.3, 0.866], dtype=dt)

    def put(t, ok, normal, base, alt, freq):
        nonlocal tbest, col
        ok = ok & (t > 1e-3) & (t < tbest)
        p = o + t[:, None] * d
        nn = normal(p)
        shade = 0.55 + 0.45 * (nn @ light).clamp_min(0)[:, None]
        col = torch.where(ok[:, None], _texture(p, base, alt, freq) * shade, col)
        tbest = torch.where(ok, t, tbest)

    up = lambda p: torch.tensor([0.0, 0, 1], dtype=dt).expand_as(p)
    # sol : disque de rayon 1.2
    t = -o[2] / d[:, 2]
    put(t, ((o + t[:, None] * d)[:, :2].norm(dim=-1) < 1.2), up, (.80, .74, .62), (.55, .50, .42), 4.0)
    # cube
    c, h = torch.tensor([-0.45, -0.25, 0.3], dtype=dt), 0.3
    t1, t2 = (c - h - o) / d, (c + h - o) / d
    tn, tf = torch.minimum(t1, t2).max(-1)[0], torch.maximum(t1, t2).min(-1)[0]

    def cube_n(p):
        q = (p - c) / h
        return torch.nn.functional.one_hot(q.abs().argmax(-1), 3).to(dt) * q.sign()
    put(tn, tn < tf, cube_n, (.85, .25, .20), (.95, .75, .25), 5.0)
    # sphère
    c2, r2 = torch.tensor([0.45, -0.35, 0.35], dtype=dt), 0.35
    b = (d * (o - c2)).sum(-1)
    disc = b ** 2 - ((o - c2) ** 2).sum() + r2 ** 2
    put(-b - disc.clamp_min(0).sqrt(), disc > 0, lambda p: (p - c2) / r2, (.15, .40, .75), (.75, .88, .95), 5.0)
    # cylindre vertical
    c3, r3, H = torch.tensor([0.1, 0.5], dtype=dt), 0.25, 0.9
    oc, dd = o[:2] - c3, d[:, :2]
    A, B = (dd ** 2).sum(-1), (dd * oc).sum(-1)
    disc = B ** 2 - A * ((oc ** 2).sum() - r3 ** 2)
    t = (-B - disc.clamp_min(0).sqrt()) / A
    z = o[2] + t * d[:, 2]

    def cyl_n(p):
        return torch.cat([(p[:, :2] - c3) / r3, torch.zeros_like(p[:, :1])], -1)
    put(t, (disc > 0) & (z > 0) & (z < H), cyl_n, (.20, .60, .35), (.90, .92, .75), 5.0)
    t = (H - o[2]) / d[:, 2]
    put(t, ((o + t[:, None] * d)[:, :2] - c3).norm(dim=-1) < r3, up, (.20, .60, .35), (.90, .92, .75), 5.0)

    img = col.reshape(n, n, 3).permute(2, 0, 1)[None]
    return torch.nn.functional.avg_pool2d(img, ss)[0].permute(1, 2, 0).float().clamp(0, 1)


def make_dataset(n_views=60, size=128):
    K = intrinsics(size)
    views = orbit(n_views)
    images = torch.stack([render_scene(v, K, size) for v in views])
    g = torch.Generator().manual_seed(0)
    pts = torch.rand(1500, 3, generator=g) * torch.tensor([2.4, 2.4, 1.0]) - torch.tensor([1.2, 1.2, 0.0])
    return {"images": images, "views": views, "K": K.expand(n_views, 3, 3).clone(),
            "points": pts, "colors": torch.full((1500, 3), 0.5)}


def main():
    """Écrit les vues de la scène comme des photographies, pour tester toute la chaîne COLMAP."""
    import argparse
    from pathlib import Path

    from PIL import Image
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw/photos_synthese")
    p.add_argument("--views", type=int, default=60)
    p.add_argument("--size", type=int, default=640)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    K = intrinsics(a.size)
    for i, v in enumerate(orbit(a.views)):
        im = (render_scene(v, K, a.size, ss=2).numpy() * 255).astype("uint8")
        Image.fromarray(im).save(out / f"{i:03d}.png")
    print(a.views, "vues écrites dans", out)


if __name__ == "__main__":
    main()
