"""Des photographies aux caméras : structure-from-motion avec pycolmap.

    python -m src.colmap --photos data/raw/photos --work data/processed/scene --max-side 800

Lancé dans son propre processus : sur Mac, pycolmap et PyTorch ne peuvent pas être chargés ensemble.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXT = {".jpg", ".jpeg", ".png", ".heic"}


def prepare_photos(src, dst, max_side=1200):
    """Copie les photos en JPEG réduit, orientation corrigée et métadonnées (GPS...) supprimées."""
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in Path(src).rglob("*") if f.suffix.lower() in EXT)
    for i, f in enumerate(files):
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        im.thumbnail((max_side, max_side))
        im.save(dst / f"{i:03d}.jpg", quality=95)
    return len(files)


def run_colmap(image_dir, work_dir):
    """Points d'intérêt, appariement, reconstruction, puis suppression de la distorsion."""
    import pycolmap
    work = Path(work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    db = work / "database.db"
    pycolmap.extract_features(db, image_dir, camera_mode=pycolmap.CameraMode.SINGLE)
    pycolmap.match_exhaustive(db)
    (work / "sparse").mkdir()
    maps = pycolmap.incremental_mapping(db, image_dir, work / "sparse")
    if not maps:
        raise RuntimeError("COLMAP n'a pas reconstruit la scène : ajoutez des photos avec plus de recouvrement.")
    best = max(maps, key=lambda k: maps[k].num_reg_images())
    pycolmap.undistort_images(work / "dense", work / "sparse" / str(best), image_dir)
    return work / "dense"


def upright(R):
    """Rotation qui amène sur +z la direction « haut » moyenne des caméras (COLMAP oriente la scène au hasard)."""
    up = -R[:, 1].mean(0)
    up /= np.linalg.norm(up)
    x = np.cross(up, np.eye(3)[np.abs(up).argmin()])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(up, x), up])


def export_scene(dense_dir, out, max_side=None):
    """Écrit images, caméras et points dans un seul fichier .npz. Recentre et redresse la scène, et met les caméras à une distance moyenne de 3."""
    import pycolmap
    dense = Path(dense_dir)
    rec = pycolmap.Reconstruction(dense / "sparse")
    images, views, Ks = [], [], []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        pose = im.cam_from_world
        M = np.eye(4)
        M[:3] = (pose() if callable(pose) else pose).matrix()      # méthode ou attribut selon la version
        K = np.array(rec.cameras[im.camera_id].calibration_matrix())
        pic = Image.open(dense / "images" / im.name).convert("RGB")
        if max_side and max(pic.size) > max_side:
            w0, h0 = pic.size
            s = max_side / max(w0, h0)
            pic = pic.resize((round(w0 * s), round(h0 * s)), Image.LANCZOS)
            K[0] *= pic.size[0] / w0
            K[1] *= pic.size[1] / h0
        images.append(np.asarray(pic, dtype=np.float32) / 255)
        views.append(M)
        Ks.append(K)
    pts = np.array([p.xyz for p in rec.points3D.values()])
    col = np.array([p.color for p in rec.points3D.values()]) / 255
    views = np.stack(views)
    centers = -(views[:, :3, :3].transpose(0, 2, 1) @ views[:, :3, 3:])[..., 0]
    mid = np.median(pts, axis=0)
    scale = 3.0 / np.linalg.norm(centers - mid, axis=1).mean()
    views[:, :3, 3] = scale * (views[:, :3, 3] + views[:, :3, :3] @ mid)
    pts = (pts - mid) * scale
    W = upright(views[:, :3, :3])
    views[:, :3, :3] = views[:, :3, :3] @ W.T
    pts = pts @ W.T
    keep = np.linalg.norm(pts, axis=1) < 40                         # points aberrants
    np.savez_compressed(out, images=(np.stack(images) * 255).round().astype(np.uint8),
                        views=views.astype(np.float32), K=np.stack(Ks).astype(np.float32),
                        points=pts[keep].astype(np.float32), colors=col[keep].astype(np.float32))
    return len(images), int(keep.sum())


def load_scene(path):
    """Relit le fichier .npz sous forme de tenseurs."""
    import torch
    with np.load(path) as d:
        scene = {k: torch.from_numpy(d[k]) for k in d.files}
    scene["images"] = scene["images"].float() / 255
    return scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photos", required=True)
    p.add_argument("--work", default="data/processed/scene")
    p.add_argument("--max-side", type=int, default=800)
    a = p.parse_args()
    work = Path(a.work)
    photos = work / "photos"
    if photos.exists():
        shutil.rmtree(photos)
    n = prepare_photos(a.photos, photos)
    if n < 3:
        raise SystemExit(f"{n} photo trouvée dans {a.photos} : il en faut 50 à 100.")
    dense = run_colmap(photos, work / "colmap")
    k, pts = export_scene(dense, work / "scene.npz", a.max_side)
    print(f"{k} photos sur {n} placées dans l'espace, {pts} points 3D -> {work / 'scene.npz'}")


if __name__ == "__main__":
    main()
