"""Télécharge ModelNet10 (environ 450 Mo) et prépare data/processed/modelnet3.npz.

    python data/prepare_modelnet.py

Même traitement que notebooks/01_data_modelnet.ipynb. Le tirage des points sur les surfaces est ici fixé
par une graine : les nuages diffèrent donc légèrement de ceux du notebook.
"""
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from sklearn.model_selection import train_test_split
from tqdm import tqdm

URL = "http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
CATEGORIES, N_POINTS, MAX_TRAIN = ["chair", "table", "sofa"], 1024, 500


def off_to_points(path):
    pts = np.asarray(trimesh.load(path, force="mesh").sample(N_POINTS))
    pts = pts - pts.mean(axis=0)
    return (pts / np.linalg.norm(pts, axis=1).max()).astype(np.float32)


def build(root, split, limit=None):
    X, y = [], []
    for label, cat in enumerate(CATEGORIES):
        files = sorted((root / cat / split).glob("*.off"))
        if limit:
            random.shuffle(files)
            files = files[:limit]
        X += [off_to_points(f) for f in tqdm(files, desc=f"{split}-{cat}")]
        y += [label] * len(files)
    return np.stack(X), np.array(y)


if __name__ == "__main__":
    raw, out = Path("data/raw"), Path("data/processed")
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if not (raw / "ModelNet10").exists():
        if not (raw / "ModelNet10.zip").exists():
            urllib.request.urlretrieve(URL, raw / "ModelNet10.zip")
        zipfile.ZipFile(raw / "ModelNet10.zip").extractall(raw)
    random.seed(42)
    np.random.seed(42)
    X, y = build(raw / "ModelNet10", "train", MAX_TRAIN)
    Xte, yte = build(raw / "ModelNet10", "test")
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    np.savez(out / "modelnet3.npz", X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte)
    print(Xtr.shape, Xva.shape, Xte.shape)
