"""Chargement du sous-ensemble ModelNet10 produit par notebooks/01_data_modelnet.ipynb."""
import numpy as np
import torch

CATEGORIES = ["chair", "table", "sofa"]


def load_modelnet(path="data/processed/modelnet3.npz"):
    d = np.load(path)
    X = {s: torch.tensor(d[f"X_{s}"], dtype=torch.float32) for s in ("train", "val", "test")}
    y = {s: d[f"y_{s}"] for s in ("train", "val", "test")}
    return X, y


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
