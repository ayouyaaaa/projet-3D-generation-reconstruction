# Génération et reconstruction 3D

Projet 6 d'IA générative visuelle, en deux parties :

1. **Génération** : un VAE apprend à produire des nuages de points de chaises, tables et canapés (ModelNet10).
2. **Reconstruction** : une scène vue sous plusieurs angles est reconstruite par Gaussian Splatting, puis compressée.

![Reconstruction et compression](results/gs_synthese/comparaison.png)

![Photos réelles](results/gs_co3d/apercu.png)

> **Photographies.** Elles viennent du jeu public CO3Dv2 (Reizenstein et al., ICCV 2021) et n'ont pas été prises pour ce projet.

Rapport : [PDF](report/rapport.pdf) · Présentation : [PDF](report/presentation.pdf)

## Résultats principaux

**Génération** (moyenne sur 3 graines, gaussienne ajustée) :

| Beta | Chamfer (test) ↓ | MMD ↓ | COV ↑ |
|---|---|---|---|
| 0,00001 | 0,0052 | 0,0097 | 0,30 |
| **0,0001** | 0,0061 | 0,0081 | 0,41 |
| 0,001 | 0,0103 | 0,0099 | 0,16 |
| Vrais objets (repère) | – | 0,0097 | 0,50 |

**Reconstruction** (scène de synthèse, vues de test, Mac M1 Pro) :

| Gaussiennes | Taille en 32 bits | Taille quantifiée | PSNR (quantifié) | SSIM (quantifié) | Images par seconde |
|---|---|---|---|---|---|
| 3632 (100 %) | 199 Ko | 60 Ko | 30,2 dB | 0,958 | 11 |
| 1816 (50 %) | 99 Ko | 30 Ko | 28,2 dB | 0,937 | 21 |
| 908 (25 %) | 50 Ko | 15 Ko | 25,8 dB | 0,884 | 37 |
| 363 (10 %) | 20 Ko | 6 Ko | 22,3 dB | 0,765 | 66 |

**Reconstruction** (80 photos réelles de CO3Dv2, vues de test) :

| Gaussiennes | Taille en 32 bits | Taille quantifiée | PSNR (quantifié) | SSIM (quantifié) | Images par seconde |
|---|---|---|---|---|---|
| 9950 (100 %) | 544 Ko | 165 Ko | 16,8 dB | 0,686 | 8 |
| 4966 (50 %) | 272 Ko | 83 Ko | 15,7 dB | 0,615 | 13 |
| 2480 (25 %) | 136 Ko | 41 Ko | 14,8 dB | 0,527 | 18 |
| 986 (10 %) | 54 Ko | 16 Ko | 13,3 dB | 0,458 | 31 |

L'objet est net ; le PSNR est bas à cause du décor et de l'exposition variable (détails dans le rapport).

Les fichiers `results/vae_beta_comparison.*` viennent des premiers essais, avec l'ancienne formule de COV :
utiliser `results/vae_runs.json`.

![Démo](results/demo_scene.jpg)

Analyse complète : [report/rapport.pdf](report/rapport.pdf).

## Installation

```bash
pip install -r requirements.txt
```

## Lancement

| Étape | Commande |
|---|---|
| Préparer ModelNet10 | `python data/prepare_modelnet.py` |
| Entraîner et évaluer les VAE | `python -m src.train_vae` |
| Reconstruire la scène de synthèse | `python -m src.reconstruct` |
| Télécharger 80 photos de CO3Dv2 | `python data/download_co3d.py` |
| Photos → caméras (COLMAP) | `python -m src.colmap --photos data/raw/photos --max-side 256` |
| Reconstruire les photos | `python -m src.reconstruct --scene data/processed/scene/scene.npz --iterations 5000 --max-gaussians 10000 --clean-floaters --out results/gs_co3d` |
| Démo | `python -m demo.app` |
| Tests | `python -m pytest tests` |

Les modèles entraînés ne sont pas dans Git : la démo des formes demande d'avoir lancé l'entraînement du VAE.
La scène compressée est fournie, donc la visite 3D fonctionne tout de suite.

## Notebooks

| Notebook | Contenu |
|---|---|
| `01_data_modelnet` | Téléchargement et préparation des nuages de points |
| `02_baseline_autoencoder` | Autoencodeur PointNet de référence |
| `03_vae_generatif` | VAE et premiers essais sur beta |
| `04_gaussian_splatting` | Caméras, reconstruction, compression, vidéo |
| `05_evaluation` | Tableaux et figures des deux parties |
| `06_demo` | Application interactive |
| `07_photos_reelles_co3d` | Reconstruction de vraies photos (CO3Dv2) |

## Organisation

`src/` code réutilisable · `configs/` paramètres · `data/` préparation et fiche des données · `results/` figures et mesures ·
`demo/` application · `report/` rapport · `docs/` licences, fiche du modèle, éthique, soutenance · `tests/` tests

## Auteur

Aya Benzine et Kourdi Hasnae. Une partie du code et de la rédaction a été réalisée avec l'aide de Claude (voir les commits).
