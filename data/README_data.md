# Fiche des données

## ModelNet10 (partie génération)
- Source : Princeton, https://modelnet.cs.princeton.edu/ ; 10 catégories d'objets 3D (maillages .off).
- Référence : Wu et al., « 3D ShapeNets: A Deep Representation for Volumetric Shapes », CVPR 2015.
- Conditions d'usage : la page officielle, consultée le 23 décembre 2026, n'affiche pas de licence explicite.
  Usage limité ici à un travail universitaire ; les données ne sont pas redistribuées.

### Sous-ensemble utilisé
- Catégories : chair, table, sofa
- 500 chaises, 392 tables, 500 canapés (graine 42), soit 1 392 objets
- Découpage stratifié : 1 183 pour l'entraînement (85 %), 209 pour la validation (15 %) ; test officiel de 300 objets

### Prétraitement
- 1 024 points tirés sur la surface de chaque objet
- Centrage en (0, 0, 0) et mise à l'échelle dans une sphère de rayon 1

### Reproduire
`python data/prepare_modelnet.py` ou `notebooks/01_data_modelnet.ipynb`.

## Scène de synthèse (validation du Gaussian Splatting)
- 60 vues d'un cube, d'une sphère et d'un cylindre texturés, calculées par `src/scene.py`. Aucun téléchargement.
- Une vue sur 8 est gardée pour le test (8 vues), les 52 autres servent à l'entraînement.

## Photographies réelles : CO3Dv2
- Source : Reizenstein et al., « Common Objects in 3D », ICCV 2021, https://github.com/facebookresearch/co3d
- Séquence `hydrant/411_56064_108483` du sous-ensemble « single-sequence » : 80 images sur 202.
- **Ces photos n'ont pas été prises par l'équipe.** Elles ne sont pas stockées dans Git, sauf quelques vignettes de résultats.
- Reproduire : `python data/download_co3d.py` (environ 10 Mo).

## Utiliser ses propres photographies
Déposer 50 à 100 photos dans `data/raw/photos/` (dossier ignoré par Git), puis lancer le notebook 04.
- Un seul objet immobile, mat et texturé ; pas de verre, de métal brillant ni de personne dans le champ.
- Trois tours complets, à trois hauteurs ; environ 70 % de recouvrement entre deux photos voisines.
- Lumière constante, sans flash ; zoom, mise au point et exposition verrouillés.
- `src/colmap.py` réduit les photos et supprime leurs métadonnées, dont la position GPS.

Les données ne sont pas stockées dans Git.
