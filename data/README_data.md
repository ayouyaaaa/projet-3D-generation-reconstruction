# Fiche des données

## Source
ModelNet10 (Princeton) : 10 catégories d'objets 3D (maillages .off).
Référence : Wu et al., "3D ShapeNets: A Deep Representation for Volumetric Shapes", CVPR 2015.
Licence / conditions d'usage : à vérifier sur la page officielle du jeu de données avant le rapport.

## Sous-ensemble utilisé
- Catégories : chair, table, sofa
- Entraînement : 500 chaises, 392 tables, 500 canapés (graine 42)
- Découpage : 85 % entraînement, 15 % validation (stratifié), test officiel (300 objets)

## Prétraitement
- Échantillonnage de 1 024 points sur la surface de chaque objet
- Centrage en (0, 0, 0) et mise à l'échelle dans une sphère de rayon 1

## Reproduire
Lancer notebooks/01_data_modelnet.ipynb (téléchargement + conversion).
Les données ne sont pas stockées dans Git.
