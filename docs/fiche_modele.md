# Fiche des modèles

## VAE de nuages de points
- **Rôle** : générer des nuages de 1 024 points ressemblant à des chaises, tables ou canapés.
- **Architecture** : encodeur de type PointNet, code latent de 128 nombres, décodeur à trois couches ; 4,05 millions de paramètres.
- **Entraînement** : 1 183 objets de ModelNet10, 150 époques, Adam (0,001), perte Chamfer + beta × KL.
- **Mesures** : voir `results/vae_runs.json` (3 valeurs de beta, 3 graines).
- **Limites** : formes floues, pas de choix de la catégorie, aucun usage industriel ou de conception.

## Gaussian Splatting
- **Rôle** : représenter une seule scène fixe et la revoir sous un nouvel angle.
- **Paramètres** : 14 nombres par gaussienne (position, taille, orientation, opacité, couleur) ; 4 000 gaussiennes au plus
  pour la scène de synthèse.
- **Entraînement** : 52 vues de 128 × 128 pixels, 3 000 itérations.
- **Photos réelles** : 70 vues de 144 × 256 pixels, 5 000 itérations, 10 000 gaussiennes au plus.
- **Mesures** : voir `results/gs_synthese/metrics.json` et `results/gs_co3d/metrics.json`.
- **Limites** : pas de reflets (couleur constante), scène immobile, qualité faible loin des vues d'entraînement.
  Sur les photos réelles, le décor lointain est flou. Le moteur `gsplat` n'a pas été exécuté.
