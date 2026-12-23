# Plan de la soutenance (10 minutes)

| Temps | Contenu | Support |
|---|---|---|
| 0:00 – 1:00 | Le sujet : générer des formes, reconstruire une scène | Une forme générée et la vidéo |
| 1:00 – 2:30 | Données : ModelNet10, nuages de 1 024 points ; prise de vue | Fiche des données |
| 2:30 – 4:30 | Autoencodeur puis VAE ; rôle de beta | `vae_beta_curves.png`, `vae_generated.png` |
| 4:30 – 5:30 | MMD et COV ; l'erreur de COV trouvée et corrigée | Schéma « réel ↔ généré » |
| 5:30 – 7:30 | Gaussian Splatting : projection, ordre, transparence ; compression | `comparaison.png`, tableau |
| 7:30 – 9:00 | Démo en direct (garder la vidéo en secours) | `python -m demo.app` |
| 9:00 – 10:00 | Limites et suite | Rapport, conclusion |

## Questions probables
- **Pourquoi un VAE plutôt qu'un autoencodeur ?** L'espace latent d'un autoencodeur n'a pas de forme imposée : un code tiré
  au hasard peut ne correspondre à rien. Le terme KL rapproche les codes d'une loi normale dont on sait tirer.
- **Pourquoi la distance de Chamfer ?** Un nuage n'a pas d'ordre ; Chamfer compare chaque point à son plus proche voisin.
- **Pourquoi MMD et COV ensemble ?** MMD mesure la qualité, COV la diversité. Un modèle qui répète une belle chaise
  garde une bonne MMD pour les chaises mais a une COV très basse.
- **Pourquoi trier les gaussiennes ?** Celles de devant cachent celles de derrière ; la couleur dépend de l'ordre.
- **Pourquoi garder des vues de test ?** Une scène peut être parfaite sur les photos apprises et fausse entre elles.
