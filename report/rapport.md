<div class="title">

# Génération et reconstruction 3D

Projet 6 · IA générative visuelle

Aya Benzine et Kourdi Hasnae

</div>

## Résumé

Ce projet étudie deux façons de produire de la 3D. La première génère des formes nouvelles : un auto-encodeur variationnel (VAE) apprend à produire des nuages de 1 024 points à partir de chaises, de tables et de canapés du jeu ModelNet10. La seconde reconstruit une scène à partir d'images prises sous plusieurs angles, avec une implémentation compacte du Gaussian Splatting, puis réduit la taille du modèle obtenu.

Avec le meilleur réglage du VAE (beta = 0,0001), les formes générées couvrent 41 % des objets de test, contre 50 % pour de vrais objets d'entraînement. La scène reconstruite atteint un PSNR de 30,2 dB sur des vues jamais apprises. Coder les gaussiennes sur 8 et 16 bits divise leur taille par 3,3 sans perte visible ; en supprimer la moitié double presque la vitesse, pour une perte de 1,9 dB.

Sur 80 photographies réelles d'une borne à incendie, l'objet est bien reconstruit, mais l'arrière-plan reste flou et le PSNR tombe à 16,8 dB.

**Origine des photographies.** Elles viennent du jeu public CO3Dv2 et n'ont pas été prises pour ce projet, alors que le sujet demandait un jeu propre à l'équipe. C'est la principale limite de ce travail.

## 1. Objectifs

Le sujet demande quatre choses : générer des formes simples, photographier un objet sous plusieurs angles, reconstruire la scène par Gaussian Splatting, puis réduire la taille du modèle et mesurer sa vitesse. L'ensemble doit fonctionner avec 12 Go de mémoire graphique au maximum.

Les deux parties se complètent. Un modèle génératif apprend ce que des objets d'une même famille ont en commun ; il invente, mais reste approximatif. Une reconstruction ne connaît qu'une seule scène ; elle est fidèle, mais n'invente rien.

## 2. Données

**ModelNet10.** Trois catégories sont utilisées : 500 chaises, 392 tables et 500 canapés, soit 1 392 objets. Ils sont répartis entre entraînement (1 183) et validation (209), en gardant les mêmes proportions de catégories. Le test est celui du jeu officiel : 300 objets, 100 par catégorie. Chaque maillage devient un nuage de 1 024 points tirés sur sa surface, centré, puis ramené dans une sphère de rayon 1.

**Scène de synthèse.** Un cube, une sphère et un cylindre texturés sont posés sur un disque. Soixante vues de 128 × 128 pixels sont calculées par lancer de rayons, à trois hauteurs de caméra, comme lors d'une prise de vue au smartphone. Une vue sur huit est réservée au test : 52 vues servent à l'entraînement et 8 à l'évaluation. L'intérêt de cette scène est que la position exacte des caméras est connue, ce qui permet de vérifier chaque étape séparément.

**Photographies réelles.** Elles viennent du sous-ensemble « single-sequence » de CO3Dv2, cité comme alternative dans le sujet : une borne à incendie filmée en tournant autour. Sur 202 images, 80 sont gardées, à intervalles réguliers, et réduites à 144 × 256 pixels ; 70 servent à l'entraînement et 10 au test.

## 3. Génération de formes

### 3.1 Méthode

**Autoencodeur de référence.** L'encodeur suit l'idée de PointNet : les mêmes couches sont appliquées à chaque point, puis un maximum sur tous les points donne un vecteur qui ne dépend pas de leur ordre. Ce vecteur est réduit à 128 nombres, le code latent. Le décodeur, formé de trois couches linéaires, en tire 1 024 points. L'erreur est la distance de Chamfer : pour chaque point d'un nuage, on mesure le carré de la distance au point le plus proche de l'autre nuage, puis on fait la moyenne dans les deux sens.

**VAE.** Un autoencodeur reconstruit, mais ne dit pas quels codes correspondent à des formes plausibles. Le VAE associe à chaque objet une petite distribution de codes et ajoute un terme de Kullback-Leibler (KL) qui rapproche ces distributions d'une loi normale. La perte est : Chamfer + beta × KL. Beta règle le compromis : trop faible, l'espace latent reste désordonné ; trop fort, le modèle perd les détails. Beta augmente progressivement pendant les 30 premières époques.

**Deux façons de tirer un code.** Soit directement dans la loi normale N(0, I), soit dans une gaussienne ajustée sur les codes des objets d'entraînement.

### 3.2 Mesures

- **MMD** : pour chaque objet réel, distance à la forme générée la plus proche, en moyenne. Plus elle est basse, mieux c'est.
- **COV** : part des objets réels qui sont le plus proche voisin d'au moins une forme générée. Elle mesure la diversité ; plus elle est haute, mieux c'est.

Une première version du code calculait COV à l'envers, en cherchant la forme générée la plus proche de chaque objet réel. Dans un cas d'effondrement où toutes les formes générées ressemblent à un seul objet sur quatre, elle donnait 0,50 au lieu de 0,25. La formule a été corrigée, puis protégée par un test automatique, et tous les entraînements ont été refaits avec trois graines par valeur de beta.

Comme repère, les mêmes mesures sont calculées en remplaçant les 300 formes générées par 300 vrais objets d'entraînement.

### 3.3 Résultats

L'autoencodeur de référence atteint une distance de Chamfer de 0,0049 sur le test.

![Autoencodeur : objets de test et reconstructions](../results/ae_reconstructions.png)

| Beta | Reconstruction (Chamfer) | MMD, loi normale | COV, loi normale | MMD, gaussienne ajustée | COV, gaussienne ajustée |
|---|---|---|---|---|---|
| 0,00001 | 0,0052 ± 0,0000 | 0,0121 ± 0,0003 | 0,18 ± 0,04 | 0,0097 ± 0,0002 | 0,30 ± 0,01 |
| 0,0001 | 0,0061 ± 0,0001 | 0,0082 ± 0,0001 | 0,38 ± 0,01 | 0,0081 ± 0,0002 | 0,41 ± 0,02 |
| 0,001 | 0,0103 ± 0,0004 | 0,0084 ± 0,0002 | 0,24 ± 0,02 | 0,0099 ± 0,0005 | 0,16 ± 0,04 |
| Vrais objets (repère) | – | 0,0097 | 0,50 | 0,0097 | 0,50 |

Moyenne ± écart-type sur trois graines. Les deux dernières colonnes utilisent la gaussienne ajustée sur les codes d'entraînement.

![Effet de beta, moyenne et écart-type sur trois graines](../results/vae_beta_curves.png)

**Beta = 0,0001 est le meilleur compromis.** C'est lui qui donne la meilleure MMD et la meilleure COV, quelle que soit la façon de tirer les codes, et l'avantage dépasse nettement les écarts entre graines, sauf pour la MMD en tirant dans la loi normale, où beta = 0,001 est presque à égalité.

- Avec beta = 0,00001, la reconstruction est la plus précise, mais les codes s'éloignent de la loi normale : en tirant directement dans celle-ci, COV tombe à 0,18. Ajuster une gaussienne corrige une partie du problème (0,30).
- Avec beta = 0,001, le terme KL écrase l'information : la reconstruction se dégrade nettement et les formes se ressemblent (COV de 0,24 et 0,16). On le voit sur la figure suivante, où les points s'accumulent toujours aux mêmes endroits.

**La correction de COV change la conclusion.** Avec l'ancienne formule, beta = 0,001 obtenait la meilleure COV (0,47 en tirant dans la loi normale) et semblait donc le plus diversifié. C'est en réalité l'un des moins diversifiés.

**Une limite de MMD.** Le VAE obtient une MMD plus basse que de vrais objets. Cela ne veut pas dire que ses formes sont meilleures : une forme moyenne, un peu floue, est assez proche de beaucoup d'objets à la fois. Il faut donc lire MMD avec COV et regarder les images.

![Formes générées pour chaque valeur de beta](../results/vae_generated.png)

**Le modèle recopie-t-il ses données ?** Rien ne l'indique. La distance médiane au plus proche objet d'entraînement est de 0,0059 pour 100 formes générées et de 0,0059 pour 100 objets de test jamais vus. Une copie donnerait une distance bien plus petite pour les formes générées.

## 4. Reconstruction par Gaussian Splatting

### 4.1 Méthode

La scène est décrite par un ensemble de gaussiennes 3D. Chacune a une position, trois tailles, une orientation, une opacité et une couleur. Pour calculer une image :

1. chaque gaussienne est projetée sur l'image, où elle devient une tache elliptique ;
2. les taches sont triées de la plus proche à la plus lointaine ;
3. la couleur d'un pixel est la somme des couleurs, pondérées par leur opacité et par la lumière que laissent passer les taches situées devant.

Toutes ces opérations sont dérivables. On compare donc l'image calculée à la vraie image, et on corrige les gaussiennes par descente de gradient. La perte combine l'écart absolu (80 %) et la similarité structurelle SSIM (20 %). Toutes les 300 itérations, les gaussiennes presque transparentes sont supprimées, et celles dont le gradient est le plus fort sont dédoublées.

Le moteur de rendu est écrit en PyTorch pur dans `src/gaussians.py`. Par rapport à la méthode d'origine, la couleur est constante, sans harmoniques sphériques : les reflets ne peuvent donc pas être représentés. Le code peut aussi appeler la bibliothèque `gsplat` sur une carte NVIDIA ; cette voie n'a pas été exécutée.

**Position des caméras.** Avec des photographies, ces positions sont inconnues. COLMAP les retrouve en appariant des points visibles sur plusieurs images. Cette étape a été vérifiée sur les 60 vues de synthèse, rendues en 640 × 640 pixels et traitées comme des photos : toutes les vues sont placées, avec une erreur moyenne de position égale à 0,1 % de la distance entre la caméra et la scène, et une distance focale juste à 0,5 % près.

### 4.2 Réduction de la taille

- **Élagage** : on ne garde que les gaussiennes les plus importantes, selon leur opacité multipliée par leur surface, puis on réentraîne pendant 400 itérations.
- **Quantification** : les positions sont codées sur 16 bits et les autres attributs sur 8 bits, au lieu de 32.

### 4.3 Résultats

| Gaussiennes | Taille en 32 bits | Taille quantifiée | PSNR (quantifié) | SSIM (quantifié) | Images par seconde |
|---|---|---|---|---|---|
| 3632 (100 %) | 199 Ko | 60 Ko | 30,2 dB | 0,958 | 11 |
| 1816 (50 %) | 99 Ko | 30 Ko | 28,2 dB | 0,937 | 21 |
| 908 (25 %) | 50 Ko | 15 Ko | 25,8 dB | 0,884 | 37 |
| 363 (10 %) | 20 Ko | 6 Ko | 22,3 dB | 0,765 | 66 |

Moyennes sur les 8 vues de test. Entraînement : 102 secondes sur un Mac M1 Pro.

![Vues de test : image attendue, puis reconstructions de plus en plus réduites](../results/gs_synthese/comparaison.png)

**La quantification est presque gratuite.** Elle divise la taille par 3,3 et coûte environ 0,01 dB : c'est la première compression à appliquer.

**L'élagage est un vrai compromis.** Garder la moitié des gaussiennes fait passer de 11 à 21 images par seconde et reste visuellement proche de l'original. À 25 %, les textures se brouillent. À 10 %, seules les formes et les couleurs générales subsistent. Les deux techniques combinées, à 50 %, réduisent la taille de 199 à 30 Ko.

**Avec les caméras retrouvées par COLMAP**, au lieu des caméras exactes, le PSNR est de 31,4 dB, contre 30,2 dB. La reconstruction ne souffre donc pas de l'estimation des caméras. Le léger gain vient sans doute du départ : COLMAP fournit des points déjà situés sur les objets, alors que l'autre essai part de points tirés au hasard. Ces deux essais n'ont été faits qu'avec une seule graine.

![Qualité en fonction de la taille](../results/gs_compromis.png)

### 4.4 Photographies réelles

COLMAP place les 80 photos dans l'espace. L'entraînement dure 3 minutes environ, avec 10 000 gaussiennes au plus.

| Gaussiennes | Taille en 32 bits | Taille quantifiée | PSNR (quantifié) | SSIM (quantifié) | Images par seconde |
|---|---|---|---|---|---|
| 9950 (100 %) | 544 Ko | 165 Ko | 16,8 dB | 0,686 | 8 |
| 4966 (50 %) | 272 Ko | 83 Ko | 15,7 dB | 0,615 | 13 |
| 2480 (25 %) | 136 Ko | 41 Ko | 14,8 dB | 0,527 | 18 |
| 986 (10 %) | 54 Ko | 16 Ko | 13,3 dB | 0,458 | 31 |

![Photographie de test, puis reconstructions de plus en plus réduites (photo : CO3Dv2)](../results/gs_co3d/apercu.png)

**L'objet est net, le décor l'est moins.** La borne, son ombre et la dalle sont fidèles. L'herbe et les bâtiments, plus lointains et vus sous moins d'angles, restent flous.

**Pourquoi un PSNR aussi bas ?** Une partie de l'écart vient de l'exposition automatique du téléphone, qui change la luminosité d'une photo à l'autre, alors que le modèle n'a qu'une couleur par gaussienne. En ajustant les couleurs de chaque image avant de comparer, le PSNR passe de 16,8 à 19,3 dB. Le reste vient sans doute surtout du décor et de l'ombre du photographe, qui bouge avec lui.

**Des gaussiennes flottantes.** Un premier essai, à 15,1 dB, montrait un voile sombre : de grandes gaussiennes se plaçaient juste devant certaines caméras pour imiter ces variations de lumière. Garder les points lointains du décor et supprimer régulièrement les gaussiennes trop proches des caméras a fait gagner 1,7 dB. Ces réglages ont été choisis en regardant les vues de test : le score est donc légèrement optimiste.

**L'élagage coûte plus cher ici.** À 25 %, la borne perd déjà sa forme : une scène réelle a besoin de plus de gaussiennes qu'une scène simple. La quantification reste sans effet visible.

## 5. Démonstration

L'application Gradio (`python -m demo.app`) comporte deux onglets. Le premier génère une forme et passe progressivement d'une forme à une autre dans l'espace latent. Le second permet de tourner autour de la scène reconstruite et de comparer les niveaux de compression. Une vidéo du tour de la scène est fournie dans `results/gs_synthese/orbite.mp4`.

![Démo : une forme générée](../results/demo_formes.jpg)

![Démo : la scène reconstruite](../results/demo_scene.jpg)

## 6. Limites

- **Photographies d'un jeu public.** La prise de vue, qui fait partie du sujet, n'a pas été réalisée. Le code accepte n'importe quel dossier de photos.
- **Résolution réduite.** 128 × 128 pixels pour la synthèse, 144 × 256 pour les photos.
- **Vitesse.** Les mesures dépendent de la machine (ici un Mac M1 Pro) et du moteur PyTorch, bien plus lent qu'un moteur spécialisé. Elles servent à comparer les niveaux de compression entre eux.
- **Formes générées floues.** La distance de Chamfer tolère une répartition inégale des points, ce qui donne des pieds de chaise peu nets.
- **Pas de contrôle de la catégorie.** On ne peut pas demander « une table » ; un VAE conditionnel le permettrait.

## 7. Conclusion

Le projet fournit une chaîne complète et reproductible pour les deux parties. Côté génération, l'étude de beta montre un optimum net à 0,0001, et la correction de COV rappelle qu'une métrique fausse peut inverser une conclusion. Côté reconstruction, un moteur de Gaussian Splatting de quelques centaines de lignes suffit à reconstruire une scène simple et un objet réel, et la quantification réduit fortement sa taille sans perte visible.

La suite serait de photographier un objet soi-même, puis de compenser les variations d'exposition entre les photos et d'utiliser `gsplat` sur une carte NVIDIA pour travailler avec plus de gaussiennes.

## Références

1. Wu et al., *3D ShapeNets: A Deep Representation for Volumetric Shapes*, CVPR 2015.
2. Qi et al., *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*, CVPR 2017.
3. Kingma et Welling, *Auto-Encoding Variational Bayes*, ICLR 2014.
4. Achlioptas et al., *Learning Representations and Generative Models for 3D Point Clouds*, ICML 2018.
5. Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, ACM Transactions on Graphics, 2023.
6. Reizenstein et al., *Common Objects in 3D: Large-Scale Learning and Evaluation of Real-life 3D Category Reconstruction*, ICCV 2021.
7. Schönberger et Frahm, *Structure-from-Motion Revisited*, CVPR 2016.

**Assistance.** Une partie du code, des expériences et de la rédaction a été réalisée avec l'aide de Claude ; les commits concernés le mentionnent.
