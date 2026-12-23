# Détection de somnolence au volant

[English](README.md) | **Français**

Un petit projet de vision par ordinateur qui surveille les yeux d'un conducteur et déclenche une alarme quand ils restent fermés environ 1,5 seconde. MediaPipe trouve les yeux, et **un CNN que j'ai construit et entraîné moi-même** (PyTorch) décide, image par image, si chaque œil est ouvert ou fermé. Je le compare à la méthode classique de l'Eye Aspect Ratio (EAR) sur 303 images de 19 conducteurs que j'ai notées à la main.

![Démo : le conducteur ferme les yeux et l'alarme se déclenche](outputs/demo_preview.gif)

Démo complète avec le son : [outputs/demo.mp4](outputs/demo.mp4) (42 s)

## Résultats

Ce sont des images que le modèle n'a jamais vues pendant l'entraînement : 303 images de 19 conducteurs du dataset [NITYMED](#datasets-et-crédits), chacune notée « ouvert » ou « fermé » à la main. « Fermé » est la classe à détecter.

| Méthode | Yeux fermés trouvés (rappel) | Précision | F1 | Exactitude |
|---|---|---|---|---|
| **Mon CNN (v2)** | **99,2 %** (121 sur 122) | 75,6 % | **85,8 %** | **86,8 %** |
| EAR (seuil 0,20) | 94,3 % (115 sur 122) | 77,2 % | 84,9 % | 86,5 % |
| Mon CNN (v1) | 95,9 % (117 sur 122) | 72,2 % | 82,4 % | 83,5 % |

![Graphique comparant CNN v1, CNN v2 et EAR](outputs/comparaison_cnn_ear.png)

En bref, le CNN ne rate presque aucun œil fermé. Ses erreurs sont surtout des « fermé » à tort sur des yeux à moitié fermés, plissés par un sourire, ou qui regardent vers le bas. La règle d'alarme en élimine la plupart : il faut que 80 % des images des 1,5 dernières secondes disent « fermé », donc quelques images fausses ne déclenchent rien.

Exactitude sur les groupes de test (personnes jamais vues pendant l'entraînement) :

| Test | v1 | v2 |
|---|---|---|
| MRL Eye Dataset (8 personnes, 13 248 yeux) | 95,8 % | 95,5 % |
| CEW (363 personnes, 726 yeux) | 92,3 % | **97,5 %** |
| Vidéo d'un chauffeur de taxi réveillé (65 s) : durée de fausse alarme | 11,8 s | **6,0 s** |

## Comment ça marche

```
image vidéo ──► MediaPipe Face Landmarker ──► découpe de chaque œil ──► mon CNN ──► ouvert / fermé
                (478 points du visage)        (carré de 1,6 × la        (32×32         │
                                               largeur de l'œil)         en gris)       ▼
                                                                règle d'alarme : ≥ 80 % « fermé »
                                                                sur les 1,5 dernières secondes
```

1. **Trouver les yeux.** [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) donne 478 points sur le visage. J'utilise les 6 points autour de chaque œil.
2. **Découper chaque œil.** Un carré centré sur l'œil, de 1,6 fois sa largeur, réduit en 32×32 en gris. Le contraste est rééquilibré avec CLAHE, qui travaille par petits morceaux de l'image.
3. **Classer.** Un petit CNN à 3 blocs de convolution (Conv, BatchNorm, ReLU, MaxPool ; 32, 64 et 128 filtres), du dropout et 2 couches entièrement connectées. Environ 355 000 paramètres. Il tourne en temps réel sur le processeur d'un ordinateur portable.
4. **Décider.** Une seule image ne suffit pas, car un clignement normal dure de 0,1 à 0,4 s. L'alarme sonne seulement si au moins 80 % des images des 1,5 dernières secondes disent « fermé ». En pratique, elle se déclenche environ 1,2 s après la fermeture des yeux.

L'EAR utilise les mêmes 6 points : EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|), avec « fermé » quand EAR < 0,20.

## De la v1 à la v2 : ce qui n'allait pas et comment je l'ai corrigé

La **v1** a été entraînée sur le MRL Eye Dataset (37 personnes, images infrarouges) et environ 1 400 images de mes propres yeux. Elle faisait 95,8 % sur les personnes de test de MRL. Mais sur une vraie vidéo en couleur d'un chauffeur de taxi réveillé, elle disait « fermé » pour ses yeux ouverts sur environ la moitié des images. J'ai regardé ce que le CNN recevait vraiment, et j'ai trouvé deux causes :

- **Les données d'entraînement ne ressemblaient pas à cette vidéo.** MRL, ce sont des gros plans infrarouges où la peau paraît gris clair. La vidéo du taxi est en couleur, en lumière faible, avec peu de contraste autour des yeux. Le modèle n'avait jamais rien vu de tel.
- **La préparation des images aggravait le problème.** L'égalisation d'histogramme sur toute l'image transformait les yeux sombres en taches noires et blanches.

Les changements de la **v2** :

| Changement | Pourquoi |
|---|---|
| Ajout de [CEW](#datasets-et-crédits) : 2 423 personnes différentes, photos en couleur, origines variées, avec et sans lunettes | Des visages et des éclairages plus variés |
| Yeux CEW montrés ~25 % du temps pendant l'entraînement (tirage pondéré) | Sinon, 3 400 yeux CEW seraient noyés parmi 59 000 yeux MRL |
| CLAHE à la place de l'égalisation globale | Plus de taches sur les yeux sombres |
| Augmentation « vraie vie » appliquée *avant* le contraste : plus sombre ou plus clair (gamma), contraste réduit, flou, basse résolution, grain, artefacts JPEG | Apprendre au modèle à reconnaître un œil dans une voiture sombre, filmé par une caméra ordinaire |
| BatchNorm, label smoothing, weight decay, vitesse d'apprentissage en cosinus, 20 époques | Un entraînement plus stable, qui marche mieux sur des images nouvelles |
| Meilleure époque choisie sur la **moyenne** des validations MRL, CEW et webcam | Pour que MRL, de loin la plus grosse source, ne décide pas seul |

**Deux idées testées puis abandonnées**, parce que les chiffres ont montré qu'elles empiraient les choses :

- **Ne pas juger les yeux quand la tête est baissée ou tournée.** Ça semblait parfait sur la vidéo du taxi. Mais sur les images NITYMED notées à la main, 18 des 24 images « tête baissée » montraient des conducteurs qui s'endormaient vraiment, la tête qui tombe. La règle ratait de vrais micro-sommeils (le rappel passait de 99 % à 84 %) sans enlever aucune fausse alarme. Détails : [outputs/experience_tete_baissee.json](outputs/experience_tete_baissee.json).
- **Suivre le plus grand visage, pour ignorer les passagers.** Demander plusieurs visages à MediaPipe lui faisait perdre le visage du conducteur 2,7 fois plus souvent quand il tournait la tête.

## Limites

- **Une décision par image.** Un sourire (yeux plissés) ou un regard vers le bas peut ressembler à des yeux fermés sur une seule image. Sur la vidéo du chauffeur de taxi réveillé, environ 10 % des images sont encore jugées « fermé » à tort quand il regarde devant lui, et davantage quand il rit ou baisse la tête. Aucune alarme ne sonne dans la démo, mais c'est le principal point faible.
- **Seulement les yeux.** Pas de bâillements, de hochements de tête, de direction du regard ni de signaux du volant, que les vrais systèmes combinent.
- **Les vidéos de test sont jouées.** Les conducteurs de NITYMED simulent la somnolence dans une voiture garée, la nuit. Les vidéos de personnes qui s'endorment vraiment en conduisant sont rares, pour des raisons évidentes de sécurité.
- **Peu de diversité dans les vidéos de conduite.** Les 19 conducteurs de NITYMED semblent tous avoir la peau claire, et une seule vidéo de conduite (le chauffeur de taxi) montre un conducteur à la peau foncée. CEW a amélioré les résultats sur des visages variés, mais il faudrait des vidéos de conduite plus variées pour bien le mesurer.
- **Notation par une seule personne.** Les 303 images ont été notées par moi seul. Pour avoir assez d'yeux fermés, la moitié a été choisie là où le CNN v1 ou l'EAR disaient « fermé ». La comparaison entre méthodes reste juste, mais en conduite réelle, il y aurait moins de fausses alarmes que ces chiffres le suggèrent.
- **Un seul visage à la fois.** Avec plusieurs personnes dans l'image, le système peut suivre la mauvaise.

## Prochaines améliorations

- Regarder plusieurs secondes au lieu d'une seule image, pour distinguer un sourire (rapide) d'un endormissement (lent).
- Ajouter la détection des bâillements (ouverture de la bouche, avec les mêmes points MediaPipe) et le PERCLOS (part du temps avec les yeux fermés sur une minute).
- Affiner le modèle sur de vraies vidéos de conduite avec des conducteurs plus variés, notées par plusieurs personnes.
- Comparer avec un modèle pré-entraîné comme MobileNet.

## Démarrage rapide

Python 3.12 nécessaire. Testé sous Windows, sur processeur uniquement.

```bash
git clone https://github.com/mifolotech/driver-drowsiness-detection.git
cd driver-drowsiness-detection
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt

# Modèle de visage MediaPipe de Google (Apache 2.0), environ 3,6 Mo
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

Lancer (depuis le dossier du projet ; touche Q pour quitter) :

```bash
python src/alert_cnn.py                     # webcam
python src/alert_cnn.py chemin/video.mp4    # fichier vidéo
```

Le modèle entraîné est inclus : `models/eye_model.pth` (v2) et `models/eye_model_v1.pth` (v1).

### Réentraîner depuis le début

Les images MRL et CEW ne sont pas dans ce dépôt (voir [Datasets et crédits](#datasets-et-crédits)). Téléchargez-les d'abord, puis :

| Étape | Script | Ce qu'il fait |
|---|---|---|
| 1 | `src/prepare_cew.py` | Découpe les yeux des visages CEW, de la même façon que dans la vidéo |
| 2 | `src/prepare_data.py` | Construit `data/processed/dataset.npz` à partir de MRL, CEW et `data/webcam/` |
| 3 | `src/split_data.py` | Répartition entraînement / validation / test **par personne** |
| 4 | `src/train.py` | Entraîne le CNN (environ 1 h 30 sur le processeur d'un portable) |
| 5 | `src/evaluate.py`, `src/compare_v1_v2.py` | Notes sur les groupes de test |
| 6 | `src/compare.py` | CNN contre EAR sur les 303 images NITYMED notées à la main (nécessite les vidéos NITYMED et `src/choisir_images.py`) |
| 7 | `src/demo.py` | Fabrique la vidéo de démo |

## Organisation du projet

```
src/                  tout le code (commentaires en français : c'est un projet d'apprentissage)
models/               les poids du CNN entraîné (v1 et v2)
data/webcam/          ~1 400 images de mes propres yeux (ouverts / fermés), utilisées pour l'entraînement
data/annotation/      les 303 notes faites à la main (corrige.csv) et la liste des images (images.csv)
data/videos/SOURCES.md  l'origine des vidéos de test
outputs/              résultats (JSON), graphiques et vidéo de démo
```

## Datasets et crédits

Les datasets ne sont **pas** redistribués ici. Merci de les obtenir auprès de leurs auteurs et de respecter leurs conditions.

- **MRL Eye Dataset**, Université technique VSB d'Ostrava : [mrl.cs.vsb.cz/eyedataset](http://mrl.cs.vsb.cz/eyedataset). R. Fusek, « Pupil localization using geodesic distance », ISVC 2018.
- **CEW, Closed Eyes in the Wild**, NUAA : [page du projet](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html). F. Song, X. Tan, X. Liu et S. Chen, « Eyes closeness detection from still images with multi-scale histograms of principal oriented gradients », *Pattern Recognition*, 2014. Pour la recherche uniquement, redistribution interdite.
- **NITYMED**, Université de Patras, CC BY 4.0 : [Kaggle](https://www.kaggle.com/datasets/nikospetrellis/nitymed). N. Petrellis et al., NITYMED (Night-Time Yawning-Microsleep-Eyeblink-driver Distraction), 2022. DOI [10.34740/KAGGLE/DSV/3921886](https://doi.org/10.34740/KAGGLE/DSV/3921886). Utilisé pour la démo et les tests.
- **Vidéo du chauffeur de taxi** par cottonbro studio sur [Pexels](https://www.pexels.com/video/a-man-sitting-in-the-driver-s-seat-of-a-car-4607375/) (licence Pexels).
- **MediaPipe Face Landmarker**, Google (Apache 2.0).

**À propos des poids entraînés :** le modèle v2 a été entraîné en partie sur CEW, réservé à la recherche. Les poids sont partagés pour un usage non commercial et éducatif. Pour un usage commercial, réentraînez sans CEW ou demandez l'autorisation aux auteurs de CEW.

## Licence

Le code est publié sous [licence MIT](LICENSE). Les poids entraînés sont réservés à un usage non commercial (voir ci-dessus), et chaque dataset garde sa propre licence.
