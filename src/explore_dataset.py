# Jour 2 - Étape 2 : regarder le dataset MRL
# Lancer : python src/explore_dataset.py

import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

DOSSIER = Path("data/raw/mrlEyes_2018_01")
SORTIE = Path("outputs")
SORTIE.mkdir(exist_ok=True)

# ===============================================================
# 1. Lire les informations cachées dans le nom de chaque fichier
#    ex : s0001_00123_0_0_1_0_0_01.png
#         personne_numéro_genre_lunettes_ÉTAT_reflets_éclairage_capteur
# ===============================================================
images = []
for chemin in DOSSIER.glob("s*/*.png"):
    morceaux = chemin.stem.split("_")
    images.append({
        "chemin": chemin,
        "personne": morceaux[0],
        "lunettes": int(morceaux[3]),
        "etat": int(morceaux[4]),  # 0 = fermé, 1 = ouvert
    })

print(f"Nombre total d'images : {len(images)}")
print(f"Nombre de personnes   : {len({im['personne'] for im in images})}")

# ===============================================================
# 2. Combien d'yeux ouverts et fermés ?
# ===============================================================
etats = Counter(im["etat"] for im in images)
print(f"\nYeux FERMÉS : {etats[0]:6d}  ({etats[0] / len(images):.0%})")
print(f"Yeux OUVERTS: {etats[1]:6d}  ({etats[1] / len(images):.0%})")

lunettes = Counter(im["lunettes"] for im in images)
print(f"\nAvec lunettes : {lunettes[1]} images ({lunettes[1] / len(images):.0%})")

# ===============================================================
# 3. Combien d'images par personne ?
# ===============================================================
par_personne = Counter(im["personne"] for im in images)
print("\nImages par personne :")
for personne, nombre in sorted(par_personne.items()):
    print(f"  {personne} : {nombre}")

# ===============================================================
# 4. Quelle taille font les images ? (on en mesure 2000 au hasard)
# ===============================================================
random.seed(0)
echantillon = random.sample(images, 2000)
tailles = [cv2.imread(str(im["chemin"]), cv2.IMREAD_GRAYSCALE).shape for im in echantillon]
largeurs = [t[1] for t in tailles]
print(f"\nTaille des images : de {min(largeurs)} à {max(largeurs)} pixels de large "
      f"(moyenne {sum(largeurs) / len(largeurs):.0f})")

# ===============================================================
# 5. Afficher 8 yeux ouverts et 8 yeux fermés, pris au hasard
# ===============================================================
fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for ligne, (etat, nom) in enumerate([(1, "OUVERT"), (0, "FERMÉ")]):
    choix = random.sample([im for im in images if im["etat"] == etat], 8)
    for colonne, im in enumerate(choix):
        img = cv2.imread(str(im["chemin"]), cv2.IMREAD_GRAYSCALE)
        ax = axes[ligne, colonne]
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{nom}\n{im['personne']}", fontsize=8)
        ax.axis("off")
plt.tight_layout()
plt.savefig(SORTIE / "exemples_dataset.png", dpi=100)
print(f"\nExemples sauvegardés dans {SORTIE / 'exemples_dataset.png'}")
