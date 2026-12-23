# Jour 2 - Étape 4 : préparer toutes les images (MRL + mes yeux)
# Amélioration (v2) : + les yeux de CEW, et la préparation CLAHE
# Lancer : python src/prepare_data.py
#
# Résultat : un seul fichier data/processed/dataset.npz qui contient
#   X        -> toutes les images 32 x 32 préparées (avec CLAHE)
#   X_brut   -> les mêmes images 32 x 32 AVANT le contraste (pour l'augmentation v2)
#   y        -> l'état de chaque œil (0 = fermé, 1 = ouvert)
#   personne -> à qui appartient chaque image (s0001 ... s0037, s0100 = moi, c00001... = CEW)

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from preprocessing import contraste, reduire

DOSSIERS = [
    (Path("data/raw/mrlEyes_2018_01"), "s*/*.png"),  # le dataset MRL (37 personnes)
    (Path("data/webcam"), "s*/*.png"),               # mes images (personne s0100)
    (Path("data/raw/cew/yeux"), "*.png"),            # CEW (2 423 personnes, découpées par prepare_cew.py)
]
SORTIE = Path("data/processed")
SORTIE.mkdir(parents=True, exist_ok=True)

# On garde une copie du dataset de la v1 (pour pouvoir comparer v1 et v2)
for nom in ("dataset", "splits"):
    ancien, copie = SORTIE / f"{nom}.npz", SORTIE / f"{nom}_v1.npz"
    if ancien.exists() and not copie.exists():
        ancien.rename(copie)
        print(f"Copie de la v1 : {copie}")

# ===============================================================
# 1. Trouver toutes les images des trois dossiers
# ===============================================================
fichiers = []
for dossier, motif in DOSSIERS:
    trouves = sorted(dossier.glob(motif))
    print(f"{dossier} : {len(trouves)} images")
    fichiers += trouves

# ===============================================================
# 2. Préparer chaque image et lire ses infos dans le nom du fichier
# ===============================================================
X, X_brut, y, personnes = [], [], [], []
for i, chemin in enumerate(fichiers):
    image = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    morceaux = chemin.stem.split("_")  # ex : s0012_00456_0_1_1_2_1_02

    petite = reduire(image)
    X_brut.append(petite)
    X.append(contraste(petite))
    y.append(int(morceaux[4]))         # morceau ⑤ = état de l'œil
    personnes.append(morceaux[0])      # morceau ① = la personne

    if (i + 1) % 10000 == 0:
        print(f"  {i + 1} / {len(fichiers)} images préparées...")

X = np.array(X, dtype=np.uint8)        # forme : (nombre d'images, 32, 32)
X_brut = np.array(X_brut, dtype=np.uint8)
y = np.array(y, dtype=np.int64)
personnes = np.array(personnes)

# ===============================================================
# 3. Tout sauvegarder dans un seul fichier
# ===============================================================
np.savez_compressed(SORTIE / "dataset.npz", X=X, X_brut=X_brut, y=y, personne=personnes)

print(f"\nTerminé : {len(X)} images de taille {X.shape[1]}x{X.shape[2]}")
print(f"  fermés : {(y == 0).sum()}   ouverts : {(y == 1).sum()}")
print(f"  personnes : {len(set(personnes))}")
taille_mo = (SORTIE / "dataset.npz").stat().st_size / 1e6
print(f"Sauvegardé dans {SORTIE / 'dataset.npz'} ({taille_mo:.0f} Mo)")

# ===============================================================
# 4. Image "avant / après" pour vérifier la préparation
# ===============================================================
rng = np.random.default_rng(0)
# (pas d'images CEW ici : ce fichier ira sur GitHub, et CEW interdit la redistribution)
est_mrl = np.char.startswith(personnes, "s") & (personnes != "s0100")
exemples = list(rng.choice(np.where(est_mrl)[0], 4, replace=False))  # 4 MRL
exemples += list(rng.choice(np.where(personnes == "s0100")[0], 4, replace=False))  # 4 webcam

fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for col, idx in enumerate(exemples):
    avant = cv2.imread(str(fichiers[idx]), cv2.IMREAD_GRAYSCALE)
    source = "webcam" if personnes[idx] == "s0100" else "MRL"
    etat = "ouvert" if y[idx] == 1 else "fermé"
    axes[0, col].imshow(avant, cmap="gray", vmin=0, vmax=255)
    axes[0, col].set_title(f"AVANT {source}\n{avant.shape[1]}x{avant.shape[0]} - {etat}", fontsize=8)
    axes[1, col].imshow(X[idx], cmap="gray", vmin=0, vmax=255)
    axes[1, col].set_title("APRÈS 32x32", fontsize=8)
    for ax in axes[:, col]:
        ax.axis("off")
plt.tight_layout()
Path("outputs").mkdir(exist_ok=True)
plt.savefig("outputs/avant_apres_preparation.png", dpi=100)
print("Image avant/après : outputs/avant_apres_preparation.png")
