# Entraîner le CNN v2 et sauvegarder models/eye_model.pth
# Lancer : python src/train.py
#
# Ce qui change par rapport à la v1 (Jour 2) :
#   1. les données : MRL + mes yeux + CEW (2 419 personnes variées, en couleur)
#   2. l'augmentation "vraie vie" : images plus sombres, floues, granuleuses, en basse qualité
#      (appliquée AVANT le contraste CLAHE, comme une vraie caméra dans une voiture la nuit)
#   3. le CNN v2 : la BatchNorm en plus
#   4. CEW montré plus souvent (~25 %), sinon il serait noyé dans MRL
#   5. 20 époques, avec une vitesse d'apprentissage qui baisse doucement (cosinus)
#   6. le meilleur modèle = la meilleure MOYENNE des 3 sources en validation (MRL, CEW, webcam)

import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from model import EyeCNN
from preprocessing import contraste

# ===============================================================
# PARTIE 1 : LES RÉGLAGES DE L'ENTRAÎNEMENT
# ===============================================================
EPOQUES = 20          # nombre de fois où le CNN voit autant d'images que le train
TAILLE_LOT = 128      # le CNN voit les images par paquets de 128
VITESSE = 0.001       # "learning rate" de départ : il baissera doucement jusqu'à presque 0
PARTS = {"mrl": 0.66, "cew": 0.25, "webcam": 0.09}   # ce que le CNN voit à chaque époque
MOI = "s0100"

torch.manual_seed(42)  # hasard fixé : on retrouve les mêmes résultats en relançant
rng = np.random.default_rng(42)

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

# ===============================================================
# PARTIE 2 : CHARGER LES DONNÉES
# ===============================================================
d = np.load("data/processed/dataset.npz")
X, X_brut, y, personnes = d["X"], d["X_brut"], d["y"], d["personne"]
s = np.load("data/processed/splits.npz")
idx_train, idx_val = s["train"], s["val"]


def source(p):
    """D'où vient une image : 'webcam' (moi), 'cew' (c00001...) ou 'mrl' (s0001...)."""
    return np.where(p == MOI, "webcam", np.where(np.char.startswith(p, "c"), "cew", "mrl"))


source_train, source_val = source(personnes[idx_train]), source(personnes[idx_val])


def abimer(image):
    """
    L'augmentation "vraie vie" : on abîme l'image AVANT le contraste, au hasard.
    Chaque défaut a une chance sur 2 ou 3 d'arriver -> le CNN voit de tout.
    Les défauts restent MODÉRÉS : CLAHE les amplifie ensuite, et l'œil doit rester visible.
    """
    image = image.astype(np.float32)
    if rng.random() < 0.5:   # plus sombre ou plus clair (gamma > 1 = plus sombre)
        gamma = rng.uniform(0.7, 2.0)
        image = 255 * (image / 255) ** gamma
    if rng.random() < 0.4:   # moins de contraste (image "terne")
        f = rng.uniform(0.5, 1.0)
        image = image.mean() + (image - image.mean()) * f
    if rng.random() < 0.3:   # flou (mise au point ratée, bougé)
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:   # basse résolution : visage loin de la caméra
        petite = int(rng.integers(14, 25))
        image = cv2.resize(cv2.resize(image, (petite, petite), interpolation=cv2.INTER_AREA),
                           (32, 32), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:   # grain (caméra dans le noir)
        image = image + rng.normal(0, rng.uniform(1, 5), image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:   # compression vidéo (JPEG de mauvaise qualité)
        _, code = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 90))])
        image = cv2.imdecode(code, cv2.IMREAD_GRAYSCALE)
    return image


# Les petites modifications de la v1 (forme et position), après le contraste
geometrie = v2.Compose([
    v2.RandomHorizontalFlip(),                       # œil retourné gauche <-> droite
    v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
])


class ImagesYeux(Dataset):
    """Donne les images au CNN une par une, au bon format."""

    def __init__(self, indices, augmenter=False):
        self.indices = indices
        self.augmenter = augmenter

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        if self.augmenter:
            image = contraste(abimer(X_brut[idx]))     # abîmer PUIS CLAHE, comme en vrai
        else:
            image = X[idx]                             # validation : l'image normale
        image = torch.from_numpy(image).float().div(255).unsqueeze(0)
        if self.augmenter:
            image = geometrie(image)
        return image, int(y[idx])


# Les "poids" du tirage : chaque source reçoit sa part, quel que soit son nombre d'images
poids = np.zeros(len(idx_train))
for nom, part in PARTS.items():
    masque = source_train == nom
    poids[masque] = part / masque.sum()
tirage = WeightedRandomSampler(poids, num_samples=len(idx_train), replacement=True)

charge_train = DataLoader(ImagesYeux(idx_train, augmenter=True), batch_size=TAILLE_LOT, sampler=tirage)
charge_val = DataLoader(ImagesYeux(idx_val), batch_size=512)

print(f"Entraînement : {len(idx_train)} images   Validation : {len(idx_val)} images")
for nom in PARTS:
    print(f"  {nom:7s}: {(source_train == nom).sum():6d} images en train, montrées ~{PARTS[nom]:.0%} du temps")

# Une image d'exemples de l'augmentation (MRL + webcam seulement : CEW ne doit pas être publié)
exemples = rng.choice(np.where(source_train != "cew")[0], 8, replace=False)
fig, axes = plt.subplots(4, 8, figsize=(12, 6.4))
for col, i in enumerate(exemples):
    idx = idx_train[i]
    axes[0, col].imshow(X[idx], cmap="gray", vmin=0, vmax=255)
    for ligne in range(1, 4):
        axes[ligne, col].imshow(contraste(abimer(X_brut[idx])), cmap="gray", vmin=0, vmax=255)
    for ax in axes[:, col]:
        ax.axis("off")
axes[0, 0].set_title("original", fontsize=9, loc="left")
axes[1, 0].set_title("abîmées au hasard", fontsize=9, loc="left")
plt.tight_layout()
plt.savefig("outputs/augmentation_exemples.png", dpi=100)
plt.close()
print("Exemples d'augmentation : outputs/augmentation_exemples.png\n")

# ===============================================================
# PARTIE 3 : LE CNN, LA MESURE D'ERREUR, L'OPTIMISEUR
# ===============================================================
modele = EyeCNN()
# label_smoothing : on dit au CNN "sûr à 97,5 %" au lieu de "sûr à 100 %"
# -> il devient moins arrogant, ce qui aide quand quelques étiquettes sont fausses
mesure_erreur = nn.CrossEntropyLoss(label_smoothing=0.05)
optimiseur = torch.optim.Adam(modele.parameters(), lr=VITESSE, weight_decay=1e-4)
# La vitesse d'apprentissage baisse doucement, en forme de cosinus : grands pas au début, petits à la fin
planning = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=EPOQUES)


def evaluer(charge):
    """Fait passer la validation dans le CNN, sans apprendre. Renvoie les prédictions."""
    modele.eval()                       # mode "examen" : Dropout coupé, BatchNorm figée
    predictions = []
    with torch.no_grad():
        for images, _ in charge:
            predictions.append(modele(images).argmax(dim=1))
    return torch.cat(predictions).numpy()


# ===============================================================
# PARTIE 4 : LA BOUCLE D'ENTRAÎNEMENT
# ===============================================================
historique = {"erreur_train": [], "precision_train": [], "val_mrl": [], "val_cew": [],
              "val_webcam": [], "val_moyenne": [], "vitesse": []}
meilleur_score = 0.0
vraies_val = y[idx_val]

for epoque in range(1, EPOQUES + 1):
    debut = time.time()
    modele.train()
    erreur_totale, bonnes, vues = 0.0, 0, 0

    for images, etiquettes in charge_train:
        sorties = modele(images)                         # 1. le CNN donne ses réponses
        erreur = mesure_erreur(sorties, etiquettes)      # 2. on mesure son erreur
        optimiseur.zero_grad()
        erreur.backward()                                # 3. qui est responsable de l'erreur ?
        optimiseur.step()                                # 4. on ajuste un peu les réglages

        erreur_totale += erreur.item() * len(images)
        bonnes += (sorties.argmax(dim=1) == etiquettes).sum().item()
        vues += len(images)

    vitesse = planning.get_last_lr()[0]
    planning.step()

    # --- Après chaque époque : la validation, source par source ---
    pred_val = evaluer(charge_val)
    scores = {nom: float((pred_val[source_val == nom] == vraies_val[source_val == nom]).mean()) for nom in PARTS}
    moyenne = float(np.mean(list(scores.values())))

    historique["erreur_train"].append(erreur_totale / vues)
    historique["precision_train"].append(bonnes / vues)
    for nom in PARTS:
        historique[f"val_{nom}"].append(scores[nom])
    historique["val_moyenne"].append(moyenne)
    historique["vitesse"].append(vitesse)

    sauvegarde = ""
    if moyenne > meilleur_score:
        meilleur_score = moyenne
        torch.save(modele.state_dict(), "models/eye_model.pth")
        sauvegarde = "  <- meilleur, sauvegardé"

    print(f"Époque {epoque:2d}/{EPOQUES} | train {bonnes / vues:.1%} | val MRL {scores['mrl']:.1%} "
          f"CEW {scores['cew']:.1%} webcam {scores['webcam']:.1%} | moyenne {moyenne:.1%} | "
          f"{time.time() - debut:.0f} s{sauvegarde}", flush=True)

# ===============================================================
# PARTIE 5 : SAUVEGARDER L'HISTORIQUE ET LES COURBES
# ===============================================================
with open("outputs/historique_entrainement.json", "w", encoding="utf-8") as f:
    json.dump(historique, f, indent=2)

epoques = range(1, EPOQUES + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(epoques, historique["erreur_train"], "o-", color="#257de0")
ax1.set_title("Erreur en entraînement (plus bas = mieux)")
ax1.set_xlabel("époque")
for nom, couleur in (("mrl", "#257de0"), ("cew", "#f47230"), ("webcam", "#00b894")):
    ax2.plot(epoques, historique[f"val_{nom}"], "o-", color=couleur, label=f"validation {nom.upper()}")
ax2.plot(epoques, historique["val_moyenne"], "--", color="#191919", label="moyenne")
ax2.set_title("Bonnes réponses en validation (plus haut = mieux)")
ax2.set_xlabel("époque")
ax2.legend()
plt.tight_layout()
plt.savefig("outputs/courbes_entrainement.png", dpi=100)

print(f"\nMeilleure moyenne en validation : {meilleur_score:.1%}")
print("Modèle : models/eye_model.pth   Courbes : outputs/courbes_entrainement.png")
