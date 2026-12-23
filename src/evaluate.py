# Jour 2 - Étape 8 : l'EXAMEN FINAL du CNN sur le test (mis à jour pour le CNN v2)
# Lancer : python src/evaluate.py
#
# Le test = 8 personnes MRL jamais vues + 363 personnes CEW jamais vues + la fin de ma séance webcam.
# Les graphiques sont en anglais (ils vont sur GitHub, public anglophone).
# On ne le regarde qu'UNE fois, à la fin : c'est la vraie note du CNN.

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from model import EyeCNN

NOMS = ["fermé", "ouvert"]  # 0 = fermé, 1 = ouvert
NAMES = ["closed", "open"]  # les mêmes, en anglais pour les graphiques

# ===============================================================
# 1. Charger le CNN entraîné et les images de test
# ===============================================================
modele = EyeCNN()
modele.load_state_dict(torch.load("models/eye_model.pth"))
modele.eval()  # mode "examen" : Dropout désactivé

d = np.load("data/processed/dataset.npz")
X, y, personnes = d["X"], d["y"], d["personne"]
s = np.load("data/processed/splits.npz")


def predire(indices):
    """Le CNN répond sur une liste d'images. Renvoie ses réponses et sa confiance."""
    images = torch.from_numpy(X[indices]).float().div(255).unsqueeze(1)  # (N, 1, 32, 32)
    with torch.no_grad():
        probas = torch.softmax(modele(images), dim=1).numpy()
    return probas.argmax(axis=1), probas.max(axis=1)


# ===============================================================
# 2. Calculer les notes
#    On regarde surtout la classe "fermé" : c'est elle qui déclenche l'alerte.
# ===============================================================
def notes(vraies, predites):
    return {
        "exactitude": accuracy_score(vraies, predites),                    # % de bonnes réponses
        "precision_ferme": precision_score(vraies, predites, pos_label=0),  # quand il dit "fermé", a-t-il raison ?
        "rappel_ferme": recall_score(vraies, predites, pos_label=0),        # trouve-t-il tous les yeux fermés ?
        "f1_ferme": f1_score(vraies, predites, pos_label=0),                # la moyenne des deux
    }


resultats = {}
groupes = {
    "Test MRL (8 personnes jamais vues)": s["test_mrl"],
    "Test CEW (363 personnes jamais vues)": s["test_cew"],
    "Test webcam (fin de ma séance)": s["test_webcam"],
    "Test complet": s["test"],
}
for nom, idx in groupes.items():
    predites, _ = predire(idx)
    r = notes(y[idx], predites)
    r["images"] = int(len(idx))
    r["matrice"] = confusion_matrix(y[idx], predites, labels=[0, 1]).tolist()
    resultats[nom] = r

    print(f"\n=== {nom} : {len(idx)} images ===")
    print(f"  Exactitude          : {r['exactitude']:.1%}   (bonnes réponses)")
    print(f"  Précision (fermé)   : {r['precision_ferme']:.1%}   (quand il dit 'fermé', il a raison)")
    print(f"  Rappel (fermé)      : {r['rappel_ferme']:.1%}   (yeux fermés bien trouvés)")
    print(f"  F1-score (fermé)    : {r['f1_ferme']:.1%}")
    (vf, fo), (of, vo) = r["matrice"]
    print(f"  Matrice de confusion :          prédit fermé   prédit ouvert")
    print(f"      vraiment fermé            {vf:>10}   {fo:>12}")
    print(f"      vraiment ouvert           {of:>10}   {vo:>12}")

# Note par personne (pour voir si le CNN a du mal avec quelqu'un en particulier)
print("\n=== Exactitude par personne du test ===")
for p in sorted(set(personnes[s["test"]])):
    idx = s["test"][personnes[s["test"]] == p]
    predites, _ = predire(idx)
    print(f"  {p} : {accuracy_score(y[idx], predites):.1%}  ({len(idx)} images)")

with open("outputs/resultats_test.json", "w", encoding="utf-8") as f:
    json.dump(resultats, f, indent=2, ensure_ascii=False)

# ===============================================================
# 3. Dessiner la matrice de confusion du test MRL
# ===============================================================
m = np.array(resultats["Test MRL (8 personnes jamais vues)"]["matrice"])
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.imshow(m, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{m[i, j]}\n({m[i, j] / m[i].sum():.1%})", ha="center", va="center",
                color="white" if m[i, j] > m.max() / 2 else "black", fontsize=12)
ax.set_xticks([0, 1], [f"predicted\n{n}" for n in NAMES])
ax.set_yticks([0, 1], [f"actually\n{n}" for n in NAMES])
ax.set_title("Confusion matrix - MRL test set\n(8 unseen people)")
plt.tight_layout()
plt.savefig("outputs/matrice_confusion.png", dpi=100)

# ===============================================================
# 4. Montrer des erreurs du CNN (pour comprendre où il se trompe)
# ===============================================================
idx_test = s["test_mrl"]
predites, confiance = predire(idx_test)
erreurs = idx_test[predites != y[idx_test]]
conf_erreurs = confiance[predites != y[idx_test]]
pires = erreurs[np.argsort(-conf_erreurs)][:16]  # les 16 erreurs où il était le plus sûr de lui

fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for ax, idx in zip(axes.flat, pires):
    pred, conf = predire(np.array([idx]))
    ax.imshow(X[idx], cmap="gray")
    ax.set_title(f"true: {NAMES[y[idx]]}\nCNN: {NAMES[pred[0]]} {conf[0]:.0%}", fontsize=8, color="red")
    ax.axis("off")
plt.suptitle("CNN mistakes on the MRL test set (the most confident ones)")
plt.tight_layout()
plt.savefig("outputs/erreurs_cnn.png", dpi=100)

print("\nSauvegardé : outputs/resultats_test.json, outputs/matrice_confusion.png, outputs/erreurs_cnn.png")
