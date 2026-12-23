# Jour 3 - Étape 5 : comparer MON CNN et l'EAR avec le corrigé humain
# (mis à jour après l'amélioration : CNN v1, CNN v2 et EAR)
# Lancer :  python src/compare.py
#
# Pour chacune des 304 images notées à la main (data/annotation/corrige.csv) :
#   - un CNN dit "fermé" si sa probabilité "ouvert" (moyenne des 2 yeux) < 0,5
#     (v1 : préparation equalizeHist, v2 : préparation CLAHE)
#   - l'EAR dit "fermé" si l'EAR (moyenne des 2 yeux) < 0,20
# Puis on compare avec le corrigé : précision, rappel, F1 (classe "fermé").

import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from model import EyeCNN, EyeCNNv1
from preprocessing import preparer_oeil

DOSSIER = Path("data/annotation")
SEUIL_CNN = 0.5
SEUIL_EAR = 0.20
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]

detecteur = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
))
cnn_v1 = EyeCNNv1()
cnn_v1.load_state_dict(torch.load("models/eye_model_v1.pth"))
cnn_v1.eval()
cnn_v2 = EyeCNN()
cnn_v2.load_state_dict(torch.load("models/eye_model.pth"))
cnn_v2.eval()


def proba_ouvert(cnn, decoupes, methode):
    lot = torch.from_numpy(np.stack([preparer_oeil(d, methode) for d in decoupes])).float().div(255).unsqueeze(1)
    with torch.no_grad():
        return torch.softmax(cnn(lot), dim=1)[:, 1].mean().item()


def points(lm, indices, w, h):
    return [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]


def ear(p):
    return (math.dist(p[1], p[5]) + math.dist(p[2], p[4])) / (2 * math.dist(p[0], p[3]))


def carre(p):
    cx, cy = (p[0][0] + p[3][0]) // 2, (p[0][1] + p[3][1]) // 2
    demi = int(math.dist(p[0], p[3]) * 1.6 / 2)
    return cx - demi, cy - demi, cx + demi, cy + demi


def analyser(image):
    """Renvoie (proba_ouvert du CNN v1, proba_ouvert du CNN v2, EAR moyen) ou None si pas de visage."""
    h, w = image.shape[:2]
    res = detecteur.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]
    yeux = [points(lm, OEIL_DROIT, w, h), points(lm, OEIL_GAUCHE, w, h)]
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    decoupes = []
    for p in yeux:
        x1, y1, x2, y2 = carre(p)
        decoupes.append(gris[max(y1, 0):y2, max(x1, 0):x2])
    return (proba_ouvert(cnn_v1, decoupes, "egalisation"), proba_ouvert(cnn_v2, decoupes, "clahe"),
            (ear(yeux[0]) + ear(yeux[1])) / 2)


def notes(vrai, predit):
    """Les 4 notes, avec "fermé" (=1) comme classe à trouver."""
    return {
        "exactitude": round(accuracy_score(vrai, predit), 3),
        "precision": round(precision_score(vrai, predit), 3),
        "rappel": round(recall_score(vrai, predit), 3),
        "f1": round(f1_score(vrai, predit), 3),
        "matrice": confusion_matrix(vrai, predit, labels=[0, 1]).tolist(),  # lignes = vrai (ouvert, fermé)
    }


def main():
    with open(DOSSIER / "corrige.csv", encoding="utf-8") as f:
        corrige = {l["image"]: l["reponse"] for l in csv.DictReader(f) if l["reponse"] != "impossible"}

    vrai, pred_v1, pred_cnn, pred_ear, details = [], [], [], [], []
    sans_visage = 0
    for nom, reponse in sorted(corrige.items()):
        r = analyser(cv2.imread(str(DOSSIER / "images" / nom)))
        if r is None:
            sans_visage += 1
            continue
        p_v1, p_ouvert, valeur_ear = r
        vrai.append(int(reponse == "ferme"))
        pred_v1.append(int(p_v1 < SEUIL_CNN))
        pred_cnn.append(int(p_ouvert < SEUIL_CNN))
        pred_ear.append(int(valeur_ear < SEUIL_EAR))
        details.append({"image": nom, "corrige": reponse, "p_ouvert_cnn_v1": round(p_v1, 3),
                        "p_ouvert_cnn": round(p_ouvert, 3), "ear": round(valeur_ear, 3)})

    resultats = {
        "images": len(vrai), "fermes": sum(vrai), "ouverts": len(vrai) - sum(vrai), "sans_visage": sans_visage,
        "cnn_v1": notes(vrai, pred_v1), "cnn": notes(vrai, pred_cnn), "ear": notes(vrai, pred_ear),
        "seuils": {"cnn_p_ouvert": SEUIL_CNN, "ear": SEUIL_EAR},
    }
    Path("outputs").mkdir(exist_ok=True)
    json.dump(resultats, open("outputs/comparaison_cnn_ear.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    with open("outputs/comparaison_details.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(details[0]))
        ecrivain.writeheader()
        ecrivain.writerows(details)

    # --- Affichage dans le terminal ---
    print(f"{len(vrai)} images comparées ({sum(vrai)} fermées, {len(vrai) - sum(vrai)} ouvertes), "
          f"{sans_visage} sans visage trouvé\n")
    print(f"{'':12}{'CNN v1':>8}{'CNN v2':>8}{'EAR':>8}")
    for cle, titre in [("exactitude", "Exactitude"), ("precision", "Précision"), ("rappel", "Rappel"), ("f1", "F1")]:
        print(f"{titre:12}{resultats['cnn_v1'][cle]:>8.1%}{resultats['cnn'][cle]:>8.1%}{resultats['ear'][cle]:>8.1%}")
    for qui in ("cnn_v1", "cnn", "ear"):
        (vo, fo), (ff, vf) = resultats[qui]["matrice"]
        print(f"\n{qui.upper()} : {vf} fermés trouvés, {ff} fermés ratés, {fo} fausses alertes (ouverts pris pour fermés)")

    # --- Graphique (en anglais : il va dans le README pour un public anglophone) ---
    titres = ["Accuracy", "Precision", "Recall", "F1"]
    cles = ["exactitude", "precision", "rappel", "f1"]
    x = np.arange(len(titres))
    largeur = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.8))
    series = [("cnn_v1", "My CNN v1", "#84b9f3"), ("cnn", "My CNN v2", "#257de0"), ("ear", "EAR (threshold 0.20)", "#f47230")]
    for i, (qui, nom, couleur) in enumerate(series):
        valeurs = [resultats[qui][c] for c in cles]
        barres = ax.bar(x + (i - 1) * (largeur + 0.02), valeurs, largeur, color=couleur, label=nom)
        for b, v in zip(barres, valeurs):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=10, color="#191919")
    ax.set_xticks(x, titres)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.tick_params(axis="y", length=0, colors="#666666")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    ax.set_title(f"Closed-eye detection: CNN v1, CNN v2 and EAR\n{len(vrai)} frames from 19 drivers (NITYMED), hand-labeled",
                 fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig("outputs/comparaison_cnn_ear.png", dpi=150)
    print("\nEnregistré : outputs/comparaison_cnn_ear.json, outputs/comparaison_details.csv, outputs/comparaison_cnn_ear.png")


if __name__ == "__main__":
    main()
