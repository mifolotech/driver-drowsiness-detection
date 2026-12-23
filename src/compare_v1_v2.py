# Amélioration du CNN - Étape 6 : l'examen final, CNN v1 contre CNN v2
# Lancer :  python src/compare_v1_v2.py
#
# 1. Les groupes TEST (jamais utilisés pendant l'entraînement) : MRL, CEW, mes yeux
# 2. Le chauffeur de taxi (Pexels) : ses yeux sont ouverts toute la vidéo
#    -> on compte les faux "fermé" et les secondes de fausse alarme
# (Les 303 images NITYMED notées à la main : voir src/compare.py)

import json
import math

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

from alert_rule import RegleAlerte
from model import EyeCNN, EyeCNNv1
from preprocessing import contraste, preparer_oeil

TAXI = "data/videos/pexels/chauffeur_taxi_reveille.mp4"
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]

cnn = {"v1": EyeCNNv1(), "v2": EyeCNN()}
cnn["v1"].load_state_dict(torch.load("models/eye_model_v1.pth"))
cnn["v2"].load_state_dict(torch.load("models/eye_model.pth"))
for m in cnn.values():
    m.eval()
METHODE = {"v1": "egalisation", "v2": "clahe"}


def probas_ouvert(version, images_32):
    """images_32 : images déjà préparées (N, 32, 32) -> probabilité 'ouvert' de chacune."""
    lot = torch.from_numpy(np.asarray(images_32)).float().div(255).unsqueeze(1)
    with torch.no_grad():
        return torch.cat([torch.softmax(cnn[version](l), dim=1)[:, 1] for l in lot.split(2048)]).numpy()


def notes(vrai_ferme, dit_ferme):
    vp = int((vrai_ferme & dit_ferme).sum())
    precision = vp / max(dit_ferme.sum(), 1)
    rappel = vp / max(vrai_ferme.sum(), 1)
    return {"exactitude": round(float((vrai_ferme == dit_ferme).mean()), 4),
            "precision": round(precision, 4), "rappel": round(rappel, 4),
            "f1": round(2 * precision * rappel / max(precision + rappel, 1e-9), 4)}


def main():
    resultats = {"tests": {}, "taxi": {}}

    # ---------------- 1. Les groupes TEST ----------------
    d = np.load("data/processed/dataset.npz")
    X, X_brut, y = d["X"], d["X_brut"], d["y"]
    s = np.load("data/processed/splits.npz")
    print(f"{'Test':10}{'images':>8}{'v1':>9}{'v2':>9}   (exactitude, F1 'fermé' entre parenthèses)")
    for nom, cle in (("MRL", "test_mrl"), ("CEW", "test_cew"), ("Mes yeux", "test_webcam")):
        idx = s[cle]
        vrai_ferme = y[idx] == 0
        images = {"v1": np.stack([contraste(im, "egalisation") for im in X_brut[idx]]), "v2": X[idx]}
        resultats["tests"][nom] = {}
        ligne = f"{nom:10}{len(idx):>8}"
        for v in ("v1", "v2"):
            n = notes(vrai_ferme, probas_ouvert(v, images[v]) < 0.5)
            resultats["tests"][nom][v] = n
            ligne += f"{n['exactitude']:>8.1%} ({n['f1']:.1%})"
        print(ligne)

    # ---------------- 2. Le chauffeur de taxi ----------------
    detecteur = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    cap = cv2.VideoCapture(TAXI)
    fps = cap.get(cv2.CAP_PROP_FPS)
    regles = {v: RegleAlerte(duree=1.5, majorite=0.8) for v in cnn}
    yeux_fermes = {v: 0 for v in cnn}
    alarme_s = {v: 0.0 for v in cnn}
    nb_yeux, n = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        instant = n / fps
        n += 1
        frame = cv2.resize(frame, None, fx=1280 / frame.shape[1], fy=1280 / frame.shape[1])
        h, w = frame.shape[:2]
        res = detecteur.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                  data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(instant * 1000))
        if res.face_landmarks:
            lm = res.face_landmarks[0]
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            decoupes = []
            for indices in (OEIL_DROIT, OEIL_GAUCHE):
                p = [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]
                cx, cy = (p[0][0] + p[3][0]) // 2, (p[0][1] + p[3][1]) // 2
                demi = int(math.dist(p[0], p[3]) * 1.6 / 2)
                if cx - demi >= 0 and cy - demi >= 0 and cx + demi <= w and cy + demi <= h:
                    decoupes.append(gris[cy - demi:cy + demi, cx - demi:cx + demi])
            if decoupes:
                nb_yeux += len(decoupes)
                for v in cnn:
                    pr = probas_ouvert(v, [preparer_oeil(c, METHODE[v]) for c in decoupes])
                    yeux_fermes[v] += int((pr < 0.5).sum())
                    regles[v].ajouter(instant, ferme=pr.mean() < 0.5)
        for v in cnn:
            if regles[v].alerte():
                alarme_s[v] += 1 / fps
    detecteur.close()

    print(f"\nChauffeur de taxi ({n / fps:.0f} s, yeux ouverts tout le temps, {nb_yeux} yeux analysés)")
    for v in cnn:
        resultats["taxi"][v] = {"faux_fermes": round(yeux_fermes[v] / nb_yeux, 4), "fausse_alarme_s": round(alarme_s[v], 1)}
        print(f"  CNN {v} : {yeux_fermes[v] / nb_yeux:.1%} des yeux dits 'fermés' (à tort), "
              f"fausse alarme pendant {alarme_s[v]:.1f} s")

    with open("outputs/comparaison_v1_v2.json", "w", encoding="utf-8") as f:
        json.dump(resultats, f, indent=1, ensure_ascii=False)
    print("\nEnregistré : outputs/comparaison_v1_v2.json")


if __name__ == "__main__":
    main()
