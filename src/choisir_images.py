# Jour 3 - Étape 4 (partie 1) : CHOISIR les images à noter
# Lancer :  python src/choisir_images.py
#           python src/choisir_images.py --zooms   -> refait seulement les zooms (tout le visage)
#
# On prend ~300 images dans les 19 vidéos NITYMED (16 par vidéo) :
#   - 8 images au hasard parmi celles où le CNN OU l'EAR pense "fermé"
#     (sinon on n'aurait presque que des yeux ouverts)
#   - le reste au hasard parmi toutes les autres images
# On ne garde que les images où un visage est trouvé.
# Les réponses du CNN et de l'EAR ne sont PAS enregistrées ici :
# l'humain notera sans les voir, et on les recalculera à l'étape 5.

import csv
import math
import random
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

from model import EyeCNN
from preprocessing import preparer_oeil

DOSSIER_VIDEOS = Path("data/videos/nitymed/microsleep")
DOSSIER_SORTIE = Path("data/annotation")
PAS = 0.5            # on regarde une image toutes les 0,5 seconde
PAR_VIDEO = 16       # 16 images par vidéo x 19 vidéos = 304 images
DOUTEUSES = 8        # dont 8 où le CNN ou l'EAR dit "fermé"
random.seed(42)

OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]

detecteur = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,   # chaque image est traitée seule
    num_faces=1,
))
cnn = EyeCNN()
cnn.load_state_dict(torch.load("models/eye_model.pth"))
cnn.eval()


def points(lm, indices, w, h):
    return [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]


def ear(p):
    return (math.dist(p[1], p[5]) + math.dist(p[2], p[4])) / (2 * math.dist(p[0], p[3]))


def carre(p):
    cx, cy = (p[0][0] + p[3][0]) // 2, (p[0][1] + p[3][1]) // 2
    demi = int(math.dist(p[0], p[3]) * 1.6 / 2)
    return cx - demi, cy - demi, cx + demi, cy + demi


def examiner(image):
    """Renvoie (dit_ferme, zone_des_yeux) ou None si pas de visage."""
    h, w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    res = detecteur.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]
    yeux = [points(lm, OEIL_DROIT, w, h), points(lm, OEIL_GAUCHE, w, h)]
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    decoupes = []
    for p in yeux:
        x1, y1, x2, y2 = carre(p)
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            return None
        decoupes.append(gris[y1:y2, x1:x2])
    lot = torch.from_numpy(np.stack([preparer_oeil(d) for d in decoupes])).float().div(255).unsqueeze(1)
    with torch.no_grad():
        p_ouvert = torch.softmax(cnn(lot), dim=1)[:, 1].mean().item()
    ear_moyen = (ear(yeux[0]) + ear(yeux[1])) / 2
    dit_ferme = p_ouvert < 0.5 or ear_moyen < 0.20

    return dit_ferme, zone_visage(lm, w, h)


def zone_visage(lm, w, h):
    """Zone à montrer à l'humain : TOUT le visage, avec 20 % de marge."""
    xs = [p.x * w for p in lm]
    ys = [p.y * h for p in lm]
    marge = 0.2 * (max(xs) - min(xs))
    return (max(int(min(xs) - marge), 0), max(int(min(ys) - marge), 0),
            min(int(max(xs) + marge), w), min(int(max(ys) + marge), h))


def faire_zoom(image, zone):
    x1, y1, x2, y2 = zone
    zoom = image[y1:y2, x1:x2]
    hauteur = 650
    return cv2.resize(zoom, (int(hauteur * zoom.shape[1] / zoom.shape[0]), hauteur), interpolation=cv2.INTER_CUBIC)


def refaire_zooms():
    """Refait seulement les zooms à partir des images déjà choisies (sans rechoisir)."""
    for chemin in sorted((DOSSIER_SORTIE / "images").glob("*.jpg")):
        image = cv2.imread(str(chemin))
        h, w = image.shape[:2]
        res = detecteur.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        zone = zone_visage(res.face_landmarks[0], w, h) if res.face_landmarks else (0, 0, w, h)
        cv2.imwrite(str(DOSSIER_SORTIE / "zooms" / chemin.name), faire_zoom(image, zone), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("Zooms refaits.")


def main():
    (DOSSIER_SORTIE / "images").mkdir(parents=True, exist_ok=True)
    (DOSSIER_SORTIE / "zooms").mkdir(parents=True, exist_ok=True)
    lignes = []

    for video in sorted(DOSSIER_VIDEOS.glob("*.mp4")):
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        saut = max(int(round(fps * PAS)), 1)
        candidates = []          # (numéro d'image, dit_ferme, zone)
        n = -1
        while True:
            ok, image = cap.read()
            if not ok:
                break
            n += 1
            if n % saut:
                continue
            r = examiner(image)
            if r:
                candidates.append((n, r[0], r[1]))

        fermees = [c for c in candidates if c[1]]
        choix = random.sample(fermees, min(DOUTEUSES, len(fermees)))
        reste = [c for c in candidates if c not in choix]
        choix += random.sample(reste, min(PAR_VIDEO - len(choix), len(reste)))
        choisis = {c[0]: c for c in choix}

        # 2e passage : on enregistre les images choisies
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        n = -1
        while choisis:
            ok, image = cap.read()
            if not ok:
                break
            n += 1
            if n in choisis:
                _, _, (x1, y1, x2, y2) = choisis.pop(n)
                nom = f"{video.stem}_{n:05d}.jpg"
                cv2.imwrite(str(DOSSIER_SORTIE / "images" / nom), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(DOSSIER_SORTIE / "zooms" / nom), faire_zoom(image, (x1, y1, x2, y2)),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                lignes.append({"image": nom, "video": video.stem, "numero": n, "seconde": round(n / fps, 2)})
        print(f"{video.stem} : {len(candidates)} images avec visage, {len(choix)} choisies", flush=True)

    random.shuffle(lignes)   # on mélange : l'humain ne voit pas les vidéos dans l'ordre
    with open(DOSSIER_SORTIE / "images.csv", "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.DictWriter(f, fieldnames=["image", "video", "numero", "seconde"])
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    print(f"\nTerminé : {len(lignes)} images dans {DOSSIER_SORTIE}/")


if __name__ == "__main__":
    import sys
    if "--zooms" in sys.argv:    # python src/choisir_images.py --zooms
        refaire_zooms()
    else:
        main()
