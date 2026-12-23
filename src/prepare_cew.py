# Amélioration du CNN - Étape 2 : découper les yeux des visages CEW
# Lancer :  python src/prepare_cew.py
#
# CEW (Closed Eyes in the Wild, Song et al. 2014) = 2 423 visages variés en couleur :
#   ClosedFace/ -> yeux fermés     OpenFace/ -> yeux ouverts
# On découpe chaque œil EXACTEMENT comme dans la vidéo (detect_cnn.py) :
# MediaPipe trouve les yeux, puis un carré de 1,6 x la largeur de l'œil.
#
# On prend les visages 100 x 100 pour LES DEUX classes : si les yeux fermés venaient
# d'images plus nettes que les ouverts, le CNN pourrait "tricher" en regardant la netteté.
#
# Résultat : data/raw/cew/yeux/*.png, nommés comme MRL :
#   c00001_1_x_x_0_x_x_cew.png  (personne _ œil _ x _ x _ ÉTAT _ ...)
# Ces images ne doivent JAMAIS être publiées (conditions de CEW : pas de redistribution).

import math
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

SOURCE = Path("data/raw/cew/dataset_B_FacialImages")
SORTIE = Path("data/raw/cew/yeux")
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]
AGRANDIR = 3     # 100 x 100 -> 300 x 300 : MediaPipe trouve mieux les visages un peu plus grands
MARGE = 60       # du fond gris autour : MediaPipe aime voir un peu plus que le visage

detecteur = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
))


def cadre_oeil(points):
    """Le même carré que dans detect_cnn.py : centre des 2 coins, côté = 1,6 x largeur de l'œil."""
    p1, p4 = points[0], points[3]
    cx, cy = (p1[0] + p4[0]) // 2, (p1[1] + p4[1]) // 2
    demi = int(math.dist(p1, p4) * 1.6 / 2)
    return cx - demi, cy - demi, cx + demi, cy + demi


def main():
    SORTIE.mkdir(parents=True, exist_ok=True)
    for ancien in SORTIE.glob("*.png"):
        ancien.unlink()   # on repart de zéro si on relance

    numero, bilan = 0, {}
    for dossier, etat in (("ClosedFace", 0), ("OpenFace", 1)):
        fichiers = sorted((SOURCE / dossier).glob("*.jpg"))
        gardes = rates = 0
        for chemin in fichiers:
            numero += 1
            image = cv2.imread(str(chemin))
            image = cv2.resize(image, None, fx=AGRANDIR, fy=AGRANDIR, interpolation=cv2.INTER_CUBIC)
            image = cv2.copyMakeBorder(image, MARGE, MARGE, MARGE, MARGE, cv2.BORDER_CONSTANT, value=(128, 128, 128))
            h, w = image.shape[:2]
            res = detecteur.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                            data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            if not res.face_landmarks:
                rates += 1
                continue
            lm = res.face_landmarks[0]
            gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for k, indices in enumerate((OEIL_DROIT, OEIL_GAUCHE), start=1):
                points = [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]
                x1, y1, x2, y2 = cadre_oeil(points)
                if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                    continue
                cv2.imwrite(str(SORTIE / f"c{numero:05d}_{k}_x_x_{etat}_x_x_cew.png"), gris[y1:y2, x1:x2])
                gardes += 1
        bilan[dossier] = (len(fichiers), rates, gardes)
        print(f"{dossier} : {len(fichiers)} visages, {rates} sans visage trouvé, {gardes} yeux découpés")

    total = sum(b[2] for b in bilan.values())
    print(f"\nTerminé : {total} yeux dans {SORTIE}/")


if __name__ == "__main__":
    main()
