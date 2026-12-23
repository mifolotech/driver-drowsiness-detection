# Jour 3 - Étape 1 : brancher MON CNN sur la vidéo
# Lancer :
#   python src/detect_cnn.py                    -> avec la webcam
#   python src/detect_cnn.py data/videos/x.mp4  -> avec un fichier vidéo
#   (appuyer sur Q pour quitter)
#
# Pour chaque image : Face Landmarker trouve les yeux, on découpe chaque œil
# EXACTEMENT comme à l'entraînement, et mon CNN dit "ouvert" ou "fermé".

import math
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

from model import EyeCNN
from preprocessing import preparer_oeil

# ===============================================================
# PARTIE 1 : LA PRÉPARATION
# ===============================================================
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]
VERT, ROUGE, BLANC = (0, 200, 0), (0, 0, 255), (255, 255, 255)

# --- Modèle 1 : Face Landmarker (Google) -> OÙ sont les yeux ---
detecteur = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,   # 1 seul visage : MediaPipe le SUIT mieux quand la tête tourne
                   # (essayé avec 3 + "le plus grand" : 2,7 fois plus d'images sans visage -> abandonné)
))

# --- Modèle 2 : MON CNN -> les yeux sont-ils OUVERTS ou FERMÉS ? ---
cnn = EyeCNN()
cnn.load_state_dict(torch.load("models/eye_model.pth"))
cnn.eval()  # mode "examen" : Dropout désactivé


def points_en_pixels(landmarks, indices, largeur, hauteur):
    return [(int(landmarks[i].x * largeur), int(landmarks[i].y * hauteur)) for i in indices]


def calculer_ear(points):
    p1, p2, p3, p4, p5, p6 = points
    return (math.dist(p2, p6) + math.dist(p3, p5)) / (2 * math.dist(p1, p4))


def cadre_oeil(points):
    """
    Le CARRÉ autour de l'œil, calculé EXACTEMENT comme pendant la collecte (jour 2) :
    centre = milieu des 2 coins, côté = 1,6 x la largeur de l'œil.
    """
    p1, p4 = points[0], points[3]
    cx, cy = (p1[0] + p4[0]) // 2, (p1[1] + p4[1]) // 2
    demi = int(math.dist(p1, p4) * 1.6 / 2)
    return cx - demi, cy - demi, cx + demi, cy + demi


def avis_du_cnn(images_yeux):
    """
    Donne les yeux découpés au CNN.
    Renvoie, pour chaque œil, la probabilité qu'il soit OUVERT (entre 0 et 1).
    """
    lot = np.stack([preparer_oeil(im) for im in images_yeux])        # même préparation qu'à l'entraînement
    lot = torch.from_numpy(lot).float().div(255).unsqueeze(1)         # 0-255 -> 0-1, forme (N, 1, 32, 32)
    with torch.no_grad():
        probas = torch.softmax(cnn(lot), dim=1)                        # [fermé, ouvert] en pourcentages
    return probas[:, 1].numpy()


def texte_etat(p_ouvert):
    """0.97 -> ('OPEN 97%', vert)   0.10 -> ('CLOSED 90%', rouge)   (texte à l'écran en anglais)"""
    if p_ouvert >= 0.5:
        return f"OPEN {p_ouvert:.0%}", VERT
    return f"CLOSED {1 - p_ouvert:.0%}", ROUGE


def analyser_image(frame, instant_ms):
    """
    Analyse UNE image : trouve les yeux, demande l'avis du CNN, dessine le résultat.
    Renvoie un dictionnaire avec les résultats (ou None si aucun visage).
    """
    hauteur, largeur = frame.shape[:2]
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultat = detecteur.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), instant_ms)

    if not resultat.face_landmarks:
        cv2.putText(frame, "No face", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ROUGE, 2)
        return None

    landmarks = resultat.face_landmarks[0]
    yeux, cadres, ears = [], [], []
    for indices in (OEIL_DROIT, OEIL_GAUCHE):
        points = points_en_pixels(landmarks, indices, largeur, hauteur)
        x1, y1, x2, y2 = cadre_oeil(points)
        if x1 < 0 or y1 < 0 or x2 > largeur or y2 > hauteur:  # l'œil touche le bord
            continue
        yeux.append(gris[y1:y2, x1:x2])
        cadres.append((x1, y1, x2, y2))
        ears.append(calculer_ear(points))

    if not yeux:
        return None

    p_ouverts = avis_du_cnn(yeux)

    p_moyen = float(np.mean(p_ouverts))   # la décision pour les deux yeux : la moyenne des deux avis
    ear = float(np.mean(ears))

    # Dessiner un cadre autour de chaque œil, avec l'avis du CNN
    for (x1, y1, x2, y2), p in zip(cadres, p_ouverts):
        texte, couleur = texte_etat(p)
        cv2.rectangle(frame, (x1, y1), (x2, y2), couleur, 2)
        cv2.putText(frame, texte, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 2)
    texte, couleur = texte_etat(p_moyen)
    cv2.putText(frame, f"CNN: {texte}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, couleur, 2)
    cv2.putText(frame, f"EAR: {ear:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLANC, 2)
    return {"p_ouvert": p_moyen, "ear": ear}


# ===============================================================
# PARTIE 2 : LA BOUCLE
# ===============================================================
def main():
    source = sys.argv[1] if len(sys.argv) > 1 else 0   # 0 = webcam
    webcam = source == 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Impossible d'ouvrir : {'la webcam' if webcam else source}")
        return
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    debut, numero = time.time(), 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break  # fin de la vidéo
        if webcam:
            frame = cv2.flip(frame, 1)
        if frame.shape[1] > 1280:  # une vidéo 4K est réduite, sinon tout serait très lent
            frame = cv2.resize(frame, None, fx=1280 / frame.shape[1], fy=1280 / frame.shape[1])

        # Le "moment" de l'image en millisecondes (MediaPipe en a besoin en mode vidéo)
        if webcam:
            instant_ms = int((time.time() - debut) * 1000)
        else:
            instant_ms = int(numero / fps_video * 1000)
        numero += 1

        top = time.time()
        analyser_image(frame, instant_ms)
        images_par_seconde = 1 / max(time.time() - top, 1e-6)
        cv2.putText(frame, f"{images_par_seconde:.0f} img/s", (frame.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLANC, 2)

        cv2.imshow("Mon CNN en direct", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ===========================================================
    # PARTIE 3 : LE RANGEMENT
    # ===========================================================
    cap.release()
    cv2.destroyAllWindows()
    detecteur.close()


if __name__ == "__main__":
    main()
