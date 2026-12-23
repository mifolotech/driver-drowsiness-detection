# Étape 7 : calculer l'EAR (Eye Aspect Ratio)
# Lancer : python src/ear.py      (appuyer sur Q pour quitter)

import math
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# ===============================================================
# PARTIE 1 : LA PRÉPARATION
# ===============================================================

# Les 6 points de chaque œil, dans l'ordre p1, p2, p3, p4, p5, p6
#
#           p2   p3
#      p1             p4
#           p6   p5
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]

options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
)
detecteur = vision.FaceLandmarker.create_from_options(options)


def points_en_pixels(landmarks, indices, largeur, hauteur):
    """MediaPipe donne des positions entre 0 et 1 : on les convertit en pixels."""
    return [(int(landmarks[i].x * largeur), int(landmarks[i].y * hauteur)) for i in indices]


def distance(a, b):
    """La distance entre deux points (en pixels), comme avec une règle."""
    return math.dist(a, b)


def calculer_ear(points):
    """
    EAR = (hauteur 1 + hauteur 2) / (2 x largeur)

    - hauteur 1 = distance entre p2 et p6
    - hauteur 2 = distance entre p3 et p5
    - largeur   = distance entre p1 et p4

    Œil ouvert -> EAR autour de 0,25 à 0,35
    Œil fermé  -> EAR proche de 0,05 à 0,15
    """
    p1, p2, p3, p4, p5, p6 = points
    hauteur_1 = distance(p2, p6)
    hauteur_2 = distance(p3, p5)
    largeur = distance(p1, p4)
    return (hauteur_1 + hauteur_2) / (2 * largeur)


# ===============================================================
# PARTIE 2 : LA BOUCLE
# ===============================================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Impossible d'ouvrir la webcam.")
    exit()

debut = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hauteur, largeur = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    instant_ms = int((time.time() - debut) * 1000)
    resultat = detecteur.detect_for_video(image_mp, instant_ms)

    if resultat.face_landmarks:
        landmarks = resultat.face_landmarks[0]

        # Les 6 points de chaque œil, en pixels
        points_droit = points_en_pixels(landmarks, OEIL_DROIT, largeur, hauteur)
        points_gauche = points_en_pixels(landmarks, OEIL_GAUCHE, largeur, hauteur)

        # L'EAR de chaque œil, puis la moyenne des deux
        ear_droit = calculer_ear(points_droit)
        ear_gauche = calculer_ear(points_gauche)
        ear = (ear_droit + ear_gauche) / 2

        # Dessiner les points des deux yeux
        for p in points_droit + points_gauche:
            cv2.circle(frame, p, 2, (0, 255, 0), -1)

        # Afficher la valeur de l'EAR à l'écran
        cv2.putText(frame, f"EAR : {ear:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Aucun visage", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("EAR", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ===============================================================
# PARTIE 3 : LE RANGEMENT
# ===============================================================
cap.release()
cv2.destroyAllWindows()
detecteur.close()
