# Étape 6 : détecter le visage et les yeux avec Face Landmarker
# Lancer : python src/detect_eyes.py      (appuyer sur Q pour quitter)

import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# ---------------------------------------------------------------
# 1. Les numéros des points autour de chaque œil
#    Face Landmarker place 478 points numérotés sur le visage.
#    Pour chaque œil on garde 6 points, toujours dans cet ordre :
#      p1 = coin extérieur, p4 = coin intérieur
#      p2, p3 = paupière du haut   |   p5, p6 = paupière du bas
#
#           p2   p3
#      p1             p4
#           p6   p5
# ---------------------------------------------------------------
OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]

# ---------------------------------------------------------------
# 2. Créer le détecteur Face Landmarker
# ---------------------------------------------------------------
options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,  # mode vidéo : plus rapide, suit le visage d'une image à l'autre
    num_faces=1,                            # on ne cherche qu'un seul visage : le conducteur
)
detecteur = vision.FaceLandmarker.create_from_options(options)


def points_en_pixels(landmarks, indices, largeur, hauteur):
    """MediaPipe donne des positions entre 0 et 1 : on les convertit en pixels."""
    return [(int(landmarks[i].x * largeur), int(landmarks[i].y * hauteur)) for i in indices]


def cadre_autour(points, marge=15):
    """Le rectangle qui entoure les points, avec une petite marge."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs) - marge, min(ys) - marge, max(xs) + marge, max(ys) + marge


# ---------------------------------------------------------------
# 3. La boucle webcam (comme à l'étape 5) + la détection
# ---------------------------------------------------------------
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

    # OpenCV range les couleurs en BGR, MediaPipe veut du RGB : on convertit
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # En mode vidéo, MediaPipe veut le moment de l'image en millisecondes
    instant_ms = int((time.time() - debut) * 1000)
    resultat = detecteur.detect_for_video(image_mp, instant_ms)

    if resultat.face_landmarks:  # un visage a été trouvé
        landmarks = resultat.face_landmarks[0]  # les 478 points du visage

        for indices in (OEIL_DROIT, OEIL_GAUCHE):
            points = points_en_pixels(landmarks, indices, largeur, hauteur)

            # Dessiner les 6 points de l'œil (petits ronds verts)
            for p in points:
                cv2.circle(frame, p, 2, (0, 255, 0), -1)

            # Dessiner le cadre autour de l'œil (rectangle bleu)
            x1, y1, x2, y2 = cadre_autour(points)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        cv2.putText(frame, "Visage detecte", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Aucun visage", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Detection des yeux", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
detecteur.close()
