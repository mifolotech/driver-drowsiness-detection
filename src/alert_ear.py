# Étape 8 : déclencher une première alerte avec l'EAR
# Lancer : python src/alert_ear.py      (appuyer sur Q pour quitter)

import math
import time
import winsound  # fourni avec Python sur Windows : pour jouer un son

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# ===============================================================
# PARTIE 1 : LA PRÉPARATION
# ===============================================================

# --- Les 2 réglages de l'alerte (tu peux les changer ici) ---
SEUIL_EAR = 0.20      # en dessous de cette valeur, on considère l'œil FERMÉ
DUREE_ALERTE = 1.5    # nombre de secondes d'yeux fermés avant l'alerte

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


def calculer_ear(points):
    """EAR = (hauteur 1 + hauteur 2) / (2 x largeur)"""
    p1, p2, p3, p4, p5, p6 = points
    return (math.dist(p2, p6) + math.dist(p3, p5)) / (2 * math.dist(p1, p4))


def jouer_alarme():
    """Joue le son d'erreur de Windows sans bloquer la vidéo."""
    winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)


# ===============================================================
# PARTIE 2 : LA BOUCLE
# ===============================================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Impossible d'ouvrir la webcam.")
    exit()

debut = time.time()

# Le chronomètre des yeux fermés :
#   None  = les yeux sont ouverts, le chrono est arrêté
#   un nombre = l'heure à laquelle les yeux se sont fermés
debut_fermeture = None
dernier_son = 0  # l'heure du dernier son joué (pour ne pas en jouer 30 par seconde)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hauteur, largeur = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    maintenant = time.time()
    resultat = detecteur.detect_for_video(image_mp, int((maintenant - debut) * 1000))

    alerte = False

    if resultat.face_landmarks:
        landmarks = resultat.face_landmarks[0]
        points_droit = points_en_pixels(landmarks, OEIL_DROIT, largeur, hauteur)
        points_gauche = points_en_pixels(landmarks, OEIL_GAUCHE, largeur, hauteur)
        ear = (calculer_ear(points_droit) + calculer_ear(points_gauche)) / 2

        # --- 1. Les yeux sont-ils fermés sur cette image ? ---
        yeux_fermes = ear < SEUIL_EAR

        # --- 2. Le chronomètre ---
        if yeux_fermes:
            if debut_fermeture is None:      # ils viennent juste de se fermer
                debut_fermeture = maintenant  # -> on démarre le chrono
            duree_fermes = maintenant - debut_fermeture
        else:
            debut_fermeture = None            # yeux ouverts -> on remet le chrono à zéro
            duree_fermes = 0

        # --- 3. Fermés depuis assez longtemps ? -> ALERTE ---
        alerte = duree_fermes >= DUREE_ALERTE

        # --- Affichage ---
        couleur = (0, 0, 255) if yeux_fermes else (0, 255, 0)  # rouge si fermés, vert si ouverts
        for p in points_droit + points_gauche:
            cv2.circle(frame, p, 2, couleur, -1)

        etat = "FERMES" if yeux_fermes else "OUVERTS"
        cv2.putText(frame, f"EAR : {ear:.2f}  Yeux : {etat}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)
        cv2.putText(frame, f"Fermes depuis : {duree_fermes:.1f} s", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)
    else:
        debut_fermeture = None  # pas de visage -> on remet le chrono à zéro
        cv2.putText(frame, "Aucun visage", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # --- L'alerte : texte rouge, cadre rouge et son ---
    if alerte:
        cv2.rectangle(frame, (0, 0), (largeur - 1, hauteur - 1), (0, 0, 255), 12)
        cv2.putText(frame, "ALERTE SOMNOLENCE", (largeur // 2 - 200, hauteur - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if maintenant - dernier_son > 1:  # un son par seconde maximum
            jouer_alarme()
            dernier_son = maintenant

    cv2.imshow("Alerte somnolence (EAR)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ===============================================================
# PARTIE 3 : LE RANGEMENT
# ===============================================================
cap.release()
cv2.destroyAllWindows()
detecteur.close()
