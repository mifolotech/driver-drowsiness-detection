# Jour 2 - Étape 3 : collecter AUTOMATIQUEMENT des images de mes yeux
# Lancer : python src/collect_webcam.py      (Q pour arrêter avant la fin)
#
# Tu n'appuies sur rien : suis simplement les bips.
#   2 BIPS   = FERME les yeux
#   1 BIP    = OUVRE les yeux
#   LONG BIP = terminé
#
# Ces images restent sur ton PC (dossier data/, jamais envoyé sur GitHub).

import math
import time
import winsound
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# ===============================================================
# PARTIE 1 : LA PRÉPARATION
# ===============================================================

# Mes images sont rangées comme celles du dataset MRL :
# un dossier "personne" et des noms de fichiers qui contiennent l'état de l'œil
DOSSIER = Path("data/webcam/s0100")
DOSSIER.mkdir(parents=True, exist_ok=True)

# --- Le programme de la séance ---
PREPARATION = 5.0   # secondes pour s'installer au début
NB_TOURS = 6        # nombre de tours "fermés puis ouverts"
DUREE_PHASE = 8.0   # secondes par phase
REACTION = 1.0      # après un bip, on attend 1 s (le temps de fermer/ouvrir les yeux)
INTERVALLE = 0.1    # une photo tous les 0,1 s (sinon les images seraient presque identiques)
SEUIL_EAR = 0.20    # pour jeter les images ratées (voir plus bas)

OEIL_DROIT = [33, 160, 158, 133, 153, 144]
OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]

# La liste des phases, dans l'ordre : (nom, durée, état)
#   état : None = on n'enregistre pas, 0 = fermés, 1 = ouverts
PHASES = [("PREPARATION", PREPARATION, None)]
for _ in range(NB_TOURS):
    PHASES.append(("FERME les yeux", DUREE_PHASE, 0))
    PHASES.append(("OUVRE les yeux", DUREE_PHASE, 1))

options = vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
)
detecteur = vision.FaceLandmarker.create_from_options(options)


def points_en_pixels(landmarks, indices, largeur, hauteur):
    return [(int(landmarks[i].x * largeur), int(landmarks[i].y * hauteur)) for i in indices]


def calculer_ear(points):
    p1, p2, p3, p4, p5, p6 = points
    return (math.dist(p2, p6) + math.dist(p3, p5)) / (2 * math.dist(p1, p4))


def decouper_oeil(gris, points):
    """
    Découpe un CARRÉ autour de l'œil, comme les images du dataset MRL.
    - le centre du carré = le milieu entre les 2 coins de l'œil (p1 et p4)
    - le côté du carré   = 1,6 x la largeur de l'œil (pour garder un peu de sourcil)
    """
    p1, p4 = points[0], points[3]
    cx, cy = (p1[0] + p4[0]) // 2, (p1[1] + p4[1]) // 2
    demi = int(math.dist(p1, p4) * 1.6 / 2)
    x1, y1, x2, y2 = cx - demi, cy - demi, cx + demi, cy + demi
    h, w = gris.shape
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:  # l'œil touche le bord de l'image
        return None
    return gris[y1:y2, x1:x2]


def prochain_numero():
    """Continue la numérotation si on lance le programme plusieurs fois."""
    numeros = [int(f.stem.split("_")[1]) for f in DOSSIER.glob("*.png")]
    return max(numeros, default=0) + 1


def bip_signal(etat):
    """Le son qui annonce chaque phase."""
    if etat == 0:                      # 2 bips = ferme les yeux
        winsound.Beep(1000, 150)
        time.sleep(0.1)
        winsound.Beep(1000, 150)
    elif etat == 1:                    # 1 bip = ouvre les yeux
        winsound.Beep(1000, 150)


# ===============================================================
# PARTIE 2 : LA BOUCLE
# ===============================================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Impossible d'ouvrir la webcam.")
    exit()

debut = time.time()
numero = prochain_numero()
compte = {0: 0, 1: 0}       # images gardées : fermés / ouverts
jetees = 0

num_phase = 0
debut_phase = time.time()
derniere_photo = 0
arret_manuel = False

while num_phase < len(PHASES):
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hauteur, largeur = frame.shape[:2]
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)   # le dataset MRL est en gris

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    maintenant = time.time()
    resultat = detecteur.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((maintenant - debut) * 1000))

    nom, duree, etat = PHASES[num_phase]
    ecoule = maintenant - debut_phase

    # --- Phase terminée ? -> on passe à la suivante et on joue son bip ---
    if ecoule >= duree:
        num_phase += 1
        if num_phase < len(PHASES):
            bip_signal(PHASES[num_phase][2])
        debut_phase = time.time()
        continue

    # --- Enregistrer (seulement après le temps de réaction) ---
    if (etat is not None and ecoule >= REACTION and resultat.face_landmarks
            and maintenant - derniere_photo >= INTERVALLE):
        derniere_photo = maintenant
        landmarks = resultat.face_landmarks[0]
        for indices in (OEIL_DROIT, OEIL_GAUCHE):
            points = points_en_pixels(landmarks, indices, largeur, hauteur)

            # On jette les images ratées : un clignement pendant "OUVRE",
            # ou un œil entrouvert pendant "FERME"
            ear = calculer_ear(points)
            if (etat == 1 and ear < SEUIL_EAR) or (etat == 0 and ear > SEUIL_EAR):
                jetees += 1
                continue

            oeil = decouper_oeil(gris, points)
            if oeil is None:
                jetees += 1
                continue

            # Nom au format MRL : personne_numéro_genre_lunettes_ÉTAT_reflets_éclairage_capteur
            # (genre = "x" : non renseigné, il ne sert pas ; capteur 99 = ma webcam)
            cv2.imwrite(str(DOSSIER / f"s0100_{numero:05d}_x_0_{etat}_0_1_99.png"), oeil)
            numero += 1
            compte[etat] += 1

    # --- Affichage ---
    couleur = (0, 255, 255) if etat is None else ((0, 0, 255) if etat == 0 else (0, 255, 0))
    cv2.putText(frame, f"{nom}  ({duree - ecoule:.0f} s)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)
    cv2.putText(frame, f"Phase {num_phase}/{len(PHASES) - 1}   ouverts : {compte[1]}   fermes : {compte[0]}",
                (10, hauteur - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if not resultat.face_landmarks:
        cv2.putText(frame, "Aucun visage", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Collecte automatique", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        arret_manuel = True
        break

# ===============================================================
# PARTIE 3 : LE RANGEMENT
# ===============================================================
if not arret_manuel:
    winsound.Beep(700, 800)   # long bip = terminé
cap.release()
cv2.destroyAllWindows()
detecteur.close()

print(f"Images gardées : {compte[1]} ouverts, {compte[0]} fermés  ({jetees} jetées)")
total = list(DOSSIER.glob("*.png"))
print(f"Total dans {DOSSIER} : {len(total)} images")
