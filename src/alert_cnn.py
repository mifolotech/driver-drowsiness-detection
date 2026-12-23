# Jour 3 - Étape 2 : mon CNN + la règle d'alerte + le son
# Lancer :
#   python src/alert_cnn.py                    -> avec la webcam
#   python src/alert_cnn.py data/videos/x.mp4  -> avec un fichier vidéo
#   (appuyer sur Q pour quitter)

import sys
import time
try:
    import winsound   # Windows seulement
except ImportError:
    winsound = None   # Mac / Linux : on utilisera le bip du terminal

import cv2

from alert_rule import RegleAlerte
from detect_cnn import analyser_image, detecteur  # l'étape 1 : yeux + avis du CNN

ROUGE, BLANC, GRIS = (0, 0, 255), (255, 255, 255), (80, 80, 80)


def jouer_alarme():
    """Le son d'erreur de Windows, sans bloquer la vidéo (ailleurs : le bip du terminal)."""
    if winsound:
        winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)
    else:
        print("\a", end="", flush=True)


def dessiner_jauge(frame, part, majorite):
    """Une barre qui se remplit avec la part d'images 'fermé' des 1,5 dernières secondes."""
    x, y, l, h = 10, 90, 250, 18
    cv2.rectangle(frame, (x, y), (x + l, y + h), GRIS, -1)
    couleur = ROUGE if part >= majorite else (0, 200, 255)
    cv2.rectangle(frame, (x, y), (x + int(l * part), y + h), couleur, -1)
    cv2.line(frame, (x + int(l * majorite), y - 3), (x + int(l * majorite), y + h + 3), BLANC, 2)  # le seuil
    cv2.putText(frame, f"Closed (1.5 s): {part:.0%}", (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLANC, 2)


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    webcam = source == 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Impossible d'ouvrir : {'la webcam' if webcam else source}")
        return
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30

    regle = RegleAlerte(duree=1.5, majorite=0.8)
    debut, numero, dernier_son = time.time(), 0, -10.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if webcam:
            frame = cv2.flip(frame, 1)
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, None, fx=1280 / frame.shape[1], fy=1280 / frame.shape[1])
        hauteur, largeur = frame.shape[:2]

        # Le moment de l'image, en secondes (temps réel pour la webcam, temps de la vidéo sinon)
        instant = (time.time() - debut) if webcam else numero / fps_video
        numero += 1

        # --- 1. L'avis du CNN sur cette image (étape 1) ---
        resultat = analyser_image(frame, int(instant * 1000))

        # --- 2. On l'ajoute à l'historique des 1,5 dernières secondes ---
        if resultat is not None:
            regle.ajouter(instant, ferme=resultat["p_ouvert"] < 0.5)
        else:
            regle.avancer(instant)   # pas de visage : on oublie quand même les vieilles réponses

        # --- 3. La règle : au moins 80 % de "fermé" sur 1,5 s ? ---
        dessiner_jauge(frame, regle.part_fermes(), regle.majorite)
        if regle.alerte():
            cv2.rectangle(frame, (0, 0), (largeur - 1, hauteur - 1), ROUGE, 14)
            cv2.putText(frame, "DROWSINESS ALERT", (largeur // 2 - 220, hauteur - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, ROUGE, 4)
            if instant - dernier_son > 1.0:  # un son par seconde au maximum
                jouer_alarme()
                dernier_son = instant

        cv2.imshow("Detection de somnolence", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    detecteur.close()


if __name__ == "__main__":
    main()
