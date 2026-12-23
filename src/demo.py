# Jour 3 - Étape 6 : fabriquer la VIDÉO DE DÉMO (pour LinkedIn et le README)
# Lancer :  python src/demo.py
#
# Le programme fait tourner le système complet (Face Landmarker + mon CNN +
# règle d'alerte de 1,5 s) sur deux extraits, et enregistre le résultat dans
# outputs/demo.mp4 :
#   1. un chauffeur réveillé     -> l'alarme ne doit PAS sonner
#   2. un conducteur qui s'endort -> l'alarme doit sonner
# Rien n'est truqué : ce qu'on voit est exactement ce que le programme calcule.

import subprocess
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from alert_rule import RegleAlerte
from detect_cnn import analyser_image, detecteur

LARGEUR, HAUTEUR, FPS = 1280, 720, 25
SORTIE = Path("outputs/demo.mp4")
SANS_SON = Path("outputs/demo_sans_son.mp4")   # fichier temporaire
SON = Path("outputs/demo_son.wav")             # fichier temporaire
FREQ_SON = 44100
ROUGE, BLANC, GRIS = (0, 0, 255), (255, 255, 255), (80, 80, 80)
POLICE = "C:/Windows/Fonts/segoeui.ttf"
POLICE_GRAS = "C:/Windows/Fonts/segoeuib.ttf"

EXTRAITS = [
    {"video": "data/videos/pexels/chauffeur_taxi_reveille.mp4", "debut": 20, "fin": 30,
     "titre": "1. Awake driver: no alarm",
     "credit": "Video: cottonbro studio (Pexels)"},
    {"video": "data/videos/nitymed/microsleep/H_P1042786_720.mp4", "debut": 97, "fin": 122,
     "titre": "2. Driver falling asleep: alarm",
     "credit": "Video: NITYMED dataset (Petrellis et al., CC BY 4.0) - acted scene, parked car"},
]


def ecrire(image, texte, position, taille, couleur=BLANC, gras=False, centre=False):
    """Écrit du texte AVEC les accents (OpenCV ne sait pas faire les accents)."""
    police = ImageFont.truetype(POLICE_GRAS if gras else POLICE, taille)
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    dessin = ImageDraw.Draw(pil)
    x, y = position
    if centre:
        x -= dessin.textlength(texte, font=police) / 2
    dessin.text((x, y), texte, font=police, fill=couleur[::-1])  # BGR -> RGB
    image[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def carton(lignes, secondes):
    """Une image fixe avec du texte (début et fin de la vidéo)."""
    image = np.full((HAUTEUR, LARGEUR, 3), 25, np.uint8)
    y = HAUTEUR // 2 - len(lignes) * 30
    for texte, taille, gras in lignes:
        ecrire(image, texte, (LARGEUR // 2, y), taille, gras=gras, centre=True)
        y += int(taille * 1.6)
    return [image] * int(secondes * FPS)


def mettre_au_format(frame):
    """Toutes les images en 1280 x 720 (bandes noires si besoin)."""
    echelle = min(LARGEUR / frame.shape[1], HAUTEUR / frame.shape[0])
    frame = cv2.resize(frame, (int(frame.shape[1] * echelle), int(frame.shape[0] * echelle)), interpolation=cv2.INTER_AREA)
    fond = np.zeros((HAUTEUR, LARGEUR, 3), np.uint8)
    y, x = (HAUTEUR - frame.shape[0]) // 2, (LARGEUR - frame.shape[1]) // 2
    fond[y:y + frame.shape[0], x:x + frame.shape[1]] = frame
    return fond


def dessiner_jauge(frame, part, majorite):
    x, y, l, h = 10, 90, 250, 18
    cv2.rectangle(frame, (x, y), (x + l, y + h), GRIS, -1)
    couleur = ROUGE if part >= majorite else (0, 200, 255)
    cv2.rectangle(frame, (x, y), (x + int(l * part), y + h), couleur, -1)
    cv2.line(frame, (x + int(l * majorite), y - 3), (x + int(l * majorite), y + h + 3), BLANC, 2)
    cv2.putText(frame, f"Closed (1.5 s): {part:.0%}", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLANC, 2)


def extrait(info, horloge_ms):
    """Fait tourner le système sur un extrait. Renvoie les images et l'horloge MediaPipe."""
    cap = cv2.VideoCapture(info["video"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    echauffement = 2   # 2 s avant le début, pour remplir la fenêtre de 1,5 s
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((info["debut"] - echauffement) * fps))
    regle = RegleAlerte(duree=1.5, majorite=0.8)
    images, n, alertes, dit_ferme = [], int((info["debut"] - echauffement) * fps), 0, 0
    bips, dernier_bip = [], -10.0   # les images où l'alarme sonne (une fois par seconde au maximum)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        instant = n / fps
        n += 1
        if instant > info["fin"]:
            break
        frame = mettre_au_format(frame)
        horloge_ms += int(1000 / fps)   # MediaPipe veut une horloge qui avance toujours
        resultat = analyser_image(frame, horloge_ms)
        if resultat is not None:
            regle.ajouter(instant, ferme=resultat["p_ouvert"] < 0.5)
        else:
            regle.avancer(instant)
        if instant < info["debut"]:
            continue  # échauffement : on calcule mais on n'enregistre pas
        if resultat is not None and resultat["p_ouvert"] < 0.5:
            dit_ferme += 1

        dessiner_jauge(frame, regle.part_fermes(), regle.majorite)
        if regle.alerte():
            alertes += 1
            if instant - dernier_bip > 1.0:
                bips.append(len(images))
                dernier_bip = instant
            cv2.rectangle(frame, (0, 0), (LARGEUR - 1, HAUTEUR - 1), ROUGE, 14)
            ecrire(frame, "DROWSINESS ALERT", (LARGEUR // 2, HAUTEUR - 150), 56, ROUGE, gras=True, centre=True)

        # Bandeau du bas : titre + crédit
        cv2.rectangle(frame, (0, HAUTEUR - 70), (LARGEUR, HAUTEUR), (25, 25, 25), -1)
        ecrire(frame, info["titre"], (20, HAUTEUR - 68), 28, gras=True)
        ecrire(frame, info["credit"], (20, HAUTEUR - 30), 18, (200, 200, 200))
        images.append(frame)

    cap.release()
    print(f"{Path(info['video']).name} : {len(images) / FPS:.1f} s, alerte sur {alertes / FPS:.1f} s, {len(bips)} bips, "
          f"CNN 'fermé' sur {dit_ferme / max(len(images), 1):.0%} des images")
    return images, bips, horloge_ms


def fabriquer_bip():
    """Un bip d'alarme fabriqué ici (deux notes aiguës), pour ne pas utiliser un son d'autrui."""
    morceaux = []
    for frequence in (1200, 900):
        t = np.arange(int(0.18 * FREQ_SON)) / FREQ_SON
        note = np.sin(2 * np.pi * frequence * t)
        enveloppe = np.minimum(1, np.minimum(t, t[-1] - t) / 0.01)   # pas de "clic" au début et à la fin
        morceaux.append(note * enveloppe)
    return np.concatenate(morceaux) * 0.6


def ecrire_son(duree_s, instants_bips):
    """La piste son : du silence, avec un bip à chaque alarme."""
    piste = np.zeros(int(duree_s * FREQ_SON) + FREQ_SON)
    bip = fabriquer_bip()
    for instant in instants_bips:
        debut = int(instant * FREQ_SON)
        piste[debut:debut + len(bip)] += bip
    with wave.open(str(SON), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)        # 16 bits
        f.setframerate(FREQ_SON)
        f.writeframes((np.clip(piste, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    SORTIE.parent.mkdir(exist_ok=True)
    film = cv2.VideoWriter(str(SANS_SON), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (LARGEUR, HAUTEUR))
    nb_images, instants_bips = 0, []

    def ajouter(images, bips=()):
        nonlocal nb_images
        instants_bips.extend((nb_images + b) / FPS for b in bips)
        for image in images:
            film.write(image)
        nb_images += len(images)

    horloge_ms = 0
    for info in EXTRAITS:
        images, bips, horloge_ms = extrait(info, horloge_ms)
        ajouter(images, bips)

    # Les cartons noirs : tous À LA FIN (la vidéo commence directement par la démo)
    ajouter(carton([("Driver drowsiness detection", 46, True),
                    ("My own CNN (PyTorch) + MediaPipe Face Landmarker", 28, False),
                    ("Alarm when the eyes stay closed for about 1.5 seconds", 28, False)], 3))
    ajouter(carton([("Results on 303 hand-labeled frames (19 drivers)", 40, True),
                    ("My CNN finds 121 of 122 closed eyes (EAR baseline: 115)", 28, False),
                    ("F1 score: my CNN 86%, classic EAR method 85%", 28, False),
                    ("Code on GitHub", 24, False)], 4))

    film.release()
    detecteur.close()

    # --- Le son, puis l'assemblage final au format H.264 (accepté par LinkedIn) ---
    ecrire_son(nb_images / FPS, instants_bips)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-i", str(SANS_SON), "-i", str(SON),
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
                    str(SORTIE)], check=True)
    SANS_SON.unlink()
    SON.unlink()
    print(f"Vidéo enregistrée : {SORTIE} ({nb_images / FPS:.0f} s, {len(instants_bips)} bips d'alarme)")


if __name__ == "__main__":
    main()
