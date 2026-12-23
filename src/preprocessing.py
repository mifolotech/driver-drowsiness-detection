# La préparation d'une image d'œil, utilisée PARTOUT dans le projet :
#   - pour préparer le dataset (jour 2)
#   - pour la webcam / les vidéos en direct (jour 3)
# Une seule fonction = on est sûr que le CNN voit toujours des images préparées pareil.
#
# La préparation = 2 morceaux :
#   reduire()   : gris + 32 x 32
#   contraste() : CLAHE (v2) ou equalizeHist (v1)
# On les sépare pour l'entraînement v2 : on peut "abîmer" l'image ENTRE les deux
# (plus sombre, floue...), comme une vraie caméra dans une voiture la nuit.

import cv2
import numpy as np

TAILLE = 32  # les images font 32 x 32 pixels

# CLAHE = un contraste rééquilibré PAR PETITS MORCEAUX (ici 4 x 4 carrés de 8 pixels),
# avec une limite (clipLimit) pour ne pas trop étirer : moins de "taches" sur les yeux sombres.
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def reduire(image):
    """Gris (si l'image a 3 couleurs) + taille 32 x 32 (INTER_AREA = la meilleure méthode pour réduire)."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(image, (TAILLE, TAILLE), interpolation=cv2.INTER_AREA).astype(np.uint8)


def contraste(image, methode="clahe"):
    """Une image trop sombre ou trop pâle devient lisible."""
    if methode == "clahe":
        return CLAHE.apply(image)
    return cv2.equalizeHist(image)   # v1 : étire les gris sur toute l'image d'un coup


def preparer_oeil(image, methode="clahe"):
    """
    Prend une image d'œil (en couleur ou en gris, de n'importe quelle taille)
    et renvoie une image 32 x 32 en gris, avec un contraste rééquilibré.
    Les valeurs restent entre 0 et 255 (on divisera par 255 au moment de l'entraînement).

    methode = "clahe"       -> la préparation du CNN v2 (douce, par morceaux)
    methode = "egalisation" -> la préparation du CNN v1 (equalizeHist sur toute l'image)
    """
    return contraste(reduire(image), methode).astype(np.uint8)
