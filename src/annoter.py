# Jour 3 - Étape 4 (partie 2) : NOTER les images à la main (le corrigé)
# Lancer :  python src/annoter.py
#
# Une image s'affiche (zoom sur les yeux d'un conducteur NITYMED).
#   O = yeux OUVERTS
#   F = yeux FERMÉS
#   I = Impossible à dire (image floue, yeux cachés...)
#   R = Retour à l'image précédente (pour corriger une erreur)
#   Q = Quitter (tout est déjà enregistré : on reprendra au même endroit)
#
# Les réponses sont écrites dans data/annotation/corrige.csv après CHAQUE touche.

import csv
from pathlib import Path

import cv2

DOSSIER = Path("data/annotation")
FICHIER_IMAGES = DOSSIER / "images.csv"
FICHIER_CORRIGE = DOSSIER / "corrige.csv"
TOUCHES = {ord("o"): "ouvert", ord("O"): "ouvert",
           ord("f"): "ferme", ord("F"): "ferme",
           ord("i"): "impossible", ord("I"): "impossible"}
COULEURS = {"ouvert": (0, 200, 0), "ferme": (0, 0, 255), "impossible": (0, 200, 255)}


def lire_corrige():
    if not FICHIER_CORRIGE.exists():
        return {}
    with open(FICHIER_CORRIGE, encoding="utf-8") as f:
        return {ligne["image"]: ligne["reponse"] for ligne in csv.DictReader(f)}


def ecrire_corrige(corrige):
    with open(FICHIER_CORRIGE, "w", newline="", encoding="utf-8") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["image", "reponse"])
        for image, reponse in corrige.items():
            ecrivain.writerow([image, reponse])


def afficher(nom, position, total, reponse_actuelle):
    zoom = cv2.imread(str(DOSSIER / "zooms" / nom))
    bandeau = 90
    cote = max((900 - zoom.shape[1]) // 2, 0)   # bandes grises sur les côtés : l'écran fait au moins 900 de large
    ecran = cv2.copyMakeBorder(zoom, bandeau, 0, cote, cote, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cv2.putText(ecran, f"Image {position + 1} / {total}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(ecran, "O = ouvert   F = ferme   I = impossible   R = retour   Q = quitter", (15, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if reponse_actuelle:   # quand on revient en arrière : on rappelle la réponse déjà donnée
        cv2.putText(ecran, f"deja note : {reponse_actuelle}", (560, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COULEURS[reponse_actuelle], 2)
    cv2.imshow("Corrige - yeux ouverts ou fermes ?", ecran)


def main():
    with open(FICHIER_IMAGES, encoding="utf-8") as f:
        noms = [ligne["image"] for ligne in csv.DictReader(f)]
    corrige = lire_corrige()

    # On reprend à la première image pas encore notée
    position = next((i for i, nom in enumerate(noms) if nom not in corrige), len(noms))

    while position < len(noms):
        nom = noms[position]
        afficher(nom, position, len(noms), corrige.get(nom))
        touche = cv2.waitKey(0) & 0xFF
        if touche in (ord("q"), ord("Q"), 27):
            break
        if touche in (ord("r"), ord("R")):
            position = max(position - 1, 0)
            continue
        if touche in TOUCHES:
            corrige[nom] = TOUCHES[touche]
            ecrire_corrige(corrige)
            position += 1

    cv2.destroyAllWindows()
    valeurs = list(corrige.values())
    print(f"Notées : {len(corrige)} / {len(noms)}  "
          f"(ouvert : {valeurs.count('ouvert')}, fermé : {valeurs.count('ferme')}, "
          f"impossible : {valeurs.count('impossible')})")
    if len(corrige) == len(noms):
        print("Bravo, le corrigé est terminé !")
    else:
        print("Relance le programme pour continuer là où tu t'es arrêté.")


if __name__ == "__main__":
    main()
