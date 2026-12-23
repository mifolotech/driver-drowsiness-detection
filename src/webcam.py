# Étape 5 : afficher la webcam avec OpenCV
# Lancer : python src/webcam.py      (appuyer sur Q pour quitter)

import cv2  # OpenCV : la bibliothèque pour la caméra et les images

# 1. Ouvrir la webcam
#    0 = la première caméra du PC (la webcam intégrée)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Impossible d'ouvrir la webcam.")
    exit()

# 2. Boucle : lire une image, l'afficher, recommencer
while True:
    ok, frame = cap.read()  # ok = True si l'image a bien été lue, frame = l'image
    if not ok:
        print("Impossible de lire une image.")
        break

    # Effet miroir : plus naturel, comme quand on se regarde dans une glace
    frame = cv2.flip(frame, 1)

    # Afficher l'image dans une fenêtre nommée "Webcam"
    cv2.imshow("Webcam", frame)

    # Attendre 1 milliseconde qu'une touche soit pressée ; si c'est Q, on sort
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 3. Libérer la webcam et fermer la fenêtre
cap.release()
cv2.destroyAllWindows()
