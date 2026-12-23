# Jour 2 - Étape 6 : le CNN qui dit si un œil est OUVERT ou FERMÉ
#
# Entrée  : une image d'œil 32 x 32 en gris
# Sortie  : 2 scores -> [score "fermé", score "ouvert"]
#           le plus grand score = la réponse du CNN

import torch
from torch import nn


class EyeCNNv1(nn.Module):
    """Le CNN du Jour 2 (v1). Gardé pour pouvoir recharger models/eye_model_v1.pth et comparer."""

    def __init__(self):
        super().__init__()

        # -----------------------------------------------------------
        # PARTIE 1 : les "yeux" du CNN -> il repère des formes
        # 3 blocs identiques. Chaque bloc :
        #   Conv2d    : passe des petits filtres 3x3 sur l'image pour repérer des formes
        #   ReLU      : garde seulement ce qui a été repéré (met les valeurs négatives à 0)
        #   MaxPool2d : divise la taille de l'image par 2 en gardant l'essentiel
        # -----------------------------------------------------------
        self.extraction = nn.Sequential(
            # Bloc 1 : 1 image 32x32 -> 32 cartes 16x16   (repère des traits, des bords)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 2 : 32 cartes 16x16 -> 64 cartes 8x8   (repère des courbes, des coins)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 3 : 64 cartes 8x8 -> 128 cartes 4x4    (repère des parties d'œil : pupille, cils...)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # -----------------------------------------------------------
        # PARTIE 2 : le "cerveau" du CNN -> il décide
        #   Flatten : met toutes les cartes à plat en une longue liste (128 x 4 x 4 = 2048 nombres)
        #   Dropout : pendant l'entraînement, éteint 30 % des neurones au hasard
        #             -> oblige le CNN à ne pas apprendre par cœur
        #   Linear  : combine les 2048 nombres pour arriver à 2 scores
        # -----------------------------------------------------------
        self.decision = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),  # 2 sorties : [fermé, ouvert]
        )

    def forward(self, x):
        """Le chemin d'une image dans le CNN : extraction puis décision."""
        x = self.extraction(x)
        x = self.decision(x)
        return x


def bloc(entree, sortie):
    """
    Un bloc de la v2 = le même bloc que la v1, avec la BatchNorm en plus :
      Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d
    BatchNorm : remet les valeurs de chaque carte "à la même échelle" (moyenne 0, écart 1)
    -> l'apprentissage est plus stable, et une image plus sombre ou plus claire gêne moins.
    """
    return nn.Sequential(
        nn.Conv2d(entree, sortie, kernel_size=3, padding=1),
        nn.BatchNorm2d(sortie),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class EyeCNN(nn.Module):
    """Le CNN v2 : la même forme que la v1 (3 blocs + décision), avec la BatchNorm."""

    def __init__(self):
        super().__init__()
        self.extraction = nn.Sequential(
            bloc(1, 32),     # 32x32 -> 16x16 : traits, bords
            bloc(32, 64),    # 16x16 -> 8x8   : courbes, coins
            bloc(64, 128),   # 8x8   -> 4x4   : parties d'œil (pupille, cils...)
        )
        self.decision = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),  # 2 sorties : [fermé, ouvert]
        )

    def forward(self, x):
        return self.decision(self.extraction(x))


# ---------------------------------------------------------------
# Petit test : lancer "python src/model.py" pour vérifier le CNN
# ---------------------------------------------------------------
if __name__ == "__main__":
    modele = EyeCNN()
    print(modele)

    nb_parametres = sum(p.numel() for p in modele.parameters())
    print(f"\nNombre de réglages (paramètres) à apprendre : {nb_parametres:,}".replace(",", " "))

    # On donne 4 fausses images 32x32 pour voir si tout passe
    fausses_images = torch.rand(4, 1, 32, 32)   # (4 images, 1 couleur (gris), 32, 32)
    sortie = modele(fausses_images)
    print(f"Entrée : {tuple(fausses_images.shape)}  ->  Sortie : {tuple(sortie.shape)}")

    # Transformer les 2 scores en pourcentages (confiance)
    confiance = torch.softmax(sortie, dim=1)
    print("Confiance du CNN (pas encore entraîné, donc au hasard) :")
    for i, (f, o) in enumerate(confiance.tolist()):
        print(f"  image {i + 1} : fermé {f:.0%}  ouvert {o:.0%}")
