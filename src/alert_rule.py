# La RÈGLE D'ALERTE : "majorité des dernières images, sur environ 1,5 seconde"
#
# On garde en mémoire les réponses des 1,5 dernières secondes.
# Si au moins 80 % de ces réponses disent "FERMÉ" -> ALERTE.
#
# Pourquoi une majorité et pas "toutes les images" ?
#   Si le CNN se trompe sur UNE seule image au milieu d'une vraie fermeture,
#   la règle "toutes les images" remettrait tout à zéro. Avec une majorité, non.
# Pourquoi 1,5 seconde ?
#   Un clignement normal dure 0,1 à 0,4 s : il ne remplit jamais 80 % de 1,5 s.

from collections import deque


class RegleAlerte:
    def __init__(self, duree=1.5, majorite=0.8, min_images=5):
        self.duree = duree            # la fenêtre regardée, en secondes
        self.majorite = majorite      # la part d'images "fermé" nécessaire
        self.min_images = min_images  # il faut assez d'images pour décider
        self.historique = deque()     # liste de (instant en secondes, fermé oui/non)

    def ajouter(self, instant, ferme):
        """Ajoute la réponse d'une image, puis oublie celles de plus de 1,5 s."""
        self.historique.append((instant, ferme))
        self.avancer(instant)

    def avancer(self, instant):
        """
        Le temps passe SANS nouvelle réponse (ex : tête baissée, on ne juge pas les yeux) :
        on oublie quand même les réponses trop vieilles, pour ne pas garder une vieille alerte.
        """
        while self.historique and instant - self.historique[0][0] > self.duree:
            self.historique.popleft()

    def part_fermes(self):
        """La part d'images 'fermé' dans les 1,5 dernières secondes (entre 0 et 1)."""
        if not self.historique:
            return 0.0
        return sum(f for _, f in self.historique) / len(self.historique)

    def fenetre_pleine(self):
        """Vrai si l'historique couvre presque toute la fenêtre (évite une alerte au démarrage)."""
        if len(self.historique) < self.min_images:
            return False
        return self.historique[-1][0] - self.historique[0][0] >= self.duree * 0.9

    def alerte(self):
        return self.fenetre_pleine() and self.part_fermes() >= self.majorite

    def vider(self):
        self.historique.clear()

