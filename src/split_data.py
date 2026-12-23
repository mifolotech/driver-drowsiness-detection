# Jour 2 - Étape 5 : séparer entraînement / validation / test PAR PERSONNE
# Lancer : python src/split_data.py
#
# - entraînement (train) : les images sur lesquelles le CNN apprend      (~70 %)
# - validation (val)     : pour surveiller l'entraînement et choisir le meilleur modèle (~15 %)
# - test                 : l'examen final, sur des personnes JAMAIS vues  (~15 %)

import json
from pathlib import Path

import numpy as np

DONNEES = Path("data/processed/dataset.npz")
MOI = "s0100"
PART_VAL = 0.15
PART_TEST = 0.15

d = np.load(DONNEES)
y, personnes = d["y"], d["personne"]

# ===============================================================
# 1. MRL : répartir des PERSONNES ENTIÈRES
#    (seulement les personnes MRL "s0001"..."s0037" : même résultat que la v1)
# ===============================================================
mrl = sorted(p for p in set(personnes) if p.startswith("s") and p != MOI)
nb_images = {p: int((personnes == p).sum()) for p in mrl}
total_mrl = sum(nb_images.values())


def note(groupes):
    """
    Plus la note est petite, meilleure est la répartition.
    On pénalise :
      - un groupe val/test trop loin de 15 % des images
      - un groupe val/test avec moins de 8 personnes
      - une personne qui fait plus de 30 % d'un groupe à elle seule
      - un groupe déséquilibré entre ouverts et fermés
    """
    score = 0.0
    for nom, cible in (("val", PART_VAL), ("test", PART_TEST)):
        membres = groupes[nom]
        n = sum(nb_images[p] for p in membres)
        score += abs(n / total_mrl - cible) * 10
        if len(membres) < 8:
            score += 10
        if max(nb_images[p] for p in membres) / n > 0.30:
            score += 10
        masque = np.isin(personnes, membres)
        score += abs(y[masque].mean() - 0.5) * 5
    return score


# On essaie 5000 répartitions au hasard et on garde la meilleure
# (seed fixe = on retrouve toujours la même répartition)
rng = np.random.default_rng(42)
meilleure, meilleure_note = None, float("inf")
for _ in range(5000):
    ordre = list(rng.permutation(mrl))
    groupes = {"val": [], "test": [], "train": []}
    n_val = n_test = 0
    for p in ordre:
        if n_val < PART_VAL * total_mrl:
            groupes["val"].append(p)
            n_val += nb_images[p]
        elif n_test < PART_TEST * total_mrl:
            groupes["test"].append(p)
            n_test += nb_images[p]
        else:
            groupes["train"].append(p)
    s = note(groupes)
    if s < meilleure_note:
        meilleure, meilleure_note = groupes, s

groupes = {k: sorted(v) for k, v in meilleure.items()}

# ===============================================================
# 2. Mes images (s0100) : couper dans l'ORDRE CHRONOLOGIQUE
#    (les images sont rangées dans l'ordre où elles ont été prises)
# ===============================================================
idx_moi = np.where(personnes == MOI)[0]   # déjà dans l'ordre des numéros de fichiers
n = len(idx_moi)
fin_train = int(n * (1 - PART_VAL - PART_TEST))
fin_val = int(n * (1 - PART_TEST))
moi = {
    "train": idx_moi[:fin_train],
    "val": idx_moi[fin_train:fin_val],
    "test": idx_moi[fin_val:],
}

# ===============================================================
# 2 bis. CEW : chaque personne n'a qu'une photo (2 yeux)
#        -> on mélange les PERSONNES et on coupe 70 / 15 / 15 %
# ===============================================================
cew_personnes = np.array(sorted(p for p in set(personnes) if p.startswith("c")))
ordre = np.random.default_rng(42).permutation(cew_personnes)
fin_train_c = int(len(ordre) * (1 - PART_VAL - PART_TEST))
fin_val_c = int(len(ordre) * (1 - PART_TEST))
cew = {
    "train": ordre[:fin_train_c],
    "val": ordre[fin_train_c:fin_val_c],
    "test": ordre[fin_val_c:],
}
cew_idx = {nom: np.where(np.isin(personnes, cew[nom]))[0] for nom in cew}

# ===============================================================
# 3. Construire la liste des numéros d'images de chaque groupe
# ===============================================================
indices = {}
for nom in ("train", "val", "test"):
    idx_mrl = np.where(np.isin(personnes, groupes[nom]))[0]
    indices[nom] = np.concatenate([idx_mrl, moi[nom], cew_idx[nom]])

# Vérification : aucune personne (MRL ou CEW) dans deux groupes
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not set(groupes[a]) & set(groupes[b]), f"Personne MRL en commun entre {a} et {b} !"
    assert not set(cew[a]) & set(cew[b]), f"Personne CEW en commun entre {a} et {b} !"

np.savez(Path("data/processed/splits.npz"),
         train=indices["train"], val=indices["val"], test=indices["test"],
         test_mrl=np.where(np.isin(personnes, groupes["test"]))[0],
         test_webcam=moi["test"],
         test_cew=cew_idx["test"])

# ===============================================================
# 4. Afficher et sauvegarder le résumé
# ===============================================================
total = len(y)
resume = {}
print(f"{'Groupe':<8}{'Images':>8}{'Part':>7}{'Ouverts':>9}   Personnes MRL")
for nom in ("train", "val", "test"):
    idx = indices[nom]
    print(f"{nom:<8}{len(idx):>8}{len(idx) / total:>7.0%}{y[idx].mean():>9.0%}   "
          f"{len(groupes[nom])} : {', '.join(groupes[nom])}")
    resume[nom] = {
        "images": int(len(idx)),
        "personnes_mrl": groupes[nom],
        "images_webcam": int(len(moi[nom])),
        "personnes_cew": int(len(cew[nom])),
        "images_cew": int(len(cew_idx[nom])),
    }

print(f"\nCEW : train {len(cew['train'])} personnes ({len(cew_idx['train'])} yeux), "
      f"val {len(cew['val'])} ({len(cew_idx['val'])}), test {len(cew['test'])} ({len(cew_idx['test'])})")
for nom in ("train", "val", "test"):
    print(f"  {nom} : {y[cew_idx[nom]].mean():.0%} ouverts")
print(f"\nMes images (s0100) : train {len(moi['train'])}, val {len(moi['val'])}, test {len(moi['test'])}")
for nom in ("train", "val", "test"):
    print(f"  {nom} : {y[moi[nom]].mean():.0%} ouverts")

Path("outputs").mkdir(exist_ok=True)
with open("outputs/repartition.json", "w", encoding="utf-8") as f:
    json.dump(resume, f, indent=2, ensure_ascii=False)
print("\nSauvegardé : data/processed/splits.npz et outputs/repartition.json")
