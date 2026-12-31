"""Classification de sentiment simple (Naive Bayes multinomial sur trigrammes de caractères).

Objectif : ajouter une tâche aval basique sur les données étiquetées déjà présentes :
- TSAC  : darija en alphabet arabe (split train/test officiel)
- TUNIZI : Tunisian Arabizi (split 80/20 reproductible)

Aucune dépendance supplémentaire (stdlib uniquement), aucun GPU, aucun appel API.

Exécution :
    .venv\\Scripts\\python.exe notebooks/sentiment_baseline.py
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
SORTIE = BASE / "results" / "tables" / "sentiment_baseline.csv"
MODELE_EXPORT = BASE / "models" / "sentiment_naive_bayes.json"
GRAINE = 42


def trigrammes(texte: str) -> list[str]:
    """Découpe en trigrammes de caractères (adapté à l'arabe comme à l'Arabizi)."""
    propre = re.sub(r"\s+", " ", texte.lower().strip())
    rembourre = "  " + propre + "  "
    return [rembourre[i : i + 3] for i in range(len(rembourre) - 2)]


def lire_tsac() -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Lit les fichiers TSAC : (train, test) sous forme (texte, 1=positif / 0=négatif)."""
    dossier = DATA / "TSAC"

    def charger(nom: str, label: int) -> list[tuple[str, int]]:
        lignes = (dossier / nom).read_text(encoding="utf-8").splitlines()
        return [(l.strip(), label) for l in lignes if l.strip()]

    train = charger("train_pos.txt", 1) + charger("train_neg.txt", 0)
    test = charger("test_pos.txt", 1) + charger("test_neg.txt", 0)
    return train, test


def lire_tunizi() -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Lit TUNIZI (`label;texte`) et fait un split 80/20 fixe."""
    chemin = (
        DATA
        / "TUNIZI-Sentiment-Analysis-Tunisian-Arabizi-Dataset"
        / "TUNIZI-Dataset.txt"
    )
    exemples: list[tuple[str, int]] = []
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        if ";" not in ligne:
            continue
        etiquette, texte = ligne.split(";", 1)
        if etiquette not in {"1", "-1"} or not texte.strip():
            continue
        exemples.append((texte.strip(), 1 if etiquette == "1" else 0))

    random.Random(GRAINE).shuffle(exemples)
    coupe = int(0.8 * len(exemples))
    return exemples[:coupe], exemples[coupe:]


def entrainer(exemples: list[tuple[str, int]]):
    """Estime les probabilités a priori et les comptes lissés par classe."""
    par_classe: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    totaux: dict[int, int] = {0: 0, 1: 0}
    vocab: set[str] = set()

    for texte, label in exemples:
        features = trigrammes(texte)
        par_classe[label].update(features)
        totaux[label] += len(features)
        vocab.update(features)

    taille_vocab = len(vocab) or 1
    priors = {
        label: math.log(sum(1 for _, y in exemples if y == label) / len(exemples))
        for label in (0, 1)
    }
    return par_classe, totaux, taille_vocab, priors


def predire(texte: str, modele) -> int:
    par_classe, totaux, taille_vocab, priors = modele
    features = Counter(trigrammes(texte))
    scores = {}
    for label in (0, 1):
        score = priors[label]
        for feature, freq in features.items():
            score += freq * math.log(
                (par_classe[label].get(feature, 0) + 1) / (totaux[label] + taille_vocab)
            )
        scores[label] = score
    return 1 if scores[1] > scores[0] else 0


def evaluer(test: list[tuple[str, int]], modele) -> dict[str, float]:
    tp = fp = fn = tn = 0
    for texte, vrai in test:
        pred = predire(texte, modele)
        if vrai == 1 and pred == 1:
            tp += 1
        elif vrai == 0 and pred == 1:
            fp += 1
        elif vrai == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    accuracy = (tp + tn) / len(test)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    rappel = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * rappel / (precision + rappel)
        if (precision + rappel)
        else 0.0
    )
    majorite = max(sum(y == 1 for _, y in test), sum(y == 0 for _, y in test)) / len(test)
    return {
        "accuracy": round(accuracy, 4),
        "baseline_majorite": round(majorite, 4),
        "precision_positif": round(precision, 4),
        "recall_positif": round(rappel, 4),
        "f1_positif": round(f1, 4),
    }


def main() -> None:
    corpus = {
        "TSAC (darija arabe)": (lire_tsac, "arabe"),
        "TUNIZI (Arabizi)": (lire_tunizi, "arabizi latin + chiffres"),
    }
    lignes = []
    modeles_export: dict[str, dict] = {}
    for nom, (lecteur, ecriture) in corpus.items():
        train, test = lecteur()
        par_classe, totaux, taille_vocab, priors = entrainer(train)
        modele = (par_classe, totaux, taille_vocab, priors)
        metriques = evaluer(test, modele)
        modeles_export[nom] = {
            "par_classe": {str(k): dict(v) for k, v in par_classe.items()},
            "totaux": {str(k): v for k, v in totaux.items()},
            "taille_vocab": taille_vocab,
            "priors": {str(k): v for k, v in priors.items()},
            "features": "trigrammes de caractères",
            "lissage": "add-1",
        }
        lignes.append(
            {
                "corpus": nom,
                "ecriture": ecriture,
                "train_textes": len(train),
                "test_textes": len(test),
                **metriques,
            }
        )

    resultat = pd.DataFrame(lignes)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    resultat.to_csv(SORTIE, index=False, encoding="utf-8-sig")
    MODELE_EXPORT.parent.mkdir(parents=True, exist_ok=True)
    MODELE_EXPORT.write_text(
        json.dumps(modeles_export, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(resultat.to_string(index=False))
    print(f"\nEnregistré : {SORTIE}")
    print(f"Modèle exporté : {MODELE_EXPORT}")


if __name__ == "__main__":
    main()
