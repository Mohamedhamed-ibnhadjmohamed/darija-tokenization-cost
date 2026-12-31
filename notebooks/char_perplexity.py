"""Petit modèle de langue bigramme et perplexité normalisée par caractère.

Objectif : montrer que la perplexité doit être comparée **par caractère** et non
par token entre tokeniseurs différents (point de vigilance du Sujet 3).

Principe (volontairement simple, sans entraînement de réseau de neurones) :
1. On découpe 100 phrases (français / darija arabe / Arabizi) avec chaque tokenizer.
2. On entraîne un bigramme avec lissage add-1 sur les 80 premières phrases.
3. On évalue la surprise du modèle sur les 20 dernières phrases :
   - perplexité par token  = exp(-log_prob / nombre_de_tokens)
   - perplexité par caractère = exp(-log_prob / nombre_de_caracteres)
4. Seule la perplexité par caractère est comparable d'un tokenizer à l'autre.

Exécution :
    .venv\\Scripts\\python.exe notebooks/char_perplexity.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
CHEMIN_COMPARAISON = BASE / "data" / "comparison" / "comparison.csv"
SORTIE = BASE / "results" / "tables" / "char_perplexity.csv"
MODELE_EXPORT = BASE / "models" / "bigram_lm.json"

N_TRAIN = 80  # split fixe : 80 phrases pour entraîner, 20 pour évaluer
LANGUES = {
    "french": "Français",
    "darija_arabic": "Darija arabe",
    "darija_arabizi": "Arabizi",
}


def charger_tokenizers() -> dict[str, object]:
    """Charge les tokenizers déjà utilisés dans l'étude (local, sans appel API)."""
    import tiktoken
    from transformers import AutoTokenizer

    tokenizers: dict[str, object] = {
        "GPT (cl100k_base)": tiktoken.get_encoding("cl100k_base")
    }
    try:
        tokenizers["XLM-RoBERTa"] = AutoTokenizer.from_pretrained(
            "FacebookAI/xlm-roberta-base", local_files_only=True
        )
    except Exception:
        tokenizers["XLM-RoBERTa"] = AutoTokenizer.from_pretrained(
            "FacebookAI/xlm-roberta-base"
        )
    return tokenizers


def tokeniser(texte: str, nom: str, tokenizer: object) -> list[str]:
    """Retourne les fragments de tokens (sans tokens spéciaux)."""
    if nom == "GPT (cl100k_base)":
        ids = tokenizer.encode(texte)
        return [
            tokenizer.decode_single_token_bytes(i).decode("utf-8", errors="replace")
            for i in ids
        ]
    ids = tokenizer.encode(texte, add_special_tokens=False)
    return tokenizer.convert_ids_to_tokens(ids)


def entrainer_bigramme(sequences: list[list[str]]):
    """Compte les unigrammes et bigrammes avec un token de début <BOS>."""
    unigrammes: Counter[str] = Counter({"<BOS>": 0})
    bigrammes: Counter[tuple[str, str]] = Counter()
    for seq in sequences:
        precedent = "<BOS>"
        for token in seq:
            unigrammes[token] += 1
            bigrammes[(precedent, token)] += 1
            precedent = token
    vocab = set(unigrammes) | {"<UNK>"}
    return unigrammes, bigrammes, len(vocab)


def evaluer(sequences: list[list[str]], textes: list[str], modele) -> tuple[float, float, int, int]:
    """Calcule la perplexité par token et par caractère sur le jeu d'évaluation."""
    unigrammes, bigrammes, taille_vocab = modele
    total_bigrammes: Counter[str] = Counter()
    for (precedent, _), compte in bigrammes.items():
        total_bigrammes[precedent] += compte

    log_prob = 0.0
    nb_tokens = 0
    nb_caracteres = sum(len(texte) for texte in textes)

    for seq in sequences:
        precedent = "<BOS>"
        for token in seq:
            token = token if token in unigrammes else "<UNK>"
            numerateur = bigrammes.get((precedent, token), 0) + 1
            denominateur = total_bigrammes.get(precedent, 0) + taille_vocab
            log_prob += math.log(numerateur / denominateur)
            nb_tokens += 1
            precedent = token

    perplexite_token = math.exp(-log_prob / nb_tokens) if nb_tokens else float("nan")
    perplexite_caractere = (
        math.exp(-log_prob / nb_caracteres) if nb_caracteres else float("nan")
    )
    return perplexite_token, perplexite_caractere, nb_tokens, nb_caracteres


def main() -> None:
    df = pd.read_csv(CHEMIN_COMPARAISON, encoding="utf-8-sig")
    tokenizers = charger_tokenizers()

    lignes = []
    modeles_export: dict[str, dict] = {}
    for nom_tokenizer, tokenizer in tokenizers.items():
        for colonne, libelle in LANGUES.items():
            textes = df[colonne].astype(str).tolist()
            sequences = [tokeniser(t, nom_tokenizer, tokenizer) for t in textes]

            unigrammes, bigrammes, taille_vocab = entrainer_bigramme(sequences[:N_TRAIN])
            modele = (unigrammes, bigrammes, taille_vocab)
            ppl_token, ppl_car, nb_tokens, nb_caracteres = evaluer(
                sequences[N_TRAIN:], textes[N_TRAIN:], modele
            )
            modeles_export[f"{libelle} | {nom_tokenizer}"] = {
                "unigrammes": dict(unigrammes),
                "bigrammes": {f"{a}\t{b}": n for (a, b), n in bigrammes.items()},
                "taille_vocab": taille_vocab,
                "lissage": "add-1",
                "phrases_entrainement": N_TRAIN,
            }
            lignes.append(
                {
                    "langue": libelle,
                    "tokenizer": nom_tokenizer,
                    "tokens_test": nb_tokens,
                    "caracteres_test": nb_caracteres,
                    "perplexite_par_token": round(ppl_token, 2),
                    "perplexite_par_caractere": round(ppl_car, 2),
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
    print(
        "\nRappel : comparer UNIQUEMENT 'perplexite_par_caractere' entre tokenizers ;\n"
        "'perplexite_par_token' n'est affichée que pour illustrer le piège."
    )


if __name__ == "__main__":
    main()
