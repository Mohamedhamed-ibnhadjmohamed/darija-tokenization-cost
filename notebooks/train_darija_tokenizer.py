"""Entraîne un tokeniseur BPE simple sur la darija (TSAC + TUNIZI) et l'exporte.

Volontairement basique : une seule ligne d'entraînement avec `tokenizers`,
vocabulaire de 8 000 tokens, aucun réseau de neurones et aucun GPU.

Exporte :
- models/darija_bpe_8000.json            (modèle de tokeniseur)
- results/tables/tokens_par_mot.csv      (comparaison tokens/mot avec les 2 autres)

Exécution :
    .venv\\Scripts\\python.exe notebooks/train_darija_tokenizer.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

BASE = Path(__file__).resolve().parent.parent
SORTIE_MODELE = BASE / "models" / "darija_bpe_8000.json"
SORTIE_CSV = BASE / "results" / "tables" / "tokens_par_mot.csv"
CHEMIN_COMPARAISON = BASE / "data" / "comparison" / "comparison.csv"
VOCAB_SIZE = 8000
LANGUES = {
    "french": "Français",
    "darija_arabic": "Darija arabe",
    "darija_arabizi": "Arabizi",
}


def corpus_darija() -> list[str]:
    """Rassemble les textes TSAC et TUNIZI (sans les étiquettes de sentiment)."""
    textes: list[str] = []
    for chemin in sorted((BASE / "data" / "TSAC").glob("*.txt")):
        textes.extend(
            l.strip()
            for l in chemin.read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    tunizi = (
        BASE
        / "data"
        / "TUNIZI-Sentiment-Analysis-Tunisian-Arabizi-Dataset"
        / "TUNIZI-Dataset.txt"
    )
    for ligne in tunizi.read_text(encoding="utf-8").splitlines():
        if ";" in ligne:
            texte = ligne.split(";", 1)[1].strip()
            if texte:
                textes.append(texte)
    return textes


def main() -> None:
    textes = corpus_darija()

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    entraineur = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<unk>"],
        min_frequency=2,
    )
    tokenizer.train_from_iterator(textes, trainer=entraineur)

    SORTIE_MODELE.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(SORTIE_MODELE))
    print(f"Corpus : {len(textes)} phrases | vocabulaire : {tokenizer.get_vocab_size()}")
    print(f"Modèle exporté : {SORTIE_MODELE}")

    # Comparaison simple en tokens par mot sur les 100 triplets
    import tiktoken
    from transformers import AutoTokenizer

    gpt = tiktoken.get_encoding("cl100k_base")
    try:
        xlm = AutoTokenizer.from_pretrained(
            "FacebookAI/xlm-roberta-base", local_files_only=True
        )
    except Exception:
        xlm = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")

    df = pd.read_csv(CHEMIN_COMPARAISON, encoding="utf-8-sig")
    compteurs = {
        "GPT (cl100k_base)": lambda t: len(gpt.encode(t)),
        "XLM-RoBERTa": lambda t: len(
            xlm.encode(t, add_special_tokens=False)
        ),
        "Darija BPE (entraîné)": lambda t: len(tokenizer.encode(t).ids),
    }

    lignes = []
    for colonne, libelle in LANGUES.items():
        phrases = df[colonne].astype(str).tolist()
        mots_moyens = sum(len(p.split()) for p in phrases) / len(phrases)
        for nom, compter in compteurs.items():
            tokens_moyens = sum(compter(p) for p in phrases) / len(phrases)
            lignes.append(
                {
                    "langue": libelle,
                    "tokenizer": nom,
                    "tokens_moyens": round(tokens_moyens, 2),
                    "mots_moyens": round(mots_moyens, 2),
                    "tokens_par_mot": round(tokens_moyens / mots_moyens, 2),
                }
            )

    resultat = pd.DataFrame(lignes)
    SORTIE_CSV.parent.mkdir(parents=True, exist_ok=True)
    resultat.to_csv(SORTIE_CSV, index=False, encoding="utf-8-sig")
    print(resultat.to_string(index=False))
    print(f"\nEnregistré : {SORTIE_CSV}")


if __name__ == "__main__":
    main()
