# Darija Tokenization Cost

A project for measuring and comparing the tokenization cost of Moroccan Darija (and related text) across tokenizers and models.

## Project structure

```text
darija-tokenization-cost/
├── data/
│   ├── raw/            # Original, immutable source data
│   ├── processed/      # Cleaned/normalized datasets ready for experiments
│   └── external/       # Third-party datasets or references
├── notebooks/          # Exploratory analysis and experiments
├── src/
│   ├── data/           # Data loading and preprocessing utilities
│   ├── tokenizers/     # Tokenizer wrappers and loading helpers
│   ├── evaluation/     # Metrics and evaluation routines
│   └── cost/           # Token-cost calculations and reporting
├── models/             # Local model/tokenizer artifacts (if any)
├── results/
│   ├── figures/        # Plots and visualizations
│   └── tables/         # CSV/TSV/table outputs
├── reports/            # Written reports and summaries
├── tests/              # Automated tests
├── config/             # Experiment and pipeline configuration
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Application Streamlit

Lancer l'application :

```bash
streamlit run streamlit_app.py
```

Fonctionnalités :

- **Tester un mot ou un paragraphe** : saisissez un texte libre (ou cliquez sur un exemple) pour voir le nombre de tokens `cl100k_base` (GPT) et `XLM-RoBERTa`, le détail des tokens et une estimation du coût en USD selon les tarifs de `config/prices.csv`. La tokenisation est locale et ne fait aucun appel API.
- Consulter les résultats agrégés de l'étude (100 phrases), les graphiques, les tarifs, ainsi que la perplexité par caractère et la classification de sentiment.

## Évaluations complémentaires (simples, sans GPU)

```bash
python notebooks/char_perplexity.py          # bigramme add-1 -> results/tables/char_perplexity.csv
python notebooks/sentiment_baseline.py       # Naive Bayes trigrammes -> results/tables/sentiment_baseline.csv
python notebooks/train_darija_tokenizer.py   # BPE 8k sur TSAC+TUNIZI -> results/tables/tokens_par_mot.csv
```

Seule la perplexité **par caractère** est comparable entre tokeniseurs ; la perplexité par token est conservée à titre d'illustration du piège à éviter.

Les modèles entraînés sont exportés dans `models/` :

- `models/bigram_lm.json` : comptages des bigrammes (un modèle par langue et tokenizer) ;
- `models/sentiment_naive_bayes.json` : paramètres Naive Bayes (TSAC et TUNIZI) ;
- `models/darija_bpe_8000.json` : tokeniseur BPE entraîné sur la darija, rechargeable avec `tokenizers.Tokenizer.from_file(...)`.

Les notebooks d'analyse peuvent être relancés avec :

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploration.ipynb notebooks/tokenization.ipynb notebooks/cost_analysis.ipynb
```

## Goals

- Compare tokenization efficiency (tokens per word/character, fertility) across tokenizers on Darija text.
- Estimate downstream API cost implications based on token counts.
- Produce reproducible tables and figures for reporting.
