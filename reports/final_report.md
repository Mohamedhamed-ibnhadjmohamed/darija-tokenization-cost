# Combien coûte la darija ? Tokenisation et coût des API LLM

## 1. Introduction

Ce projet étudie la consommation de tokens de trois types de textes : le français, la darija tunisienne en alphabet arabe et la darija tunisienne en Arabizi. L'objectif est de comprendre si le choix de la langue ou de l'écriture influence le nombre de tokens utilisés, puis d'estimer l'impact théorique sur le coût d'appels à des API de modèles de langage.

Le travail reste volontairement simple et adapté à un niveau étudiant : aucune modélisation, aucun entraînement et aucun appel API payant ne sont réalisés.

## 2. Problématique

Les API LLM facturent généralement l'utilisation en tokens, séparément pour les tokens d'entrée et les tokens de sortie. Or, un même message peut produire un nombre différent de tokens selon sa langue et son système d'écriture.

La question centrale est donc la suivante : pour des phrases de sens équivalent, la darija tunisienne consomme-t-elle plus de tokens que le français, et cela change-t-il le coût estimé d'utilisation d'une API ?

## 3. Présentation des datasets

Trois sources de données ont été utilisées :

- **TSAC** : phrases de darija tunisienne, principalement en alphabet arabe, parfois avec du latin ou des chiffres.
- **TUNIZI** : phrases de sentiment en Tunisian Arabizi, au format `label;texte`.
- **FineWiki** : corpus français en fichiers Parquet. Les textes y sont plus longs et moins adaptés à des triplets courts de même sens. Ils ont servi à l'exploration, mais pas à la constitution du jeu de comparaison final.

À partir de TSAC et TUNIZI, un jeu de **100 triplets** a été construit dans `data/comparison/comparison.csv` avec trois colonnes :

- `french`
- `darija_arabic`
- `darija_arabizi`

Les phrases sources sont réelles et vérifiées dans TSAC ou TUNIZI. Les traductions associées sont manuelles et ne sont pas certifiées par un locuteur natif.

## 4. Méthodologie

La méthodologie suit quatre étapes simples :

1. **Exploration** : chargement des fichiers TXT et Parquet, comptage des lignes et détection des textes vides ou dupliqués.
2. **Préparation** : sélection de phrases courtes et création de 100 triplets de sens équivalent.
3. **Tokenisation** : comptage des tokens avec deux tokenizers :
   - `tiktoken` avec `cl100k_base`, utilisé comme référence pour les estimations GPT ;
   - XLM-RoBERTa (`FacebookAI/xlm-roberta-base`), tokenizer multilingue de recherche.
4. **Coût théorique** : utilisation des seuls tokens `cl100k_base` et de tarifs officiels documentés.

Formule utilisée pour le coût :

```text
Coût total = (tokens_input / 1 000 000 × prix_input)
           + (tokens_output / 1 000 000 × prix_output)
```

Hypothèses principales :

- chaque phrase reçoit une réponse de **50 tokens** ;
- les prix sont exprimés en **USD pour 1 million de tokens** ;
- aucun appel API réel n'est effectué ;
- les tarifs sont relevés sur la documentation officielle OpenAI à la date du **19/12/2026**.

## 5. Résultats de tokenisation

Les résultats détaillés sont disponibles dans `results/results.csv` et le résumé dans `results/tables/tokenization_summary.csv`.

### Avec GPT (`cl100k_base`)

| Langue | Tokens moyens par phrase | Ratio vs français |
|---|---:|---:|
| Français | 10.83 | 1.00 |
| Darija arabe | 15.98 | 1.48 |
| Arabizi | 11.45 | 1.06 |

La darija arabe consomme environ **48 % de tokens en plus** par rapport au français. L'Arabizi est très proche du français, avec environ **6 % de tokens en plus**.

### Avec XLM-RoBERTa

| Langue | Tokens moyens par phrase | Ratio vs français |
|---|---:|---:|
| Français | 9.56 | 1.00 |
| Darija arabe | 7.73 | 0.81 |
| Arabizi | 10.35 | 1.08 |

Avec ce tokenizer multilingue, la darija arabe consomme moins de tokens que le français dans cet échantillon. Cela montre que les résultats dépendent fortement du tokenizer utilisé.

## 6. Estimation des coûts API

Les tarifs utilisés sont conservés dans `config/prices.csv` :

| Modèle | Prix input (USD / 1M) | Prix output (USD / 1M) | Source | Date |
|---|---:|---:|---|---|
| gpt-4o-mini | 0.15 | 0.60 | https://platform.openai.com/docs/pricing | 2026-12-19 |
| gpt-4.1-mini | 0.40 | 1.60 | https://platform.openai.com/docs/pricing | 2026-12-19 |
| gpt-4o | 2.50 | 10.00 | https://platform.openai.com/docs/pricing | 2026-12-19 |

Le tableau complet est disponible dans `results/tables/cost_comparison.csv`.

### Coût estimé pour 1 000 phrases

| Modèle | Français | Darija arabe | Arabizi |
|---|---:|---:|---:|
| gpt-4o-mini | 0.0316 USD | 0.0324 USD | 0.0317 USD |
| gpt-4.1-mini | 0.0843 USD | 0.0864 USD | 0.0846 USD |
| gpt-4o | 0.5271 USD | 0.5399 USD | 0.5286 USD |

### Coût estimé pour 10 000 phrases

| Modèle | Français | Darija arabe | Arabizi |
|---|---:|---:|---:|
| gpt-4o-mini | 0.3162 USD | 0.3240 USD | 0.3172 USD |
| gpt-4.1-mini | 0.8433 USD | 0.8639 USD | 0.8458 USD |
| gpt-4o | 5.2707 USD | 5.3995 USD | 5.2862 USD |

Ces valeurs sont des **estimations théoriques**. Elles ne représentent pas une facturation réelle, car elles ignorent les frais annexes, les remises éventuelles, la mise en cache, les taxes et les variations de prix dans le temps.

## 7. Graphiques et interprétation

Les graphiques sont enregistrés dans `results/figures/` :

- `tokens_moyens_par_langue.png` : comparaison du nombre moyen de tokens par langue pour les deux tokenizers ;
- `cout_1000_phrases.png` : comparaison des coûts estimés pour 1 000 phrases ;
- `cout_10000_phrases.png` : comparaison des coûts estimés pour 10 000 phrases.

Le graphique des tokens montre clairement que l'écart entre langues dépend du tokenizer. Avec `cl100k_base`, la darija arabe est nettement plus coûteuse en tokens que le français. Avec XLM-RoBERTa, le classement est différent.

Les graphiques de coût montrent que la darija arabe reste légèrement plus chère dans les estimations basées sur `cl100k_base`, mais l'écart reste faible en valeur absolue. L'Arabizi est presque au même niveau que le français.

## 8. Évaluation scientifique simple

Deux expériences volontairement basiques, en Python standard (sans `_scikit-learn_`, sans PyTorch et sans GPU), complètent la mesure des tokens.

### 8.1 Perplexité d'un petit modèle de langue, par caractère

Un modèle **bigramme avec lissage add-1** est entraîné sur les 80 premières phrases de chaque colonne du jeu de comparaison et évalué sur les 20 dernières, pour chaque tokenizer (`notebooks/char_perplexity.py`, résultats dans `results/tables/char_perplexity.csv`).

| Langue | Tokenizer | Perplexité / token | **Perplexité / caractère** |
|---|---|---:|---:|
| Français | GPT (`cl100k_base`) | 116,51 | **5,19** |
| Darija arabe | GPT (`cl100k_base`) | 38,03 | **15,73** |
| Arabizi | GPT (`cl100k_base`) | 222,88 | **9,22** |
| Français | XLM-RoBERTa | 126,85 | **3,99** |
| Darija arabe | XLM-RoBERTa | 140,62 | **6,63** |
| Arabizi | XLM-RoBERTa | 256,01 | **8,83** |

**Point de vigilance illustré** : en lisant la colonne « par token », la darija arabe avec `cl100k_base` (38,03) semblerait bien mieux modélisée qu'avec XLM-RoBERTa (140,62). En normalisant **par caractère**, le classement s'inverse (15,73 contre 6,63) : le découpage en plus de tokens rend chaque prédiction individuellement plus facile sans améliorer réellement la modélisation du texte. **Seule la perplexité par caractère est comparable entre tokeniseurs.**

### 8.2 Classification de sentiment (tâche aval)

Un **Naive Bayes multinomial sur trigrammes de caractères** (`notebooks/sentiment_baseline.py`, résultats dans `results/tables/sentiment_baseline.csv`) est évalué sur les deux corpus étiquetés :

| Corpus | Écriture | Textes train / test | Accuracy | Baseline majorité | F1 (positif) |
|---|---|---:|---:|---:|---:|
| TSAC | Darija arabe | 13 665 / 3 400 | 0,876 | 0,500 | 0,878 |
| TUNIZI | Arabizi | 2 398 / 600 | 0,772 | 0,523 | 0,770 |

TSAC utilise son split officiel `train`/`test` ; TUNIZI est découpé en 80/20 avec une graine fixe (42). Les deux modèles dépassent largement la baseline majoritaire, ce qui confirme que ces corpus permettent une tâche aval simple sans entraînement lourd.

### 8.3 Tokeniseur entraîné sur la darija (tokens par mot)

Un BPE simple de 8 000 tokens est entraîné sur les 20 065 phrases de TSAC + TUNIZI avec `tokenizers` (`notebooks/train_darija_tokenizer.py`) et exporté dans `models/darija_bpe_8000.json`. Le nombre moyen de tokens par mot sur les 100 triplets est comparé aux deux tokeniseurs existants (`results/tables/tokens_par_mot.csv`) :

| Langue | GPT (`cl100k_base`) | XLM-RoBERTa | BPE darija (entraîné) |
|---|---:|---:|---:|
| Français | 1,69 | 1,49 | 2,17 |
| Darija arabe | 3,71 | 1,79 | **1,42** |
| Arabizi | 2,43 | 2,19 | **1,59** |

Le tokeniseur entraîné réduit nettement la fragmentation de la darija arabe et de l'Arabizi par rapport aux tokeniseurs génériques, au prix d'une dégradation sur le français (corpus d'entraînement uniquement darija).

### 8.4 Modèles exportés

Les artefacts entraînés sont conservés dans `models/` :

- `models/bigram_lm.json` : comptages des modèles bigrammes (6 paires langue/tokenizer) ;
- `models/sentiment_naive_bayes.json` : paramètres des deux classifieurs (TSAC, TUNIZI) ;
- `models/darija_bpe_8000.json` : tokeniseur BPE entraîné, rechargeable avec `tokenizers.Tokenizer.from_file(...)`.

## 9. Limites de l'étude

Plusieurs limites doivent être signalées :

- L'échantillon contient 100 triplets seulement.
- Les traductions manuelles ne sont pas vérifiées par un locuteur natif.
- `cl100k_base` ne représente pas exactement tous les modèles GPT.
- XLM-RoBERTa n'est pas un tokenizer d'API commerciale.
- Le coût output est fixé arbitrairement à 50 tokens pour toutes les langues.
- Les tarifs utilisés sont ceux de la date de vérification et peuvent évoluer.
- Les calculs ne prennent pas en compte la mise en cache, les lots, les taxes ou les offres particulières.
- Les résultats portent sur des phrases courtes et ne sont pas directement généralisables à des documents longs.
- Le modèle bigramme est entraîné sur seulement 80 phrases par langue : les perplexités sont indicatives, pas des références de modèles de langue modernes.
- Le classifieur Naive Bayes sur trigrammes sert de baseline pédagogique ; il ne reflète pas la performance de modèles de sentiment spécialisés.

## 10. Conclusion générale

Cette étude montre que le choix de la langue et du système d'écriture peut influencer la consommation de tokens. Sur les 100 triplets étudiés, la darija arabe consomme plus de tokens avec `cl100k_base` que le français, tandis que l'Arabizi reste proche du français.

En revanche, le tokenizer XLM-RoBERTa donne un classement différent, ce qui rappelle que le nombre de tokens n'est pas une propriété absolue d'un texte : il dépend de l'outil utilisé pour le découper.

Du point de vue du coût théorique, l'augmentation observée pour la darija arabe existe mais reste modeste sur cet échantillon. Les deux évaluations complémentaires montrent d'une part que la perplexité doit être normalisée par caractère pour rester comparable, et d'autre part que les corpus TSAC et TUNIZI permettent une classification de sentiment simple au-dessus de la baseline majoritaire. Le projet fournit ainsi une première approximation pédagogique du lien entre tokenisation, langue et coût des API LLM, sans prétendre remplacer une mesure réelle de facturation.
