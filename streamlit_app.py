"""Application Streamlit : résultats du projet et test de tokenisation personnalisé.

L'app lit les fichiers déjà générés :
- results/tables/tokenization_summary.csv
- results/tables/cost_comparison.csv
- config/prices.csv
- results/figures/*.png

Elle permet aussi de saisir un mot ou un paragraphe pour compter ses tokens
localement avec `cl100k_base` (tiktoken) et XLM-RoBERTa, puis d'estimer son coût.
Aucun appel API, aucun entraînement.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent

CHEMIN_TOKENS = BASE / "results" / "tables" / "tokenization_summary.csv"
CHEMIN_TOKENS_PAR_MOT = BASE / "results" / "tables" / "tokens_par_mot.csv"
CHEMIN_COUTS = BASE / "results" / "tables" / "cost_comparison.csv"
CHEMIN_PPL = BASE / "results" / "tables" / "char_perplexity.csv"
CHEMIN_SENTIMENT = BASE / "results" / "tables" / "sentiment_baseline.csv"
CHEMIN_PRIX = BASE / "config" / "prices.csv"
DOSSIER_FIGURES = BASE / "results" / "figures"

TOKENS_OUTPUT_DEFAUT = 50

EXEMPLES = {
    "Exemple darija arabe": "تبارك الله عليه",
    "Exemple arabizi": "tbarak allah 3lih",
    "Exemple français": "Que Dieu le bénisse",
}


# ----------------------------------------------------------------------
# Chargement des tokenizers (mis en cache, aucun appel API payant)
# ----------------------------------------------------------------------
@st.cache_resource
def charger_encodeur_gpt():
    """Charge l'encodage tiktoken `cl100k_base`."""
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


@st.cache_resource
def charger_tokenizer_xlm():
    """Charge le tokenizer XLM-RoBERTa (avec repli sur le cache local hors ligne)."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
    except Exception:
        return AutoTokenizer.from_pretrained(
            "FacebookAI/xlm-roberta-base", local_files_only=True
        )


# ----------------------------------------------------------------------
# Fonctions pures de tokenisation et de coût
# ----------------------------------------------------------------------
def analyser_tokens_gpt(texte: str, encodeur) -> tuple[list[int], list[str]]:
    """Retourne les IDs et les fragments de tokens `cl100k_base`."""
    ids = encodeur.encode(texte)
    pieces = [
        encodeur.decode_single_token_bytes(i).decode("utf-8", errors="replace")
        for i in ids
    ]
    return ids, pieces


def analyser_tokens_xlm(texte: str, tokenizer) -> tuple[list[int], list[str]]:
    """Retourne les IDs et les tokens XLM-RoBERTa (sans tokens spéciaux)."""
    ids = tokenizer.encode(texte, add_special_tokens=False)
    return ids, tokenizer.convert_ids_to_tokens(ids)


def calculer_cout_texte(
    tokens_input: int,
    tokens_output: int,
    prix: pd.DataFrame,
) -> pd.DataFrame:
    """Estime le coût d'une requête (entrée + sortie supposée) pour chaque modèle."""
    cout_input = tokens_input / 1_000_000 * prix["price_input_usd_per_1m"]
    cout_output = tokens_output / 1_000_000 * prix["price_output_usd_per_1m"]
    cout_total = cout_input + cout_output

    return pd.DataFrame(
        {
            "Modèle": prix["model"].values,
            "Tokens entrée": tokens_input,
            "Tokens sortie (supposés)": tokens_output,
            "Coût entrée (USD)": cout_input.values,
            "Coût total (USD)": cout_total.values,
            "Coût pour 1 000 requêtes (USD)": (cout_total * 1_000).values,
        }
    )


def _remplir_exemple(texte: str) -> None:
    st.session_state["texte_libre"] = texte


def afficher_section_test(prix: pd.DataFrame) -> None:
    """Affiche la zone de saisie d'un mot/paragraphe et ses résultats."""
    st.header("1. Tester un mot ou un paragraphe")
    st.markdown(
        "Saisissez un **mot**, une **phrase** ou un **paragraphe** ci-dessous. "
        "La tokenisation est faite **localement** avec les mêmes tokenizers que "
        "l'étude (`cl100k_base` et `XLM-RoBERTa`) : aucun texte n'est envoyé à une API."
    )

    colonnes_exemples = st.columns(len(EXEMPLES))
    for colonne, (libelle, texte_exemple) in zip(colonnes_exemples, EXEMPLES.items()):
        colonne.button(
            libelle,
            key=f"btn_{libelle}",
            on_click=_remplir_exemple,
            args=(texte_exemple,),
            use_container_width=True,
        )

    texte = st.text_area(
        "Votre mot ou paragraphe",
        placeholder="Exemple : مرحبا بيك، كيفاش الصحة ؟",
        height=130,
        key="texte_libre",
    )

    tokens_output = int(
        st.number_input(
            "Tokens de réponse supposés (pour l'estimation du coût total)",
            min_value=0,
            value=TOKENS_OUTPUT_DEFAUT,
            step=10,
        )
    )

    if not texte.strip():
        st.info(
            "Saisissez un mot ou un paragraphe ci-dessus pour afficher "
            "le nombre de tokens et le coût estimé."
        )
        return

    encodeur_gpt = None
    try:
        encodeur_gpt = charger_encodeur_gpt()
    except Exception as erreur:
        st.error(f"Impossible de charger `cl100k_base` : {erreur}")

    tokenizer_xlm = None
    try:
        tokenizer_xlm = charger_tokenizer_xlm()
    except Exception as erreur:
        st.error(f"Impossible de charger XLM-RoBERTa : {erreur}")

    ids_gpt, pieces_gpt = (
        analyser_tokens_gpt(texte, encodeur_gpt) if encodeur_gpt is not None else ([], [])
    )
    ids_xlm, pieces_xlm = (
        analyser_tokens_xlm(texte, tokenizer_xlm)
        if tokenizer_xlm is not None
        else ([], [])
    )

    nb_mots = len(texte.split())
    col_gpt, col_xlm, col_mots, col_car = st.columns(4)
    col_gpt.metric("Tokens GPT (cl100k_base)", len(ids_gpt) if encodeur_gpt else "N/A")
    col_xlm.metric("Tokens XLM-RoBERTa", len(ids_xlm) if tokenizer_xlm else "N/A")
    col_mots.metric("Mots (séparés par espaces)", nb_mots)
    col_car.metric("Caractères", len(texte))

    if ids_gpt:
        with st.expander(f"Détail des {len(ids_gpt)} tokens GPT (cl100k_base)"):
            st.caption(
                "Le symbole `�` indique un fragment d'octets d'un caractère UTF-8 "
                "réparti sur plusieurs tokens (fréquent en arabe avec `cl100k_base`)."
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Position": range(1, len(ids_gpt) + 1),
                        "ID": ids_gpt,
                        "Fragment décodé": [repr(p) for p in pieces_gpt],
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    if ids_xlm:
        with st.expander(f"Détail des {len(ids_xlm)} tokens XLM-RoBERTa"):
            st.caption("`▁` représente un espace en début de token (SentencePiece).")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Position": range(1, len(ids_xlm) + 1),
                        "ID": ids_xlm,
                        "Token": pieces_xlm,
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("Coût estimé de ce texte")
    if encodeur_gpt is None:
        st.warning("Coût indisponible sans le comptage `cl100k_base`.")
        return

    st.caption(
        f"Basé sur {len(ids_gpt)} tokens d'entrée `cl100k_base` (approximation des modèles "
        f"GPT) et {tokens_output} tokens de sortie supposés. Estimation théorique, "
        "sans appel API."
    )
    couts_texte = calculer_cout_texte(len(ids_gpt), tokens_output, prix)
    st.dataframe(
        couts_texte,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Coût entrée (USD)": st.column_config.NumberColumn(format="%.8f"),
            "Coût total (USD)": st.column_config.NumberColumn(format="%.8f"),
            "Coût pour 1 000 requêtes (USD)": st.column_config.NumberColumn(
                format="%.4f"
            ),
        },
    )


def main() -> None:
    # Lecture des fichiers (les résultats ne sont pas modifiés)
    tokens = pd.read_csv(CHEMIN_TOKENS, encoding="utf-8-sig")
    tokens_par_mot = pd.read_csv(CHEMIN_TOKENS_PAR_MOT, encoding="utf-8-sig")
    couts = pd.read_csv(CHEMIN_COUTS, encoding="utf-8-sig")
    perplexite = pd.read_csv(CHEMIN_PPL, encoding="utf-8-sig")
    sentiment = pd.read_csv(CHEMIN_SENTIMENT, encoding="utf-8-sig")
    prix = pd.read_csv(CHEMIN_PRIX, encoding="utf-8-sig")

    st.set_page_config(page_title="Darija Tokenization Cost", page_icon="📊")
    st.title("Combien coûte la darija ?")
    st.markdown(
        """
Application pédagogique qui présente les résultats obtenus sur 100 phrases
en français, darija arabe et Arabizi.

Les valeurs affichées sont des **estimations théoriques**, pas une facturation réelle.
"""
    )

    afficher_section_test(prix)

    st.header("2. Résultats de tokenisation")
    st.markdown(
        "Nombre moyen de tokens par phrase selon le tokenizer utilisé. "
        "Le tokenizer XLM-RoBERTa sert de comparaison multilingue ; "
        "il n'est pas un tokenizer d'API commerciale."
    )
    st.dataframe(tokens, use_container_width=True)
    st.image(
        str(DOSSIER_FIGURES / "tokens_moyens_par_langue.png"),
        caption="Comparaison du nombre moyen de tokens par langue",
    )

    st.subheader("Tokens par mot (avec tokeniseur entraîné sur la darija)")
    st.markdown(
        "Le tokeniseur `Darija BPE (entraîné)` est un BPE de 8 000 tokens entraîné sur "
        "TSAC + TUNIZI et exporté dans `models/darija_bpe_8000.json`."
    )
    st.dataframe(tokens_par_mot, use_container_width=True, hide_index=True)

    st.header("3. Estimation des coûts API")
    st.markdown(
        "Coûts calculés avec les tokens `cl100k_base` et une réponse supposée de 50 tokens. "
        "Choisissez un modèle pour afficher ses résultats détaillés."
    )

    modele = st.selectbox("Modèle API", options=prix["model"].tolist())
    resultats_modele = couts[couts["model"] == modele]

    st.dataframe(
        resultats_modele[
            [
                "langue",
                "tokens_input_moyens",
                "tokens_output_supposes",
                "cout_moyen_phrase_usd",
                "cout_1000_phrases_usd",
                "cout_10000_phrases_usd",
            ]
        ],
        use_container_width=True,
    )

    st.image(
        str(DOSSIER_FIGURES / "cout_1000_phrases.png"),
        caption="Coût estimé pour 1 000 phrases (USD)",
    )
    st.image(
        str(DOSSIER_FIGURES / "cout_10000_phrases.png"),
        caption="Coût estimé pour 10 000 phrases (USD)",
    )

    st.header("4. Évaluation scientifique simple")
    st.subheader("Perplexité d'un petit modèle de langue (par caractère)")
    st.markdown(
        "Modèle bigramme avec lissage add-1 entraîné sur 80 phrases et évalué sur 20 phrases "
        "(100 triplets du jeu de comparaison). **Seule la `perplexite_par_caractere` est "
        "comparable entre tokenizeurs** : la `perplexite_par_token` est affichée uniquement "
        "pour montrer pourquoi elle est trompeuse (un découpage plus fin donne plus de tokens "
        "et artificiellement moins de surprise par token)."
    )
    st.dataframe(perplexite, use_container_width=True)

    st.subheader("Classification de sentiment (tâche aval)")
    st.markdown(
        "Naive Bayes multinomial sur trigrammes de caractères, sans dépendance supplémentaire "
        "ni GPU : TSAC utilise son split train/test officiel, TUNIZI un split fixe 80/20. "
        "La colonne `baseline_majorite` donne la précision en prédisant toujours la classe majoritaire."
    )
    st.dataframe(sentiment, use_container_width=True)

    st.header("5. Tarifs utilisés")
    st.dataframe(prix, use_container_width=True)

    st.header("Hypothèses et limites")
    st.markdown(
        """
- 100 phrases uniquement, traductions manuelles non vérifiées par un locuteur natif.
- `cl100k_base` ne représente pas exactement tous les modèles GPT.
- Réponse fixée à 50 tokens dans l'étude (modifiable dans la section de test).
- Tarifs officiels OpenAI vérifiés le 19/12/2026.
- Perplexité : bigramme très simple sur 80 phrases d'entraînement, valeur indicative uniquement.
- Classification : baseline linéaire sur trigrammes de caractères, pas d'entraînement profond.
- Aucun appel API payant n'a été effectué : la saisie libre est tokenisée localement.
"""
    )


if __name__ == "__main__":
    main()
