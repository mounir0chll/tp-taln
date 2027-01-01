"""TP2 — Text Preprocessing, Part 2."""
from collections import Counter

import pandas as pd
from wordcloud import WordCloud
from corpus import cli
from preprocessing import split_into_sentences, words, stem, english_stopwords


# TP2 · Deux résultats proviennent des mêmes phrases. Les options de filtrage et de racinisation
# concernent uniquement le nuage.
def run(df, folder, algo=None, remove_stop=True, limit=120):
    # rows recevra une ligne par phrase. counts cumulera les occurrences des termes sur toute la
    # sélection.
    rows, counts = [], Counter()
    # Si le filtre est actif, charger les mots vides anglais de NLTK. Un ensemble vide laisse passer
    # tous les mots.
    excluded = english_stopwords() if remove_stop else set()
    # Lire chaque article séparément pour conserver son numéro et ses frontières.
    for doc in df.itertuples():
        # Découper sur les signes . ? ! et les retours à la ligne. Les points des sigles et des
        # décimales sont protégés.
        for sentence in split_into_sentences(doc.text):
            # Extraire les mots et nombres en minuscules, sans ponctuation terminale ni balises.
            terms = words(sentence)
            # Garder la phrase uniquement si elle contient au moins un token reconnu.
            if terms:
                # Mémoriser le numéro de l’article, le texte segmenté et la version balisée. *terms
                # insère les mots un à un entre <s> et </s>.
                rows.append((doc.article, sentence, " ".join(["<s>", *terms, "</s>"])))
            # Compter chaque occurrence. Les balises ajoutées à rows ne font pas partie de terms.
            for token in terms:
                # Écarter par exemple « the » si le filtre est actif, avant de modifier la forme des
                # mots.
                if token not in excluded:
                    # Prendre la racine si algo est défini, sinon le token. Ajouter 1 au compteur de
                    # cette forme.
                    counts[stem(token, algo) if algo else token] += 1
    # Vérifier qu’il reste au moins un terme à dessiner après filtrage.
    if not counts:
        # Si tous les mots ont été écartés, indiquer comment relancer le calcul.
        raise ValueError("Aucun terme pour le nuage. Essayez de garder les mots vides.")
    # Construire un tableau où chaque ligne représente une phrase. len(phrases) donne le nombre
    # demandé.
    phrases = pd.DataFrame(rows, columns=["Article", "Phrase", "Tokens"])
    # Trier les termes par fréquence décroissante et garder tous les effectifs, même au-delà de la
    # limite du nuage.
    freq = pd.DataFrame(counts.most_common(), columns=["Mot", "Fréquence"])
    # Fixer les dimensions en pixels et le nombre maximal de mots visibles.
    cloud = WordCloud(width=1200, height=540, max_words=limit, background_color="white",
                      # La graine 42 stabilise la disposition. Les fréquences sont déjà établies
                      # pour des mots individuels.
                      colormap="viridis", random_state=42, collocations=False)
    # Utiliser les fréquences pour dimensionner les mots et enregistrer le nuage en PNG.
    cloud.generate_from_frequencies(counts).to_file(str(folder / "nuage.png"))
    # Conserver le lien entre les phrases et leurs articles d’origine.
    phrases.to_csv(folder / "phrases.csv", index=False)
    # Exporter les fréquences exactes utilisées pour le nuage.
    freq.to_csv(folder / "frequences.csv", index=False)
    # Renvoyer le tableau des phrases et le tableau des fréquences à l’interface.
    return phrases, freq


if __name__ == "__main__":
    # run renvoie deux tableaux. Prendre le premier avec [0] puis compter ses lignes.
    print(len(run(*cli("TP2"))[0]), "phrases")
