"""TP1 — Text Preprocessing."""
from collections import Counter

import pandas as pd
from corpus import cli
from preprocessing import STEMMERS, stem, tokenize_text, raw_tokens

# Exemple du TP1, page 22. Pour étudier les signes de ponctuation avant les balises, examiner
# raw_tokens(EXAMPLE_TEXT).
EXAMPLE_TEXT = (
    "This example provides a few guidelines to help you prepare your regular "
    "expressions. Abbreviations such as U.S.T.H.B., u.s.t.h.b., or u.S.T.h.b. "
    "should be properly handled. Certain metric names should also be recognized, "
    "for example: Precision@10, precision@140.45, Precision-453, or Precision-453.45. "
    "In addition, combinations of letters and digits like A2020, 2020A, £347 or "
    "600€ should be taken into account. Parentheses are not considered in this "
    "context — for example: (DZ) or (AI). You should also handle numeric "
    "combinations such as 2020, 2020.45, 2020-45, or 2020,45, as well as mixed "
    "character sequences like State-of-the-art. Finally, remember that "
    "combinations of characters are perfectly fine — after all, most of this text "
    "is made up of them ;) and don't forget to check the list of tokens extracted "
    "from this text."
)


# TP1 · Une occurrence est une position dans le texte. Une forme est une valeur distincte.
# Dans « cats cats run », il y a trois occurrences et deux formes avant l’ajout des balises.
def run(df, folder, algo="Porter", keep_punctuation=False):
    # Parcourir chaque article de df.text, puis chaque token de cet article. La liste conserve
    # l’ordre, les répétitions et les balises produites par preprocessing.tokenize_text.
    before = [t for text in df.text for t in tokenize_text(text, keep_punctuation)]
    # Une liste vide signifie qu’aucun token n’a été reconnu dans la sélection.
    if not before:
        # Interrompre l’analyse pour éviter de présenter un vocabulaire vide comme résultat normal.
        raise ValueError("Aucun token.")
    # Une seule racinisation par forme distincte, même pour les 2 225 articles.
    # set élimine les doublons. sorted range les formes dans un ordre reproductible.
    unique = sorted(set(before))
    # Associer chaque forme w à sa racine selon l’algorithme choisi.
    # Porter transforme par exemple « cats » en « cat ».
    roots = {w: stem(w, algo) for w in unique}
    # Reprendre chaque occurrence dans l’ordre initial et retrouver sa racine dans roots. Une ligne
    # aligne le mot et sa racine, donc le nombre de lignes ne change pas.
    tokens = pd.DataFrame({"Token": before, algo: [roots[w] for w in before]})
    # Sauvegarder les deux colonnes sans ajouter l’index interne de pandas.
    tokens.to_csv(folder / "tokens.csv", index=False)
    # Préparer un dictionnaire de deux tableaux de fréquences, avant et après racinisation.
    tables = {}
    # Traiter la colonne Token puis la colonne qui porte le nom de l’algorithme.
    for col in tokens:
        # Compter les occurrences de chaque forme. Si « cat » et « cats » donnent la même
        # racine « cat », leurs effectifs s’additionnent après racinisation.
        counts = Counter(tokens[col])
        # Classer les formes par fréquence décroissante. Une ligne de ce tableau correspond à une
        # forme distincte.
        tables[col] = pd.DataFrame(counts.most_common(), columns=["Forme", "Fréquence"])
        # Exporter séparément les deux vocabulaires pour pouvoir comparer leurs tailles.
        tables[col].to_csv(folder / f"vocabulaire_{col}.csv", index=False)
    # len(tokens) donne le total des occurrences. len(tables[col]) donne le nombre de formes
    # distinctes de la colonne col.
    return tokens, tables


if __name__ == "__main__":
    # Lire la sélection d’articles, le répertoire de sortie et le choix éventuel de racinisation.
    data, out, method = cli("TP1")
    # Avec --stem, tester la méthode choisie. Sinon comparer les trois méthodes sur les mêmes
    # textes.
    for name in [method] if method else STEMMERS:
        # Isoler les résultats de chaque méthode dans son propre dossier.
        (out / name).mkdir(exist_ok=True)
        # Récupérer le tableau aligné des occurrences et les deux vocabulaires.
        tokens, vocab = run(data, out / name, name)
        # Afficher la méthode, le total des tokens et le nombre de racines distinctes.
        print(name, len(tokens), len(vocab[name]))
