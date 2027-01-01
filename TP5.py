"""TP5 — Text Classification, Part 1. Apprentissage multinomial."""
import numpy as np
from corpus import cli, LABELS, SIZES
from nb_core import NaiveBayes, preprocess_words


def learn(data, algo=None):
    """Vérifier le corpus avant le calcul du vocabulaire ou des probabilités."""
    # Compter les documents de chaque catégorie et vérifier les cinq effectifs attendus, soit 2 225
    # articles au total.
    if data.category.value_counts().to_dict() != SIZES:
        raise ValueError("Apprentissage réservé au corpus BBC complet.")
    # Vérifier ligne par ligne que le numéro de classe correspond bien à la catégorie de l'article.
    if not data.category.map(LABELS).equals(data.label_id):
        raise ValueError("Numérotation des classes BBC incorrecte.")
    # Conserver l'ordre officiel des colonnes, de Business (1) à Tech (5).
    names = list(LABELS)
    # Transformer chaque article en une liste de mots. Le retrait des mots vides est systématique,
    # la racinisation dépend de la présence d'un algorithme.
    docs = [preprocess_words(t, bool(algo), algo or "Porter") for t in data.text]
    # Au moins un article doit fournir un mot pour définir le vocabulaire de taille V.
    if not any(docs):
        raise ValueError("Aucun mot après suppression des mots vides.")
    # Suivre NaiveBayes.fit dans nb_core.py pour le détail. Le modèle estime les 5 probabilités de
    # classe et les V × 5 probabilités de mots sachant la classe.
    model = NaiveBayes().fit(docs, data.label_id.tolist(), names)
    # Vérifier les dimensions, puis additionner les lignes de chaque colonne. Pour une classe fixée,
    # la somme des probabilités de ses V mots doit être proche de 1.
    if (model.cond.shape != (model.V, len(names)) or not np.allclose(model.cond.sum(0), 1)
            # Contrôler aussi que les probabilités des cinq classes totalisent 1, à l'arrondi
            # numérique près.
            or not np.isclose(model.priors.sum(), 1)):
        raise ValueError("Probabilités de classe ou conditionnelles invalides.")
    # Renvoyer le modèle entraîné pour l'export ou pour la prédiction du TP6.
    return model


def save(data, folder, model, algo=None):
    # Utiliser les mêmes noms et le même ordre que dans la matrice apprise.
    names = model.class_names
    # Conserver la correspondance entre chaque article et sa classe réelle.
    labels = data[["article", "label_id", "label"]]
    labels.to_csv(folder / "articles.csv", index=False)
    # Exporter une probabilité a priori par classe, calculée à partir des nombres d'articles.
    model.class_prob_table().to_csv(folder / "classes.csv", index=False)
    # Exporter une ligne par mot et une colonne de probabilités par classe.
    model.conditional_table().to_csv(folder / "conditionnelles.csv", index=False)
    # Le vocabulaire sauvegardé dans l'archive donne l'ordre des lignes des matrices numériques.
    np.savez_compressed(folder / "naive_bayes.npz", classes=names, vocab=model.vocab,
                        # Distinguer les effectifs bruts, les probabilités de classe et les
                        # probabilités conditionnelles lissées.
                        counts=model.counts, priors=model.priors, conditional=model.cond,
                        # Mémoriser le traitement à reproduire sur un futur document.
                        stem=algo or "")
    return model, labels


def run(df, folder, algo=None):
    # L'appel intérieur apprend les paramètres. L'appel extérieur enregistre ensuite les tableaux et
    # le modèle.
    return save(df, folder, learn(df, algo), algo)


if __name__ == "__main__":
    nb, labels = run(*cli("TP5", True))
    print(nb.class_names, nb.priors, nb.cond.shape)
