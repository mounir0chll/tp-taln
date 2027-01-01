"""TP6 — Text Classification, Part 2. Test et détail des scores."""
import pandas as pd
import TP5
from corpus import cli, TEST, LABELS
from nb_core import accuracy, load_test_dataset, preprocess_words


def official_test():
    # Associer chaque texte de test à son étiquette de référence avec la même numérotation que dans
    # le TP5.
    test = load_test_dataset(str(TEST), LABELS)
    # Vérifier l'effectif officiel et l'absence d'étiquette inconnue, codée par zéro.
    if len(test) != 20 or (test.label_id == 0).any():
        raise ValueError("20 articles et leurs 20 étiquettes sont attendus dans BBC_classification_testing.")
    return test


def evaluate(model, folder, algo=None, test=None):
    """Le modèle est déjà ajusté avant toute lecture du jeu de test."""
    # Construire le dictionnaire qui transforme le nom d'une catégorie réelle en numéro de classe.
    ids = dict(zip(model.class_names, model.class_ids))
    # Utiliser le jeu officiel lorsqu'aucun autre jeu de test n'a été fourni.
    if test is None:
        test = official_test()
    # Réinitialiser les indices pour respecter l'ordre des documents sélectionnés.
    test = test.reset_index(drop=True)
    # Séparer le résumé par article du détail des calculs par classe.
    rows, details = [], []
    # Lire un article à la fois en le numérotant à partir de 1.
    for i, doc in enumerate(test.itertuples(), 1):
        # Appliquer le même prétraitement qu'à l'apprentissage afin que les formes correspondent au
        # vocabulaire appris.
        tokens = preprocess_words(doc.text, bool(algo), algo or "Porter")
        # Dans nb_core.py, predict additionne log P(classe) et les log P(mot sachant classe), puis
        # retient la classe de score maximal. Seul le texte intervient ici.
        pred = model.predict(tokens)
        # Les classes BBC commencent à 1, les indices Python à 0. La classe 4 se lit donc à l'indice
        # 3.
        label = model.class_names[pred.class_id - 1]
        # Réunir la référence et la prédiction après la décision. Une référence inconnue reçoit le
        # code 0.
        rows.append((i, ids.get(doc.category, 0), doc.category, pred.class_id, label,
                     # Distinguer les occurrences reconnues et le nombre total de tokens après
                     # prétraitement.
                     pred.n_known, pred.n_tokens))
        # Obtenir les cinq scores et leurs probabilités normalisées pour expliquer la décision.
        scores = model.prediction_table(pred)
        # Rattacher chacune de ces cinq lignes au bon article.
        scores.insert(0, "Article", i)
        # Conserver toutes les classes, y compris celles écartées par la prédiction.
        details.append(scores)
    # Créer une ligne de synthèse par article, donc 20 sur le jeu officiel.
    results = pd.DataFrame(rows, columns=["Article", "Réel", "Catégorie", "Prédit",
                                         "Prédiction", "Connus", "Tokens"])
    # Empiler les détails de tous les articles. Avec 20 textes et 5 classes, on attend 100 lignes.
    scores = pd.concat(details, ignore_index=True)
    # Comparer les classes prédites aux références connues. Par exemple, 18 bonnes réponses sur 20
    # donnent (0,9, 18, 20), soit 90 %.
    rate = accuracy(results["Prédit"], results["Réel"])
    results.to_csv(folder / "predictions.csv", index=False)
    scores.to_csv(folder / "scores.csv", index=False)
    test[["category", "text"]].to_csv(folder / "test.csv", index=False)
    # Renvoyer le résumé, les calculs détaillés, le bilan et les textes pour inspecter les erreurs.
    return results, scores, rate, test


def run(df, folder, algo=None):
    # Estimer les paramètres sur les données d'apprentissage uniquement.
    model = TP5.learn(df, algo)
    # Évaluer le modèle déjà ajusté sur les articles de test avec le même choix de racinisation.
    return evaluate(model, folder, algo)


if __name__ == "__main__":
    results, _, rate, _ = run(*cli("TP6", True))
    print(results, rate)
