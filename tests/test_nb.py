"""
test_nb.py — Tests automatiques du TP N°5 / N°6 (Naive Bayes)
=======================================================

Lancer :  python -m pytest -q test_nb.py

Chaque test vérifie une fonction de nb_core.py en comparant le résultat du code
avec un calcul fait À LA MAIN sur un tout petit exemple (toy_model ci-dessous).
Si un test échoue, c'est qu'une formule de nb_core.py ne donne plus le bon résultat.
"""
import math

import numpy as np
import pytest

import nb_core as nb


def toy_model():
    """
    Mini-corpus de 3 articles, utilisé pour les calculs à la main :
      classe 1 : ["apple", "banana", "apple"]  et  ["apple"]
      classe 2 : ["banana", "cherry"]
    """
    # classe 1 : 2 articles, classe 2 : 1 article
    docs = [["apple", "banana", "apple"], ["apple"], ["banana", "cherry"]]
    return nb.NaiveBayes().fit(docs, [1, 1, 2], ["One", "Two"])


# ---------- chargement et numérotation ---------------------------------------
def test_load_folder_and_numbering(tmp_path):
    """Un dossier bbc/ est lu correctement, README ignoré, numéros 0001/001 et labels 1..K corrects."""
    # on fabrique un faux dossier bbc/ dans un répertoire temporaire
    for cat, ids in {"tech": ["001"], "business": ["001", "002"], "entertainment": ["001"]}.items():
        d = tmp_path / "bbc" / cat
        d.mkdir(parents=True)
        for i in ids:
            (d / f"{i}.txt").write_text(f"text of {cat} {i}", encoding="utf-8")
    (tmp_path / "bbc" / "README.TXT").write_text("ignore me")     # doit être ignoré

    df = nb.load_dataset(str(tmp_path / "bbc"))
    # tri alphabétique : business(2 articles), entertainment(1), tech(1) -> numéros globaux 1..4
    assert df["article"].tolist() == ["0001/001", "0002/002", "0003/001", "0004/001"]
    assert df["label_id"].tolist() == [1, 1, 2, 3]            # business, entertainment, tech
    assert df["label"].tolist() == ["Business", "Business", "Entertainment", "Tech"]
    assert df["n_article"].tolist() == [1, 2, 3, 4]


def test_load_csv(tmp_path):
    """Un CSV (colonnes category, text) est converti avec la même numérotation."""
    p = tmp_path / "bbc-text.csv"
    p.write_text("category,text\nsport,goal match\nbusiness,market shares\nsport,cup win\n")
    df = nb.load_dataset(str(p))
    assert df["article"].tolist() == ["0001/001", "0002/001", "0003/002"]
    assert df["label_id"].tolist() == [1, 2, 2]               # business=1, sport=2


def test_load_errors(tmp_path):
    """Chemin inexistant ou dossier sans .txt : erreur claire."""
    with pytest.raises(FileNotFoundError):
        nb.load_dataset(str(tmp_path / "nope"))
    with pytest.raises(ValueError):
        nb.load_dataset(str(tmp_path))                          # dossier sans .txt


# ---------- prétraitement ------------------------------------------------------
def test_preprocess():
    """<s>, </s> et stop-words (the, are) disparaissent ; le stemming est optionnel."""
    assert nb.preprocess_words("The <s> Cats </s> are running!") == ["cats", "running"]
    assert nb.preprocess_words("The <s> Cats </s> are running!", True, "Porter") == ["cat", "run"]


def test_ordinal_names():
    """Titres de colonnes : 1st, 2nd, 3rd, 4th... et cas particuliers 11th, 12th, 21st."""
    assert [nb.ordinal_name(i) for i in (1, 2, 3, 4, 5, 11, 12, 21)] == [
        "1st Class", "2nd Class", "3rd Class", "4th Class", "5th Class",
        "11th Class", "12th Class", "21st Class",
    ]


# ---------- apprentissage : P(c) et P(w|c) -----------------------------------
def test_priors():
    """P(c) = N_c / N : 2 articles sur 3 en classe 1, 1 sur 3 en classe 2."""
    m = toy_model()
    assert m.priors == pytest.approx([2 / 3, 1 / 3])
    assert m.class_prob_table().columns.tolist() == ["1st Class", "2nd Class"]


def test_conditional_probabilities_hand_computed():
    """P(w|c) = (count + 1) / (total de la classe + |V|), vérifié à la main."""
    m = toy_model()
    # classe 1 : apple 3, banana 1 -> 4 mots ; classe 2 : banana 1, cherry 1 -> 2 mots ; |V| = 3
    assert m.V == 3 and m.totals.tolist() == [4, 2]
    i = m.word_index                                            # mot -> numéro de ligne
    assert m.cond[i["apple"], 0] == pytest.approx(4 / 7)       # (3+1)/(4+3)
    assert m.cond[i["cherry"], 0] == pytest.approx(1 / 7)      # lissage : mot absent de la classe
    assert m.cond[i["apple"], 1] == pytest.approx(1 / 5)       # (0+1)/(2+3)
    assert m.cond[i["banana"], 1] == pytest.approx(2 / 5)      # (1+1)/(2+3)
    assert m.cond.sum(axis=0) == pytest.approx([1.0, 1.0])      # chaque colonne somme à 1


def test_conditional_table_sorted_by_frequency():
    """Le tableau P(w|c) liste les mots du plus fréquent au moins fréquent."""
    t = toy_model().conditional_table()
    assert t.columns.tolist() == ["P(w|c)", "1st Class", "2nd Class"]
    assert t["P(w|c)"].tolist() == ["apple", "banana", "cherry"]  # 3, 2, 1 occurrences


# ---------- test : classification ------------------------------------------------
def test_predict_hand_computed():
    """Les scores de predict() correspondent exactement à log P(c) + somme des log P(w|c)."""
    m = toy_model()
    p = m.predict(["apple", "apple"])
    assert p.class_id == 1
    assert p.scores[0] == pytest.approx(math.log(2 / 3) + 2 * math.log(4 / 7))
    assert p.scores[1] == pytest.approx(math.log(1 / 3) + 2 * math.log(1 / 5))
    assert p.scores == pytest.approx(p.log_prior + p.log_likelihood)
    assert p.posterior.sum() == pytest.approx(1.0)              # les P(c|d) somment à 1
    # « cherry » est plus probable dans la classe 2 malgré le prior plus faible
    assert m.predict(["cherry"]).class_id == 2


def test_unknown_words_ignored_and_empty_doc():
    """Un mot inconnu est ignoré ; un document vide est classé uniquement grâce à P(c)."""
    m = toy_model()
    a, b = m.predict(["zzz", "cherry"]), m.predict(["cherry"])
    assert a.scores == pytest.approx(b.scores)                  # « zzz » n'a eu aucun effet
    assert (a.n_tokens, a.n_known) == (2, 1)
    empty = m.predict([])                                       # seul le prior décide
    assert empty.class_id == 1 and empty.scores == pytest.approx(m.log_priors)


def test_prediction_table_and_errors():
    """Tableau de détail bien formé ; fit() refuse un corpus vide."""
    m = toy_model()
    t = m.prediction_table(m.predict(["apple"]))
    assert t.columns.tolist() == ["Class", "log P(c)", "Σ log P(w|c)", "Score", "P(c|d)"]
    assert len(t) == 2
    with pytest.raises(ValueError):
        nb.NaiveBayes().fit([], [], [])


def test_end_to_end_on_text():
    """Test de bout en bout : texte brut -> prétraitement -> apprentissage -> classification."""
    texts = {
        1: ["the market and the shares", "profit of the company shares"],   # vocabulaire « business »
        2: ["the team won the match", "a goal in the cup match"],           # vocabulaire « sport »
    }
    docs, labels = [], []
    for y, ts in texts.items():
        for t in ts:
            docs.append(nb.preprocess_words(t))
            labels.append(y)
    m = nb.NaiveBayes().fit(docs, labels, ["Business", "Sport"])
    assert m.predict(nb.preprocess_words("shares of the market")).class_id == 1
    assert m.predict(nb.preprocess_words("a match and a goal")).class_id == 2


def test_class_columns_follow_real_class_ids():
    """Si on n'apprend que sur les classes 3 et 5, les colonnes s'appellent « 3rd » et « 5th »."""
    m = nb.NaiveBayes().fit([["apple"], ["banana"]], [3, 5], ["Politics", "Tech"])
    assert m.class_columns == ["3rd Class", "5th Class"]
    assert m.predict(["banana"]).class_id == 5


# ---------- Part 2 : jeu de test externe (BBC_classification_testing) ------------
LABELS = {"business": 1, "entertainment": 2, "politics": 3, "sport": 4, "tech": 5}


def test_detect_category():
    """La catégorie est devinée depuis le nom du fichier, sinon depuis les dossiers."""
    cats = list(LABELS)
    assert nb.detect_category(["sport", "03"], cats) == "sport"            # dossier parent
    assert nb.detect_category(["business_07"], cats) == "business"         # nom du fichier
    assert nb.detect_category(["Sports", "1"], cats) == "sport"            # pluriel / majuscule
    assert nb.detect_category(["technology", "x"], cats) == "tech"         # « technology » contient « tech »
    assert nb.detect_category(["politic_2"], cats) == "politics"           # alias
    assert nb.detect_category(["12"], cats) is None                        # rien de reconnu
    assert nb.detect_category(["sport_tech"], cats) is None                # ambigu


def test_load_test_dataset_flat_files_natural_order(tmp_path):
    """Fichiers à plat : labels pris dans le nom, ordre naturel (2 avant 10)."""
    for name in ["sport_10", "tech_2", "business_1"]:
        (tmp_path / f"{name}.txt").write_text(f"text {name}", encoding="utf-8")
    df = nb.load_test_dataset(str(tmp_path), LABELS)
    assert df["file"].tolist() == ["business_1.txt", "sport_10.txt", "tech_2.txt"]   # ordre alphabétique des préfixes
    assert df["n_article"].tolist() == [1, 2, 3]
    assert dict(zip(df["file"], df["label_id"])) == {"business_1.txt": 1, "sport_10.txt": 4, "tech_2.txt": 5}


def test_natural_sort_numbers(tmp_path):
    """1.txt, 2.txt, 10.txt doivent être dans cet ordre (et pas 1, 10, 2)."""
    for i in (10, 2, 1):
        (tmp_path / f"{i}.txt").write_text("x", encoding="utf-8")
    df = nb.load_test_dataset(str(tmp_path), LABELS)
    assert df["file"].tolist() == ["1.txt", "2.txt", "10.txt"]
    assert df["label_id"].tolist() == [0, 0, 0]                            # aucun label reconnu
    assert df["label"].tolist() == ["?", "?", "?"]


def test_load_test_dataset_subfolders_and_errors(tmp_path):
    """Sous-dossiers par catégorie ; erreurs claires si le dossier est absent ou vide."""
    for cat in ("politics", "sport"):
        (tmp_path / cat).mkdir()
        (tmp_path / cat / "001.txt").write_text(f"{cat} article", encoding="utf-8")
    df = nb.load_test_dataset(str(tmp_path), LABELS)
    assert df["label"].tolist() == ["Politics", "Sport"]
    assert df["label_id"].tolist() == [3, 4]
    with pytest.raises(FileNotFoundError):
        nb.load_test_dataset(str(tmp_path / "nope"), LABELS)
    (tmp_path / "vide").mkdir()
    with pytest.raises(ValueError):
        nb.load_test_dataset(str(tmp_path / "vide"), LABELS)


def test_accuracy():
    """Accuracy = bons / évalués ; les classes réelles inconnues (0) sont ignorées."""
    assert nb.accuracy([1, 2, 3, 4], [1, 2, 4, 4]) == (0.75, 3, 4)
    assert nb.accuracy([1, 2, 3], [1, 0, 0]) == (1.0, 1, 1)               # 2 articles sans label ignorés
    assert nb.accuracy([1, 2], [0, 0]) == (0.0, 0, 0)                     # rien à évaluer


def test_label_files_are_not_articles_and_give_the_class(tmp_path):
    """Format du TP6 : 001.txt + 001_label.txt (contenu = numéro de classe ou nom de classe)."""
    (tmp_path / ".DS_Store").write_bytes(b"\x00junk")                      # fichier parasite macOS : ignoré
    data = {"001": ("sport article", "4"), "002": ("market article", "Business\n"),
            "003": ("goal article", "\ufeffsport"), "010": ("code article", " 5 \n")}
    for num, (text, label) in data.items():
        (tmp_path / f"{num}.txt").write_text(text, encoding="utf-8")
        (tmp_path / f"{num}_label.txt").write_text(label, encoding="utf-8")
    df = nb.load_test_dataset(str(tmp_path), LABELS)
    assert df["file"].tolist() == ["001.txt", "002.txt", "003.txt", "010.txt"]   # 4 articles, pas 8
    assert df["label_id"].tolist() == [4, 1, 4, 5]
    assert df["label"].tolist() == ["Sport", "Business", "Sport", "Tech"]


def test_parse_label_text():
    """« 4 » -> sport ; « Politics » -> politics ; contenu inconnu -> None."""
    assert nb.parse_label_text("4", LABELS) == "sport"
    assert nb.parse_label_text("Politics\n", LABELS) == "politics"
    assert nb.parse_label_text("class n°3", LABELS) == "politics"
    assert nb.parse_label_text("99", LABELS) is None
    assert nb.parse_label_text("   ", LABELS) is None
