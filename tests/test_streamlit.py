"""Tests fonctionnels avec le moteur Streamlit et de vrais fichiers temporaires."""
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import corpus
import TP5
import TP8
import neural_lm


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "OUTPUTS", tmp_path)
    st.cache_resource.clear()
    app = AppTest.from_file(str(corpus.ROOT / "app.py"), default_timeout=180).run()
    check(app)
    return app


def check(ui):
    assert not ui.exception, [e.message for e in ui.exception]
    assert not ui.error, [e.value for e in ui.error]


def page(ui, number):
    nav = ui.sidebar.radio[0]
    nav.set_value(nav.options[number - 1]).run()
    check(ui)


def set_value(ui, kind, label, value):
    item = next(i for i in getattr(ui, kind) if i.label == label)
    item.set_value(value).run()
    check(ui)


def click(ui, name):
    next(b for b in ui.button if b.label == name).click().run()
    check(ui)


def test_sources_and_exports(ui, tmp_path):
    source = tmp_path / "mon article.txt"
    source.write_text("Running cats! The cats run.", encoding="utf8")
    set_value(ui, "selectbox", "Source", "Chemin local")
    set_value(ui, "text_input", "Dossier ou fichier", str(source))
    set_value(ui, "selectbox", "Racinisation", "Lancaster")
    click(ui, "Analyser le texte")
    assert "Lancaster" in ui.dataframe[0].value
    generated = next(tmp_path.glob("interface/TP1*"))
    assert pd.read_csv(generated / "tokens.csv").equals(ui.dataframe[0].value)
    set_value(ui, "selectbox", "Fichier", generated / "tokens.csv")
    assert len(ui.download_button) == 2
    ui.download_button[-1].click().run()
    check(ui)
    assert len(list(tmp_path.glob("interface/TP1*"))) == 1
    set_value(ui, "selectbox", "Source", "Texte libre")
    click(ui, "Analyser le texte")
    assert "precision@140.45" in ui.dataframe[0].value.Token.tolist()
    set_value(ui, "selectbox", "Source", "Importer")
    content = BytesIO()
    with ZipFile(content, "w") as z:
        z.writestr("news/sport/001.txt", "One two. Three four.")
        z.writestr("news/tech/002.txt", "Five six.")
    ui.file_uploader[0].upload("data.zip", content.getvalue(), "application/zip").run()
    check(ui)
    set_value(ui, "radio", "Sélection", "Corpus complet")
    page(ui, 2)
    click(ui, "Générer le nuage et les phrases")
    assert ui.metric[0].value == "3"
    assert len(ui.get("imgs")) + len(ui.get("image")) >= 1
    set_value(ui, "radio", "Sélection", "Une catégorie")
    set_value(ui, "selectbox", "Catégorie", "tech")
    click(ui, "Générer le nuage et les phrases")
    assert ui.metric[0].value == "1"


def test_ngram_controls(ui):
    page(ui, 3)
    set_value(ui, "checkbox", "Normaliser le texte", True)
    set_value(ui, "selectbox", "Racinisation", "Snowball")
    set_value(ui, "checkbox", "Retirer les mots vides", True)
    set_value(ui, "checkbox", "Concaténer les articles", False)
    for n in range(1, 5):
        set_value(ui, "selectbox", "Ordre", n)
        click(ui, "Générer les N-grammes")
        assert int(ui.metric[0].value) > 0
    set_value(ui, "text_input", "Filtrer les N-grammes", "time")
    assert ui.dataframe[0].value.iloc[:, 0].str.contains("time").all()
    set_value(ui, "checkbox", "Normaliser le texte", False)
    page(ui, 4)
    set_value(ui, "radio", "Sélection", "Une catégorie")
    set_value(ui, "selectbox", "Catégorie", "sport")
    set_value(ui, "text_input", "Contexte", "sir alex")
    set_value(ui, "slider", "Poids du bigramme λ₁", .25)
    click(ui, "Estimer")
    assert ui.dataframe[0].value.iloc[0, 0] == "ferguson"
    set_value(ui, "radio", "Estimation", "Séquence entière")
    click(ui, "Estimer")
    assert ui.dataframe[0].value.iloc[0, 0] == "manchester united manager"
    set_value(ui, "checkbox", "Inclure P(w₁)", True)
    set_value(ui, "checkbox", "Lissage de Laplace", True)
    click(ui, "Estimer")
    assert (ui.dataframe[0].value.Probability > 0).all()


def test_classification_cache_and_testing(ui, monkeypatch):
    calls = []
    learn = TP5.learn

    def count(data, algo):
        calls.append((len(data), algo))
        return learn(data, algo)

    monkeypatch.setattr(TP5, "learn", count)
    page(ui, 5)
    assert "Source" not in [s.label for s in ui.selectbox]
    click(ui, "Apprendre les probabilités")
    set_value(ui, "text_input", "Chercher un mot", "said")
    assert ui.dataframe[-1].value.iloc[0, 0] == "said"
    page(ui, 6)
    click(ui, "Évaluer les 20 articles")
    assert len(ui.dataframe[-1].value) == 20
    set_value(ui, "number_input", "N° du document de test", 20)
    assert ui.dataframe[0].value.Article.unique().tolist() == [20]
    set_value(ui, "radio", "Évaluation officielle ou prédiction libre", "Saisir un article")
    click(ui, "Classer le texte")
    assert len(ui.dataframe[-1].value) == 1
    set_value(ui, "radio", "Évaluation officielle ou prédiction libre", "Importer pour prédire")
    ui.file_uploader[0].upload("test.csv", b"category,text\nsport,football match", "text/csv").run()
    check(ui)
    click(ui, "Classer le texte")
    assert ui.dataframe[-1].value.iloc[0]["Catégorie"] == "sport"
    assert calls == [(2225, None)]


def test_sgns_and_neural_controls(ui, tmp_path, monkeypatch):
    page(ui, 7)
    set_value(ui, "number_input", "Négatifs K", 2)
    click(ui, "Générer le dataset")
    dataset = next(tmp_path.glob("interface/TP7*"))
    assert int(ui.metric[-1].value) == 2 * int(ui.metric[-2].value)
    for mode in ["One center", "Entire centers", "Entire dataset"]:
        set_value(ui, "radio", "Affichage des paires", mode)
        cols = ui.dataframe[-1].value.columns
        assert ("label" in cols) == (mode == "Entire dataset")
    page(ui, 8)
    defaults = {i.label: i.value for i in ui.number_input}
    assert [defaults[k] for k in ("Dimension d", "Taille du lot", "Époques", "Taux η")] == [50, 4096, 150, .1]
    set_value(ui, "selectbox", "Données d’entraînement", dataset)
    set_value(ui, "number_input", "Époques", 2)
    click(ui, "SGNS")
    trained = next(tmp_path.glob("interface/TP8*"))
    assert (trained / "dataset.csv.gz").read_bytes() == (dataset / "dataset.csv.gz").read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("Nouvel entraînement non demandé")

    monkeypatch.setattr(TP8, "train", unexpected)
    set_value(ui, "radio", "Matrice", "C")
    set_value(ui, "selectbox", "Vecteurs utilisés", "W + C")
    set_value(ui, "checkbox", "Inclure le mot demandé comme dans la capture", True)
    click(ui, "Best Similar Words")
    sim = next(d.value for d in ui.dataframe if "Similarity" in d.value)
    assert len(sim) == 50 and sim.Similarity.iloc[0] == pytest.approx(1)
    click(ui, "Similarity")
    page(ui, 9)
    click(ui, "Best Similar Words")
    set_value(ui, "radio", "Travail", "Neural Language Model")
    assert ui.sidebar.selectbox[0].value == "Text Classification · TP6"
    assert next(i.value for i in ui.number_input if i.label == "Mots de contexte") == 2
    set_value(ui, "number_input", "Mots de contexte", 2)
    set_value(ui, "number_input", "Époques", 2)
    click(ui, "Entraîner le réseau")
    monkeypatch.setattr(neural_lm, "run", unexpected)
    set_value(ui, "text_input", "Début de phrase", "ad sales")
    set_value(ui, "slider", "Nombre de candidats", 5)
    click(ui, "Prédire le prochain mot")
    table = next(d.value for d in ui.dataframe if "Probabilité" in d.value)
    assert len(table) == 5 and table["Probabilité"].is_monotonic_decreasing
    assert len(ui.download_button) >= 3

