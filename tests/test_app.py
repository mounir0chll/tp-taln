"""Parcours réels de l'interface, avec sorties temporaires."""
import corpus
from streamlit.testing.v1 import AppTest


def test_app(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "OUTPUTS", tmp_path)
    app = AppTest.from_file(str(corpus.ROOT / "app.py"), default_timeout=120).run()

    def verify():
        assert not app.exception, [e.message for e in app.exception]
        assert not app.error, [e.value for e in app.error]

    def click(label):
        verify()
        next(b for b in app.button if b.label == label).click().run()
        verify()

    verify()
    nav = app.sidebar.radio[0].options
    for i, label in enumerate(["Analyser le texte", "Générer le nuage et les phrases",
                               "Générer les N-grammes", "Estimer", "Apprendre les probabilités",
                               "Évaluer les 20 articles", "Générer le dataset", "SGNS"]):
        print(nav[i], flush=True)
        app.sidebar.radio[0].set_value(nav[i]).run()
        click(label)
        assert len(app.dataframe) > 0
    click("Best Similar Words")
    assert any(len(d.value) == 50 for d in app.dataframe)
    click("Similarity")
    app.sidebar.radio[0].set_value(nav[8]).run()
    verify()
    next(r for r in app.radio if r.label == "Travail").set_value("Neural Language Model").run()
    click("Entraîner le réseau")
    click("Prédire le prochain mot")
    assert len(app.success)
