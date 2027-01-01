"""Vérifications sur les deux jeux originaux, sans modifier les sorties livrées."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from nltk.corpus import stopwords

import corpus
import TP1
import TP2
import TP3
import TP4
import TP5
import TP6
import TP7
from preprocessing import words


@pytest.fixture(scope="module")
def bbc():
    return corpus.training_data()


def test_train_test_disjoint(bbc, tmp_path):
    assert bbc.category.value_counts().to_dict() == {
        "business": 510, "entertainment": 386, "politics": 417, "sport": 511, "tech": 401}
    test = TP6.official_test()
    assert test.label_id.value_counts().to_dict() == {4: 6, 1: 5, 3: 5, 5: 4}
    assert test.file.tolist() == [f"{i:03d}.txt" for i in range(1, 21)]
    for row in test.itertuples():
        ref = (corpus.TEST / row.file.replace(".txt", "_label.txt")).read_text()
        assert int(ref) == row.label_id
        assert corpus.decode((corpus.TEST / row.file).read_bytes()) == row.text
    def canonical(series):
        return {" ".join(t.casefold().split()) for t in series}
    assert canonical(bbc.text).isdisjoint(canonical(test.text))
    with pytest.raises(ValueError):
        TP5.learn(pd.concat([bbc, test]))
    with pytest.raises(ValueError):
        TP5.learn(test)


def test_training_only(bbc, tmp_path):
    """Recalcul indépendant des effectifs et de chaque terme de Laplace."""
    model, labels = TP5.run(bbc, tmp_path)
    assert labels.label_id.tolist() == bbc.category.map(corpus.LABELS).tolist()
    excluded = set(stopwords.words("english")) | {"<s>", "</s>"}
    counts = [Counter(w for t in bbc[bbc.category == name].text for w in words(t)
                      if w not in excluded) for name in corpus.LABELS]
    assert set(model.vocab) == set().union(*counts)
    assert excluded.isdisjoint(model.vocab)
    prior = np.array([510, 386, 417, 511, 401])/2225
    assert np.allclose(prior, model.priors)
    matrix = np.array([[group[w] for group in counts] for w in model.vocab])
    assert np.array_equal(matrix, model.counts)
    probabilities = (matrix+1)/(matrix.sum(0)+len(matrix))
    assert np.allclose(probabilities, model.cond)
    with np.load(tmp_path / "naive_bayes.npz", allow_pickle=False) as saved:
        assert np.array_equal(saved["counts"], matrix)
        assert saved["vocab"].tolist() == model.vocab
        assert np.allclose(saved["conditional"], probabilities)
    result, scores, rate, test = TP6.evaluate(model, tmp_path)
    assert len(result) == 20 and len(scores) == 100
    expected = []
    unseen = set()
    for i, text in enumerate(test.text, 1):
        tokens = [w for w in words(text) if w not in excluded]
        unseen.update(set(tokens) - model.word_index.keys())
        rows = [model.word_index[t] for t in tokens if t in model.word_index]
        log_scores = np.log(prior) + np.log(probabilities[rows]).sum(0)
        assert np.allclose(scores[scores.Article == i].Score, log_scores)
        expected.append(int(log_scores.argmax()+1))
    assert unseen and unseen.isdisjoint(model.vocab)
    assert result["Prédit"].tolist() == expected
    assert rate == (np.mean(test.label_id == expected), sum(test.label_id == expected), 20)
    assert expected[0] == 4
    # Changer le texte et les vérités terrain ne modifie aucun poids.
    extra = corpus.load("free.txt", b"zzzxunknown zzzxunknown")
    pred, post, _, _ = TP6.evaluate(model, tmp_path, test=extra)
    assert pred.Connus.iloc[0] == 0 and np.allclose(post["P(c|d)"], prior)
    assert np.array_equal(model.counts, matrix)
    assert np.allclose(model.cond, probabilities) and "zzzxunknown" not in model.vocab


def test_pdf_sample(bbc, tmp_path):
    article = bbc[bbc.category == "tech"].iloc[2:3]
    tokens, counts = TP1.run(article, tmp_path)
    assert (len(tokens), len(counts["Token"]), len(counts["Porter"])) == (236, 122, 118)
    assert tokens.Token.tolist().count("<s>") == tokens.Token.tolist().count("</s>") == 11
    business = bbc[bbc.category == "business"]
    table, total = TP3.run(business, tmp_path, n=1)
    freq = table.set_index("Unigram").Frequency
    assert [freq[w] for w in ["much", "tax", "rose", "back", "euros"]] == [132,132,131,131,130]
    tri, nt = TP3.run(business, tmp_path, n=3)
    assert total - nt == 2
    phrases, _ = TP2.run(business, tmp_path)
    assert len(phrases) == freq["<s>"] == freq["</s>"]
    assert phrases.Tokens.str.startswith("<s> ").all()
    assert phrases.Tokens.str.endswith(" </s>").all()
    print("Business", len(phrases), total, len(table), nt, len(tri))
    sport = bbc[bbc.category == "sport"]
    for phrase, target in [("sir", "alex"), ("sir alex", "ferguson")]:
        next_words = TP4.run(sport, tmp_path, phrase=phrase, weight=.25)
        assert next_words.iloc[0, 0] == target
    ranked = TP4.run(sport, tmp_path, phrase="Manchester manager United", reorder=True)
    assert ranked.Sequence.iloc[0] == "manchester united manager" and len(ranked) == 6


def test_sampling_distribution_and_boundaries(tmp_path):
    data = corpus.load("demo.txt", b"alex was left. was left. alone.")
    for alpha in [0., .75, 1.]:
        vocab, groups = TP7.run(data, tmp_path, alpha=alpha, window=1, k=3)
        assert vocab.word.tolist() == ["alex", "alone", "left", "was"]
        assert vocab["count"].tolist() == [1, 1, 2, 2]
        weights = np.array([1, 1, 2, 2])**alpha
        assert np.allclose(vocab.noise, weights/weights.sum())
        assert np.allclose(vocab.cumulative, vocab.noise.cumsum())
        assert len(groups) == 6
        assert np.array_equal(groups[:, :2], [[0,3],[3,0],[3,2],[2,3],[3,2],[2,3]])
        assert not (groups[:, 2:] == groups[:, :1]).any()
        assert not (groups[:, 2:] == groups[:, 1:2]).any()
        page, n = TP7.page(vocab, groups, "Entire dataset", offset=3, size=5)
        assert n == 24 and page.label.tolist() == [0,1,0,0,0]

