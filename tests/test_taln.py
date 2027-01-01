import io
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import torch

import corpus
import TP1
import TP2
import TP3
import TP4
import TP5
import TP6
import TP7
import TP8
import neural_lm


def text(value):
    return corpus.load("demo.txt", value.encode())


def test_imports():
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("bbc/README.TXT", "ignore")
        z.writestr("bbc/tech/001.txt", "Laptop")
        z.writestr("bbc/tech/001_label.txt", "5")
    assert corpus.load("sample.zip", archive.getvalue()).category.tolist() == ["tech"]
    assert corpus.load("demo.csv", b"category,text\nsport,ball").text.tolist() == ["ball"]


def test_tp1(tmp_path):
    sample = text("U.S.T.H.B. Precision@140.45 Precision-453.45 A2020 2020A £347 600€ (AI) 2020,45 State-of-the-art.\nGo!")
    expected = "<s> u.s.t.h.b. precision@140.45 precision-453.45 a2020 2020a £347 600€ ai 2020,45 state-of-the-art . </s> <s> go ! </s>"
    for name in TP1.STEMMERS:
        table, counts = TP1.run(sample, tmp_path, name, keep_punctuation=True)
        assert table.Token.tolist() == expected.split()
        assert counts[name]["Fréquence"].sum() == len(table)


def test_tp2(tmp_path):
    sentences, counts = TP2.run(text("Red? Blue. Green!\nYellow\n£2.50 today."), tmp_path)
    assert len(sentences) == 5
    assert (tmp_path / "nuage.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("n", range(1, 5))
def test_tp3(tmp_path, n):
    table, total = TP3.run(text("a b c d a b c e"), tmp_path, n=n, marked=False)
    assert total == 9 - n
    groups = table.iloc[:, 0].map(lambda s: tuple(s.split()[:-1]))
    assert np.allclose(table.iloc[:, 2].groupby(groups).sum(), 1)


def test_tp4(tmp_path):
    df = text("a b c. d b f.")
    table = TP4.run(df, tmp_path, phrase="a b", weight=.4)
    assert table.iloc[0].P == pytest.approx(.8)
    ranked = TP4.run(df, tmp_path, phrase="c a b", reorder=True)
    assert len(ranked) == 6 and ranked.Sequence.iloc[0] == "a b c"


def test_tp5_tp6(tmp_path):
    df = corpus.load("example.csv", b"category,text\nbusiness,bank bank\nsport,ball field")
    with pytest.raises(ValueError):
        TP5.run(df, tmp_path)
    model = TP5.NaiveBayes().fit([["bank", "bank"], ["ball", "field"]], [1, 2], ["business", "sport"])
    assert model.cond[model.word_index["bank"], 0] == pytest.approx(3/5)
    test = corpus.load("example.csv", b"category,text\nsport,ball")
    result, scores, rate, _ = TP6.evaluate(model, tmp_path, test=test)
    assert rate == (1., 1, 1)
    assert np.isclose(scores["P(c|d)"].sum(), 1)


def test_tp7(tmp_path):
    vocab, groups = TP7.run(text("alex ferguson was left frustrated"), tmp_path, k=2)
    assert groups.shape == (14, 4)
    assert np.all(groups[:, 2:] != groups[:, :1])
    assert np.all(groups[:, 2:] != groups[:, 1:2])
    assert vocab.cumulative.iloc[-1] == 1
    assert np.allclose(vocab.noise, .2)
    csv = pd.read_csv(tmp_path / "dataset.csv.gz")
    assert np.array_equal(csv.to_numpy(), TP7.triples(groups))
    assert csv.label.sum() == 14
    rows, n = TP7.page(vocab, groups, "One center", "alex")
    assert rows.context.tolist() == ["ferguson", "was"] and n == 2
    with pytest.raises(ValueError):
        TP7.run(text("one two"), tmp_path)


def test_tp8(tmp_path):
    TP8.run(text("bank loans money finance bank. bank loans money."), tmp_path, epochs=2, dim=7)
    checkpoint = torch.load(tmp_path / "sgns.pt", weights_only=True)
    for name in ("W", "C"):
        matrix = np.load(tmp_path / f"{name}.npy")
        assert matrix.shape == (4, 7)
        assert np.allclose(matrix, np.loadtxt(tmp_path / f"{name}.txt"))
        assert torch.equal(checkpoint["state"][name+".weight"], torch.from_numpy(matrix))
    assert TP8.cosines(tmp_path, "bank", "bank").Similarity.iloc[0] == 1
    result = TP8.cosines(tmp_path, "BANK")
    assert len(result) == 3 and result.Similarity.is_monotonic_decreasing
    with pytest.raises(ValueError):
        TP8.cosines(tmp_path, "absent")


def test_skipgram_support_and_center_rows(tmp_path):
    """Vérifier le profil du support sur un corpus minuscule, y compris les 150 époques."""
    TP8.run(text("the prime minister met the uk minister."), tmp_path)
    saved = torch.load(tmp_path / "sgns.pt", weights_only=True)
    keys = ("window", "k", "alpha", "dim", "batch", "epochs", "lr")
    assert tuple(saved["params"][k] for k in keys) == (2, 5, .75, 50, 4096, 150, .1)
    assert len(pd.read_csv(tmp_path / "loss.csv")) == 150
    vocab, groups = TP7.load(tmp_path)
    examples = pd.read_csv(tmp_path / "exemples.csv")
    assert examples.label.tolist() == [1, 0, 0, 0, 0, 0] * len(groups)
    assert examples.center.iloc[0] == "the" and examples.context.iloc[0] == "prime"
    targets = pd.read_csv(tmp_path / "target.csv")
    assert targets.word.tolist() == vocab.word.tolist() == saved["vocab"]
    assert targets.id.tolist() == list(range(len(vocab)))
    W = np.loadtxt(tmp_path / "W.txt")
    np.testing.assert_allclose(targets.iloc[:, 2:], W)
    u, v = (W[saved["vocab"].index(word)] for word in ("minister", "uk"))
    cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    pair = pd.read_csv(tmp_path / "similarity.csv").iloc[0]
    assert (pair.Center, pair.Word) == ("minister", "uk")
    assert pair.Similarity == pytest.approx(cosine, abs=1e-6)
    assert "minister" not in pd.read_csv(tmp_path / "top50.csv").Word.tolist()
    assert pd.read_csv(tmp_path / "top50_support.csv").Word.iloc[0] == "minister"


def test_text_classification_next_word(tmp_path):
    data = corpus.load("test.csv", b"category,text\nsport,the premier league\ntech,an ai agent")
    vocab, x, y = neural_lm.sequences(data, tmp_path, context=2)
    assert not {"sport", "tech"}.intersection(vocab)
    assert x.shape == (6, 2) and y.shape == (6,)
    assert neural_lm.preview(tmp_path).iloc[2].tolist() == ["the", "premier", "league"]
    assert neural_lm.preview(tmp_path).iloc[3].tolist() == ["<s>", "<s>", "an"]


def test_neural_language_model(tmp_path):
    df = text("the prime minister. the minister speaks.")
    model = neural_lm.run(df, tmp_path, context=2, epochs=2)
    preview = neural_lm.preview(tmp_path)
    assert preview.iloc[2].tolist() == ["the", "prime", "minister"]
    assert preview.iloc[3].tolist() == ["<s>", "<s>", "the"]
    context, predictions = neural_lm.predict(tmp_path, "new prime")
    assert context == ["<unk>", "prime"]
    assert np.isclose(predictions["Probabilité"].sum(), 1)
    restored, _, _ = neural_lm.load(tmp_path)
    assert all(torch.equal(x, y) for x, y in zip(model.parameters(), restored.parameters()))


def test_long_permutation_export(tmp_path):
    df = text("a b c a b c a b c")
    ranked = TP4.run(df, tmp_path, phrase="a b c a b c a b c", reorder=True)
    all_rows = pd.read_csv(tmp_path / "permutations.csv.gz")
    assert ranked.attrs["n_combinations"] == all_rows.Sequence.nunique() == 1680
    assert ranked.Probability.is_monotonic_decreasing
    assert len(ranked) == 500 and ranked.Probability.iloc[0] == pytest.approx(all_rows.Probability.max())
