"""Tests automatiques : python -m pytest -q test_ngram.py"""
import math
import os
import random
import zipfile

import pytest

import TP3 as ng

TOY = ["the cat sat on the mat", "the cat ate the fish"]


# ---------- comptages ---------------------------------------------------------
def test_make_ngrams():
    assert ng.make_ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]
    assert ng.make_ngrams(["a", "b"], 3) == []


def test_counts_concat_formula():
    seqs = ng.build_sequences(TOY)
    N = sum(len(s) for s in seqs)
    for n in (1, 2, 3, 4):
        total, _ = ng.ngram_summary(ng.count_ngrams(seqs, n, concat=True))
        assert total == N - n + 1            # 186345 -> 186343 pour n=3 dans le TP


def test_counts_no_concat():
    seqs = ng.build_sequences(TOY)
    total, _ = ng.ngram_summary(ng.count_ngrams(seqs, 2, concat=False))
    assert total == sum(len(s) - 1 for s in seqs)


# ---------- probabilités ------------------------------------------------------
def test_unigram_probabilities():
    seqs = ng.build_sequences(TOY)
    t = ng.ngram_table(ng.count_ngrams(seqs, 1), 1)
    row = t[t["Unigram"] == "the"].iloc[0]
    assert row["Frequency"] == 4
    assert row["Probability P(Wn|W...)"] == pytest.approx(4 / 11)
    assert t["Probability P(Wn|W...)"].sum() == pytest.approx(1.0)


def test_bigram_hand_computed():
    # flux concaténé : the cat sat on the mat the cat ate the fish
    seqs = ng.build_sequences(TOY)
    m = ng.BigramModel.from_sequences(seqs)
    # "the" est suivi de : cat, mat, cat, fish  (4 bigrammes commençant par "the")
    assert m.p_bigram("the", "cat") == pytest.approx(2 / 4)
    assert m.p_bigram("the", "mat") == pytest.approx(1 / 4)
    assert m.p_bigram("cat", "sat") == pytest.approx(1 / 2)
    assert m.p_bigram("sat", "on") == pytest.approx(1.0)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_probabilities_sum_to_one_per_context(n):
    rnd = random.Random(0)
    words = "a b c d e f g".split()
    seqs = [[rnd.choice(words) for _ in range(300)] for _ in range(3)]
    t = ng.ngram_table(ng.count_ngrams(seqs, n), n)
    label = ng.NGRAM_LABELS[n]
    ctx = t[label].str.rsplit(" ", n=1).str[0]
    sums = t.groupby(ctx)["Probability P(Wn|W...)"].sum()
    assert all(s == pytest.approx(1.0) for s in sums)


def test_sentence_probability_chain_rule():
    seqs = ng.build_sequences(TOY)
    m = ng.BigramModel.from_sequences(seqs)
    toks = ["the", "cat", "sat"]
    res = m.sentence_probability(toks)
    expected = (4 / 11) * (2 / 4) * (1 / 2)
    assert res["probability"] == pytest.approx(expected)
    assert res["log10"] == pytest.approx(math.log10(expected))
    assert len(res["steps"]) == 3


def test_sentence_unseen_and_laplace():
    m = ng.BigramModel.from_sequences(ng.build_sequences(TOY))
    assert m.sentence_probability(["the", "dog"])["probability"] == 0.0
    r = m.sentence_probability(["the", "dog"], laplace=True)
    assert 0 < r["probability"] < 1
    # Laplace : la somme sur tout le vocabulaire vaut 1 pour un contexte donné
    s = sum(m.p_bigram("the", w, True) for w in m.unigrams)
    assert s == pytest.approx(1.0)


def test_next_words():
    m = ng.BigramModel.from_sequences(ng.build_sequences(TOY))
    nx = m.next_words("the")
    assert nx.iloc[0]["Next word"] == "cat"
    assert nx["P(w | prev)"].sum() == pytest.approx(1.0)
    assert m.next_words("zzz").empty


# ---------- prétraitement ---------------------------------------------------------
def test_preprocess():
    assert ng.preprocess("The Running, 2 DOGS!") == ["the", "running", "dogs"]
    raw = ng.preprocess("Hello, World! It's 2026.")
    assert raw == ["hello", "world", "it's"]
    assert ng.preprocess("running dogs", True, "Porter") == ["run", "dog"]
    assert ng.preprocess("the running dogs", True, "Snowball", True) == ["run", "dog"]
    assert ng.stem("running", "Lancaster") == "run"


# ---------- chargement (dossier / zip / csv) -------------------------------------------
@pytest.fixture()
def fake_bbc(tmp_path):
    rnd = random.Random(1)
    vocab = ("market shares tax bank company said government minister election film "
             "star music team match tech software internet users").split()
    root = tmp_path / "bbc"
    for cat in ["business", "politics", "sport"]:
        (root / cat).mkdir(parents=True)
        for i in range(1, 6):
            text = " ".join(rnd.choice(vocab) for _ in range(120)) + " It's £5m."
            (root / cat / f"{i:03d}.txt").write_bytes(text.encode("latin-1"))
    (root / "README.TXT").write_text("readme")
    return root


def test_load_folder_zip_csv(fake_bbc, tmp_path):
    df = ng.load_dataset(str(fake_bbc))
    assert len(df) == 15 and set(df.category) == {"business", "politics", "sport"}
    zpath = tmp_path / "bbc.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for dp, _, fs in os.walk(fake_bbc):
            for f in fs:
                full = os.path.join(dp, f)
                z.write(full, os.path.relpath(full, tmp_path))
    assert len(ng.load_dataset(str(zpath))) == 15
    csvp = tmp_path / "bbc-text.csv"
    df[["category", "text"]].to_csv(csvp, index=False)
    assert len(ng.load_dataset(str(csvp))) == 15


def test_all_combinations(fake_bbc):
    df = ng.load_dataset(str(fake_bbc))
    scopes = {"Entire dataset": df.text.tolist(),
              "business": df[df.category == "business"].text.tolist()}
    res = ng.all_combinations(scopes)
    # 2 portées x 7 normalisations x 4 n
    assert len(res) == 2 * 7 * 4
    assert set(res["N-gram"]) == {"Unigram", "Bigram", "Trigram", "4-gram"}
    r = res[(res.Scope == "Entire dataset") & (res.Normalization == "Sans normalisation")]
    uni = r[r["N-gram"] == "Unigram"].Total.iloc[0]
    tri = r[r["N-gram"] == "Trigram"].Total.iloc[0]
    assert uni - tri == 2
