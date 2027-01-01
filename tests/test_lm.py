"""Tests automatiques : python -m pytest -q test_lm.py"""
import math

import pytest

import TP4 as lm


def model(text, **kw):
    return lm.NGramLM(lm.build_sentences([text], **kw))


# ---------- prétraitement -----------------------------------------------------
def test_split_and_tokenize():
    sents = lm.split_sentences("Hello world. Second one!\nThird")
    assert sents == ["Hello world.", "Second one!", "Third"]
    assert lm.tokenize("United's Alex") == ["united", "s", "alex"]
    assert lm.preprocess_words("running dogs", True, "Porter") == ["run", "dog"]


# ---------- comptages avec <s> et </s> ---------------------------------------
def test_counts_with_markers():
    m = model("the cat sat. the cat ate the fish.")
    assert m.bi[("<s>", "the")] == 2
    assert m.bi[("sat", "</s>")] == 1
    assert m.tri[("<s>", "the", "cat")] == 2
    assert m.N == 8 and m.V == 5 and m.n_sentences == 2
    # chaque mot réel est suivi de quelque chose -> sum_x C(v x) = C(v)
    for w, c in m.uni.items():
        assert m.bi_ctx[w] == c


def test_probabilities_sum_to_one():
    m = model("a b c. a b c. x b d. a b d.")
    for v in m.bi_ctx:
        assert sum(m.p_bi(v, w) for w in m.bi_next[v]) == pytest.approx(1.0)
    for ctx in m.tri_ctx:
        assert sum(m.p_tri(*ctx, w) for w in m.tri_next[ctx]) == pytest.approx(1.0)


# ---------- I. mot suivant -------------------------------------------------------
def test_case1_bigram_only():
    m = model("the cat sat. the cat ate the fish.")
    df = m.next_word(["the"], k=5)
    assert df.iloc[0]["Next word"] == "cat"
    assert df.iloc[0]["P"] == pytest.approx(2 / 3)
    assert df["P"].sum() == pytest.approx(1.0)
    assert df["P_trigram"].isna().all()


def test_case2_interpolation_hand_computed():
    m = model("a b c. a b c. x b d.")
    # P_bi(c|b)=2/3, P_bi(d|b)=1/3 ; P_tri(c|a,b)=1, P_tri(d|a,b)=0
    df = m.next_word(["a", "b"], lambda1=0.25, k=5).set_index("Next word")
    assert df.loc["c", "P"] == pytest.approx(0.25 * 2 / 3 + 0.75 * 1)
    assert df.loc["d", "P"] == pytest.approx(0.25 * 1 / 3)
    assert df["P"].sum() == pytest.approx(1.0)
    # le contexte (x, b) renverse le classement grâce au trigramme
    top = m.next_word(["x", "b"], lambda1=0.25, k=1).iloc[0]
    assert top["Next word"] == "d" and top["P"] == pytest.approx(0.25 / 3 + 0.75)
    # λ1 = 1 -> bigramme pur ; λ1 = 0 -> trigramme pur
    assert m.next_word(["x", "b"], 1.0).iloc[0]["Next word"] == "c"
    assert m.next_word(["x", "b"], 0.0).iloc[0]["Next word"] == "d"


def test_uses_only_last_two_words_and_end_marker():
    m = model("a b c. a b c. x b d.")
    assert m.next_word(["zzz", "a", "b"], 0.5).equals(m.next_word(["a", "b"], 0.5))
    assert "</s>" in m.next_word(["c"], k=5)["Next word"].tolist()
    assert m.next_word(["unknown"]).empty


def test_next_word_errors():
    m = model("a b c.")
    with pytest.raises(ValueError):
        m.next_word([])
    with pytest.raises(ValueError):
        m.next_word(["a", "b"], lambda1=1.5)


# ---------- II. séquence entière -------------------------------------------------
def test_sequence_probability_hand_computed():
    m = model("the cat sat. the cat sat. cat the sat.")
    assert m.sequence_probability(["the", "cat", "sat"]) == pytest.approx((2 / 3) * (2 / 3))
    assert m.sequence_probability(["cat", "the", "sat"]) == pytest.approx((1 / 3) * (1 / 3))
    assert m.sequence_probability(["sat", "the"]) == 0.0
    # avec P(w1) en plus
    uni_the = m.uni["the"] / m.N
    assert m.sequence_probability(["the", "cat", "sat"], include_first=True) == pytest.approx(
        uni_the * (2 / 3) * (2 / 3)
    )


def test_rank_permutations():
    m = model("the cat sat. the cat sat. cat the sat.")
    r = m.rank_permutations(["sat", "cat", "the"])
    assert r.attrs["n_combinations"] == 6
    assert r.iloc[0]["Sequence"] == "the cat sat"
    assert r["Probability"].is_monotonic_decreasing
    assert r.iloc[0]["log10 P"] == pytest.approx(math.log10(4 / 9))


def test_permutations_deduplicated_and_limit():
    m = model("a b a b. a a b.")
    assert m.rank_permutations(["a", "a", "b"], top=10).attrs["n_combinations"] == 3
    with pytest.raises(ValueError):
        m.rank_permutations(list("abcdefghi"))


def test_laplace_gives_non_zero():
    m = model("the cat sat. the cat sat. cat the sat.")
    assert m.sequence_probability(["sat", "the", "cat"]) == 0.0
    p = m.sequence_probability(["sat", "the", "cat"], laplace=True)
    assert 0 < p < 1
    r = m.rank_permutations(["sat", "the", "cat"], laplace=True)
    assert r.iloc[0]["Sequence"] == "the cat sat" and (r["Probability"] > 0).all()
