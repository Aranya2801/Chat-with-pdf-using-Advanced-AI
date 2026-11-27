import itertools

import numpy as np
import pytest

from eval.common import auroc, bootstrap_ci, contains_answer, normalize
from eval.retrieval import gold_ngrams


def test_normalize_matches_squad():
    assert normalize("The  Normans, in 1066!") == "normans in 1066"
    assert normalize("an apple") == "apple"


def test_contains_answer_uses_word_boundaries():
    assert contains_answer("battle of hastings in 1066", ["1066"])
    assert not contains_answer("in 10660 bc", ["1066"])


def test_auroc_against_brute_force():
    rng = np.random.default_rng(1)
    pos = rng.normal(1, 1, 40).round(1)  # rounding creates ties
    neg = rng.normal(0, 1, 30).round(1)
    brute = np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg)])
    assert auroc(pos, neg) == pytest.approx(brute)


def test_bootstrap_ci_contains_mean():
    x = np.r_[np.ones(70), np.zeros(30)]
    m, lo, hi = bootstrap_ci(x)
    assert m == pytest.approx(0.7)
    assert lo < 0.7 < hi
    assert hi - lo < 0.25


def test_gold_ngrams_pick_the_answer_sentence():
    ctx = "Rollo was a Viking leader. He became Duke of Normandy in 911 after a treaty. Later events followed."
    q = {"context": ctx, "answer_starts": [ctx.index("911")]}
    grams = gold_ngrams(q)
    assert "became duke of normandy in 911" in grams
    assert not any("viking" in g for g in grams)
