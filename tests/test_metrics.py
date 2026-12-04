import random
import string
from dataclasses import asdict

import pytest

from sd3_speller.metrics import (
    aligned_reward,
    char_error_rate,
    edit_distance,
    exact_match,
    official_reward,
    score_text,
    substring_edit_distance,
    word_accuracy,
)

TARGET = "Fresh Bread"


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("", "", 0),
        ("abc", "", 3),
        ("", "abc", 3),
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
        ("same", "same", 0),
    ],
)
def test_edit_distance(a, b, expected):
    assert edit_distance(a, b) == expected
    assert edit_distance(b, a) == expected


@pytest.mark.parametrize(
    ("target", "text", "expected"),
    [
        ("hello", "say hello world", 0),
        ("hello", "say hallo world", 1),
        ("hello", "", 5),
        ("", "anything", 0),
        ("abc", "xyz", 3),
    ],
)
def test_substring_edit_distance(target, text, expected):
    assert substring_edit_distance(target, text) == expected


def test_substring_distance_is_never_above_full_distance():
    rng = random.Random(0)
    for _ in range(300):
        target = "".join(rng.choices(string.ascii_lowercase[:4], k=rng.randint(1, 8)))
        text = "".join(rng.choices(string.ascii_lowercase[:4], k=rng.randint(0, 12)))
        distance = substring_edit_distance(target, text)
        assert 0 <= distance <= len(target)
        assert distance <= edit_distance(target, text)


@pytest.mark.parametrize(
    ("ocr_text", "official", "aligned"),
    [
        ("Fresh Bread", 1.0, 1.0),
        ("Fresh Bresd", 0.9, 0.9),
        ("FRESH BREAD", 1.0, 1.0),
        ("FreshBread", 1.0, 1.0),
        ("Fresh Bread Bakery since 1987", 1.0, 1.0),
        ("Fresh Bread Fresh Bresd", 1.0, 1.0),
        ("Fresh", 0.5, 0.5),
        ("Fresh Bresd Bakery since 1987", 0.0, 0.9),
        ("", 0.0, 0.0),
    ],
)
def test_rewards_on_notebook_cases(ocr_text, official, aligned):
    assert official_reward(TARGET, ocr_text) == pytest.approx(official)
    assert aligned_reward(TARGET, ocr_text) == pytest.approx(aligned)


def test_rewards_stay_between_zero_and_one():
    rng = random.Random(1)
    for _ in range(300):
        target = "".join(rng.choices("ab ", k=rng.randint(1, 8))).strip() or "a"
        text = "".join(rng.choices("ab ", k=rng.randint(0, 12)))
        assert 0.0 <= official_reward(target, text) <= 1.0
        assert 0.0 <= aligned_reward(target, text) <= 1.0
        assert official_reward(target, text) <= aligned_reward(target, text) + 1e-9


def test_exact_match_needs_same_case_and_whole_words():
    assert exact_match("Open Late", "Open Late")
    assert exact_match("Open Late", "cafe   Open Late  daily")
    assert not exact_match("Open Late", "open late")
    assert not exact_match("art", "start")
    assert not exact_match("Open Late", "Open Very Late")
    assert not exact_match("Open Late", "")


def test_exact_match_ignores_punctuation_the_target_does_not_have():
    assert exact_match("maple parrot", "maple parrot.")
    assert exact_match("Open Late", '"Open Late"!')
    assert not exact_match("Stop.", "Stop")
    assert exact_match("Stop.", "Stop.")
    assert exact_match("Open Late", "“Open Late”")
    assert exact_match("Open Late", "— Open Late —")
    assert not exact_match("Open Late", "Open-Late")


def test_char_error_rate_counts_extra_text():
    assert char_error_rate("hello", "hello") == 0.0
    assert char_error_rate("hello", "hallo") == pytest.approx(0.2)
    assert char_error_rate("hello", "hello there") == pytest.approx(6 / 5)
    assert char_error_rate("hello", "") == 1.0


def test_word_accuracy_respects_order():
    assert word_accuracy("red blue green", "red blue green") == 1.0
    assert word_accuracy("red blue green", "red green") == pytest.approx(2 / 3)
    assert word_accuracy("red blue", "blue red") == pytest.approx(1 / 2)
    assert word_accuracy("red blue", "") == 0.0


def test_rewards_miss_what_strict_metrics_catch():
    wrong_case = score_text("Open Late", "OPEN LATE")
    assert wrong_case.official == 1.0
    assert not wrong_case.exact_match

    extra_text = score_text("Open Late", "Open Late Open Late Opn Lat")
    assert extra_text.official == 1.0
    assert extra_text.char_error_rate > 1.0


def test_score_text_returns_all_metrics():
    assert asdict(score_text("hello", "hello")) == {
        "official": 1.0,
        "aligned": 1.0,
        "exact_match": True,
        "char_error_rate": 0.0,
        "word_accuracy": 1.0,
    }


@pytest.mark.parametrize(
    "metric", [official_reward, aligned_reward, exact_match, char_error_rate, word_accuracy]
)
def test_empty_target_is_rejected(metric):
    with pytest.raises(ValueError):
        metric("   ", "anything")
