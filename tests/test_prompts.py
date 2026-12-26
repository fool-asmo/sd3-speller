from collections import Counter
from pathlib import Path

import pytest

from sd3_speller.prompts import (
    CASINGS,
    LENGTH_BUCKETS,
    TEST_TEMPLATES,
    TRAIN_TEMPLATES,
    WORDS,
    build_suite,
    main,
    read_jsonl,
    split_vocabulary,
)

PINNED_TEST_SPLIT = Path(__file__).parents[1] / "data" / "test_prompts.jsonl"
PINNED_SIZE = 600


def _words(target: str) -> list[str]:
    return [token.lower() for token in target.split() if not token.isdigit()]


def test_word_list_is_unique_lowercase_ascii():
    assert len(WORDS) == len(set(WORDS))
    assert all(word.isascii() and word.isalpha() and word.islower() for word in WORDS)


def test_templates_are_disjoint_and_have_one_quoted_slot():
    assert not set(TRAIN_TEMPLATES) & set(TEST_TEMPLATES)
    for template in TRAIN_TEMPLATES + TEST_TEMPLATES:
        assert template.count('"{text}"') == 1


def test_vocabulary_split_is_disjoint_and_complete():
    train, test = split_vocabulary(seed=0)
    assert not set(train) & set(test)
    assert sorted(train + test) == sorted(WORDS)
    assert split_vocabulary(seed=0) == (train, test)
    assert split_vocabulary(seed=1) != (train, test)


@pytest.mark.parametrize("split", ["train", "test"])
def test_build_is_deterministic(split):
    assert build_suite(split, 90, seed=3) == build_suite(split, 90, seed=3)
    assert build_suite(split, 90, seed=3) != build_suite(split, 90, seed=4)


@pytest.mark.parametrize("seed", [0, 1, 1000])
def test_targets_use_only_their_split_vocabulary(seed):
    train_vocabulary, test_vocabulary = map(set, split_vocabulary())
    for item in build_suite("train", 450, seed=seed):
        assert set(_words(item.target)) <= train_vocabulary
    for item in build_suite("test", 450, seed=seed):
        assert set(_words(item.target)) <= test_vocabulary


@pytest.mark.parametrize("split", ["train", "test"])
def test_prompt_structure(split):
    suite = build_suite(split, 450, seed=0)
    templates = TRAIN_TEMPLATES if split == "train" else TEST_TEMPLATES
    for item in suite:
        assert item.split == split
        assert item.prompt == templates[item.template].format(text=item.target)
        assert item.prompt.count(f'"{item.target}"') == 1
        low, high = LENGTH_BUCKETS[item.length]
        assert low <= item.n_words == len(item.target.split()) <= high
        assert item.has_digit == any(token.isdigit() for token in item.target.split())
        assert not (item.has_digit and item.n_words == 1)
    assert len({item.id for item in suite}) == len(suite)
    assert len({item.prompt for item in suite}) == len(suite)


def test_casing_is_applied():
    for item in build_suite("train", 90, seed=0):
        words = [token for token in item.target.split() if not token.isdigit()]
        if item.casing == "upper":
            assert all(word.isupper() for word in words)
        elif item.casing == "title":
            assert all(word == word.capitalize() for word in words)
        else:
            assert all(word.islower() for word in words)


def test_suite_is_balanced_over_length_and_casing():
    counts = Counter((item.length, item.casing) for item in build_suite("test", 450, seed=0))
    assert set(counts) == {(length, casing) for length in LENGTH_BUCKETS for casing in CASINGS}
    assert set(counts.values()) == {50}


def test_suite_can_leave_out_a_length():
    counts = Counter(item.length for item in build_suite("train", 90, lengths=("medium", "long")))
    assert set(counts) == {"medium", "long"}
    assert abs(counts["medium"] - counts["long"]) <= len(CASINGS)


def test_digit_rate_bounds():
    assert not any(item.has_digit for item in build_suite("train", 180, seed=0, digit_rate=0.0))
    multi_word = [i for i in build_suite("train", 180, seed=0, digit_rate=1.0) if i.n_words > 1]
    assert multi_word and all(item.has_digit for item in multi_word)


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        build_suite("validation", 10)
    with pytest.raises(ValueError):
        build_suite("train", -1)


def test_cli_writes_readable_jsonl(tmp_path, capsys):
    out = tmp_path / "nested" / "train.jsonl"
    main(["--split", "train", "--n", "18", "--seed", "5", "--out", str(out)])
    assert read_jsonl(out) == build_suite("train", 18, seed=5)
    assert "wrote 18 train prompts" in capsys.readouterr().out


def test_pinned_test_split_matches_generator():
    assert read_jsonl(PINNED_TEST_SPLIT) == build_suite("test", PINNED_SIZE, seed=0)
