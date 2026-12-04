import unicodedata
from dataclasses import dataclass


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings.

    Args:
        a: First string.
        b: Second string.

    Returns:
        Fewest insertions, deletions and substitutions that turn a into b.
    """
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]


def substring_edit_distance(target: str, text: str) -> int:
    """Smallest edit distance between target and any substring of text.

    Args:
        target: String to look for.
        text: String to look in.

    Returns:
        0 if target occurs in text, at most len(target) otherwise.
    """
    previous = [0] * (len(text) + 1)
    for i, char_t in enumerate(target, start=1):
        current = [i]
        for j, char_x in enumerate(text, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_t != char_x))
            )
        previous = current
    return min(previous)


def _squash(text: str) -> str:
    """Lowercase and remove spaces, as the official reward does."""
    return text.replace(" ", "").lower()


def _trim_punctuation(word: str, keep: str) -> str:
    """Drop punctuation and symbols from both ends of a word.

    Args:
        word: Word read by OCR.
        keep: Characters that must stay. The target text is passed here.

    Returns:
        The trimmed word. May be empty.
    """
    extra = "".join(c for c in set(word) if unicodedata.category(c)[0] in "PS" and c not in keep)
    return word.strip(extra)


def _check_target(target: str) -> None:
    """Reject an empty target.

    Args:
        target: Target text.

    Raises:
        ValueError: The target is empty.
    """
    if not target.strip():
        raise ValueError("target is empty")


def official_reward(target: str, ocr_text: str) -> float:
    """Reward as computed in the official Flow-GRPO code (flow_grpo/ocr.py).

    Case and spaces are ignored. If the target occurs in the OCR text the reward
    is 1. Otherwise the edit distance to the whole OCR text is used.

    Args:
        target: Text the image should contain.
        ocr_text: Text read from the image.

    Returns:
        Reward from 0 to 1.

    Raises:
        ValueError: The target is empty.
    """
    _check_target(target)
    want, got = _squash(target), _squash(ocr_text)
    if want in got:
        return 1.0
    return 1 - min(edit_distance(got, want), len(want)) / len(want)


def aligned_reward(target: str, ocr_text: str) -> float:
    """Reward that ignores other text in the image.

    Like official_reward, but the target is matched against the closest
    substring of the OCR text.

    Args:
        target: Text the image should contain.
        ocr_text: Text read from the image.

    Returns:
        Reward from 0 to 1.

    Raises:
        ValueError: The target is empty.
    """
    _check_target(target)
    want = _squash(target)
    return 1 - substring_edit_distance(want, _squash(ocr_text)) / len(want)


def exact_match(target: str, ocr_text: str) -> bool:
    """Check that the target is in the OCR text exactly.

    The target words must appear in order, as whole words, with the same case.
    Punctuation at the edges of OCR words is ignored unless the target has it.

    Args:
        target: Text the image should contain.
        ocr_text: Text read from the image.

    Returns:
        True if the target is found.

    Raises:
        ValueError: The target is empty.
    """
    _check_target(target)
    want = target.split()
    got = [_trim_punctuation(word, keep=target) for word in ocr_text.split()]
    got = [word for word in got if word]
    return any(got[i : i + len(want)] == want for i in range(len(got) - len(want) + 1))


def char_error_rate(target: str, ocr_text: str) -> float:
    """Character error rate against the whole OCR text.

    Case-sensitive. Extra text counts as errors.

    Args:
        target: Text the image should contain.
        ocr_text: Text read from the image.

    Returns:
        Edit distance divided by the target length. Can be above 1.

    Raises:
        ValueError: The target is empty.
    """
    _check_target(target)
    want = " ".join(target.split())
    return edit_distance(want, " ".join(ocr_text.split())) / len(want)


def word_accuracy(target: str, ocr_text: str) -> float:
    """Share of target words found in the OCR text in the right order.

    Case-sensitive, whole words only.

    Args:
        target: Text the image should contain.
        ocr_text: Text read from the image.

    Returns:
        Value from 0 to 1.

    Raises:
        ValueError: The target is empty.
    """
    _check_target(target)
    want, got = target.split(), ocr_text.split()
    previous = [0] * (len(got) + 1)
    for word in want:
        current = [0]
        for j, candidate in enumerate(got, start=1):
            if word == candidate:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1] / len(want)


@dataclass(frozen=True)
class TextScores:
    """All text metrics for one image.

    Attributes:
        official: Reward of the official Flow-GRPO code.
        aligned: Reward that ignores other text in the image.
        exact_match: Whether the target is read exactly.
        char_error_rate: Character error rate, can be above 1.
        word_accuracy: Share of target words found in order.
    """

    official: float
    aligned: float
    exact_match: bool
    char_error_rate: float
    word_accuracy: float


def score_text(target: str, ocr_text: str) -> TextScores:
    """Compute all text metrics for one OCR reading.

    Args:
        target: Text the image should contain.
        ocr_text: Text read from the image.

    Returns:
        The five metrics.

    Raises:
        ValueError: The target is empty.
    """
    return TextScores(
        official=official_reward(target, ocr_text),
        aligned=aligned_reward(target, ocr_text),
        exact_match=exact_match(target, ocr_text),
        char_error_rate=char_error_rate(target, ocr_text),
        word_accuracy=word_accuracy(target, ocr_text),
    )
