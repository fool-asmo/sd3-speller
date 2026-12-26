from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from sd3_speller.judges import Line
from sd3_speller.metrics import edit_distance

Box = tuple[float, float, float, float]

TYPICAL_PLACE = 0.1


@dataclass(frozen=True)
class Reading:
    """What one image says about its target, word by word.

    Attributes:
        scores: Score of every word of the target, from 0 to 1.
        boxes: Where every word was found, None for a word that is missing.
        extra: Boxes of the letters that belong to no word of the target.
        text: Everything that was read, line after line.
    """

    scores: tuple[float, ...]
    boxes: tuple[Box | None, ...]
    extra: tuple[Box, ...]
    text: str


def letter_boxes(line: Line) -> list[tuple[str, Box]]:
    """Split a line into letters.

    The reader gives one box per line, so the letters are taken to be equally
    wide. A box much taller than wide is read from top to bottom, as
    PaddleOCR does.

    Args:
        line: A line of text found in an image.

    Returns:
        Every character except spaces and its box: left, top, right, bottom.
    """
    corners = np.array(line.corners, dtype=float)
    width = max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3]))
    height = max(np.linalg.norm(corners[3] - corners[0]), np.linalg.norm(corners[2] - corners[1]))
    if height >= 1.5 * width:
        left, right = corners[[0, 1]], corners[[3, 2]]
    else:
        left, right = corners[[0, 3]], corners[[1, 2]]
    letters = []
    for index, char in enumerate(line.text):
        if char.isspace():
            continue
        edges = [left + (right - left) * (index + side) / len(line.text) for side in (0, 1)]
        points = np.concatenate(edges)
        letters.append((char, (*points.min(axis=0).tolist(), *points.max(axis=0).tolist())))
    return letters


def find_word(word: str, text: str) -> tuple[int, int, int]:
    """Find the part of a text that is closest to a word.

    Args:
        word: Word to look for.
        text: Text to look in.

    Returns:
        Edit distance to the closest part, and where this part starts and
        stops. The first one wins if there are several.
    """
    previous = [(0, start) for start in range(len(text) + 1)]
    for i, char_w in enumerate(word, start=1):
        current = [(i, 0)]
        for j, char_t in enumerate(text, start=1):
            current.append(
                min(
                    (previous[j - 1][0] + (char_w != char_t), previous[j - 1][1]),
                    (previous[j][0] + 1, previous[j][1]),
                    (current[j - 1][0] + 1, current[j - 1][1]),
                    key=lambda option: option[0],
                )
            )
        previous = current
    stop = min(range(len(text) + 1), key=lambda j: previous[j][0])
    distance, start = previous[stop]
    return distance, start, stop


def _free_runs(used: Sequence[bool]) -> Iterator[tuple[int, int]]:
    """Unbroken stretches of letters that no word has taken yet.

    Args:
        used: For every letter of a line, whether a word has taken it.

    Yields:
        Start and stop of a stretch.
    """
    start = 0
    for index, taken in enumerate([*used, True]):
        if taken:
            if index > start:
                yield start, index
            start = index + 1


def _around(boxes: Sequence[Box]) -> Box:
    """The smallest box around several boxes."""
    sides = np.array(boxes)
    return (*sides[:, :2].min(axis=0).tolist(), *sides[:, 2:].max(axis=0).tolist())


def read_words(target: str, lines: Sequence[Line], strict_case: bool = False) -> Reading:
    """Match the lines read in an image with the words of the target.

    Every word takes the closest letters that are still free. Words that are
    drawn without a mistake go first, so that a missing word cannot take their
    letters, and longer words go before shorter ones. Half of the score is how
    many letters are right, once with and once without the case, and half is
    given only for the whole word. A word with more than half of its letters
    wrong is missing.

    Args:
        target: Text the image should contain.
        lines: Lines found by the reader.
        strict_case: Give the half for the whole word only if the case is
            right as well.

    Returns:
        Scores and places of the words, and the letters nobody asked for.
    """
    words = target.split()
    rows = [letter_boxes(line) for line in lines]
    used = [[False] * len(row) for row in rows]
    scores, boxes = [0.0] * len(words), [None] * len(words)
    order = sorted(range(len(words)), key=lambda i: -len(words[i]))
    for index, exact in [(i, True) for i in order] + [(i, False) for i in order]:
        if boxes[index] is not None:
            continue
        word, best = words[index], None
        for row, taken in zip(rows, used, strict=True):
            for start, stop in _free_runs(taken):
                text = "".join(char for char, _ in row[start:stop]).lower()
                distance, first, last = find_word(word.lower(), text)
                if best is None or distance < best[0]:
                    best = distance, row, taken, start + first, start + last
        if best is None or best[0] > (0 if exact else len(word) / 2):
            continue
        distance, row, taken, start, stop = best
        found = "".join(char for char, _ in row[start:stop])
        right = 1 - distance / len(word)
        cased = 1 - min(edit_distance(found, word), len(word)) / len(word)
        whole = found == word if strict_case else distance == 0
        scores[index] = (right + cased) / 4 + whole / 2
        boxes[index] = _around([box for _, box in row[start:stop]])
        taken[start:stop] = [True] * (stop - start)
    extra = [
        box
        for row, taken in zip(rows, used, strict=True)
        for (char, box), is_taken in zip(row, taken, strict=True)
        if char.isalnum() and not is_taken
    ]
    text = " ".join(line.text for line in lines)
    return Reading(tuple(scores), tuple(boxes), tuple(extra), text)


def _paint(area: torch.Tensor, box: Box, scale: float, margin: int) -> None:
    """Set the cells of a grid under a box to 1.

    Args:
        area: Grid of cells, changed in place.
        box: Left, top, right and bottom in pixels.
        scale: Cells per pixel.
        margin: Cells added on every side.
    """
    left, top = (max(int(np.floor(side * scale)) - margin, 0) for side in box[:2])
    right, bottom = (int(np.ceil(side * scale)) + margin for side in box[2:])
    area[top:bottom, left:right] = 1


def credit_maps(
    readings: Sequence[Reading], size: int, cells: int, margin: int = 2, extra_weight: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Say for every place of every image whether it did better than the others.

    The images of one prompt start from the same noise, so a word sits in
    about the same place in all of them. The place of a word is every cell
    where one of the images has it. There an image gets the score of the word
    minus the mean score of the group. Letters nobody asked for count against
    the image in the place where they are.

    A place is divided by the square root of its area, so the noise has the
    same strength in every place, large or small. A place that covers a tenth
    of the image, about what a word takes, keeps its scores as they are.

    Args:
        readings: Result of read_words for every image of the group.
        size: Image height and width in pixels.
        cells: Height and width of the map.
        margin: Cells added around every word.
        extra_weight: How much letters nobody asked for count.

    Returns:
        Credit per image and cell, shape [images, cells, cells], and the cells
        that belong to some text, shape [cells, cells].
    """
    scale = cells / size
    credit = torch.zeros(len(readings), cells, cells)
    text = torch.zeros(cells, cells)
    for index in range(len(readings[0].scores)):
        place = torch.zeros(cells, cells)
        for reading in readings:
            if reading.boxes[index] is not None:
                _paint(place, reading.boxes[index], scale, margin)
        if place.any():
            scores = torch.tensor([reading.scores[index] for reading in readings])
            strength = (TYPICAL_PLACE / place.mean()) ** 0.5
            credit += strength * (scores - scores.mean())[:, None, None] * place
            text = torch.maximum(text, place)
    extra = torch.zeros(len(readings), cells, cells)
    for area, reading in zip(extra, readings, strict=True):
        for box in reading.extra:
            _paint(area, box, scale, margin=1)
    where = extra.amax(dim=0)
    if where.any():
        strength = (TYPICAL_PLACE / where.mean()) ** 0.5
        credit -= extra_weight * strength * (extra - extra.mean(dim=0))
        text = torch.maximum(text, where)
    return credit, text


def tilt_loss(
    velocity: torch.Tensor,
    base_velocity: torch.Tensor,
    images: torch.Tensor,
    credit: torch.Tensor,
    sigma: torch.Tensor,
    temperature: float | torch.Tensor,
) -> torch.Tensor:
    """Move the model towards images that did well and hold it near the base model.

    At a given noise level the velocity is a guess of the clean image. The
    first term shifts this guess, place by place, towards the images that did
    better than the others and away from those that did worse. The second one
    pulls it back to the guess of the base model.

    If the images were fair samples of everything the model can still draw
    from these latents, the two would be in balance when the chance of an
    image is that of the base model times exp(score / temperature). Images
    that differ only in the noise of one step vary several times less, so in
    training the same temperature holds the model closer to the base.

    Args:
        velocity: Output of the trained model for the latents all images grew
            from, shape [1, channels, height, width].
        base_velocity: Output of the base model for the same latents.
        images: Final latents of the images, shape [images, channels, height, width].
        credit: Credit of every image and cell from credit_maps.
        sigma: Noise level of the latents the images grew from.
        temperature: How much score is worth moving away from the base model,
            one number or one per cell, shape [height, width]. A high value
            keeps the model close to it.

    Returns:
        Scalar loss.
    """
    towards = (credit[:, None] * images).sum(dim=0) / (len(images) - 1)
    pull = temperature * sigma / 2 * (velocity - base_velocity) ** 2
    return (towards * velocity + pull).sum()
