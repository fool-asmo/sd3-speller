import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Line:
    """One line of text found in an image.

    Attributes:
        text: What was read.
        corners: The four corners in pixels, x and y each, clockwise from the
            top left of the text.
    """

    text: str
    corners: tuple[tuple[float, float], ...]


Judge = Callable[[Image.Image], str]
LineReader = Callable[[Image.Image], list[Line]]


def paddle_lines() -> LineReader:
    """Build a PaddleOCR reader that keeps the place of every line.

    Same settings as in the official Flow-GRPO code.

    Returns:
        A function that takes an image and returns the lines it read.
    """
    from paddleocr import PaddleOCR

    logging.getLogger("ppocr").setLevel(logging.ERROR)
    ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False)

    def read(image: Image.Image) -> list[Line]:
        """Read the text in an image.

        Args:
            image: Image to read.

        Returns:
            The lines found, in the order PaddleOCR gives them.
        """
        found = ocr.ocr(np.array(image), cls=False)[0] or []
        return [Line(text, tuple(map(tuple, corners))) for corners, (text, _) in found]

    return read


def paddle_judge() -> Judge:
    """Build the PaddleOCR judge, the one used for the reward.

    Returns:
        A function that takes an image and returns the text it read, the
        lines joined with spaces. Empty if nothing was found.
    """
    read = paddle_lines()
    return lambda image: " ".join(line.text for line in read(image))


def easyocr_judge(gpu: bool = False) -> Judge:
    """Build the EasyOCR judge, the second opinion never used for the reward.

    Args:
        gpu: Run the model on the GPU.

    Returns:
        A function that takes an image and returns the text it read.
    """
    import easyocr

    reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(image: Image.Image) -> str:
        """Read the text in an image.

        Args:
            image: Image to read.

        Returns:
            The pieces of text found, joined with spaces. Empty if nothing was found.
        """
        return " ".join(text for _, text, _ in reader.readtext(np.array(image)))

    return read


def load_judges(
    names: Sequence[str] = ("paddle", "easyocr"), gpu: bool = False
) -> dict[str, Judge]:
    """Build judges by name.

    Args:
        names: Any of "paddle" and "easyocr".
        gpu: Run EasyOCR on the GPU.

    Returns:
        Judge name to judge function.

    Raises:
        ValueError: A name is not known.
    """
    judges = {}
    for name in names:
        if name == "paddle":
            judges[name] = paddle_judge()
        elif name == "easyocr":
            judges[name] = easyocr_judge(gpu=gpu)
        else:
            raise ValueError(f"unknown judge: {name}")
    return judges
