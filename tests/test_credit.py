import pytest
import torch

from sd3_speller.credit import credit_maps, find_word, letter_boxes, read_words, tilt_loss
from sd3_speller.judges import Line


def line(text, left, top, width=None, height=20):
    """A straight line of text with letters 10 pixels wide by default."""
    right = left + (10 * len(text) if width is None else width)
    corners = ((left, top), (right, top), (right, top + height), (left, top + height))
    return Line(text, corners)


def test_letters_share_the_line_equally_and_spaces_are_dropped():
    letters = letter_boxes(line("ab c", 100, 50))
    assert [char for char, _ in letters] == ["a", "b", "c"]
    assert letters[1][1] == (110, 50, 120, 70)
    assert letters[2][1] == (130, 50, 140, 70)


def test_letters_follow_a_tilted_line():
    letters = letter_boxes(Line("ab", ((0, 0), (20, 10), (20, 30), (0, 20))))
    assert letters[0][1] == (0, 0, 10, 25)
    assert letters[1][1] == (10, 5, 20, 30)


def test_a_tall_line_is_read_from_top_to_bottom():
    letters = letter_boxes(line("ab", 0, 0, width=20, height=60))
    assert letters[0][1] == (0, 0, 20, 30)
    assert letters[1][1] == (0, 30, 20, 60)


@pytest.mark.parametrize(
    ("word", "text", "expected"),
    [
        ("river", "theriverbank", (0, 3, 8)),
        ("river", "rivr", (1, 0, 4)),
        ("river", "xxrixerxx", (1, 2, 7)),
        ("river", "", (5, 0, 0)),
    ],
)
def test_find_word(word, text, expected):
    assert find_word(word, text) == expected


def test_right_words_score_one_wherever_the_line_breaks():
    for lines in ([line("Red Apple", 0, 0)], [line("Red", 0, 0), line("Apple", 0, 40)]):
        reading = read_words("Red Apple", lines)
        assert reading.scores == (1, 1)
        assert reading.extra == ()
    assert reading.boxes[1] == (0, 40, 50, 60)


def test_words_read_without_a_space_are_told_apart():
    reading = read_words("ranch walnut", [line("ranchwalnut", 0, 0)])
    assert reading.scores == (1, 1)
    assert reading.boxes[0] == (0, 0, 50, 20)
    assert reading.boxes[1] == (50, 0, 110, 20)


def test_case_and_wrong_letters_cost_a_part_of_the_score():
    upper, typo = read_words("apple river", [line("APPLE rivxr", 0, 0)]).scores
    assert upper == pytest.approx(0.25 + 0.5)
    assert typo == pytest.approx(0.8 / 2)


def test_with_strict_case_only_the_right_case_is_a_whole_word():
    lines = [line("APPLE river", 0, 0)]
    assert read_words("apple river", lines, strict_case=True).scores == pytest.approx((0.25, 1))
    assert read_words("APPLE river", lines, strict_case=True).scores == pytest.approx((1, 1))


@pytest.mark.parametrize("target", ["river raven", "raven river", "rave raven", "raven rave"])
def test_a_missing_word_does_not_take_the_letters_of_another(target):
    reading = read_words(target, [line("raven", 0, 0)])
    found = target.split().index("raven")
    assert reading.scores[found] == 1 and reading.boxes[found] == (0, 0, 50, 20)
    assert reading.scores[1 - found] == 0 and reading.boxes[1 - found] is None


def test_a_word_with_more_than_half_of_its_letters_wrong_is_missing():
    known = read_words("river", [line("rxvex", 0, 0)])
    assert known.scores == pytest.approx((0.3,)) and known.boxes[0] is not None
    unknown = read_words("river", [line("rxvxx", 0, 0)])
    assert unknown.scores == (0,) and unknown.boxes == (None,)
    assert len(unknown.extra) == 5


def test_missing_word_has_no_place_and_stray_letters_are_extra():
    reading = read_words("apple river", [line("apple", 0, 0), line("zq!", 0, 40)])
    assert reading.scores == (1, 0)
    assert reading.boxes[1] is None
    assert reading.extra == ((0, 40, 10, 60), (10, 40, 20, 60))


def test_a_doubled_word_is_used_once():
    reading = read_words("apple", [line("apple", 0, 0), line("apple", 0, 40)])
    assert reading.scores == (1,)
    assert len(reading.extra) == 5


def test_an_image_without_text():
    reading = read_words("apple river", [])
    assert reading.scores == (0, 0)
    assert reading.boxes == (None, None)
    assert reading.text == ""


def test_credit_sits_on_the_word_that_differs():
    good = read_words("apple river", [line("apple", 0, 0), line("river", 0, 64)])
    bad = read_words("apple river", [line("apple", 0, 0)])
    credit, text = credit_maps([good, bad, bad, bad], size=128, cells=16, margin=0)
    river = torch.zeros(16, 16, dtype=torch.bool)
    river[8:11, 0:7] = True
    assert (credit[0][river] > 0).all()
    assert (credit[1:, river] < 0).all()
    assert (credit[:, ~river] == 0).all()
    assert credit.sum(dim=0).abs().max() < 1e-6
    assert text[:3, :7].all() and text[river].all()
    assert text.sum() == 2 * river.sum()


def test_a_place_reaches_beyond_the_word_on_every_side():
    readings = [read_words("river", lines) for lines in ([line("river", 40, 40)], [])]
    for margin in (0, 1, 2):
        _, text = credit_maps(readings, size=128, cells=16, margin=margin)
        rows, columns = text.nonzero(as_tuple=True)
        assert (rows.min(), rows.max()) == (5 - margin, 7 + margin)
        assert (columns.min(), columns.max()) == (5 - margin, 11 + margin)


def test_noise_is_equally_strong_in_small_and_large_places():
    good = read_words("apple river", [line("apple", 0, 0), line("river", 0, 64, 120, 60)])
    bad = read_words("apple river", [])
    credit, _ = credit_maps([good, bad], size=128, cells=16)
    energy = credit[0].pow(2)
    assert energy[:6].sum() == pytest.approx(energy[6:].sum().item())


def test_stray_letters_count_against_the_image_that_has_them():
    clean = read_words("apple", [line("apple", 0, 0)])
    messy = read_words("apple", [line("apple", 0, 0), line("zzz", 60, 90)])
    credit, _ = credit_maps([clean, messy], size=128, cells=16)
    assert credit[1].min() < 0 < credit[0].max()
    assert (credit[1] <= 0).all()
    twice, _ = credit_maps([clean, messy], size=128, cells=16, extra_weight=1)
    assert torch.allclose(twice, 2 * credit)


def test_no_text_anywhere_gives_no_credit():
    credit, text = credit_maps([read_words("apple", [])] * 4, size=128, cells=16)
    assert not credit.any() and not text.any()


def test_loss_is_balanced_where_images_follow_the_tilted_chances():
    generator = torch.Generator().manual_seed(0)
    sigma, temperature, slope = torch.tensor(0.8), 0.5, 0.3
    images = 0.7 + 0.4 * torch.randn(100_000, 1, 1, 1, generator=generator)
    credit = slope * (images - images.mean())[:, 0]
    latents = torch.full((1, 1, 1, 1), 1.0)
    base = (latents - 0.7) / sigma

    velocity = base.clone().requires_grad_()
    tilt_loss(velocity, base, images, credit, sigma, temperature).backward()
    balance = velocity.detach() - velocity.grad / (temperature * sigma)
    chances = torch.exp(slope * images / temperature)
    tilted_mean = (images * chances).sum() / chances.sum()
    assert (latents - sigma * balance).item() == pytest.approx(tilted_mean.item(), abs=2e-3)


def test_loss_without_differences_only_pulls_to_the_base_model():
    images, credit = torch.randn(4, 2, 3, 3), torch.zeros(4, 3, 3)
    base = torch.randn(1, 2, 3, 3)
    velocity = (base + 1).requires_grad_()
    temperature = torch.tensor([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.4, 0.4, 0.4]])
    tilt_loss(velocity, base, images, credit, torch.tensor(0.5), temperature).backward()
    assert torch.allclose(velocity.grad, 0.5 * temperature.expand_as(base))
