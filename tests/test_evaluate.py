from types import SimpleNamespace

import pytest
from PIL import Image

from sd3_speller.evaluate import (
    METRICS,
    bootstrap_ci,
    paired_change,
    read_scores,
    score_run,
    summarize,
)
from sd3_speller.generate import GenConfig, generate, read_manifest
from sd3_speller.prompts import build_suite


class IndexPipe:
    def __init__(self):
        self.count = 0

    def __call__(self, prompt, num_inference_steps, guidance_scale, height, width, generator):
        images = []
        for _ in prompt:
            images.append(Image.new("RGB", (width, height), (self.count, 0, 0)))
            self.count += 1
        return SimpleNamespace(images=images)


def image_index(image) -> int:
    return image.getpixel((0, 0))[0]


@pytest.fixture
def run_dir(tmp_path):
    generate(
        GenConfig(size=32, batch_size=4), build_suite("test", 18, seed=0), tmp_path, IndexPipe()
    )
    return tmp_path


def test_score_run_and_summary_with_fake_judges(run_dir):
    targets = [row["target"] for row in read_manifest(run_dir)]
    judges = {"perfect": lambda image: targets[image_index(image)], "blind": lambda image: ""}

    scores = score_run(run_dir, judges)
    assert len(scores) == 36

    summary = summarize(read_manifest(run_dir), scores, gpu_price=0.5)
    perfect_all = summary["judges"]["perfect"]["all"]
    blind_all = summary["judges"]["blind"]["all"]
    assert perfect_all["n"] == 18
    assert perfect_all["official"]["mean"] == 1.0 and perfect_all["exact_match"]["mean"] == 1.0
    assert blind_all["official"]["mean"] == 0.0 and blind_all["char_error_rate"]["mean"] == 1.0
    assert set(perfect_all) == {"n", *METRICS}

    groups = set(summary["judges"]["perfect"])
    assert {"all", "length=short", "length=medium", "length=long"} <= groups
    assert {"casing=lower", "casing=title", "casing=upper"} <= groups
    assert (
        sum(summary["judges"]["perfect"][f"length={g}"]["n"] for g in ("short", "medium", "long"))
        == 18
    )

    assert summary["images"] == 18
    assert summary["usd_per_1000_images"] == pytest.approx(
        summary["seconds_per_image"] * 1000 / 3600 * 0.5, abs=1e-3
    )


def test_scoring_continues_where_it_stopped(run_dir):
    calls = []

    def counting(image):
        calls.append(image_index(image))
        return ""

    assert len(score_run(run_dir, {"blind": counting})) == 18
    assert len(calls) == 18

    assert len(score_run(run_dir, {"blind": counting})) == 18
    assert len(calls) == 18
    assert len(score_run(run_dir, {"blind": counting, "other": lambda image: ""})) == 36
    assert len(calls) == 18

    lines = (run_dir / "scores.jsonl").read_text().splitlines()
    (run_dir / "scores.jsonl").write_text("\n".join(lines[:10]) + "\n")
    assert len(score_run(run_dir, {"blind": counting})) == 18
    assert len(calls) == 26
    pairs = [(score["id"], score["judge"]) for score in read_scores(run_dir)]
    assert len(pairs) == len(set(pairs))


def test_bootstrap_ci_brackets_the_mean():
    values = [0.0] * 30 + [1.0] * 70
    low, high = bootstrap_ci(values)
    assert low < 0.7 < high
    assert 0.55 < low and high < 0.85
    assert bootstrap_ci(values) == (low, high)
    assert bootstrap_ci([1.0] * 20) == (1.0, 1.0)


def test_paired_change_takes_the_error_from_the_differences():
    before = [0.0, 0.4, 0.8, 0.2]
    after = [0.1, 0.7, 0.9, 0.5]
    result = paired_change(before, after)
    assert result["before"] == pytest.approx(0.35) and result["after"] == pytest.approx(0.55)
    assert result["change"] == pytest.approx(0.2)
    assert result["error"] == pytest.approx(0.11547 / 2, abs=1e-5)
    assert result["z"] == pytest.approx(result["change"] / result["error"])
    assert paired_change(before, before)["z"] == 0.0


def test_paired_change_needs_the_same_prompts():
    with pytest.raises(ValueError):
        paired_change([0.1, 0.2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        paired_change([0.1], [0.2])
