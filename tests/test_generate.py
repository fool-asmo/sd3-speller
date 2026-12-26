import json
from types import SimpleNamespace

import pytest
from PIL import Image

from sd3_speller.generate import (
    GenConfig,
    adapter_on_first_steps,
    generate,
    main,
    prompt_seed,
    read_manifest,
)
from sd3_speller.prompts import build_suite


class FakePipe:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, num_inference_steps, guidance_scale, height, width, generator):
        self.calls.append(
            {
                "prompts": prompt,
                "steps": num_inference_steps,
                "devices": [g.device.type for g in generator],
                "first_draws": [int(g.initial_seed()) for g in generator],
            }
        )
        return SimpleNamespace(images=[Image.new("RGB", (width, height), "white") for _ in prompt])


def test_prompt_seed_is_stable_and_differs_per_prompt():
    assert prompt_seed(0, "test-abc") == prompt_seed(0, "test-abc")
    assert prompt_seed(0, "test-abc") != prompt_seed(0, "test-abd")
    assert prompt_seed(0, "test-abc") != prompt_seed(1, "test-abc")


def test_generate_writes_images_and_manifest(tmp_path):
    prompts = build_suite("test", 5, seed=0)
    pipe = FakePipe()
    config = GenConfig(steps=7, size=32, batch_size=2)

    assert generate(config, prompts, tmp_path, pipe) == 5

    rows = read_manifest(tmp_path)
    assert [row["id"] for row in rows] == [prompt.id for prompt in prompts]
    assert all((tmp_path / "images" / f"{row['id']}.png").exists() for row in rows)
    assert all(row["seed"] == prompt_seed(0, row["id"]) and row["seconds"] >= 0 for row in rows)
    assert rows[0]["target"] == prompts[0].target
    assert [len(call["prompts"]) for call in pipe.calls] == [2, 2, 1]
    assert all(call["steps"] == 7 for call in pipe.calls)


def test_each_prompt_gets_its_own_cpu_generator(tmp_path):
    prompts = build_suite("test", 4, seed=0)
    pipe = FakePipe()
    generate(GenConfig(size=32, batch_size=4), prompts, tmp_path, pipe)

    (call,) = pipe.calls
    assert call["devices"] == ["cpu"] * 4
    assert call["first_draws"] == [prompt_seed(0, prompt.id) for prompt in prompts]


def test_generate_skips_what_is_already_done(tmp_path):
    prompts = build_suite("test", 6, seed=0)
    config = GenConfig(size=32, batch_size=4)
    generate(config, prompts[:4], tmp_path, FakePipe())

    pipe = FakePipe()
    assert generate(config, prompts, tmp_path, pipe) == 2
    assert [len(call["prompts"]) for call in pipe.calls] == [2]
    lines = (tmp_path / "manifest.jsonl").read_text().splitlines()
    assert len(lines) == 6 and len({json.loads(line)["id"] for line in lines}) == 6


def test_a_run_cannot_be_continued_with_another_config(tmp_path):
    prompts = build_suite("test", 4, seed=0)
    generate(GenConfig(steps=10, size=32), prompts[:2], tmp_path, FakePipe())

    with pytest.raises(ValueError, match="was started with"):
        generate(GenConfig(steps=40, size=32), prompts, tmp_path, FakePipe())
    assert len(read_manifest(tmp_path)) == 2

    assert generate(GenConfig(steps=10, size=32, batch_size=1), prompts, tmp_path, FakePipe()) == 2


def test_base_and_adapter_images_cannot_share_a_folder(tmp_path):
    prompts = build_suite("test", 4, seed=0)
    generate(GenConfig(size=32), prompts[:2], tmp_path / "base", FakePipe())
    saved = json.loads((tmp_path / "base" / "config.json").read_text())
    assert "adapter" not in saved

    with pytest.raises(ValueError, match="was started with"):
        generate(GenConfig(size=32, adapter="abc"), prompts, tmp_path / "base", FakePipe())

    generate(GenConfig(size=32, adapter="abc"), prompts[:2], tmp_path / "tuned", FakePipe())
    with pytest.raises(ValueError, match="was started with"):
        generate(GenConfig(size=32), prompts, tmp_path / "tuned", FakePipe())
    with pytest.raises(ValueError, match="was started with"):
        generate(GenConfig(size=32, adapter="abd"), prompts, tmp_path / "tuned", FakePipe())


def test_adapter_settings_are_checked(tmp_path):
    with pytest.raises(ValueError, match="at least one step"):
        adapter_on_first_steps(0)
    with pytest.raises(SystemExit):
        main(["--prompts", "none.jsonl", "--out", str(tmp_path), "--lora-scale", "0.5"])


def test_adapter_strength_is_part_of_the_config(tmp_path):
    prompts = build_suite("test", 4, seed=0)
    generate(GenConfig(size=32, adapter="abc"), prompts[:2], tmp_path, FakePipe())
    with pytest.raises(ValueError, match="was started with"):
        generate(
            GenConfig(size=32, adapter="abc", adapter_scale=0.5), prompts, tmp_path, FakePipe()
        )
