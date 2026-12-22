import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from PIL import Image

from sd3_speller.generate import GenConfig, generate, load_pipeline
from sd3_speller.prompts import build_suite
from sd3_speller.sampling import encode_prompts
from sd3_speller.train import (
    TrainConfig,
    add_lora,
    cased_reward,
    collect,
    evaluate_adapter,
    noise_seed,
    save_adapter,
    train,
    trained_steps,
)


def brightness(images, prompts):
    return [float(np.asarray(image).mean() / 255) for image in images]


def base_weights(transformer):
    return {
        name.replace(".base_layer", ""): parameter.detach().clone()
        for name, parameter in transformer.named_parameters()
        if "lora" not in name
    }


def test_noise_seed_depends_on_every_part():
    base = noise_seed(0, 1, "train-abc", 2)
    assert base == noise_seed(0, 1, "train-abc", 2)
    assert len({base, noise_seed(1, 1, "train-abc", 2), noise_seed(0, 2, "train-abc", 2)}) == 3
    assert len({base, noise_seed(0, 1, "train-abd", 2), noise_seed(0, 1, "train-abc", 3)}) == 3


@pytest.mark.parametrize(
    ("target", "ocr_text", "reward"),
    [
        ("bird", "bird", 1.0),
        ("bird", "BIRD", 0.5),
        ("Open", "a sign OPEN here", 0.5),
        ("Fresh Bread", "FreshBread", 1.0),
        ("Fresh Bread", "Fresh Bred", 0.9),
        ("bird", "", 0.0),
    ],
)
def test_cased_reward_takes_half_for_the_case(target, ocr_text, reward):
    assert cased_reward(target, ocr_text) == pytest.approx(reward)


def test_without_a_window_the_first_steps_are_trained():
    assert trained_steps(TrainConfig(steps=10, train_steps=9), epoch=3, group=5) == range(9)


def test_window_is_a_block_inside_the_trained_steps():
    config = TrainConfig(steps=10, train_steps=9, sde_window=2)
    blocks = [trained_steps(config, epoch, group) for epoch in range(5) for group in range(20)]
    assert all(len(block) == 2 and block.step == 1 for block in blocks)
    assert {block.start for block in blocks} == set(range(8))
    assert trained_steps(config, 1, 2) == trained_steps(config, 1, 2)


@pytest.mark.parametrize("shared_start", [True, False])
def test_shared_start_gives_a_prompt_one_starting_point(tiny_pipe, tiny_model, shared_start):
    config = TrainConfig(
        model=tiny_model,
        steps=4,
        train_steps=3,
        sde_window=1,
        shared_start=shared_start,
        size=32,
        groups=2,
        group_size=4,
        batch_size=2,
    )
    prompts = build_suite("train", 2, seed=0)
    cache = encode_prompts(tiny_pipe, [prompt.prompt for prompt in prompts], config.guidance)
    with ThreadPoolExecutor(max_workers=1) as pool:
        batches = collect(tiny_pipe, config, prompts, cache, 0, brightness, pool)
    assert [batch.groups.tolist() for batch in batches] == [[0, 0], [0, 0], [1, 1], [1, 1]]
    assert batches[0].steps == batches[1].steps and batches[2].steps == batches[3].steps

    first = (
        torch.cat([batch.trajectory.latents[:, 0] for batch in batches]).flatten(1).view(2, 4, -1)
    )
    last = torch.cat([batch.trajectory.latents[:, -1] for batch in batches]).flatten(1)
    assert bool((first == first[:, :1]).all()) == shared_start
    assert not torch.equal(first[0, 0], first[1, 0])
    assert len({tuple(row.tolist()) for row in last}) == 8


def test_only_the_adapter_is_trainable(fresh_tiny_pipe):
    parameters = add_lora(fresh_tiny_pipe, rank=4, alpha=8)
    trainable = [
        name for name, p in fresh_tiny_pipe.transformer.named_parameters() if p.requires_grad
    ]
    assert trainable and all("lora" in name for name in trainable)
    assert len(parameters) == len(trainable)
    assert all(p.dtype == torch.float32 for p in parameters)
    assert not any(p.requires_grad for p in fresh_tiny_pipe.vae.parameters())


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_gpu)])
def test_untrained_adapter_evaluates_like_the_base_model(device, tiny_model, tmp_path):
    pipe = load_pipeline(GenConfig(model=tiny_model), device)
    prompts = build_suite("test", 4, seed=0)
    config = TrainConfig(model=tiny_model, size=32, batch_size=4, eval_steps=2)
    base = GenConfig(model=tiny_model, steps=2, guidance=config.guidance, size=32, batch_size=4)
    generate(base, prompts, tmp_path / "base", pipe)

    parameters = add_lora(pipe, rank=4, alpha=8)
    evaluate_adapter(pipe, config, prompts, tmp_path / "adapter", {"blind": lambda image: ""})
    assert all(parameter.dtype == torch.float32 for parameter in parameters)

    for prompt in prompts:
        name = f"images/{prompt.id}.png"
        assert (tmp_path / "base" / name).read_bytes() == (tmp_path / "adapter" / name).read_bytes()


def test_saved_adapter_gives_the_same_images_in_a_fresh_pipeline(
    fresh_tiny_pipe, tiny_model, tmp_path
):
    prompts = build_suite("test", 4, seed=0)
    config = TrainConfig(model=tiny_model, size=32, batch_size=4, eval_steps=2)
    gen = GenConfig(model=tiny_model, steps=2, guidance=config.guidance, size=32, batch_size=4)
    generate(gen, prompts, tmp_path / "base", fresh_tiny_pipe)

    torch.manual_seed(0)
    for parameter in add_lora(fresh_tiny_pipe, rank=4, alpha=8):
        torch.nn.init.normal_(parameter, std=0.2)
    evaluate_adapter(fresh_tiny_pipe, config, prompts, tmp_path / "memory", {})
    save_adapter(fresh_tiny_pipe, tmp_path / "lora")

    loaded = load_pipeline(gen, "cpu", tmp_path / "lora" / "pytorch_lora_weights.safetensors")
    generate(gen, prompts, tmp_path / "loaded", loaded)

    def pixels(folder):
        return np.stack(
            [
                np.asarray(Image.open(tmp_path / folder / "images" / f"{prompt.id}.png"), dtype=int)
                for prompt in prompts
            ]
        )

    assert np.abs(pixels("memory") - pixels("base")).max() > 5
    assert np.array_equal(pixels("memory"), pixels("loaded"))


@pytest.mark.parametrize("sde_window", [0, 1])
def test_training_run_writes_logs_evaluations_and_adapters(
    fresh_tiny_pipe, tiny_model, tmp_path, sde_window
):
    before = base_weights(fresh_tiny_pipe.transformer)
    config = TrainConfig(
        model=tiny_model,
        steps=3,
        train_steps=2,
        sde_window=sde_window,
        size=32,
        groups=2,
        group_size=4,
        batch_size=4,
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-2,
        epochs=2,
        eval_every=2,
        eval_steps=2,
    )
    train(
        config,
        fresh_tiny_pipe,
        tmp_path,
        brightness,
        build_suite("test", 4, seed=0),
        {"blind": lambda image: ""},
    )

    rows = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == [0, 1, 2]
    assert "eval" in rows[0] and "eval" not in rows[1] and "eval" in rows[2]
    assert all(row["images"] == 8 and row["on_policy_error"] == 0 for row in rows[:2])
    assert all(0 <= row["reward"] <= 1 for row in rows[:2])
    assert all([len(group) for group in row["rewards"]] == [4, 4] for row in rows[:2])
    assert all(row["grad_norm"] > 0 for row in rows[:2])
    assert 0 < rows[0]["adapter_size"] <= config.learning_rate * config.updates_per_epoch * 1.01
    assert rows[1]["adapter_size"] != rows[0]["adapter_size"]

    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["groups"] == 2 and "commit" in saved
    for tag in ("0000", "0002"):
        assert (tmp_path / "eval" / tag / "summary.json").exists()
        assert (tmp_path / "lora" / tag / "pytorch_lora_weights.safetensors").exists()

    after = base_weights(fresh_tiny_pipe.transformer)
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], value) for name, value in before.items())
    assert any(
        "lora_B" in name and parameter.abs().sum() > 0
        for name, parameter in fresh_tiny_pipe.transformer.named_parameters()
    )


def test_training_does_not_depend_on_how_often_it_is_evaluated(tiny_model, tmp_path):
    logs = []
    for eval_every in (1, 3):
        config = TrainConfig(
            model=tiny_model,
            steps=3,
            train_steps=2,
            size=32,
            groups=2,
            group_size=2,
            batch_size=2,
            lora_rank=4,
            lora_alpha=8,
            learning_rate=1e-2,
            epochs=3,
            eval_every=eval_every,
            eval_steps=2,
            seed=5,
        )
        out_dir = tmp_path / str(eval_every)
        train(
            config,
            load_pipeline(GenConfig(model=tiny_model), "cpu"),
            out_dir,
            brightness,
            build_suite("test", 2, seed=0),
            {"blind": lambda image: ""},
        )
        rows = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text().splitlines()]
        logs.append([(row["rewards"], row["loss"], row["adapter_size"]) for row in rows[:3]])
    assert logs[0] == logs[1]
    assert logs[0][0][0] != logs[0][2][0]
