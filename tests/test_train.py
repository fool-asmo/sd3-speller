import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from sd3_speller.branches import grow_branches
from sd3_speller.credit import Reading, credit_maps
from sd3_speller.generate import GenConfig, generate, load_pipeline
from sd3_speller.judges import Line
from sd3_speller.merge import read_adapter
from sd3_speller.prompts import build_suite
from sd3_speller.sampling import condition, decode, encode_prompts, predict_velocity
from sd3_speller.train import (
    TrainConfig,
    add_lora,
    cased_reward,
    collect,
    evaluate_adapter,
    learn_from_words,
    load_adapter,
    noise_seed,
    save_adapter,
    train,
    trained_steps,
    word_reward,
)


def brightness(images, prompts):
    return [float(np.asarray(image).mean() / 255) for image in images]


def bright_words(images, prompts):
    readings = []
    for image, prompt in zip(images, prompts, strict=True):
        words = prompt.target.split()
        brightness = np.asarray(image)[:16].mean() / 255
        score = float(np.clip((brightness - 0.44) * 80 + 0.5, 0, 1))
        boxes = ((0, 0, 32, 16),) * len(words)
        readings.append(Reading((score,) * len(words), boxes, (), prompt.target))
    return readings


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


@pytest.mark.parametrize("credit", ["image", "word"])
def test_training_goes_on_from_a_saved_adapter(tiny_model, tmp_path, credit):
    settings = {"size": 32, "groups": 1, "group_size": 2, "batch_size": 2, "steps": 2}
    config = TrainConfig(
        model=tiny_model, train_steps=2, lora_rank=4, lora_alpha=8, epochs=1, credit=credit,
        eval_first=False, eval_last=False, finish=1, updates_per_epoch=1, **settings,
    )  # fmt: skip
    first = load_pipeline(GenConfig(model=tiny_model), "cpu")
    for parameter in add_lora(first, rank=4, alpha=8):
        torch.nn.init.normal_(parameter, std=0.2)
    save_adapter(first, tmp_path / "start")
    start = tmp_path / "start" / "pytorch_lora_weights.safetensors"

    pipe = load_pipeline(GenConfig(model=tiny_model), "cpu")
    reward_fn = bright_words if credit == "word" else lambda images, prompts: [0.0] * len(images)
    train(replace(config, init_lora=str(start)), pipe, tmp_path / "run", reward_fn, [], {})
    saved, _ = read_adapter(tmp_path / "run" / "lora" / "0000" / start.name)
    wanted, _ = read_adapter(start)
    assert saved.keys() == wanted.keys()
    assert all(torch.equal(saved[name], value) for name, value in wanted.items())

    with pytest.raises(ValueError, match="rank 4"):
        other = load_pipeline(GenConfig(model=tiny_model), "cpu")
        add_lora(other, rank=2, alpha=8)
        load_adapter(other, start)


def test_adapter_scale_and_steps(fresh_tiny_pipe, tiny_model, tmp_path):
    prompts = build_suite("test", 4, seed=0)
    torch.manual_seed(0)
    for parameter in add_lora(fresh_tiny_pipe, rank=4, alpha=8):
        torch.nn.init.normal_(parameter, std=0.2)
    save_adapter(fresh_tiny_pipe, tmp_path / "lora")
    weights = tmp_path / "lora" / "pytorch_lora_weights.safetensors"

    def pixels(name, some=prompts, lora=weights, **settings):
        config = GenConfig(model=tiny_model, steps=3, size=32, batch_size=2, **settings)
        generate(config, some, tmp_path / name, load_pipeline(config, "cpu", lora))
        images = [Image.open(tmp_path / name / "images" / f"{prompt.id}.png") for prompt in some]
        return np.stack([np.asarray(image, dtype=int) for image in images])

    base, full = pixels("base", lora=None), pixels("full")
    assert np.abs(full - base).max() > 5
    assert np.array_equal(pixels("one", adapter_scale=1.0), full)
    assert np.abs(pixels("zero", adapter_scale=0.0) - base).max() <= 1
    assert np.array_equal(pixels("every_step", adapter_steps=3), full)

    minus, first = pixels("minus", adapter_scale=-1.0), pixels("first", adapter_steps=1)
    for changed in (minus, first):
        assert np.abs(changed - base).max() > 5 and np.abs(changed - full).max() > 5
    assert np.array_equal(pixels("second_batch", prompts[2:], adapter_steps=1), first[2:])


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


def test_training_on_words_writes_logs_and_leaves_the_base_model_alone(
    fresh_tiny_pipe, tiny_model, tmp_path
):
    before = base_weights(fresh_tiny_pipe.transformer)
    config = TrainConfig(
        model=tiny_model,
        steps=4,
        train_steps=4,
        size=32,
        groups=2,
        group_size=4,
        batch_size=4,
        lora_rank=4,
        lora_alpha=8,
        learning_rate=1e-2,
        epochs=3,
        eval_every=3,
        eval_first=False,
        eval_steps=2,
        credit="word",
        lengths=("medium", "long"),
        finish=2,
    )
    prompts = build_suite("test", 4, seed=0)
    train(config, fresh_tiny_pipe, tmp_path, bright_words, prompts, {"blind": lambda image: ""})

    rows = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert ["eval" in row for row in rows] == [False, False, False, True]
    assert not (tmp_path / "eval" / "0000").exists()
    groups = [group for row in rows[:3] for group in row["readings"]]
    assert [group["step"] for group in groups] == [1, 2, 3, 1, 2, 3]
    expected = [prompt.id for prompt in build_suite("train", 6, lengths=("medium", "long"))]
    assert [group["id"] for group in groups] == expected
    assert all(len(group["scores"]) == len(group["text"]) == 4 for group in groups)
    assert all(row["images"] == 8 and row["grad_norm"] > 0 for row in rows[:3])
    assert rows[0]["moved_text"] == rows[0]["moved_scene"] == 0
    assert rows[2]["moved_text"] > 0 and rows[2]["moved_scene"] > 0

    after = base_weights(fresh_tiny_pipe.transformer)
    assert all(torch.equal(after[name], value) for name, value in before.items())


def top_light(images, prompts):
    readings = []
    for image, prompt in zip(images, prompts, strict=True):
        words = prompt.target.split()
        score = float(np.asarray(image)[:16].mean())
        boxes = ((0, 0, 32, 16),) * len(words)
        readings.append(Reading((score,) * len(words), boxes, (), prompt.target))
    return readings


def word_setup(pipe, model, groups, **settings):
    pipe.scheduler = type(pipe.scheduler)(shift=3.0)
    torch.manual_seed(0)
    parameters = add_lora(pipe, rank=4, alpha=8)
    config = TrainConfig(model=model, size=32, groups=groups, credit="word", **settings)
    prompts = build_suite("train", groups, seed=0)
    cache = encode_prompts(pipe, [prompt.prompt for prompt in prompts], config.guidance)

    def learn(epoch, reward_fn, learning_rate, away=False):
        with ThreadPoolExecutor(max_workers=1) as pool:
            return learn_from_words(
                pipe,
                config,
                prompts,
                cache,
                epoch,
                reward_fn,
                pool,
                torch.optim.SGD(parameters, lr=learning_rate, maximize=away),
                torch.amp.GradScaler("cpu", enabled=False),
                parameters,
            )

    return parameters, config, prompts, cache, learn


def test_updates_on_words_raise_their_score(fresh_tiny_pipe, tiny_model):
    parameters, _, _, _, learn = word_setup(
        fresh_tiny_pipe, tiny_model, 1, group_size=8, batch_size=8, train_steps=5
    )
    start = [parameter.detach().clone() for parameter in parameters]
    gains = {False: [], True: []}
    for epoch in range(4):
        for away, changes in gains.items():
            before = learn(epoch, top_light, 0.3, away)
            after = learn(epoch, top_light, 0.0)
            changes.append(after["reward"] - before["reward"])
            assert before["readings"][0]["step"] == epoch + 1
            for parameter, value in zip(parameters, start, strict=True):
                parameter.data.copy_(value)
    assert np.mean(gains[False]) > 0.01
    assert np.mean(gains[True]) < -0.01


def test_update_on_words_follows_the_written_rule(fresh_tiny_pipe, tiny_pipe, tiny_model):
    parameters, config, prompts, cache, learn = word_setup(
        fresh_tiny_pipe,
        tiny_model,
        2,
        steps=5,
        train_steps=4,
        finish=2,
        group_size=4,
        batch_size=4,
        temperature=20.0,
        hold=60.0,
        seed=3,
    )
    for parameter in parameters:
        torch.nn.init.normal_(parameter, std=0.2)

    def read(images, prompts):
        top = 16 * (prompts[0].id == first)
        scores = [1000 * float(np.asarray(image)[top : top + 16].mean()) for image in images]
        return [Reading((score,), ((0, top, 24, top + 12),), (), "") for score in scores]

    first, epoch, moved = prompts[0].id, 1, {"moved_text": [], "moved_scene": []}
    for group, prompt in enumerate(prompts):
        generator = torch.Generator().manual_seed(noise_seed(3, epoch, prompt.id, 0))
        start, noise = (torch.randn(n, 4, 32, 32, generator=generator) for n in (1, 4))
        step = 3 - 2 * group
        grown = grow_branches(
            fresh_tiny_pipe,
            cache,
            group,
            start,
            noise,
            step=step,
            steps=5,
            finish=2,
            guidance=4.5,
            batch_size=4,
        )
        credit, text = credit_maps(
            read(decode(fresh_tiny_pipe, grown.final), [prompt]), size=32, cells=32
        )
        sigma = fresh_tiny_pipe.scheduler.sigmas[step]
        inputs = grown.latents, sigma * 1000, *condition(cache, torch.tensor([group])), 4.5
        velocity = predict_velocity(fresh_tiny_pipe, *inputs)
        with torch.no_grad():
            base = predict_velocity(tiny_pipe, *inputs)
        change = velocity.detach() - base
        towards = (credit[:, None] * grown.final).sum(dim=0) / 3
        pull = torch.where(text > 0, 20.0, 60.0) * sigma * change
        velocity.backward((towards + pull) / 64 / 2)
        for name, place in (("moved_text", text > 0), ("moved_scene", text == 0)):
            moved[name].append((change[..., place].norm() / base[..., place].norm()).item())
    expected = [parameter.grad.clone() for parameter in parameters]
    norm = torch.cat([gradient.flatten() for gradient in expected]).norm().item()
    before = [parameter.detach().clone() for parameter in parameters]
    for parameter in parameters:
        parameter.grad = None

    row = learn(epoch, read, 1.0)
    assert norm > 1.5 and row["grad_norm"] == pytest.approx(norm, rel=1e-3)
    for parameter, old, gradient in zip(parameters, before, expected, strict=True):
        assert torch.allclose(old - parameter, gradient / norm, atol=1e-4)
    for name, values in moved.items():
        assert row[name] == pytest.approx(np.mean(values), rel=1e-3)


def test_word_reward_reads_every_image_against_its_own_prompt():
    prompts = build_suite("train", 2, seed=0)
    images = [Image.new("L", (64, 64), shade) for shade in (0, 1)]

    def read(image):
        text = prompts[image.getpixel((0, 0))].target
        return [Line(text, ((0, 0), (60, 0), (60, 10), (0, 10)))]

    reward = word_reward(read)
    assert all(set(reading.scores) == {1} for reading in reward(images, prompts))
    assert all(min(reading.scores) < 1 for reading in reward(images, prompts[::-1]))


def test_a_folder_with_a_finished_run_is_not_reused(tiny_pipe, tmp_path):
    (tmp_path / "train_log.jsonl").write_text("{}\n")
    with pytest.raises(FileExistsError):
        train(TrainConfig(), tiny_pipe, tmp_path, brightness, [], {})


def test_training_stops_when_the_loss_is_not_a_number(fresh_tiny_pipe, tiny_model, tmp_path):
    config = TrainConfig(
        model=tiny_model,
        steps=2,
        train_steps=2,
        size=32,
        groups=1,
        group_size=2,
        batch_size=2,
        lora_rank=4,
        epochs=3,
        eval_every=3,
        eval_first=False,
        credit="word",
        temperature=float("nan"),
        finish=1,
    )
    with pytest.raises(FloatingPointError):
        train(config, fresh_tiny_pipe, tmp_path, bright_words, [], {})
    assert len((tmp_path / "train_log.jsonl").read_text().splitlines()) == 1
