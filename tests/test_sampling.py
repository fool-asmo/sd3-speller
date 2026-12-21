import numpy as np
import pytest
import torch

from sd3_speller.sampling import condition, decode, encode_prompts, predict_velocity, sample
from sd3_speller.sde import sde_step

TEXTS = ['A sign that says "Open"', 'A cup with "Tea" on it', 'A box labeled "Fresh Bread"']
GROUPS = torch.tensor([0, 1, 2])


def generators():
    return [torch.Generator("cpu").manual_seed(seed) for seed in (11, 22, 33)]


@pytest.mark.parametrize("guidance", [4.5, 1.0])
def test_without_noise_the_sampler_matches_the_pipeline(tiny_pipe, guidance):
    embeds, pooled = condition(encode_prompts(tiny_pipe, TEXTS, guidance), GROUPS)
    trajectory = sample(tiny_pipe, embeds, pooled, 4, guidance, 32, 0.0, generators())
    ours = decode(tiny_pipe, trajectory.latents[:, -1])
    theirs = tiny_pipe(
        prompt=TEXTS,
        num_inference_steps=4,
        guidance_scale=guidance,
        height=32,
        width=32,
        generator=generators(),
    ).images
    for a, b in zip(ours, theirs, strict=True):
        assert np.abs(np.asarray(a, dtype=int) - np.asarray(b, dtype=int)).max() <= 1


def test_trajectory_keeps_every_step(tiny_pipe):
    embeds, pooled = condition(encode_prompts(tiny_pipe, TEXTS, 4.5), GROUPS)
    trajectory = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.7, generators())
    assert trajectory.latents.shape == (3, 5, 4, 32, 32)
    assert trajectory.log_probs.shape == (3, 4)
    assert torch.isfinite(trajectory.log_probs).all()


def test_only_the_chosen_steps_get_noise(tiny_pipe):
    embeds, pooled = condition(encode_prompts(tiny_pipe, TEXTS, 4.5), GROUPS)
    plain = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.0, generators())
    windowed = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.7, generators(), noisy=range(1, 3))
    assert torch.equal(windowed.latents[:, :2], plain.latents[:, :2])
    assert not torch.equal(windowed.latents[:, 2], plain.latents[:, 2])
    assert torch.isfinite(windowed.log_probs).all(dim=0).tolist() == [False, True, True, False]

    sigmas = tiny_pipe.scheduler.sigmas.float()
    before = windowed.latents[:, 3]
    with torch.no_grad():
        velocity = predict_velocity(
            tiny_pipe, before, tiny_pipe.scheduler.timesteps[3], embeds, pooled, 4.5
        )
    assert torch.allclose(windowed.latents[:, 4], before + velocity * (sigmas[4] - sigmas[3]))


def test_start_generators_set_only_the_starting_latents(tiny_pipe):
    embeds, pooled = condition(encode_prompts(tiny_pipe, TEXTS, 4.5), GROUPS)
    starts = [torch.Generator("cpu").manual_seed(5) for _ in range(3)]
    shared = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.7, generators(), starts=starts)
    own = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.7, generators())
    assert torch.equal(shared.latents[0, 0], shared.latents[1, 0])
    assert torch.equal(shared.latents[0, 0], shared.latents[2, 0])
    assert not torch.equal(shared.latents[0, 0], own.latents[0, 0])
    assert not torch.equal(
        shared.latents[0, 1] - shared.latents[0, 0], own.latents[0, 1] - own.latents[0, 0]
    )
    assert torch.isfinite(shared.log_probs).all()


def test_same_seeds_give_the_same_trajectory(tiny_pipe):
    embeds, pooled = condition(encode_prompts(tiny_pipe, TEXTS, 4.5), GROUPS)
    first = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.7, generators())
    second = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.7, generators())
    assert torch.equal(first.latents, second.latents)


def test_rescoring_the_stored_steps_gives_ratio_one(tiny_pipe):
    embeds, pooled = condition(encode_prompts(tiny_pipe, TEXTS, 4.5), GROUPS)
    trajectory = sample(tiny_pipe, embeds, pooled, 4, 4.5, 32, 0.7, generators())
    tiny_pipe.scheduler.set_timesteps(4)
    sigmas = tiny_pipe.scheduler.sigmas.float()
    with torch.no_grad():
        for step, timestep in enumerate(tiny_pipe.scheduler.timesteps):
            latents = trajectory.latents[:, step]
            velocity = predict_velocity(tiny_pipe, latents, timestep, embeds, pooled, 4.5)
            _, log_prob, _, _ = sde_step(
                velocity,
                latents,
                sigmas[step],
                sigmas[step + 1],
                sigmas[1],
                0.7,
                next_sample=trajectory.latents[:, step + 1],
            )
            assert torch.equal(log_prob, trajectory.log_probs[:, step])


def test_condition_puts_the_empty_prompt_first_when_guidance_is_on(tiny_pipe):
    with_cfg = encode_prompts(tiny_pipe, TEXTS, 4.5, chunk=2)
    embeds, pooled = condition(with_cfg, torch.tensor([2, 0]))
    assert embeds.shape[0] == pooled.shape[0] == 4
    assert torch.equal(embeds[:2], with_cfg["negative_embeds"].expand(2, -1, -1))
    assert torch.equal(embeds[2:], with_cfg["embeds"][[2, 0]])

    without = encode_prompts(tiny_pipe, TEXTS, 1.0)
    embeds, pooled = condition(without, torch.tensor([2, 0]))
    assert embeds.shape[0] == pooled.shape[0] == 2
    assert "negative_embeds" not in without
