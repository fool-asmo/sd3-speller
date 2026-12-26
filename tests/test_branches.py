from itertools import pairwise

import pytest
import torch

from sd3_speller.branches import finishing_levels, grow_branches, redraw_noise
from sd3_speller.sampling import condition, encode_prompts, predict_velocity


def test_redrawn_noise_repeats_the_noising_process_backwards():
    torch.manual_seed(0)
    clean, sigma, sigma_next = 3.0, torch.tensor(0.9), torch.tensor(0.7)
    first, second, fresh = torch.randn(3, 200_000)
    after = (1 - sigma_next) * clean + sigma_next * first
    ratio = (1 - sigma) / (1 - sigma_next)
    before = ratio * after + (sigma**2 - (ratio * sigma_next) ** 2).sqrt() * second

    velocity = (before - clean) / sigma
    again = redraw_noise(before, velocity, sigma, sigma_next, fresh)
    assert again.mean() == pytest.approx(after.mean().item(), abs=0.01)
    assert torch.cov(torch.stack([before, again])).flatten().tolist() == pytest.approx(
        torch.cov(torch.stack([before, after])).flatten().tolist(), abs=0.01
    )


def test_finishing_levels_end_at_zero_with_the_spacing_of_the_scheduler():
    even = finishing_levels(torch.tensor(0.8), 4, shift=1.0)
    assert even.tolist() == pytest.approx([0.8, 0.6, 0.4, 0.2, 0])
    shifted = finishing_levels(torch.tensor(0.9), 3, shift=3.0)
    times = [0.75, 0.5, 0.25, 0]
    assert shifted.tolist() == pytest.approx([3 * t / (1 + 2 * t) for t in times])


@pytest.mark.parametrize("step", [0, 2])
def test_shared_path_gives_the_same_images_as_drawing_each_alone(fresh_tiny_pipe, step):
    pipe = fresh_tiny_pipe
    pipe.scheduler = type(pipe.scheduler)(shift=3.0)
    cache = encode_prompts(pipe, ['A sign that says "red"', 'A mug with "blue"'], 4.5)
    start = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(1))
    noise = torch.randn(4, 4, 32, 32, generator=torch.Generator().manual_seed(2))
    grown = grow_branches(
        pipe, cache, 1, start, noise, step=step, steps=4, finish=2, guidance=4.5, batch_size=3
    )

    def velocity(latents, sigma):
        return predict_velocity(
            pipe, latents, sigma * 1000, *condition(cache, torch.tensor([1])), 4.5
        )

    sigmas = pipe.scheduler.sigmas
    for image, its_noise in zip(grown.final, noise, strict=True):
        latents = start
        for sigma, sigma_next in pairwise(sigmas[: step + 1]):
            latents = latents + velocity(latents, sigma) * (sigma_next - sigma)
        assert torch.allclose(latents, grown.latents, atol=1e-5)
        sigma, sigma_next = sigmas[step], sigmas[step + 1]
        latents = redraw_noise(latents, velocity(latents, sigma), sigma, sigma_next, its_noise)
        for here, there in pairwise(finishing_levels(sigma_next, 2, 3.0)):
            latents = latents + velocity(latents, here) * (there - here)
        assert torch.allclose(latents[0], image, atol=1e-4)
    assert grown.step == step
