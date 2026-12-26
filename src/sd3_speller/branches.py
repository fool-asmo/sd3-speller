from dataclasses import dataclass
from itertools import pairwise

import torch
from diffusers import DiffusionPipeline

from sd3_speller.sampling import condition, predict_velocity


@dataclass
class Branches:
    """Images of one prompt that share their path up to one step.

    Attributes:
        step: The step that got new noise, different in every image.
        latents: Latents before this step, shape [1, channels, height, width].
        noise: The new noise, shape [images, channels, height, width].
        final: Latents of the finished images, same shape as noise.
    """

    step: int
    latents: torch.Tensor
    noise: torch.Tensor
    final: torch.Tensor


def redraw_noise(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Take one step and swap a part of the noise for new noise.

    The velocity splits the latents into a clean image and the noise on top.
    They are mixed again for the next noise level, with as much new noise as
    in the exact random process that turns noise into images. The amount of
    noise is the same as after a plain step.

    Args:
        latents: Latents before the step.
        velocity: Model output for them.
        sigma: Noise level before the step.
        sigma_next: Noise level after the step.
        noise: New noise, one row per image.

    Returns:
        Latents after the step, one row per image.
    """
    share = 1 - ((1 - sigma) / sigma * sigma_next / (1 - sigma_next)) ** 2
    clean = latents - sigma * velocity
    old_noise = latents + (1 - sigma) * velocity
    mixed = (1 - share) ** 0.5 * old_noise + share**0.5 * noise
    return (1 - sigma_next) * clean + sigma_next * mixed


def finishing_levels(sigma: torch.Tensor, calls: int, shift: float) -> torch.Tensor:
    """Noise levels for finishing an image in a few steps.

    The levels are spaced like those of the scheduler: evenly before its
    shift towards high noise. The scheduler itself would spend its last step
    on almost no noise.

    Args:
        sigma: Noise level of the image now.
        calls: Number of steps.
        shift: Shift of the scheduler.

    Returns:
        Noise levels from sigma to 0, shape [calls + 1].
    """
    time = sigma / (shift - (shift - 1) * sigma)
    times = time * torch.linspace(1, 0, calls + 1, device=sigma.device)
    return shift * times / (1 + (shift - 1) * times)


@torch.no_grad()
def grow_branches(
    pipe: DiffusionPipeline,
    cache: dict[str, torch.Tensor],
    group: int,
    start: torch.Tensor,
    noise: torch.Tensor,
    *,
    step: int,
    steps: int,
    finish: int,
    guidance: float,
    batch_size: int,
) -> Branches:
    """Draw images of one prompt that differ only in the noise of one step.

    The path up to this step is the same for all of them and is computed once.

    Args:
        pipe: SD3 pipeline.
        cache: Result of encode_prompts.
        group: Index of the prompt in the cache.
        start: Starting latents, shape [1, channels, height, width].
        noise: New noise for every image, shape [images, channels, height, width].
        step: The step that gets the new noise, counted from 0.
        steps: Steps of the schedule that the shared path follows.
        finish: Steps after the one with the noise.
        guidance: Guidance scale.
        batch_size: Images per transformer call.

    Returns:
        The images and what is needed to learn from them.
    """
    device = pipe.transformer.device
    pipe.scheduler.set_timesteps(steps, device=device)
    sigmas = pipe.scheduler.sigmas.to(torch.float32)
    scale = pipe.scheduler.config.num_train_timesteps

    def velocity(latents: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        groups = torch.full((len(latents),), group, device=device)
        return predict_velocity(pipe, latents, sigma * scale, *condition(cache, groups), guidance)

    latents = start
    for sigma, sigma_next in pairwise(sigmas[: step + 1]):
        latents = latents + velocity(latents, sigma) * (sigma_next - sigma)
    sigma, sigma_next = sigmas[step], sigmas[step + 1]
    parted = redraw_noise(latents, velocity(latents, sigma), sigma, sigma_next, noise)

    levels = finishing_levels(sigma_next, finish, pipe.scheduler.config.shift)
    final = []
    for images in parted.split(batch_size):
        for here, there in pairwise(levels):
            images = images + velocity(images, here) * (there - here)
        final.append(images)
    return Branches(step, latents, noise, torch.cat(final))
