import math

import torch
from diffusers.utils.torch_utils import randn_tensor


def sde_step(
    velocity: torch.Tensor,
    sample: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    sigma_max: torch.Tensor,
    noise_level: float,
    next_sample: torch.Tensor | None = None,
    generator: torch.Generator | list[torch.Generator] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One reverse step of the Flow-GRPO SDE and its log-probability.

    Same formulas as sde_step_with_logprob in the official code. With
    noise_level 0 the mean is the plain Euler step of the ODE.

    Args:
        velocity: Model output for the sample, shape [batch, ...].
        sample: Current latents.
        sigma: Current value of the noise schedule, from 1 (noise) to 0 (data).
        sigma_next: Value of the schedule after the step.
        sigma_max: Second value of the schedule. It replaces sigma in the
            denominator at sigma = 1, where the formula is not defined.
        noise_level: Scale of the injected noise.
        next_sample: Latents to score. If None, they are sampled.
        generator: Random generator for the sampled noise.

    Returns:
        The next latents, their log-probability per batch item (mean over the
        other dimensions), the mean of the step, and the noise scale before
        the time step is applied.
    """
    dt = sigma_next - sigma
    std = noise_level * torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigma_max, sigma)))
    mean = (
        sample * (1 + std**2 / (2 * sigma) * dt)
        + velocity * (1 + std**2 * (1 - sigma) / (2 * sigma)) * dt
    )
    step_std = std * torch.sqrt(-dt)
    if next_sample is None:
        noise = randn_tensor(
            sample.shape, generator=generator, device=sample.device, dtype=sample.dtype
        )
        next_sample = mean + step_std * noise
    log_prob = (
        -((next_sample.detach() - mean) ** 2) / (2 * step_std**2)
        - torch.log(step_std)
        - 0.5 * math.log(2 * math.pi)
    )
    return next_sample, log_prob.mean(dim=tuple(range(1, log_prob.ndim))), mean, std
