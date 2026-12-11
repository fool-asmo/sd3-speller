import pytest
import torch

from sd3_speller.sde import sde_step

SIGMAS = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0])


@pytest.fixture
def state():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(3, 4, 8, 8, generator=generator), torch.randn(
        3, 4, 8, 8, generator=generator
    )


def test_without_noise_the_step_is_the_euler_step(state):
    velocity, sample = state
    next_sample, _, mean, std = sde_step(velocity, sample, SIGMAS[1], SIGMAS[2], SIGMAS[1], 0.0)
    assert torch.allclose(mean, sample + velocity * (SIGMAS[2] - SIGMAS[1]))
    assert torch.equal(next_sample, mean)
    assert std == 0


def test_log_prob_is_the_gaussian_density_averaged_over_dimensions(state):
    velocity, sample = state
    generator = torch.Generator().manual_seed(1)
    next_sample, log_prob, mean, std = sde_step(
        velocity, sample, SIGMAS[1], SIGMAS[2], SIGMAS[1], 0.7, generator=generator
    )
    normal = torch.distributions.Normal(mean, std * torch.sqrt(SIGMAS[1] - SIGMAS[2]))
    assert log_prob.shape == (3,)
    assert torch.allclose(log_prob, normal.log_prob(next_sample).mean(dim=(1, 2, 3)), atol=1e-6)


def test_scoring_a_sampled_step_gives_the_same_log_prob(state):
    velocity, sample = state
    generator = torch.Generator().manual_seed(2)
    next_sample, log_prob, _, _ = sde_step(
        velocity, sample, SIGMAS[2], SIGMAS[3], SIGMAS[1], 0.7, generator=generator
    )
    again, rescored, _, _ = sde_step(
        velocity, sample, SIGMAS[2], SIGMAS[3], SIGMAS[1], 0.7, next_sample=next_sample
    )
    assert torch.equal(again, next_sample)
    assert torch.equal(rescored, log_prob)


def test_first_step_uses_the_second_sigma_in_the_denominator(state):
    velocity, sample = state
    _, log_prob, mean, std = sde_step(velocity, sample, SIGMAS[0], SIGMAS[1], SIGMAS[1], 0.7)
    assert std == pytest.approx(0.7 * (1 / (1 - 0.8)) ** 0.5)
    assert torch.isfinite(mean).all() and torch.isfinite(log_prob).all()


def test_more_noise_spreads_the_samples_further_from_the_mean(state):
    velocity, sample = state
    spreads = []
    for noise_level in (0.3, 1.0):
        generator = torch.Generator().manual_seed(3)
        next_sample, _, mean, _ = sde_step(
            velocity, sample, SIGMAS[1], SIGMAS[2], SIGMAS[1], noise_level, generator=generator
        )
        spreads.append((next_sample - mean).std().item())
    assert spreads[1] == pytest.approx(spreads[0] * 1.0 / 0.3, rel=1e-4)
