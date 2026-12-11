import pytest
import torch

from sd3_speller.grpo import group_advantages, grpo_loss, kl_to_reference


def test_advantages_are_centered_per_group_and_scaled_by_the_global_std():
    rewards = torch.tensor([0.0, 1.0, 0.5, 0.5, 0.2, 0.8])
    groups = torch.tensor([0, 0, 1, 1, 2, 2])
    advantages = group_advantages(rewards, groups)

    scale = rewards.std(correction=0) + 1e-4
    assert torch.allclose(advantages, torch.tensor([-0.5, 0.5, 0.0, 0.0, -0.3, 0.3]) / scale)
    for group in range(3):
        assert advantages[groups == group].sum().abs() < 1e-6


def test_equal_rewards_give_zero_advantages():
    advantages = group_advantages(torch.full((4,), 0.7), torch.tensor([0, 0, 1, 1]))
    assert torch.equal(advantages, torch.zeros(4))


def test_loss_at_ratio_one_is_minus_the_mean_advantage():
    log_prob = torch.tensor([-1.0, -2.0, -3.0])
    advantage = torch.tensor([1.0, -0.5, 2.0])
    assert grpo_loss(log_prob, log_prob.clone(), advantage, clip=0.1) == pytest.approx(
        -advantage.mean().item()
    )


def test_gradient_raises_log_prob_of_good_samples_and_lowers_it_for_bad_ones():
    log_prob = torch.zeros(2, requires_grad=True)
    grpo_loss(log_prob, torch.zeros(2), torch.tensor([1.0, -1.0]), clip=0.1).backward()
    assert log_prob.grad[0] < 0 < log_prob.grad[1]


def test_no_gradient_once_the_ratio_moved_past_the_clip_in_the_good_direction():
    log_prob = torch.tensor([0.5, -0.5], requires_grad=True)
    grpo_loss(log_prob, torch.zeros(2), torch.tensor([1.0, -1.0]), clip=0.1).backward()
    assert torch.equal(log_prob.grad, torch.zeros(2))


def test_gradient_stays_when_the_ratio_moved_in_the_bad_direction():
    log_prob = torch.tensor([-0.5, 0.5], requires_grad=True)
    grpo_loss(log_prob, torch.zeros(2), torch.tensor([1.0, -1.0]), clip=0.1).backward()
    assert log_prob.grad[0] < 0 < log_prob.grad[1]


def test_kl_penalty():
    mean = torch.zeros(2, 4, 8, 8)
    assert kl_to_reference(mean, mean.clone(), torch.tensor(0.5)) == 0
    shifted = torch.full_like(mean, 0.1)
    assert kl_to_reference(shifted, mean, torch.tensor(0.5)) == pytest.approx(0.01 / (2 * 0.25))
