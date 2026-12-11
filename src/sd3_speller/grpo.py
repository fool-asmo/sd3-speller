import torch


def group_advantages(rewards: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Advantage of each sample inside its prompt group.

    As in the official code with global_std on: the reward minus the mean of
    its group, divided by the std of all rewards in the epoch.

    Args:
        rewards: Reward per sample, shape [n].
        groups: Group index per sample, shape [n], values from 0 to groups - 1.

    Returns:
        Advantage per sample, shape [n].
    """
    count = int(groups.max()) + 1
    sums = torch.zeros(count, dtype=rewards.dtype, device=rewards.device)
    sizes = torch.zeros(count, dtype=rewards.dtype, device=rewards.device)
    sums.index_add_(0, groups, rewards)
    sizes.index_add_(0, groups, torch.ones_like(rewards))
    return (rewards - (sums / sizes)[groups]) / (rewards.std(correction=0) + 1e-4)


def grpo_loss(
    log_prob: torch.Tensor, old_log_prob: torch.Tensor, advantage: torch.Tensor, clip: float
) -> torch.Tensor:
    """Clipped policy-gradient loss on the importance ratio.

    Args:
        log_prob: Log-probability of the stored step under the current model.
        old_log_prob: Log-probability under the model that sampled it.
        advantage: Advantage per sample.
        clip: The ratio is clipped to [1 - clip, 1 + clip].

    Returns:
        Scalar loss.
    """
    ratio = torch.exp(log_prob - old_log_prob)
    clipped = ratio.clamp(1 - clip, 1 + clip)
    return torch.maximum(-advantage * ratio, -advantage * clipped).mean()


def kl_to_reference(
    mean: torch.Tensor, reference_mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Penalty for moving the step mean away from the frozen base model.

    Args:
        mean: Step mean under the current model, shape [batch, ...].
        reference_mean: Step mean under the base model.
        std: Noise scale of the step.

    Returns:
        Scalar penalty, the squared distance over 2 * std**2.
    """
    distance = ((mean - reference_mean) ** 2).mean(dim=tuple(range(1, mean.ndim)))
    return (distance / (2 * std**2)).mean()
