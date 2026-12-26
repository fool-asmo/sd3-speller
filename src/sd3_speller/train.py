import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from diffusers import DiffusionPipeline, StableDiffusion3Pipeline
from diffusers.training_utils import cast_training_params
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image

from sd3_speller.branches import grow_branches
from sd3_speller.credit import Reading, credit_maps, read_words, tilt_loss
from sd3_speller.evaluate import score_run, summarize
from sd3_speller.generate import GenConfig, code_version, generate, load_pipeline, read_manifest
from sd3_speller.grpo import group_advantages, grpo_loss, kl_to_reference
from sd3_speller.judges import Judge, LineReader, load_judges, paddle_lines
from sd3_speller.merge import ALPHA, RANK, read_adapter
from sd3_speller.metrics import edit_distance, official_reward
from sd3_speller.prompts import LENGTH_BUCKETS, TextPrompt, build_suite, read_jsonl
from sd3_speller.sampling import (
    Trajectory,
    condition,
    decode,
    encode_prompts,
    predict_velocity,
    sample,
)
from sd3_speller.sde import sde_step

LORA_TARGETS = [
    "attn.add_k_proj",
    "attn.add_q_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "attn.to_k",
    "attn.to_out.0",
    "attn.to_q",
    "attn.to_v",
]

RewardFn = Callable[[list[Image.Image], list[TextPrompt]], list[float] | list[Reading]]


@dataclass(frozen=True)
class TrainConfig:
    """Settings of one training run.

    Defaults follow the official text-rendering config, without its EMA of the weights.

    Attributes:
        model: Hugging Face id or local path of the diffusers pipeline.
        steps: Sampling steps during training.
        train_steps: How many of the first steps are trained on.
        sde_window: With a value above 0 only this many steps in a row get the
            noise and are trained on, at a random place among the first
            train_steps, as in Flow-GRPO-Fast. 0 uses every step.
        shared_start: Give every image of a prompt the same starting latents,
            so the rewards inside a group differ only through the noise of
            the steps.
        guidance: Classifier-free guidance scale, for sampling and training.
        size: Image height and width in pixels.
        noise_level: Noise scale of the SDE sampler.
        groups: Prompts per epoch.
        lengths: Text lengths of the training prompts, in equal shares.
        group_size: Images per prompt.
        batch_size: Images per transformer call, the same for sampling and training.
        updates_per_epoch: Optimizer steps per epoch. Gradients are accumulated in between.
        learning_rate: AdamW learning rate.
        clip: The importance ratio is clipped to [1 - clip, 1 + clip].
        advantage_clip: Advantages are clipped to this absolute value.
        beta: Weight of the KL penalty to the base model. 0 turns it off.
        reward: Training reward, a key of REWARDS.
        credit: "image" is GRPO, where one reward judges the whole image.
            "word" judges every word in its own place and keeps the rest of
            the image near the base model. It draws group_size images that
            differ in the noise of one step, any of the first train_steps but
            the very first. The noise_level, clip, beta, reward and
            updates_per_epoch settings are for "image" only.
        temperature: With credit "word", how much score is worth moving away
            from the base model where the image has text.
        hold: The same for the rest of the image, where no score is given.
            A high value keeps the scene as the base model draws it.
        strict_case: With credit "word", a word in the wrong case loses the
            half of its score that is for whole words.
        extra_weight: With credit "word", how much letters nobody asked for
            count against an image.
        init_lora: Adapter file to start from. It has to have the rank and
            alpha of the settings. The model is still held near the base model
            and not near this adapter.
        finish: With credit "word", sampling steps after the one with the noise.
        lora_rank: LoRA rank.
        lora_alpha: LoRA alpha.
        epochs: Number of epochs.
        eval_every: Evaluate and save the adapter every this many epochs.
        eval_first: Evaluate before the first update too. This is the base
            model, so it can be skipped if its results are already there.
        eval_last: Evaluate after the last update too. It can be skipped if a
            larger evaluation follows.
        eval_steps: Sampling steps at evaluation, with the ODE sampler.
        seed: Base seed for prompts and noise.
    """

    model: str = "stabilityai/stable-diffusion-3.5-medium"
    steps: int = 10
    train_steps: int = 9
    sde_window: int = 0
    shared_start: bool = False
    guidance: float = 4.5
    size: int = 512
    noise_level: float = 0.7
    groups: int = 48
    lengths: tuple[str, ...] = tuple(LENGTH_BUCKETS)
    group_size: int = 24
    batch_size: int = 8
    updates_per_epoch: int = 2
    learning_rate: float = 3e-4
    clip: float = 1e-4
    advantage_clip: float = 5.0
    beta: float = 0.04
    reward: str = "official"
    credit: str = "image"
    temperature: float = 0.005
    hold: float = 0.03
    strict_case: bool = False
    extra_weight: float = 0.5
    init_lora: str | None = None
    finish: int = 4
    lora_rank: int = 32
    lora_alpha: int = 64
    epochs: int = 10
    eval_every: int = 5
    eval_first: bool = True
    eval_last: bool = True
    eval_steps: int = 20
    seed: int = 0


@dataclass
class Batch:
    """One sampled batch, kept until the update.

    Attributes:
        groups: Index of the prompt of every image, shape [batch].
        trajectory: Latents and log-probabilities of every step.
        steps: Steps to train on.
        rewards: Pending rewards of the final images.
    """

    groups: torch.Tensor
    trajectory: Trajectory
    steps: range
    rewards: Future


def add_lora(pipe: DiffusionPipeline, rank: int, alpha: int) -> list[torch.nn.Parameter]:
    """Freeze the pipeline and attach a trainable LoRA to the transformer.

    Args:
        pipe: SD3 pipeline.
        rank: LoRA rank.
        alpha: LoRA alpha.

    Returns:
        The trainable parameters, in float32.
    """
    for module in (
        pipe.transformer,
        pipe.vae,
        pipe.text_encoder,
        pipe.text_encoder_2,
        pipe.text_encoder_3,
    ):
        module.requires_grad_(False)
    pipe.transformer.add_adapter(
        LoraConfig(
            r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=LORA_TARGETS
        )
    )
    cast_training_params(pipe.transformer, dtype=torch.float32)
    return [parameter for parameter in pipe.transformer.parameters() if parameter.requires_grad]


@contextmanager
def text_encoders_on(pipe: DiffusionPipeline, device: torch.device) -> Iterator[None]:
    """Keep the text encoders on the device only inside the block.

    In half precision they take about 11 GB of SD3.5-M and are needed only to
    encode prompts, so the rest of the time they wait on the CPU.

    Args:
        pipe: SD3 pipeline.
        device: Device of the transformer.
    """
    encoders = (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3)
    for encoder in encoders:
        encoder.to(device)
    try:
        yield
    finally:
        for encoder in encoders:
            encoder.to("cpu")


def load_adapter(pipe: DiffusionPipeline, path: Path) -> None:
    """Put the weights of a saved adapter into the trainable one.

    Args:
        pipe: SD3 pipeline with the adapter.
        path: File written by save_adapter.

    Raises:
        ValueError: The file has another rank or alpha, or other layers.
    """
    tensors, saved = read_adapter(path)
    config = pipe.transformer.peft_config["default"]
    if (saved[RANK], saved[ALPHA]) != (config.r, config.lora_alpha):
        raise ValueError(f"{path} has rank {saved[RANK]} and alpha {saved[ALPHA]}")
    weights = {name.removeprefix("transformer."): tensor for name, tensor in tensors.items()}
    if weights.keys() != get_peft_model_state_dict(pipe.transformer).keys():
        raise ValueError(f"{path} is for other layers")
    set_peft_model_state_dict(pipe.transformer, weights)


def save_adapter(pipe: DiffusionPipeline, folder: Path) -> None:
    """Write the adapter in the format of diffusers' load_lora_weights.

    The LoRA config is stored in the file as well. Without it the loader takes
    alpha equal to the rank and applies the adapter at the wrong strength.

    Args:
        pipe: SD3 pipeline with the adapter.
        folder: Folder for pytorch_lora_weights.safetensors.
    """
    StableDiffusion3Pipeline.save_lora_weights(
        folder,
        transformer_lora_layers=get_peft_model_state_dict(pipe.transformer),
        transformer_lora_adapter_metadata=pipe.transformer.peft_config["default"].to_dict(),
    )


@contextmanager
def adapter_as(pipe: DiffusionPipeline, dtype: torch.dtype) -> Iterator[None]:
    """Hold the adapter weights in another precision inside the block.

    Args:
        pipe: SD3 pipeline with the adapter.
        dtype: Precision for the block. The trained weights come back after it.
    """
    parameters = [
        parameter for parameter in pipe.transformer.parameters() if parameter.requires_grad
    ]
    trained = [parameter.data for parameter in parameters]
    for parameter in parameters:
        parameter.data = parameter.data.to(dtype)
    try:
        yield
    finally:
        for parameter, data in zip(parameters, trained, strict=True):
            parameter.data = data


def adapter_size(pipe: DiffusionPipeline) -> float:
    """How far the adapter is from its start.

    Every LoRA pair has one matrix that starts at zero, so the pair changes
    nothing until training moves it.

    Args:
        pipe: SD3 pipeline with the adapter.

    Returns:
        Root mean square of the entries of those matrices.
    """
    moved = [
        parameter.detach().flatten()
        for name, parameter in pipe.transformer.named_parameters()
        if "lora_B" in name
    ]
    return torch.cat(moved).pow(2).mean().sqrt().item()


def cased_reward(target: str, ocr_text: str) -> float:
    """Official reward with half of it tied to the case.

    The official reward ignores case, so capitals for a lowercase target
    still score 1. Here half is the official reward and half is the same
    formula with the case kept.

    Args:
        target: Text the image should contain.
        ocr_text: Text read from the image.

    Returns:
        Reward from 0 to 1.

    Raises:
        ValueError: The target is empty.
    """
    official = official_reward(target, ocr_text)
    want, got = target.replace(" ", ""), ocr_text.replace(" ", "")
    cased = 1.0 if want in got else 1 - min(edit_distance(got, want), len(want)) / len(want)
    return (official + cased) / 2


REWARDS = {"official": official_reward, "cased": cased_reward}


def ocr_reward(judge: Judge, score: Callable[[str, str], float] = official_reward) -> RewardFn:
    """Build the training reward from an OCR judge.

    Args:
        judge: Function that reads the text in an image.
        score: Reward for a target and the text read from the image.

    Returns:
        A function that gives the reward for every image.
    """

    def reward(images: list[Image.Image], prompts: list[TextPrompt]) -> list[float]:
        """Score a batch of images.

        Args:
            images: Generated images.
            prompts: The prompt of every image.

        Returns:
            One reward per image.
        """
        return [
            score(prompt.target, judge(image))
            for image, prompt in zip(images, prompts, strict=True)
        ]

    return reward


def word_reward(read: LineReader, strict_case: bool = False) -> RewardFn:
    """Build the reward for learning from words.

    Args:
        read: Function that finds the lines of text in an image.
        strict_case: Passed on to read_words.

    Returns:
        A function that gives the score and the place of every word.
    """

    def reward(images: list[Image.Image], prompts: list[TextPrompt]) -> list[Reading]:
        """Read a batch of images.

        Args:
            images: Generated images.
            prompts: The prompt of every image.

        Returns:
            One reading per image.
        """
        return [
            read_words(prompt.target, read(image), strict_case)
            for image, prompt in zip(images, prompts, strict=True)
        ]

    return reward


def noise_seed(seed: int, epoch: int, prompt_id: str, index: int) -> int:
    """Seed for the starting noise of one training image.

    Args:
        seed: Base seed of the run.
        epoch: Epoch number.
        prompt_id: Id of the prompt.
        index: Position of the image inside its group.

    Returns:
        A 32-bit seed.
    """
    digest = hashlib.sha256(f"{seed}:{epoch}:{prompt_id}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def trained_steps(config: TrainConfig, epoch: int, group: int) -> range:
    """Steps of one prompt group that are trained on.

    Args:
        config: Training settings.
        epoch: Epoch number.
        group: Position of the prompt inside the epoch.

    Returns:
        The first train_steps steps, or with sde_window a block of that
        length at a place that depends on the seed, the epoch and the group.
    """
    if config.sde_window == 0:
        return range(config.train_steps)
    digest = hashlib.sha256(f"{config.seed}:{epoch}:{group}:window".encode()).digest()
    first = int.from_bytes(digest[:4], "big") % (config.train_steps - config.sde_window + 1)
    return range(first, first + config.sde_window)


def collect(
    pipe: DiffusionPipeline,
    config: TrainConfig,
    prompts: Sequence[TextPrompt],
    cache: dict[str, torch.Tensor],
    epoch: int,
    reward_fn: RewardFn,
    pool: ThreadPoolExecutor,
) -> list[Batch]:
    """Sample every group of the epoch and send the images for scoring.

    A batch takes the noise window of the group of its first image, so a
    group has one window when batch_size divides group_size.

    Args:
        pipe: SD3 pipeline with the adapter.
        config: Training settings.
        prompts: Prompts of the epoch.
        cache: Result of encode_prompts for these prompts.
        epoch: Epoch number, used for the noise seeds.
        reward_fn: Reward for a batch of images.
        pool: Thread pool that runs the reward while sampling goes on.

    Returns:
        The sampled batches with pending rewards.
    """
    device = pipe.transformer.device
    groups = torch.arange(len(prompts), device=device).repeat_interleave(config.group_size)
    batches = []
    for start in range(0, len(groups), config.batch_size):
        batch_groups = groups[start : start + config.batch_size]
        generators = [
            torch.Generator("cpu").manual_seed(
                noise_seed(
                    config.seed, epoch, prompts[group].id, (start + offset) % config.group_size
                )
            )
            for offset, group in enumerate(batch_groups.tolist())
        ]
        starts = None
        if config.shared_start:
            starts = [
                torch.Generator("cpu").manual_seed(
                    noise_seed(config.seed, epoch, prompts[group].id, config.group_size)
                )
                for group in batch_groups.tolist()
            ]
        embeds, pooled = condition(cache, batch_groups)
        steps = trained_steps(config, epoch, int(batch_groups[0]))
        trajectory = sample(
            pipe,
            embeds,
            pooled,
            config.steps,
            config.guidance,
            config.size,
            config.noise_level,
            generators,
            noisy=steps if config.sde_window else None,
            starts=starts,
        )
        images = decode(pipe, trajectory.latents[:, -1])
        rewards = pool.submit(
            reward_fn, images, [prompts[group] for group in batch_groups.tolist()]
        )
        batches.append(Batch(batch_groups, trajectory, steps, rewards))
    return batches


def score_step(
    pipe: DiffusionPipeline,
    config: TrainConfig,
    trajectory: Trajectory,
    step: int,
    embeds: torch.Tensor,
    pooled: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score one stored step under the transformer as it is now.

    The scheduler must already be set to config.steps.

    Args:
        pipe: SD3 pipeline.
        config: Training settings.
        trajectory: Sampled batch.
        step: Index of the step to score.
        embeds: Token embeddings from condition.
        pooled: Pooled embeddings from condition.

    Returns:
        Log-probability per image, the mean of the step and its noise scale.
    """
    sigmas = pipe.scheduler.sigmas.to(torch.float32)
    latents = trajectory.latents[:, step]
    velocity = predict_velocity(
        pipe, latents, pipe.scheduler.timesteps[step], embeds, pooled, config.guidance
    )
    _, log_prob, mean, std = sde_step(
        velocity,
        latents,
        sigmas[step],
        sigmas[step + 1],
        sigmas[1],
        config.noise_level,
        next_sample=trajectory.latents[:, step + 1],
    )
    return log_prob, mean, std


def take_step(
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    parameters: Sequence[torch.nn.Parameter],
) -> float:
    """Apply the accumulated gradient and clear it.

    Args:
        optimizer: Optimizer over the adapter weights.
        scaler: Gradient scaler for half precision.
        parameters: The adapter weights.

    Returns:
        Norm of the gradient before it is clipped.
    """
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0).item()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    return norm


def update(
    pipe: DiffusionPipeline,
    config: TrainConfig,
    batches: Sequence[Batch],
    cache: dict[str, torch.Tensor],
    advantages: Sequence[torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    parameters: Sequence[torch.nn.Parameter],
) -> dict[str, float]:
    """One epoch of policy updates on the sampled batches.

    Args:
        pipe: SD3 pipeline with the adapter.
        config: Training settings.
        batches: Result of collect.
        cache: Result of encode_prompts for the epoch's prompts.
        advantages: Advantage per image, one tensor per batch.
        optimizer: Optimizer over the adapter weights.
        scaler: Gradient scaler for half precision.
        parameters: The adapter weights.

    Returns:
        Mean loss terms and ratio statistics. "on_policy_error" is the largest
        distance of the ratio from 1 before the first optimizer step, and has
        to be about 0. "grad_norm" is the mean gradient norm of the optimizer
        steps before it is clipped.
    """
    pipe.scheduler.set_timesteps(config.steps, device=pipe.transformer.device)
    total = sum(len(batch.steps) for batch in batches)
    stops = {total * (k + 1) // config.updates_per_epoch for k in range(config.updates_per_epoch)}
    accumulate = max(total // config.updates_per_epoch, 1)
    loss_sum = kl_sum = clipped_sum = on_policy_error = norm_sum = 0.0
    done, stepped = 0, False

    optimizer.zero_grad()
    for index in torch.randperm(len(batches)).tolist():
        batch = batches[index]
        embeds, pooled = condition(cache, batch.groups)
        advantage = advantages[index].clamp(-config.advantage_clip, config.advantage_clip)
        for step in batch.steps:
            log_prob, mean, std = score_step(pipe, config, batch.trajectory, step, embeds, pooled)
            old_log_prob = batch.trajectory.log_probs[:, step]
            loss = grpo_loss(log_prob, old_log_prob, advantage, config.clip)
            ratio_error = (torch.exp(log_prob.detach() - old_log_prob) - 1).abs()
            if not stepped:
                on_policy_error = max(on_policy_error, ratio_error.max().item())
            clipped_sum += (ratio_error > config.clip).float().mean().item()

            if config.beta > 0:
                pipe.transformer.disable_adapters()
                with torch.no_grad():
                    _, base_mean, _ = score_step(
                        pipe, config, batch.trajectory, step, embeds, pooled
                    )
                pipe.transformer.enable_adapters()
                penalty = kl_to_reference(mean, base_mean, std)
                kl_sum += penalty.item()
                loss = loss + config.beta * penalty

            loss_sum += loss.item()
            scaler.scale(loss / accumulate).backward()
            done += 1
            if done in stops:
                norm_sum += take_step(optimizer, scaler, parameters)
                stepped = True

    return {
        "loss": loss_sum / total,
        "kl": kl_sum / total,
        "clipped": clipped_sum / total,
        "on_policy_error": on_policy_error,
        "grad_norm": norm_sum / len(stops),
    }


def learn_from_images(
    pipe: DiffusionPipeline,
    config: TrainConfig,
    prompts: Sequence[TextPrompt],
    cache: dict[str, torch.Tensor],
    epoch: int,
    reward_fn: RewardFn,
    pool: ThreadPoolExecutor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    parameters: Sequence[torch.nn.Parameter],
) -> dict:
    """One epoch of GRPO, where a reward judges the whole image.

    Args:
        pipe: SD3 pipeline with the adapter.
        config: Training settings.
        prompts: Prompts of the epoch.
        cache: Result of encode_prompts for these prompts.
        epoch: Epoch number.
        reward_fn: Reward for a batch of images.
        pool: Thread pool that runs the reward while sampling goes on.
        optimizer: Optimizer over the adapter weights.
        scaler: Gradient scaler for half precision.
        parameters: The adapter weights.

    Returns:
        What the training log says about the epoch.
    """
    device = pipe.transformer.device
    started = time.perf_counter()
    batches = collect(pipe, config, prompts, cache, epoch, reward_fn, pool)
    rewards = [torch.tensor(batch.rewards.result(), device=device) for batch in batches]
    sampled = time.perf_counter()
    advantages = group_advantages(
        torch.cat(rewards), torch.cat([batch.groups for batch in batches])
    ).split([len(batch.groups) for batch in batches])
    stats = update(pipe, config, batches, cache, advantages, optimizer, scaler, parameters)
    return {
        "reward": torch.cat(rewards).mean().item(),
        "rewards": [
            [round(reward, 4) for reward in group]
            for group in torch.cat(rewards).view(len(prompts), -1).tolist()
        ],
        "images": sum(len(batch.groups) for batch in batches),
        "sample_seconds": round(sampled - started, 1),
        "update_seconds": round(time.perf_counter() - sampled, 1),
        **stats,
    }


def learn_from_words(
    pipe: DiffusionPipeline,
    config: TrainConfig,
    prompts: Sequence[TextPrompt],
    cache: dict[str, torch.Tensor],
    epoch: int,
    reward_fn: RewardFn,
    pool: ThreadPoolExecutor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    parameters: Sequence[torch.nn.Parameter],
) -> dict:
    """One epoch where every word is judged in its own place.

    The images of a prompt share their path up to one step and part there, so
    one transformer call per prompt is enough to learn from all of them. The
    step moves on by one from prompt to prompt.

    Args:
        pipe: SD3 pipeline with the adapter.
        config: Training settings.
        prompts: Prompts of the epoch.
        cache: Result of encode_prompts for these prompts.
        epoch: Epoch number.
        reward_fn: Reading of a batch of images.
        pool: Thread pool that reads images while sampling goes on.
        optimizer: Optimizer over the adapter weights.
        scaler: Gradient scaler for half precision.
        parameters: The adapter weights.

    Returns:
        What the training log says about the epoch. "moved_text" and
        "moved_scene" are the change of the velocity against the base model,
        relative to its size, where some image has text and in the rest.
    """
    device = pipe.transformer.device
    side = config.size // pipe.vae_scale_factor
    shape = (pipe.transformer.config.in_channels, side, side)
    started = time.perf_counter()
    grown, pending = [], []
    for group, prompt in enumerate(prompts):
        generator = torch.Generator("cpu").manual_seed(noise_seed(config.seed, epoch, prompt.id, 0))
        branches = grow_branches(
            pipe,
            cache,
            group,
            torch.randn(1, *shape, generator=generator).to(device),
            torch.randn(config.group_size, *shape, generator=generator).to(device),
            step=1 + (epoch * len(prompts) + group) % (config.train_steps - 1),
            steps=config.steps,
            finish=config.finish,
            guidance=config.guidance,
            batch_size=config.batch_size,
        )
        images = [
            image
            for part in branches.final.split(config.batch_size)
            for image in decode(pipe, part)
        ]
        pending.append(pool.submit(reward_fn, images, [prompt] * len(images)))
        grown.append(branches)
    readings = [task.result() for task in pending]
    sampled = time.perf_counter()

    sigmas = pipe.scheduler.sigmas.to(torch.float32)
    losses, moved = [], {"text": [], "scene": []}
    for group, (branches, read) in enumerate(zip(grown, readings, strict=True)):
        credit, text = (
            part.to(device)
            for part in credit_maps(read, config.size, side, extra_weight=config.extra_weight)
        )
        sigma = sigmas[branches.step]
        inputs = (
            pipe,
            branches.latents,
            sigma * pipe.scheduler.config.num_train_timesteps,
            *condition(cache, torch.tensor([group], device=device)),
            config.guidance,
        )
        velocity = predict_velocity(*inputs)
        pipe.transformer.disable_adapters()
        with torch.no_grad():
            base = predict_velocity(*inputs)
        pipe.transformer.enable_adapters()
        temperature = torch.where(text > 0, config.temperature, config.hold)
        loss = tilt_loss(velocity, base, branches.final, credit, sigma, temperature)
        scaler.scale(loss / velocity.numel() ** 0.5 / len(grown)).backward()
        losses.append(loss.item())
        change, size = ((x**2).mean(dim=(0, 1)) for x in (velocity.detach() - base, base))
        for name, place in (("text", text > 0), ("scene", text == 0)):
            if place.any():
                moved[name].append((change[place].sum() / size[place].sum()).sqrt().item())
    norm = take_step(optimizer, scaler, parameters)
    words = [score for group in readings for reading in group for score in reading.scores]
    return {
        "reward": sum(words) / len(words),
        "readings": [
            {
                "id": prompt.id,
                "step": branches.step,
                "scores": [[round(score, 3) for score in reading.scores] for reading in read],
                "text": [reading.text for reading in read],
            }
            for prompt, branches, read in zip(prompts, grown, readings, strict=True)
        ],
        "images": sum(map(len, readings)),
        "sample_seconds": round(sampled - started, 1),
        "update_seconds": round(time.perf_counter() - sampled, 1),
        "loss": sum(losses) / len(losses),
        "grad_norm": norm,
        **{f"moved_{name}": sum(x) / len(x) for name, x in moved.items() if x},
    }


def evaluate_adapter(
    pipe: DiffusionPipeline,
    config: TrainConfig,
    prompts: Sequence[TextPrompt],
    run_dir: Path,
    judges: dict[str, Judge],
) -> dict[str, dict[str, float]]:
    """Generate the test prompts with the stock pipeline and score them.

    The adapter is cast to the precision of the transformer for the run, so
    nothing needs autocast: under it T5 loses the float32 layers it keeps for
    half precision and the text in the images gets worse. The folder has the
    same layout as a baseline run, so the same tools read it.

    The starting noise is the default one whatever the seed of the run is, so
    that every run is compared with the base model on the same noise.

    Args:
        pipe: SD3 pipeline with the adapter.
        config: Training settings.
        prompts: Test prompts.
        run_dir: Folder for this evaluation.
        judges: Judges to score with.

    Returns:
        Mean reward and exact match per judge.
    """
    gen = GenConfig(
        model=config.model,
        steps=config.eval_steps,
        guidance=config.guidance,
        size=config.size,
        batch_size=config.batch_size,
    )
    with adapter_as(pipe, pipe.transformer.dtype):
        generate(gen, prompts, run_dir, pipe)
    summary = summarize(read_manifest(run_dir), score_run(run_dir, judges))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {
        judge: {
            "reward": groups["all"]["official"]["mean"],
            "exact": groups["all"]["exact_match"]["mean"],
        }
        for judge, groups in summary["judges"].items()
    }


def train(
    config: TrainConfig,
    pipe: DiffusionPipeline,
    out_dir: Path,
    reward_fn: RewardFn,
    eval_prompts: Sequence[TextPrompt],
    judges: dict[str, Judge],
) -> None:
    """Fine-tune the transformer's LoRA on the rewards.

    Writes config.json, one line per epoch to train_log.jsonl, and every
    eval_every epochs, before the first update and after the last one, an
    adapter checkpoint and an evaluation folder. The text encoders are on the
    device only at these points, when the training prompts up to the next one
    are encoded too, and are left on the CPU.

    Args:
        config: Training settings.
        pipe: SD3 pipeline, already on its device.
        out_dir: Folder for logs, evaluations and adapters.
        reward_fn: Training reward for a batch of images.
        eval_prompts: Test prompts for the evaluations.
        judges: Judges for the evaluations.

    Raises:
        FileExistsError: The folder already has a training run in it.
        FloatingPointError: The loss of an epoch is not a finite number.
    """
    out_dir = Path(out_dir)
    if (out_dir / "train_log.jsonl").exists():
        raise FileExistsError(f"{out_dir} already has a training run")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps({**asdict(config), "commit": code_version()}, indent=2) + "\n", encoding="utf-8"
    )
    device = pipe.transformer.device
    torch.manual_seed(config.seed)
    parameters = add_lora(pipe, config.lora_rank, config.lora_alpha)
    if config.init_lora:
        load_adapter(pipe, Path(config.init_lora))
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(
        device.type,
        init_scale=2.0**12 if config.credit == "word" else 2.0**16,
        enabled=device.type == "cuda",
    )
    began = time.perf_counter()
    suite = build_suite(
        "train", config.groups * config.epochs, seed=config.seed, lengths=config.lengths
    )
    learn = learn_from_words if config.credit == "word" else learn_from_images
    encoded = {}

    with ThreadPoolExecutor(max_workers=1) as pool, (out_dir / "train_log.jsonl").open("a") as log:
        for epoch in range(config.epochs + 1):
            row = {"epoch": epoch}
            tag = f"{epoch:04d}"
            training = epoch < config.epochs
            if epoch % config.eval_every == 0 or not training:
                save_adapter(pipe, out_dir / "lora" / tag)
                evaluating = config.eval_first if epoch == 0 else training or config.eval_last
                with text_encoders_on(pipe, device):
                    if evaluating:
                        row["eval"] = evaluate_adapter(
                            pipe, config, eval_prompts, out_dir / "eval" / tag, judges
                        )
                    for ahead in range(epoch, min(epoch + config.eval_every, config.epochs)):
                        prompts = suite[ahead * config.groups : (ahead + 1) * config.groups]
                        cache = encode_prompts(
                            pipe, [prompt.prompt for prompt in prompts], config.guidance
                        )
                        encoded[ahead] = prompts, {key: value.cpu() for key, value in cache.items()}
            if training:
                prompts, cache = encoded.pop(epoch)
                cache = {key: value.to(device) for key, value in cache.items()}
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                row.update(
                    learn(
                        pipe,
                        config,
                        prompts,
                        cache,
                        epoch,
                        reward_fn,
                        pool,
                        optimizer,
                        scaler,
                        parameters,
                    ),
                    adapter_size=adapter_size(pipe),
                )
                row["loss_scale"] = scaler.get_scale()
            row["elapsed_seconds"] = round(time.perf_counter() - began, 1)
            if device.type == "cuda":
                row["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row))
            if training and not math.isfinite(row["loss"]):
                raise FloatingPointError(f"the loss of epoch {epoch} is {row['loss']}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run a training from the command line.

    Args:
        argv: Command-line arguments. Defaults to sys.argv.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-prompts", type=Path, required=True)
    parser.add_argument("--eval-limit", type=int, default=120, help="only the first N test prompts")
    parser.add_argument("--model", default=TrainConfig.model)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--groups", type=int, default=TrainConfig.groups)
    parser.add_argument(
        "--lengths", nargs="+", choices=tuple(LENGTH_BUCKETS), default=TrainConfig.lengths
    )
    parser.add_argument("--group-size", type=int, default=TrainConfig.group_size)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--steps", type=int, default=TrainConfig.steps)
    parser.add_argument("--train-steps", type=int, default=TrainConfig.train_steps)
    parser.add_argument("--sde-window", type=int, default=TrainConfig.sde_window)
    parser.add_argument("--shared-start", action="store_true")
    parser.add_argument("--noise-level", type=float, default=TrainConfig.noise_level)
    parser.add_argument("--clip", type=float, default=TrainConfig.clip)
    parser.add_argument("--guidance", type=float, default=TrainConfig.guidance)
    parser.add_argument("--size", type=int, default=TrainConfig.size)
    parser.add_argument("--beta", type=float, default=TrainConfig.beta)
    parser.add_argument("--reward", choices=sorted(REWARDS), default=TrainConfig.reward)
    parser.add_argument("--credit", choices=("image", "word"), default=TrainConfig.credit)
    parser.add_argument("--temperature", type=float, default=TrainConfig.temperature)
    parser.add_argument("--hold", type=float, default=TrainConfig.hold)
    parser.add_argument("--strict-case", action="store_true")
    parser.add_argument("--extra-weight", type=float, default=TrainConfig.extra_weight)
    parser.add_argument("--init-lora", help="adapter file to start from")
    parser.add_argument("--lora-rank", type=int, default=TrainConfig.lora_rank)
    parser.add_argument("--lora-alpha", type=int, default=TrainConfig.lora_alpha)
    parser.add_argument("--finish", type=int, default=TrainConfig.finish)
    parser.add_argument("--learning-rate", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--updates-per-epoch", type=int, default=TrainConfig.updates_per_epoch)
    parser.add_argument("--eval-every", type=int, default=TrainConfig.eval_every)
    parser.add_argument("--skip-first-eval", action="store_true")
    parser.add_argument("--skip-last-eval", action="store_true")
    parser.add_argument("--eval-steps", type=int, default=TrainConfig.eval_steps)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--device", help="cuda or cpu, default: cuda if there is one")
    args = parser.parse_args(argv)

    config = TrainConfig(
        model=args.model,
        epochs=args.epochs,
        groups=args.groups,
        lengths=tuple(args.lengths),
        group_size=args.group_size,
        batch_size=args.batch_size,
        steps=args.steps,
        train_steps=args.train_steps,
        sde_window=args.sde_window,
        shared_start=args.shared_start,
        noise_level=args.noise_level,
        clip=args.clip,
        guidance=args.guidance,
        size=args.size,
        beta=args.beta,
        reward=args.reward,
        credit=args.credit,
        temperature=args.temperature,
        hold=args.hold,
        strict_case=args.strict_case,
        extra_weight=args.extra_weight,
        init_lora=args.init_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        finish=args.finish,
        learning_rate=args.learning_rate,
        updates_per_epoch=args.updates_per_epoch,
        eval_every=args.eval_every,
        eval_first=not args.skip_first_eval,
        eval_last=not args.skip_last_eval,
        eval_steps=args.eval_steps,
        seed=args.seed,
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipe = load_pipeline(GenConfig(model=config.model), device)
    judges = load_judges(gpu=device == "cuda")
    eval_prompts = read_jsonl(args.eval_prompts)[: args.eval_limit]
    if config.credit == "word":
        reward_fn = word_reward(paddle_lines(), config.strict_case)
    else:
        reward_fn = ocr_reward(judges["paddle"], REWARDS[config.reward])
    train(config, pipe, args.out, reward_fn, eval_prompts, judges)


if __name__ == "__main__":
    main()
