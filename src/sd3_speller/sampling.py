from collections.abc import Sequence
from dataclasses import dataclass

import torch
from diffusers import DiffusionPipeline
from PIL import Image

from sd3_speller.sde import sde_step


@dataclass
class Trajectory:
    """Sampled denoising paths of one batch.

    Attributes:
        latents: Latents before the first step and after every step,
            shape [batch, steps + 1, channels, height, width].
        log_probs: Log-probability of every step, shape [batch, steps].
            Not defined for steps taken without noise.
    """

    latents: torch.Tensor
    log_probs: torch.Tensor


@torch.no_grad()
def encode_prompts(
    pipe: DiffusionPipeline, texts: Sequence[str], guidance: float, chunk: int = 16
) -> dict[str, torch.Tensor]:
    """Encode every prompt once.

    Args:
        pipe: SD3 pipeline.
        texts: Prompt texts.
        guidance: Guidance scale. Above 1 the empty-prompt embeddings are kept too.
        chunk: Prompts per text-encoder call.

    Returns:
        Tensors "embeds" and "pooled" with one row per prompt, and
        "negative_embeds" and "negative_pooled" with one row if guidance is on.
    """
    use_cfg = guidance > 1
    embeds, pooled, cache = [], [], {}
    for start in range(0, len(texts), chunk):
        positive, negative, positive_pooled, negative_pooled = pipe.encode_prompt(
            prompt=list(texts[start : start + chunk]),
            prompt_2=None,
            prompt_3=None,
            do_classifier_free_guidance=use_cfg,
            device=pipe.transformer.device,
        )
        embeds.append(positive)
        pooled.append(positive_pooled)
        if use_cfg:
            cache = {"negative_embeds": negative[:1], "negative_pooled": negative_pooled[:1]}
    return {"embeds": torch.cat(embeds), "pooled": torch.cat(pooled), **cache}


def condition(
    cache: dict[str, torch.Tensor], groups: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the embeddings of one batch from the cache.

    Args:
        cache: Result of encode_prompts.
        groups: Index of the prompt of every image in the batch.

    Returns:
        Token embeddings and pooled embeddings in the layout predict_velocity expects.
    """
    embeds, pooled = cache["embeds"][groups], cache["pooled"][groups]
    if "negative_embeds" not in cache:
        return embeds, pooled
    count = len(groups)
    negative = cache["negative_embeds"].expand(count, -1, -1)
    negative_pooled = cache["negative_pooled"].expand(count, -1)
    return torch.cat([negative, embeds]), torch.cat([negative_pooled, pooled])


def predict_velocity(
    pipe: DiffusionPipeline,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    embeds: torch.Tensor,
    pooled: torch.Tensor,
    guidance: float,
) -> torch.Tensor:
    """Run the transformer on a batch of latents, with guidance if asked.

    Args:
        pipe: SD3 pipeline.
        latents: Latents, shape [batch, channels, height, width], float32.
        timestep: Timestep of the schedule, a scalar tensor.
        embeds: Token embeddings from condition.
        pooled: Pooled embeddings from condition.
        guidance: Guidance scale, the same one that was passed to encode_prompts.

    Returns:
        Velocity in float32, same shape as latents.
    """
    use_cfg = guidance > 1
    inputs = torch.cat([latents, latents]) if use_cfg else latents
    half = latents.device.type == "cuda"
    with torch.autocast(latents.device.type, dtype=torch.float16, enabled=half):
        output = pipe.transformer(
            hidden_states=inputs,
            timestep=timestep.expand(len(inputs)),
            encoder_hidden_states=embeds,
            pooled_projections=pooled,
            return_dict=False,
        )[0]
    output = output.float()
    if use_cfg:
        unconditional, conditional = output.chunk(2)
        return unconditional + guidance * (conditional - unconditional)
    return output


@torch.no_grad()
def sample(
    pipe: DiffusionPipeline,
    embeds: torch.Tensor,
    pooled: torch.Tensor,
    steps: int,
    guidance: float,
    size: int,
    noise_level: float,
    generators: list[torch.Generator],
    noisy: range | None = None,
    starts: list[torch.Generator] | None = None,
) -> Trajectory:
    """Sample one batch with the SDE and keep every step.

    Args:
        pipe: SD3 pipeline.
        embeds: Token embeddings from condition.
        pooled: Pooled embeddings from condition.
        steps: Number of sampling steps.
        guidance: Guidance scale.
        size: Image height and width in pixels.
        noise_level: Noise scale of the SDE. With 0 this is the ODE sampler
            and the log-probabilities are not defined.
        generators: One CPU generator per image.
        noisy: Steps that get the noise. The others are ODE steps and their
            log-probabilities are not defined. Every step by default.
        starts: One CPU generator per image for the starting latents.
            By default they come from generators too.

    Returns:
        The latents of every step and the log-probabilities.
    """
    noisy = range(steps) if noisy is None else noisy
    device = pipe.transformer.device
    pipe.scheduler.set_timesteps(steps, device=device)
    sigmas = pipe.scheduler.sigmas.to(torch.float32)
    latents = pipe.prepare_latents(
        len(generators),
        pipe.transformer.config.in_channels,
        size,
        size,
        torch.float32,
        device,
        generators if starts is None else starts,
    )
    path, log_probs = [latents], []
    for i, timestep in enumerate(pipe.scheduler.timesteps):
        velocity = predict_velocity(pipe, latents, timestep, embeds, pooled, guidance)
        latents, log_prob, _, _ = sde_step(
            velocity,
            latents,
            sigmas[i],
            sigmas[i + 1],
            sigmas[1],
            noise_level if i in noisy else 0.0,
            generator=generators,
        )
        path.append(latents)
        log_probs.append(log_prob)
    return Trajectory(torch.stack(path, dim=1), torch.stack(log_probs, dim=1))


@torch.no_grad()
def decode(pipe: DiffusionPipeline, latents: torch.Tensor) -> list[Image.Image]:
    """Turn final latents into images.

    Args:
        pipe: SD3 pipeline.
        latents: Latents after the last step, shape [batch, channels, height, width].

    Returns:
        One image per batch item.
    """
    scaled = latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    pixels = pipe.vae.decode(scaled.to(pipe.vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(pixels, output_type="pil")
