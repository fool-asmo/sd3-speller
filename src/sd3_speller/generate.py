import argparse
import hashlib
import json
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import torch
from diffusers import DiffusionPipeline

from sd3_speller.prompts import TextPrompt, read_jsonl


@dataclass(frozen=True)
class GenConfig:
    """Settings of one generation run.

    Attributes:
        model: Hugging Face id or local path of the diffusers pipeline.
        steps: Number of sampling steps.
        guidance: Classifier-free guidance scale.
        size: Image height and width in pixels.
        seed: Base seed, combined with the prompt id for each image.
        batch_size: Images generated per pipeline call.
        adapter: SHA-256 of the LoRA weights loaded into the transformer,
            None for the base model.
        adapter_scale: Strength of the adapter, 1 is the trained one and
            None means 1.
        adapter_steps: The adapter works only on this many first steps and
            the base model finishes the image. None is every step.
    """

    model: str = "stabilityai/stable-diffusion-3.5-medium"
    steps: int = 40
    guidance: float = 4.5
    size: int = 512
    seed: int = 0
    batch_size: int = 4
    adapter: str | None = None
    adapter_scale: float | None = None
    adapter_steps: int | None = None


def prompt_seed(seed: int, prompt_id: str) -> int:
    """Seed for one prompt, so the image does not depend on batch order.

    Args:
        seed: Base seed of the run.
        prompt_id: Id of the prompt.

    Returns:
        A 32-bit seed.
    """
    digest = hashlib.sha256(f"{seed}:{prompt_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def load_pipeline(config: GenConfig, device: str, lora: Path | None = None) -> DiffusionPipeline:
    """Load the diffusers pipeline and move it to the device.

    Args:
        config: Run settings.
        device: "cuda" or "cpu". Half precision is used on GPU.
        lora: LoRA weights to load into the transformer. They are not
            merged: in half precision a small update would be rounded away.

    Returns:
        The pipeline, with the progress bar turned off.
    """
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = DiffusionPipeline.from_pretrained(config.model, dtype=dtype)
    if lora is not None:
        pipe.load_lora_weights(lora)
        if config.adapter_scale is not None:
            pipe.transformer.set_adapters(pipe.transformer.active_adapters(), config.adapter_scale)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def read_manifest(run_dir: Path) -> list[dict]:
    """Read manifest.jsonl of a run.

    Args:
        run_dir: Folder of the run.

    Returns:
        One dict per generated image. Empty if the run has not started.
    """
    path = Path(run_dir) / "manifest.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def check_config(config: GenConfig, out_dir: Path) -> None:
    """Save the config on the first run and check it on later ones.

    Args:
        config: Settings asked for now.
        out_dir: Folder of the run.

    Raises:
        ValueError: The folder was started with different settings. Only
            batch_size is allowed to change.
    """
    wanted = {
        key: value
        for key, value in asdict(config).items()
        if key != "batch_size" and value is not None
    }
    path = Path(out_dir) / "config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != wanted:
            raise ValueError(f"{out_dir} was started with {saved}, now asked for {wanted}")
    else:
        path.write_text(json.dumps(wanted, indent=2) + "\n", encoding="utf-8")


def adapter_on_first_steps(count: int) -> Callable[..., dict]:
    """Build a pipeline callback that switches the adapter off early.

    Args:
        count: Number of first steps the adapter works on.

    Returns:
        A function for callback_on_step_end. After the last step it switches
        the adapter on again, so the next image starts with it.

    Raises:
        ValueError: The count is below 1. Without the adapter on any step
            this is the base model.
    """
    if count < 1:
        raise ValueError(f"the adapter needs at least one step, got {count}")

    def after_step(pipe: DiffusionPipeline, step: int, timestep: torch.Tensor, _: dict) -> dict:
        """Switch the adapter after a step.

        Args:
            pipe: The running pipeline.
            step: Index of the step that has just ended.
            timestep: Timestep of that step.

        Returns:
            An empty dict: no tensors are replaced.
        """
        if step + 1 == pipe.num_timesteps:
            pipe.transformer.enable_lora()
        elif step + 1 == count:
            pipe.transformer.disable_lora()
        return {}

    return after_step


def generate(
    config: GenConfig, prompts: Sequence[TextPrompt], out_dir: Path, pipe: DiffusionPipeline
) -> int:
    """Generate one image per prompt and record it in manifest.jsonl.

    Prompts already in the manifest are skipped, so an interrupted run can be
    started again with the same settings. The starting noise comes from a CPU
    generator, so it is the same on any device.

    Args:
        config: Run settings.
        prompts: Prompts to generate.
        out_dir: Folder for images/ and manifest.jsonl.
        pipe: Text-to-image pipeline.

    Returns:
        Number of new images.

    Raises:
        ValueError: The folder was started with different settings.
    """
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    check_config(config, out_dir)
    done = {row["id"] for row in read_manifest(out_dir)}
    todo = [prompt for prompt in prompts if prompt.id not in done]
    extra = {}
    if config.adapter_steps is not None:
        extra["callback_on_step_end"] = adapter_on_first_steps(config.adapter_steps)

    with (out_dir / "manifest.jsonl").open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), config.batch_size):
            batch = todo[start : start + config.batch_size]
            seeds = [prompt_seed(config.seed, prompt.id) for prompt in batch]
            if config.adapter_steps is not None:
                pipe.transformer.enable_lora()
            began = time.perf_counter()
            images = pipe(
                prompt=[prompt.prompt for prompt in batch],
                num_inference_steps=config.steps,
                guidance_scale=config.guidance,
                height=config.size,
                width=config.size,
                generator=[torch.Generator("cpu").manual_seed(seed) for seed in seeds],
                **extra,
            ).images
            seconds = (time.perf_counter() - began) / len(batch)
            for prompt, seed, image in zip(batch, seeds, images, strict=True):
                image.save(out_dir / "images" / f"{prompt.id}.png")
                row = {**asdict(prompt), "seed": seed, "seconds": round(seconds, 4)}
                handle.write(json.dumps(row) + "\n")
            handle.flush()
    return len(todo)


def code_version() -> str | None:
    """Git commit of this checkout.

    Returns:
        The commit hash, or None outside a git checkout.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def main(argv: Sequence[str] | None = None) -> None:
    """Generate images from the command line and write run.json.

    Args:
        argv: Command-line arguments. Defaults to sys.argv.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=GenConfig.model)
    parser.add_argument("--steps", type=int, default=GenConfig.steps)
    parser.add_argument("--guidance", type=float, default=GenConfig.guidance)
    parser.add_argument("--size", type=int, default=GenConfig.size)
    parser.add_argument("--seed", type=int, default=GenConfig.seed)
    parser.add_argument("--batch-size", type=int, default=GenConfig.batch_size)
    parser.add_argument("--lora", type=Path, help="LoRA weights to load into the transformer")
    parser.add_argument("--lora-scale", type=float, help="strength of the LoRA, default: 1")
    parser.add_argument("--lora-steps", type=int, help="use the LoRA only on the first N steps")
    parser.add_argument("--limit", type=int, help="only the first N prompts")
    parser.add_argument("--device", help="cuda or cpu, default: cuda if there is one")
    args = parser.parse_args(argv)
    if args.lora is None and (args.lora_scale is not None or args.lora_steps is not None):
        parser.error("--lora-scale and --lora-steps need --lora")
    if args.lora_steps is not None and not 0 < args.lora_steps <= args.steps:
        parser.error("--lora-steps must be between 1 and --steps")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = GenConfig(
        model=args.model,
        steps=args.steps,
        guidance=args.guidance,
        size=args.size,
        seed=args.seed,
        batch_size=args.batch_size,
        adapter=hashlib.sha256(args.lora.read_bytes()).hexdigest() if args.lora else None,
        adapter_scale=args.lora_scale,
        adapter_steps=args.lora_steps,
    )
    pipe = load_pipeline(config, device, args.lora)
    on_gpu = device == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()

    began = time.perf_counter()
    new_images = generate(config, read_jsonl(args.prompts)[: args.limit], args.out, pipe)
    info = {
        "commit": code_version(),
        "device": torch.cuda.get_device_name(0) if on_gpu else "cpu",
        "torch": torch.__version__,
        "diffusers": version("diffusers"),
        "transformers": version("transformers"),
        "images": len(read_manifest(args.out)),
        "last_run": {
            "new_images": new_images,
            "batch_size": config.batch_size,
            "seconds": round(time.perf_counter() - began, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if on_gpu else None,
        },
    }
    (args.out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"{new_images} new images in {info['last_run']['seconds']}s -> {args.out}")


if __name__ == "__main__":
    main()
