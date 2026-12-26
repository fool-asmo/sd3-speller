import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

RANK, ALPHA = "transformer.r", "transformer.lora_alpha"


def read_adapter(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Read an adapter written by save_adapter.

    Args:
        path: The safetensors file.

    Returns:
        The weights and the LoRA config stored in the file.
    """
    with safe_open(path, "pt") as handle:
        config = json.loads(handle.metadata()["lora_adapter_metadata"])
        return {name: handle.get_tensor(name) for name in handle.keys()}, config


def merge_adapters(paths: Sequence[Path], weights: Sequence[float], out: Path) -> None:
    """Write one adapter that changes the model by a weighted sum of several.

    A LoRA changes a layer by up @ down. The matrices are stacked along the
    rank, so the sum is exact and the rank of the result is the sum of ranks.

    Args:
        paths: Adapters over the same layers.
        weights: Weight of every adapter.
        out: The safetensors file to write.

    Raises:
        ValueError: The number of weights is wrong, or the adapters cover
            different layers or have a different ratio of alpha to rank.
    """
    if len(paths) != len(weights) or not paths:
        raise ValueError(f"got {len(paths)} adapters and {len(weights)} weights")
    adapters = [read_adapter(path) for path in paths]
    tensors, config = adapters[0]
    for other, other_config in adapters[1:]:
        if other.keys() != tensors.keys():
            raise ValueError("the adapters cover different layers")
        if other_config[ALPHA] * config[RANK] != config[ALPHA] * other_config[RANK]:
            raise ValueError("the adapters have a different ratio of alpha to rank")

    merged = {}
    for name in tensors:
        parts = [adapter[name] for adapter, _ in adapters]
        if "lora_B" in name:
            parts = [part * weight for part, weight in zip(parts, weights, strict=True)]
            merged[name] = torch.cat(parts, dim=1)
        else:
            merged[name] = torch.cat(parts, dim=0)
    rank = sum(other[RANK] for _, other in adapters)
    config = {**config, RANK: rank, ALPHA: config[ALPHA] * rank // config[RANK]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, out, {"lora_adapter_metadata": json.dumps(config, indent=2)})


def main(argv: Sequence[str] | None = None) -> None:
    """Merge adapters from the command line.

    Args:
        argv: Command-line arguments. Defaults to sys.argv.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=float, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    merge_adapters(args.lora, args.weights, args.out)
    print(f"{len(args.lora)} adapters -> {args.out}")


if __name__ == "__main__":
    main()
