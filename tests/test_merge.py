import numpy as np
import pytest
import torch
from PIL import Image

from sd3_speller.generate import GenConfig, generate, load_pipeline
from sd3_speller.merge import merge_adapters
from sd3_speller.prompts import build_suite
from sd3_speller.train import add_lora, save_adapter


def make_adapter(pipe, folder, seed):
    torch.manual_seed(seed)
    for parameter in pipe.transformer.parameters():
        if parameter.requires_grad:
            torch.nn.init.normal_(parameter, std=0.2)
    save_adapter(pipe, folder)
    return folder / "pytorch_lora_weights.safetensors"


def test_merged_adapter_is_the_weighted_sum(fresh_tiny_pipe, tiny_model, tmp_path):
    add_lora(fresh_tiny_pipe, rank=4, alpha=8)
    first, second = (
        make_adapter(fresh_tiny_pipe, tmp_path / name, i) for i, name in enumerate("ab")
    )
    prompts = build_suite("test", 2, seed=0)
    config = GenConfig(model=tiny_model, steps=2, size=32, batch_size=2)

    def pixels(name, pipe):
        generate(config, prompts, tmp_path / name, pipe)
        images = [Image.open(tmp_path / name / "images" / f"{prompt.id}.png") for prompt in prompts]
        return np.stack([np.asarray(image, dtype=int) for image in images])

    def merged(name, paths, weights):
        merge_adapters(paths, weights, tmp_path / name / "merged.safetensors")
        return pixels(name, load_pipeline(config, "cpu", tmp_path / name / "merged.safetensors"))

    both = load_pipeline(config, "cpu")
    both.load_lora_weights(first, adapter_name="first")
    both.load_lora_weights(second, adapter_name="second")
    both.transformer.set_adapters(["first", "second"], [0.7, -0.4])
    expected = pixels("both", both)

    alone = pixels("alone", load_pipeline(config, "cpu", first))
    assert np.abs(expected - alone).max() > 5
    assert np.abs(merged("sum", [first, second], [0.7, -0.4]) - expected).max() <= 1
    assert np.abs(merged("one", [first, second], [1, 0]) - alone).max() <= 1
    assert np.abs(merged("halves", [first, first], [0.5, 0.5]) - alone).max() <= 1


def test_merge_checks_its_input(fresh_tiny_pipe, tmp_path):
    add_lora(fresh_tiny_pipe, rank=4, alpha=8)
    path = make_adapter(fresh_tiny_pipe, tmp_path / "a", 0)
    with pytest.raises(ValueError, match="1 adapters and 2 weights"):
        merge_adapters([path], [1, 2], tmp_path / "out.safetensors")
