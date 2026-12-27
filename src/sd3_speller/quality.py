import argparse
import json
import logging
import statistics
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFilter
from safetensors.torch import load_file
from torch import nn
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BertTokenizer,
    BlipTextConfig,
    BlipTextModel,
    BlipVisionConfig,
    BlipVisionModel,
    CLIPImageProcessor,
    CLIPModel,
    CLIPVisionConfig,
    CLIPVisionModelWithProjection,
    GroundingDinoForObjectDetection,
)

from sd3_speller.generate import read_manifest

PICKSCORE = "yuvalkirstain/PickScore_v1"
PICKSCORE_REVISION = "a4e4367c6dfa7288a00c550414478f865b875800"
AESTHETIC = "shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE"
AESTHETIC_REVISION = "684098de3856fa4678bf800efc05635de5b6cde5"
IMAGE_REWARD = "RE-N-Y/ImageReward"
IMAGE_REWARD_REVISION = "77c55421925a093f452b582e51dbc44f8f823a5b"
IMAGE_REWARD_MEAN, IMAGE_REWARD_STD = 0.16717362830052426, 1.0333394966054072
IMAGE_REWARD_NAMES = (
    ("cls_token", "embeddings.class_embedding"),
    ("pos_embed", "embeddings.position_embedding"),
    ("patch_embed.proj", "embeddings.patch_embedding"),
    ("blocks.", "encoder.layers."),
    ("attn.qkv", "self_attn.qkv"),
    ("attn.proj.", "self_attn.projection."),
    (".norm", ".layer_norm"),
)
BERT = "bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
DETECTOR = "IDEA-Research/grounding-dino-base"
DETECTOR_REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"

SCENES = (
    "A hot air balloon",
    "A tote bag hanging on a chair",
    "A theater marquee lit at dusk",
    "A skateboard deck, the underside",
    "Wet sand on a beach",
    "A bakery box tied with string",
    "A lighthouse wall",
    "A concert ticket stub",
)
OBJECTS = (
    "hot air balloon",
    "tote bag",
    "theater marquee",
    "skateboard",
    "sand",
    "box",
    "lighthouse",
    "ticket",
)


Rater = Callable[[Sequence[Image.Image], Sequence[dict]], dict[str, Sequence]]


def rating_head(weights: dict[str, torch.Tensor], prefix: str) -> nn.Sequential:
    """Small network that turns an embedding into one score.

    The aesthetic predictor and ImageReward use the same shape. Dropout has no
    weights and does nothing here, it only keeps the numbers of the layers.

    Args:
        weights: Weights of the whole model.
        prefix: What the names of the layers of this network start with.

    Returns:
        The network with its weights loaded.
    """
    head = nn.Sequential(
        nn.Linear(768, 1024),
        nn.Dropout(0.2),
        nn.Linear(1024, 128),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.Dropout(0.1),
        nn.Linear(64, 16),
        nn.Linear(16, 1),
    )
    head.load_state_dict(
        {name[len(prefix) :]: value for name, value in weights.items() if name.startswith(prefix)}
    )
    return head


def with_and_without_text(rows: Sequence[dict]) -> list[str]:
    """Two prompts per image: the full one, and only its scene.

    Args:
        rows: Manifest rows of test images.

    Returns:
        The prompts, one image after the other.
    """
    return [text for row in rows for text in (row["prompt"], SCENES[row["template"]])]


def load_preference(device: str) -> Rater:
    """Build PickScore, a CLIP model tuned on which of two images people picked.

    Args:
        device: Device to run on.

    Returns:
        A rater. "preference" uses the full prompt, so readable text counts.
        "scene" uses the prompt without the text to write.
    """
    model = CLIPModel.from_pretrained(PICKSCORE, revision=PICKSCORE_REVISION).to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(PICKSCORE, revision=PICKSCORE_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(PICKSCORE, revision=PICKSCORE_REVISION)

    @torch.no_grad()
    def rate(images: Sequence[Image.Image], rows: Sequence[dict]) -> dict[str, Sequence]:
        """Rate images against both of their prompts.

        Args:
            images: Images to rate.
            rows: Their rows in the manifest.

        Returns:
            Scores of every image, by name.
        """
        pixels = processor(images=list(images), return_tensors="pt").to(device)
        texts = with_and_without_text(rows)
        tokens = tokenizer(
            texts, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
        ).to(device)
        output = model(pixel_values=pixels["pixel_values"], **tokens)
        text_embeds = output.text_embeds.reshape(len(images), -1, output.text_embeds.shape[-1])
        cosine = torch.einsum("id,ipd->ip", output.image_embeds, text_embeds)
        full, scene = (model.logit_scale.exp() * cosine).T.tolist()
        return {"preference": full, "scene": scene}

    return rate


def load_image_reward(device: str) -> Rater:
    """Build ImageReward, a BLIP model tuned on how people ranked images.

    The network is put together from the BLIP parts of transformers, because
    the package of its authors does not work with this version.

    Args:
        device: Device to run on.

    Returns:
        A rater. "reward" and "reward_scene" are to this model what
        "preference" and "scene" are to PickScore.
    """
    weights = load_file(
        hf_hub_download(IMAGE_REWARD, "model.safetensors", revision=IMAGE_REWARD_REVISION)
    )
    seen, read = {}, {}
    for name, value in weights.items():
        if name.startswith("blip.visual_encoder."):
            name = name.removeprefix("blip.visual_encoder.")
            for old, new in IMAGE_REWARD_NAMES:
                name = name.replace(old, new)
            seen[name.replace("norm.", "post_layernorm.") if name[:5] == "norm." else name] = value
        elif name.startswith("blip.text_encoder.") and "position_ids" not in name:
            read[name.removeprefix("blip.text_encoder.")] = value
    vision = BlipVisionModel(
        BlipVisionConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            image_size=224,
            patch_size=16,
            layer_norm_eps=1e-6,
        )
    )
    reader = BlipTextModel(
        BlipTextConfig(
            vocab_size=30524,
            encoder_hidden_size=1024,
            intermediate_size=3072,
            num_attention_heads=12,
        ),
        add_pooling_layer=False,
    )
    vision.load_state_dict(seen)
    reader.load_state_dict(read)
    head = rating_head(weights, "mlp.layers.")
    vision, reader, head = (part.to(device).eval() for part in (vision, reader, head))
    processor = CLIPImageProcessor()
    tokenizer = BertTokenizer.from_pretrained(BERT, revision=BERT_REVISION)

    @torch.no_grad()
    def rate(images: Sequence[Image.Image], rows: Sequence[dict]) -> dict[str, Sequence]:
        """Rate images against both of their prompts.

        Args:
            images: Images to rate.
            rows: Their rows in the manifest.

        Returns:
            Scores of every image, by name.
        """
        pixels = processor(images=list(images), return_tensors="pt").to(device)
        texts = with_and_without_text(rows)
        tokens = tokenizer(
            texts, padding="max_length", truncation=True, max_length=35, return_tensors="pt"
        ).to(device)
        patches = vision(pixel_values=pixels["pixel_values"]).last_hidden_state
        patches = patches.repeat_interleave(2, dim=0)
        output = reader(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            encoder_hidden_states=patches,
        )
        raw = head(output.last_hidden_state[:, 0])[:, 0]
        full, scene = ((raw - IMAGE_REWARD_MEAN) / IMAGE_REWARD_STD).view(-1, 2).T.tolist()
        return {"reward": full, "reward_scene": scene}

    return rate


def load_aesthetic(device: str) -> Rater:
    """Build the LAION aesthetic predictor, which sees the image and no prompt.

    Args:
        device: Device to run on.

    Returns:
        A rater. "aesthetic" is its score and "embedding" is what it is made
        of, normalized.
    """
    config = CLIPVisionConfig.from_pretrained(AESTHETIC, revision=AESTHETIC_REVISION)
    model = CLIPVisionModelWithProjection.from_pretrained(
        AESTHETIC, revision=AESTHETIC_REVISION, config=config
    )
    model = model.to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(AESTHETIC, revision=AESTHETIC_REVISION)
    weights = load_file(
        hf_hub_download(AESTHETIC, "model.safetensors", revision=AESTHETIC_REVISION)
    )
    head = rating_head(weights, "layers.").to(device).eval()

    @torch.no_grad()
    def rate(images: Sequence[Image.Image], rows: Sequence[dict]) -> dict[str, Sequence]:
        """Rate images.

        Args:
            images: Images to rate.
            rows: Not used.

        Returns:
            Score and embedding of every image, by name.
        """
        pixels = processor(images=list(images), return_tensors="pt").to(device)
        embeds = model(pixel_values=pixels["pixel_values"]).image_embeds
        embeds = embeds / embeds.norm(dim=-1, keepdim=True)
        return {"aesthetic": head(embeds)[:, 0].tolist(), "embedding": embeds.cpu()}

    return rate


def load_detector(device: str) -> Rater:
    """Build Grounding DINO, a detector that takes the object in words.

    Args:
        device: Device to run on.

    Returns:
        A rater. "object" is how sure the detector is that the main thing of
        the scene is in the image, from 0 to 1.
    """
    processor = AutoProcessor.from_pretrained(DETECTOR, revision=DETECTOR_REVISION)
    model = GroundingDinoForObjectDetection.from_pretrained(DETECTOR, revision=DETECTOR_REVISION)
    model = model.to(device).eval()

    @torch.no_grad()
    def find(image: Image.Image, name: str) -> float:
        """Look for an object.

        Args:
            image: Image to search.
            name: The object, in lowercase words.

        Returns:
            Confidence of the best box, the mean over the words of the name.
        """
        size = {"shortest_edge": 512, "longest_edge": 512}
        inputs = processor(images=image, text=f"{name}.", size=size, return_tensors="pt")
        words = slice(1, inputs["input_ids"].shape[1] - 2)
        logits = model(**inputs.to(device)).logits[0]
        return logits.sigmoid()[:, words].mean(dim=-1).max().item()

    def rate(images: Sequence[Image.Image], rows: Sequence[dict]) -> dict[str, Sequence]:
        """Look for the main thing of the scene in every image.

        Args:
            images: Images to search.
            rows: Their rows in the manifest.

        Returns:
            Confidence for every image, by name.
        """
        names = [OBJECTS[row["template"]] for row in rows]
        return {"object": [find(image, name) for image, name in zip(images, names, strict=True)]}

    return rate


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    """Area of a polygon.

    Args:
        points: Corners in order, x and y each.

    Returns:
        The area in the units of the corners, squared.
    """
    x, y = np.asarray(points, dtype=float).T
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def load_text_area() -> Rater:
    """Build the text detector of PaddleOCR.

    Returns:
        A rater. "text_area" is the share of the image covered by text.
    """
    from paddleocr import PaddleOCR

    logging.getLogger("ppocr").setLevel(logging.ERROR)
    ocr = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False)

    def measure(image: Image.Image) -> float:
        """Measure how much of an image is text.

        Args:
            image: Image to measure.

        Returns:
            Share of the image inside the boxes the detector found.
        """
        boxes = ocr.ocr(np.array(image), det=True, rec=False, cls=False)[0]
        found = sum(polygon_area(box) for box in boxes) if boxes is not None else 0.0
        return found / (image.width * image.height)

    def rate(images: Sequence[Image.Image], rows: Sequence[dict]) -> dict[str, Sequence]:
        """Measure how much of every image is text.

        Args:
            images: Images to measure.
            rows: Not used.

        Returns:
            Share of text in every image, by name.
        """
        return {"text_area": [measure(image) for image in images]}

    return rate


def scene_similarity(embeds: torch.Tensor, scenes: Sequence[int]) -> list[float]:
    """How much each image looks like the other images of its scene.

    A model that starts drawing one picture for every prompt pushes this up.

    Args:
        embeds: Normalized embeddings, one row per image.
        scenes: Scene of each image.

    Returns:
        Mean cosine to the other images of the scene, per image. 0 for an
        image that is alone in its scene.
    """
    labels = torch.tensor(scenes)
    same = (labels[:, None] == labels[None, :]).float()
    same.fill_diagonal_(0)
    total = (embeds @ embeds.T * same).sum(dim=1)
    return (total / same.sum(dim=1).clamp(min=1)).tolist()


def score_quality(
    run_dirs: Sequence[Path],
    loaders: Sequence[Callable[[], Rater]],
    batch_size: int = 8,
    blur: int = 0,
) -> list[list[dict]]:
    """Rate every image of several runs and write a quality.jsonl for each.

    The raters take turns, so only one model is in memory at a time.

    Args:
        run_dirs: Folders written by generate from test prompts.
        loaders: Functions that build the raters, load_preference and so on.
        batch_size: Images per batch.
        blur: Radius in pixels of a blur put on every image first. It takes the
            detail away and leaves the composition. The file is then called
            quality_blur{blur}.jsonl.

    Returns:
        For every run one dict per image, with the scores of all raters. If
        there are embeddings, "similarity" takes their place, see
        scene_similarity.

    Raises:
        ValueError: A run has prompts outside the test split.
    """
    manifests = [read_manifest(run_dir) for run_dir in run_dirs]
    if any(row["split"] != "test" for manifest in manifests for row in manifest):
        raise ValueError("scene descriptions exist only for the test prompts")
    columns = [{"id": [row["id"] for row in manifest]} for manifest in manifests]
    for load in loaders:
        rate = load()
        for run_dir, manifest, scores in zip(run_dirs, manifests, columns, strict=True):
            for start in range(0, len(manifest), batch_size):
                batch = manifest[start : start + batch_size]
                paths = [Path(run_dir) / "images" / f"{row['id']}.png" for row in batch]
                images = [Image.open(path).convert("RGB") for path in paths]
                if blur:
                    images = [image.filter(ImageFilter.GaussianBlur(blur)) for image in images]
                for name, values in rate(images, batch).items():
                    scores.setdefault(name, []).extend(values)
        del rate
        torch.cuda.empty_cache()

    results = []
    for run_dir, manifest, scores in zip(run_dirs, manifests, columns, strict=True):
        embeds = scores.pop("embedding", None)
        if embeds is not None:
            scenes = [row["template"] for row in manifest]
            scores["similarity"] = scene_similarity(torch.stack(embeds), scenes)
        rows = [
            dict(zip(scores, values, strict=True)) for values in zip(*scores.values(), strict=True)
        ]
        name = f"quality_blur{blur}.jsonl" if blur else "quality.jsonl"
        with (Path(run_dir) / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                rounded = {k: v if k == "id" else round(v, 5) for k, v in row.items()}
                handle.write(json.dumps(rounded) + "\n")
        results.append(rows)
    return results


def main(argv: Sequence[str] | None = None) -> None:
    """Rate runs from the command line.

    Args:
        argv: Command-line arguments. Defaults to sys.argv.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--blur", type=int, default=0)
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = (load_preference, load_image_reward, load_aesthetic, load_detector)
    loaders = [*(partial(load, device) for load in models), load_text_area]
    for run, rows in zip(
        args.run, score_quality(args.run, loaders, args.batch_size, args.blur), strict=True
    ):
        means = {key: statistics.mean(row[key] for row in rows) for key in rows[0] if key != "id"}
        print(run, len(rows), " ".join(f"{key} {value:.3f}" for key, value in means.items()))


if __name__ == "__main__":
    main()
