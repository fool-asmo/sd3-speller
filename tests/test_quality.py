import json
import weakref

import pytest
import torch
from PIL import Image

from sd3_speller.prompts import TEST_TEMPLATES, build_suite
from sd3_speller.quality import (
    OBJECTS,
    SCENES,
    polygon_area,
    scene_similarity,
    score_quality,
    with_and_without_text,
)


def make_run(folder, split="test", n=10):
    (folder / "images").mkdir(parents=True)
    rows = []
    for index, prompt in enumerate(build_suite(split, n, seed=0)):
        row = {
            "id": prompt.id,
            "split": split,
            "prompt": prompt.prompt,
            "template": prompt.template,
        }
        rows.append(row)
        Image.new("RGB", (8, 8), (index, 0, 0)).save(folder / "images" / f"{prompt.id}.png")
    (folder / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def red(images):
    return torch.tensor([float(image.getpixel((0, 0))[0]) for image in images])


def fake_loaders(prompts_seen):
    def load_prompted():
        def rate(images, rows):
            prompts_seen.extend(with_and_without_text(rows))
            return {"preference": red(images).tolist(), "scene": (red(images) + 100).tolist()}

        return rate

    def load_plain():
        def rate(images, rows):
            vectors = torch.nn.functional.normalize(torch.ones(len(images), 4), dim=1)
            return {"aesthetic": (red(images) + 200).tolist(), "embedding": vectors}

        return rate

    return [load_prompted, load_plain]


def test_scores_stay_with_their_images_across_batches_and_runs(tmp_path):
    manifests = [make_run(tmp_path / name, n=n) for name, n in (("one", 10), ("two", 3))]
    prompts = []
    results = score_quality(
        [tmp_path / "one", tmp_path / "two"], fake_loaders(prompts), batch_size=4
    )
    for name, manifest, rows in zip(("one", "two"), manifests, results, strict=True):
        assert [row["id"] for row in rows] == [row["id"] for row in manifest]
        for key, first in (("preference", 0), ("scene", 100), ("aesthetic", 200)):
            assert [row[key] for row in rows] == [first + index for index in range(len(rows))]
        assert list(rows[0]) == ["id", "preference", "scene", "aesthetic", "similarity"]
        saved = (tmp_path / name / "quality.jsonl").read_text().splitlines()
        assert [json.loads(line)["id"] for line in saved] == [row["id"] for row in manifest]
    scenes = [(row["prompt"], SCENES[row["template"]]) for row in manifests[0] + manifests[1]]
    assert prompts == [text for pair in scenes for text in pair]


def test_only_one_model_is_in_memory_at_a_time(tmp_path):
    make_run(tmp_path / "run", n=2)
    alive = []

    def loader(name):
        def load():
            assert all(model() is None for model in alive)

            def rate(images, rows):
                return {name: red(images).tolist()}

            alive.append(weakref.ref(rate))
            return rate

        return load

    score_quality([tmp_path / "run"], [loader(name) for name in "abc"])
    assert len(alive) == 3


def test_scenes_and_objects_follow_the_test_templates():
    assert len(SCENES) == len(OBJECTS) == len(TEST_TEMPLATES)
    for scene, name, template in zip(SCENES, OBJECTS, TEST_TEMPLATES, strict=True):
        assert scene.split(",")[0].split()[-1].lower() in template.lower()
        assert name in scene.lower()


def test_similarity_is_taken_inside_a_scene_without_the_image_itself():
    embeds = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [1.0, 0.0]])
    assert scene_similarity(embeds, [0, 0, 0, 1]) == pytest.approx([0.3, 0.7, 0.4, 0.0])


def test_polygon_area():
    assert polygon_area([[0, 0], [4, 0], [4, 3], [0, 3]]) == pytest.approx(12)
    assert polygon_area([[2, 0], [4, 2], [2, 4], [0, 2]]) == pytest.approx(8)


def test_train_prompts_are_refused(tmp_path):
    make_run(tmp_path / "run", split="train")
    with pytest.raises(ValueError, match="test prompts"):
        score_quality([tmp_path / "run"], fake_loaders([]))


def test_blur_changes_the_images_and_the_file_name(tmp_path):
    make_run(tmp_path / "run", n=1)
    Image.linear_gradient("L").convert("RGB").save(next((tmp_path / "run/images").iterdir()))
    [sharp] = score_quality([tmp_path / "run"], fake_loaders([]))
    [blurred] = score_quality([tmp_path / "run"], fake_loaders([]), blur=8)
    assert blurred[0]["preference"] > sharp[0]["preference"]
    assert (tmp_path / "run/quality.jsonl").exists()
    assert (tmp_path / "run/quality_blur8.jsonl").exists()
