import argparse
import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
from PIL import Image

from sd3_speller.generate import read_manifest
from sd3_speller.judges import Judge, load_judges
from sd3_speller.metrics import TextScores, score_text

METRICS = tuple(field.name for field in fields(TextScores))


def read_scores(run_dir: Path) -> list[dict]:
    """Read the scores written so far for a run.

    Args:
        run_dir: Folder of the run.

    Returns:
        One dict per image and judge. Empty if nothing has been scored yet.
    """
    path = Path(run_dir) / "scores.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def score_run(run_dir: Path, judges: dict[str, Judge]) -> list[dict]:
    """Read every image with every judge and score it against its target.

    Results are appended to scores.jsonl. Image and judge pairs already in the
    file are skipped, so an interrupted scoring can be started again.

    Args:
        run_dir: Folder written by generate, with images and manifest.jsonl.
        judges: Judge name to a function that reads text from a PIL image.

    Returns:
        All scores of the run, old and new.
    """
    run_dir = Path(run_dir)
    done = {(score["id"], score["judge"]) for score in read_scores(run_dir)}
    with (run_dir / "scores.jsonl").open("a", encoding="utf-8") as handle:
        for row in read_manifest(run_dir):
            todo = [name for name in judges if (row["id"], name) not in done]
            if not todo:
                continue
            image = Image.open(run_dir / "images" / f"{row['id']}.png").convert("RGB")
            for name in todo:
                text = judges[name](image)
                score = {
                    "id": row["id"],
                    "judge": name,
                    "read": text,
                    **asdict(score_text(row["target"], text)),
                }
                handle.write(json.dumps(score) + "\n")
            handle.flush()
    return read_scores(run_dir)


def bootstrap_ci(
    values: Sequence[float], resamples: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap interval for the mean.

    Args:
        values: The sample.
        resamples: Number of bootstrap resamples.
        seed: Seed of the random generator.

    Returns:
        Lower and upper bound.
    """
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), size=(resamples, len(data)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def paired_change(before: Sequence[float], after: Sequence[float]) -> dict[str, float]:
    """Change of a metric between two runs on the same prompts.

    The error comes from the per-prompt differences, so what the two runs
    share, the prompt and the seed, does not count as noise.

    Args:
        before: Metric per prompt in the first run.
        after: Metric per prompt in the second run, in the same order.

    Returns:
        "before" and "after" are the two means, "change" is the mean
        difference, "error" is its standard error and "z" is their ratio,
        0 when every difference is the same.

    Raises:
        ValueError: The runs have different lengths or fewer than two prompts.
    """
    if len(before) != len(after) or len(before) < 2:
        raise ValueError(f"need two runs of the same length, got {len(before)} and {len(after)}")
    first, second = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    differences = second - first
    change = float(differences.mean())
    error = float(differences.std(ddof=1) / np.sqrt(len(differences)))
    return {
        "before": float(first.mean()),
        "after": float(second.mean()),
        "change": change,
        "error": error,
        "z": change / error if error > 0 else 0.0,
    }


def summarize(
    manifest: Sequence[dict], scores: Sequence[dict], gpu_price: float | None = None
) -> dict:
    """Average every metric per judge, overall and per length and casing group.

    Args:
        manifest: Rows of manifest.jsonl.
        scores: Rows of scores.jsonl.
        gpu_price: GPU price in USD per hour. If given, the cost of generating
            1000 images is added.

    Returns:
        Nested dict: judge, group, metric, then the mean and the interval bounds.
    """
    rows = {row["id"]: row for row in manifest}
    groups = {"all": set(rows)}
    for key in ("length", "casing"):
        for row in manifest:
            groups.setdefault(f"{key}={row[key]}", set()).add(row["id"])

    summary = {"images": len(rows), "judges": {}}
    for judge in sorted({score["judge"] for score in scores}):
        by_group = {}
        for group, ids in groups.items():
            picked = [score for score in scores if score["judge"] == judge and score["id"] in ids]
            if not picked:
                continue
            stats = {"n": len(picked)}
            for metric in METRICS:
                values = [float(score[metric]) for score in picked]
                low, high = bootstrap_ci(values)
                stats[metric] = {
                    "mean": round(statistics.mean(values), 4),
                    "low": round(low, 4),
                    "high": round(high, 4),
                }
            by_group[group] = stats
        summary["judges"][judge] = by_group

    if rows:
        seconds = statistics.median(row["seconds"] for row in manifest)
        summary["seconds_per_image"] = round(seconds, 3)
        if gpu_price is not None:
            summary["usd_per_1000_images"] = round(seconds * 1000 / 3600 * gpu_price, 3)
    return summary


def print_summary(summary: dict) -> None:
    """Print the summary as one table per judge.

    Args:
        summary: Result of summarize.
    """
    for judge, by_group in summary["judges"].items():
        print(f"\n{judge}")
        print(f"  {'':<16}{'n':>5}{'official':>10}{'exact':>8}{'cer':>8}{'word acc':>10}")
        for group, stats in by_group.items():
            print(
                f"  {group:<16}{stats['n']:>5}{stats['official']['mean']:>10.3f}"
                f"{stats['exact_match']['mean']:>8.3f}{stats['char_error_rate']['mean']:>8.3f}"
                f"{stats['word_accuracy']['mean']:>10.3f}"
            )
    if "seconds_per_image" in summary:
        cost = summary.get("usd_per_1000_images")
        tail = f", ${cost} per 1000 images" if cost is not None else ""
        print(f"\n{summary['seconds_per_image']}s per image{tail}")


def main(argv: Sequence[str] | None = None) -> None:
    """Score a run from the command line and write summary.json.

    Args:
        argv: Command-line arguments. Defaults to sys.argv.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="folder written by generate")
    parser.add_argument("--judges", nargs="+", default=["paddle", "easyocr"])
    parser.add_argument("--gpu", action="store_true", help="run EasyOCR on the GPU")
    parser.add_argument("--gpu-price", type=float, help="USD per hour, to get cost per 1000 images")
    args = parser.parse_args(argv)

    scores = score_run(args.run, load_judges(args.judges, gpu=args.gpu))
    summary = summarize(read_manifest(args.run), scores, args.gpu_price)
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_summary(summary)


if __name__ == "__main__":
    main()
