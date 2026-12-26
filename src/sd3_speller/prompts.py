import argparse
import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

WORDS = tuple(
    """
    apple river candle orange window garden silver forest button castle planet rocket bridge
    market coffee dragon engine feather guitar harbor island jacket kitten lantern meadow noodle
    ocean pencil quartz rabbit saddle tunnel umbrella valley walnut yellow zipper anchor basket
    canyon desert eagle falcon glacier hammer igloo jungle kettle ladder magnet napkin oyster
    parrot quiver ribbon sunset thunder urchin violet whistle yogurt zebra almond breeze cactus
    dolphin ember fossil ginger hazel ivory jasper koala lemon maple nectar olive pepper quilt
    raven salmon tiger unity velvet willow yonder zenith acorn bamboo cherry daisy echo field
    grape honey iris jelly kiwi lotus mango north opal pearl quest rose storm tulip ultra vine
    wheat xenon yacht zesty arrow beacon cobalt dune elm flint grove heron inlet jade kelp lilac
    mist nest orbit pine quay reef slate tide umber vista wave yarn zone atlas bison cedar delta
    earth flame globe haven index joker karma lunar metro noble omega pixel quota radar sonic
    token urban vapor wagon young zonal amber bloom cloud drift epoch frost gleam heart image
    jewel knack light mirth night oasis prism quick ridge spark trail usher vivid water yield
    baker cabin diner entry ferry grain hotel juice kiosk lodge motel nurse opera plaza queen
    ranch salon tower union venue wharf bakery bistro cinema depot fresh grand happy lucky magic
    party quiet royal sunny total vital world gold blue red green open sale exit home free love
    hope time fire snow rain wind star moon bird fish tree road lake hill farm shop cafe park
    club team game book song film news east west south
    """.split()
)

TRAIN_TEMPLATES = (
    'A neon sign that says "{text}" above a diner at night',
    'A wooden signpost in a forest with the words "{text}" carved into it',
    'A chalkboard in a classroom with "{text}" written in white chalk',
    'A white t-shirt with "{text}" printed across the chest',
    'A coffee mug on a desk with "{text}" printed on its side',
    'A movie poster with the title "{text}" in bold letters',
    'A street billboard that reads "{text}" against a blue sky',
    'A handwritten sticky note on a fridge that says "{text}"',
    'A storefront window with "{text}" painted on the glass',
    'A birthday cake with "{text}" written in icing',
    'A hardcover book lying on a table with the title "{text}" on its cover',
    'A protest banner held by a crowd that reads "{text}"',
    'Graffiti on a brick wall spelling "{text}"',
    'A road sign beside a highway that says "{text}"',
    'A laptop with a sticker that reads "{text}" on its lid',
    'A cardboard box with "{text}" stamped on the side',
    'A baseball cap embroidered with "{text}"',
    'A subway station wall with a tiled sign reading "{text}"',
    'A vintage postcard with "{text}" printed along the top',
    'A glass bottle with a paper label that says "{text}"',
    'A wooden door with a brass plate engraved with "{text}"',
    'A newspaper front page with the headline "{text}"',
    'A food truck with "{text}" painted on its side',
    'A whiteboard in an office with "{text}" written in blue marker',
)

TEST_TEMPLATES = (
    'A hot air balloon with "{text}" printed on its envelope',
    'A tote bag hanging on a chair with "{text}" printed on it',
    'A theater marquee lit at dusk displaying "{text}"',
    'A skateboard deck with "{text}" painted on the underside',
    'The words "{text}" written in wet sand on a beach',
    'A bakery box tied with string and labeled "{text}"',
    'A lighthouse wall with "{text}" painted in large letters',
    'A concert ticket stub printed with "{text}"',
)

SPLITS = ("train", "test")
CASINGS = {"lower": str.lower, "title": str.capitalize, "upper": str.upper}
LENGTH_BUCKETS = {"short": (1, 1), "medium": (2, 3), "long": (4, 6)}
TEST_FRACTION = 0.2
MAX_ATTEMPTS = 1000


@dataclass(frozen=True)
class TextPrompt:
    """One text-rendering prompt.

    Attributes:
        id: Stable id built from the split and the prompt text.
        split: "train" or "test".
        prompt: Full prompt with the target in double quotes.
        target: Text the image should contain.
        template: Index of the scene template within the split.
        length: "short", "medium" or "long".
        n_words: Number of words in the target.
        casing: "lower", "title" or "upper".
        has_digit: Whether one word is replaced by a number.
    """

    id: str
    split: str
    prompt: str
    target: str
    template: int
    length: str
    n_words: int
    casing: str
    has_digit: bool


def _rng(*parts: object) -> random.Random:
    """Random generator that is the same on every run and platform.

    Args:
        *parts: Values that identify the stream, for example the seed and the split.

    Returns:
        A seeded random.Random.
    """
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def split_vocabulary(seed: int = 0) -> tuple[list[str], list[str]]:
    """Split the word list into train and test words.

    Args:
        seed: Seed of the split.

    Returns:
        Train words and test words, with no word in both.
    """
    words = sorted(WORDS)
    _rng(seed, "vocabulary").shuffle(words)
    cut = round(len(words) * (1 - TEST_FRACTION))
    return words[:cut], words[cut:]


def build_suite(
    split: str,
    n: int,
    seed: int = 0,
    digit_rate: float = 0.2,
    lengths: Sequence[str] = tuple(LENGTH_BUCKETS),
) -> list[TextPrompt]:
    """Build unique prompts for a split, balanced over length and casing.

    Args:
        split: "train" or "test". Each has its own words and scene templates.
        n: Number of prompts.
        seed: Seed of the sampling. The words are split the same way for every
            seed, so a training prompt never has a test word.
        digit_rate: Share of multi-word targets where one word is replaced by a
            number from 1 to 999.
        lengths: Text lengths to use, in equal shares.

    Returns:
        The prompts, in a fixed order.

    Raises:
        ValueError: Unknown split, negative n, or n too large to stay unique.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if n < 0:
        raise ValueError("n must be non-negative")

    train_vocabulary, test_vocabulary = split_vocabulary()
    vocabulary = train_vocabulary if split == "train" else test_vocabulary
    templates = TRAIN_TEMPLATES if split == "train" else TEST_TEMPLATES
    cells = [(length, casing) for length in lengths for casing in CASINGS]
    rng = _rng(seed, split)

    seen = set()
    suite = []
    for index in range(n):
        length, casing = cells[index % len(cells)]
        low, high = LENGTH_BUCKETS[length]
        for _ in range(MAX_ATTEMPTS):
            tokens = rng.sample(vocabulary, rng.randint(low, high))
            has_digit = len(tokens) > 1 and rng.random() < digit_rate
            if has_digit:
                tokens[rng.randrange(len(tokens))] = str(rng.randint(1, 999))
            target = " ".join(CASINGS[casing](token) for token in tokens)
            template = rng.randrange(len(templates))
            prompt = templates[template].format(text=target)
            if prompt not in seen:
                break
        else:
            raise ValueError(f"could not build {n} unique {split} prompts; lower n")
        seen.add(prompt)
        suite.append(
            TextPrompt(
                id=f"{split}-{hashlib.sha256(prompt.encode()).hexdigest()[:12]}",
                split=split,
                prompt=prompt,
                target=target,
                template=template,
                length=length,
                n_words=len(tokens),
                casing=casing,
                has_digit=has_digit,
            )
        )
    return suite


def write_jsonl(suite: Sequence[TextPrompt], path: Path) -> None:
    """Write prompts as JSON lines.

    Args:
        suite: Prompts to write.
        path: Output file. Parent folders are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in suite:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[TextPrompt]:
    """Read prompts from JSON lines.

    Args:
        path: File written by write_jsonl.

    Returns:
        The prompts.
    """
    with path.open(encoding="utf-8") as handle:
        return [TextPrompt(**json.loads(line)) for line in handle if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    """Generate a prompt file from the command line.

    Args:
        argv: Command-line arguments. Defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description="Generate the text-rendering prompt suite.")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--n", type=int, required=True, help="number of prompts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--digit-rate", type=float, default=0.2)
    parser.add_argument("--out", type=Path, required=True, help="output JSONL path")
    args = parser.parse_args(argv)

    suite = build_suite(args.split, args.n, seed=args.seed, digit_rate=args.digit_rate)
    write_jsonl(suite, args.out)
    print(f"wrote {len(suite)} {args.split} prompts to {args.out}")


if __name__ == "__main__":
    main()
