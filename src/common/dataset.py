import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..paths import FINAL_PAIRS, PROVENANCE, SAMPLES_DIR
from .io import iter_jsonl

PLACEHOLDER_INSTRUCTIONS = {"humorous"}


@dataclass(frozen=True)
class ImageRef:
    sample_id: str
    key: str
    path: Path

    @property
    def image_id(self) -> str:
        return f"{self.sample_id}/{self.key}"


def iter_samples() -> Iterator[dict]:
    samples = {}
    for pair in iter_jsonl(FINAL_PAIRS):
        sample_id, first = pair["a"].split("/")
        second = pair["b"].split("/")[1]
        sample = samples.setdefault(sample_id, {"id": sample_id, "request": pair["request"],
                                                "instruction": pair.get("instruction"), "keys": set(), "pairs": []})
        sample["keys"].update((first, second))
        sample["pairs"].append((first, second, pair["p"]))
    for sample in samples.values():
        keys = sorted(sample.pop("keys"))
        yield {**sample, "original": "original.jpg", "edits": [{"image": f"{key}.jpg"} for key in keys]}


def is_placeholder(instruction: str | None) -> bool:
    return re.sub(r"[^a-z]", "", (instruction or "").lower()) in PLACEHOLDER_INSTRUCTIONS


def text_of(sample: dict, kind: str = "instruction") -> str:
    if kind not in ("instruction", "request"):
        raise ValueError(f"unknown text kind {kind!r}; expected instruction or request")
    instruction = sample.get("instruction") if kind == "instruction" else None
    text = (None if is_placeholder(instruction) else instruction) or sample["request"]
    return " ".join(text.split())


def images_of(sample: dict) -> list[ImageRef]:
    folder = SAMPLES_DIR / sample["id"]
    refs = [ImageRef(sample["id"], "original", folder / sample["original"])]
    refs += [ImageRef(sample["id"], Path(edit["image"]).stem, folder / edit["image"]) for edit in sample["edits"]]
    return refs


def iter_images(scope: str = "all") -> Iterator[ImageRef]:
    if scope not in ("all", "originals", "edits"):
        raise ValueError(f"unknown scope {scope!r}")
    for sample in iter_samples():
        for ref in images_of(sample):
            if scope == "all" or (scope == "originals") == (ref.key == "original"):
                yield ref


def not_trainable() -> set[str]:
    if not PROVENANCE.exists():
        return set()
    return {record["id"] for record in iter_jsonl(PROVENANCE) if not record.get("trainable", True)}
