import hashlib
import json
import os
from collections import defaultdict

from ..common.dataset import not_trainable
from ..common.io import iter_jsonl, write_json
from ..paths import FINAL_PAIRS, PROVENANCE, RANKING_DIR, SAMPLES_DIR, SCORER_DIR

SPLITS = (("train", 0.70), ("dev", 0.15), ("test", 0.15))
DUPLICATES_FILE = SCORER_DIR / "duplicates.json"
_duplicates_cache: dict = {}


def image_listing() -> list[tuple[str, int]]:
    listing = []
    if SAMPLES_DIR.is_dir():
        for folder in os.scandir(SAMPLES_DIR):
            if folder.is_dir():
                listing += [(f"{folder.name}/{entry.name.rsplit('.', 1)[0]}", entry.stat().st_size)
                            for entry in os.scandir(folder.path) if entry.is_file() and entry.name.endswith(".jpg")]
    return sorted(listing)


def listing_fingerprint(listing: list[tuple[str, int]]) -> str:
    return hashlib.sha256("\n".join(f"{image_id}\t{size}" for image_id, size in listing).encode()).hexdigest()


def find_duplicates(listing: list[tuple[str, int]] | None = None) -> dict:
    listing = image_listing() if listing is None else listing
    by_size = defaultdict(list)
    for image_id, size in listing:
        by_size[size].append(image_id)
    by_hash = defaultdict(list)
    for image_ids in by_size.values():
        if len(image_ids) > 1:
            for image_id in image_ids:
                by_hash[hashlib.sha256((SAMPLES_DIR / f"{image_id}.jpg").read_bytes()).hexdigest()].append(image_id)
    files = {image_id: digest for digest, image_ids in by_hash.items() if len(image_ids) > 1 for image_id in image_ids}
    return {"fingerprint": listing_fingerprint(listing), "files": dict(sorted(files.items()))}


def ensure_duplicates() -> dict:
    listing = image_listing()
    if not listing:
        return {"files_with_twin": 0}
    stored = json.loads(DUPLICATES_FILE.read_text()) if DUPLICATES_FILE.exists() else {}
    if stored.get("fingerprint") != listing_fingerprint(listing):
        stored = find_duplicates(listing)
        write_json(DUPLICATES_FILE, stored)
    return {"files_with_twin": len(stored["files"])}


def duplicate_index() -> dict:
    stamp = (str(DUPLICATES_FILE), DUPLICATES_FILE.stat().st_mtime_ns if DUPLICATES_FILE.exists() else None)
    if _duplicates_cache.get("stamp") != stamp:
        files = json.loads(DUPLICATES_FILE.read_text())["files"] if stamp[1] is not None else {}
        _duplicates_cache.update(stamp=stamp, index={"files": files, "group": duplicate_groups(files)})
    return _duplicates_cache["index"]


def duplicate_groups(files: dict[str, str]) -> dict[str, str]:
    parent = {}

    def root(sample_id):
        parent.setdefault(sample_id, sample_id)
        while parent[sample_id] != sample_id:
            parent[sample_id] = parent[parent[sample_id]]
            sample_id = parent[sample_id]
        return sample_id

    first_owner = {}
    for image_id, digest in sorted(files.items()):
        sample_id = image_id.split("/")[0]
        owner = first_owner.setdefault(digest, sample_id)
        low, high = sorted((root(owner), root(sample_id)))
        parent[high] = low
    return {sample_id: root(sample_id) for sample_id in parent if root(sample_id) != sample_id}


def identical_files(sample_id: str, first_key: str, second_key: str) -> bool:
    files = duplicate_index()["files"]
    first, second = files.get(f"{sample_id}/{first_key}"), files.get(f"{sample_id}/{second_key}")
    return first is not None and first == second


def split_of(sample_id: str) -> str:
    group_id = duplicate_index()["group"].get(sample_id, sample_id)
    position = int(hashlib.sha1(group_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    edge = 0.0
    for name, share in SPLITS:
        edge += share
        if position < edge:
            return name
    return SPLITS[-1][0]


def sample_order(sample_id: str) -> str:
    return hashlib.sha1(f"order:{sample_id}".encode()).hexdigest()


def version_ids(version: str | None) -> set[str] | None:
    if version in (None, "all"):
        return None
    manifest = RANKING_DIR / version / "manifest.json"
    if not manifest.exists():
        raise SystemExit(f"version {version!r} needs {manifest} (not in the final dataset); use version 'all'")
    return {sid for ids in json.loads(manifest.read_text())["chunks"].values() for sid in ids}


def load_pairs(version: str | None = "all", split: str | None = None) -> list[dict]:
    banned, keep = not_trainable(), version_ids(version)
    pairs = []
    for pair in iter_jsonl(FINAL_PAIRS):
        sample_id, better = pair["a"].split("/")
        worse = pair["b"].split("/")[1]
        if (sample_id in banned or (keep is not None and sample_id not in keep)
                or identical_files(sample_id, better, worse)):
            continue
        sample_split = split_of(sample_id)
        if split is None or sample_split == split:
            pairs.append({"id": sample_id, "a": better, "b": worse, "p_a": pair["p"],
                          "winner": better, "split": sample_split})
    return pairs


def load_rankings(version: str | None = "all") -> dict[str, dict]:
    wins, margins = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float))
    keys = defaultdict(set)
    for pair in load_pairs(version):
        sample_id, neutral = pair["id"], pair["p_a"] == 0.5
        wins[sample_id][pair["a"]] += 0.5 if neutral else 1.0
        wins[sample_id][pair["b"]] += 0.5 if neutral else 0.0
        margins[sample_id][pair["a"]] += pair["p_a"] - 0.5
        margins[sample_id][pair["b"]] -= pair["p_a"] - 0.5
        keys[sample_id].update((pair["a"], pair["b"]))
    rankings = {}
    for sample_id, edits in keys.items():
        strength = {edit: (wins[sample_id][edit], round(margins[sample_id][edit], 9)) for edit in edits}
        order = sorted(edits, key=lambda edit: (-strength[edit][0], -strength[edit][1], edit))
        rankings[sample_id] = {"ranking": order,
                               "best": [edit for edit in order if strength[edit] == strength[order[0]]]}
    for record in iter_jsonl(PROVENANCE):
        if record["id"] in rankings:
            rankings[record["id"]]["source"] = record["source"]
    for final in RANKING_DIR.glob("v*/final/rankings.jsonl"):
        for record in iter_jsonl(final):
            if record["id"] in rankings:
                replaced = record.get("replaced", [])
                rankings[record["id"]]["rankings"] = {slot: order for slot, order in record["rankings"].items()
                                                      if slot not in replaced}
                if record.get("source"):
                    rankings[record["id"]].setdefault("source", record["source"])
    return rankings
