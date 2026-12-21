import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

from ..common.io import iter_jsonl, write_jsonl
from ..paths import (
    FILTERED_DIR,
    FILTERS_DIR,
    FINAL_PAIRS,
    INSTRUCTIONS_DIR,
    RANKING_DIR,
    SAMPLES_DIR,
    SAMPLES_JSONL,
    UNRANKED_DIR,
)

TASKS = ("nsfw", "watermark")
INSTRUCTIONS = INSTRUCTIONS_DIR / "qwen2.5-vl-7b" / "final.jsonl"


def request_analysis() -> dict[str, dict]:
    return {row["id"]: {"instruction": row["instruction"], "categories": row["categories"]}
            for row in iter_jsonl(INSTRUCTIONS)}


def flagged_images() -> dict[str, set[str]]:
    out = {}
    for task in TASKS:
        path = FILTERS_DIR / task / "decisions.jsonl"
        if path.exists():
            out[task] = {row["image_id"] for row in iter_jsonl(path) if row["flagged"]}
    return out


def ranked_samples() -> tuple[list[tuple[dict, list[str], dict]], dict]:
    requests = {sample["id"]: sample for sample in iter_jsonl(SAMPLES_JSONL)}
    out, per_version, version_of = [], {}, {}
    for final in sorted(RANKING_DIR.glob("v*/final/rankings.jsonl")):
        version = final.parent.parent.name
        pairs_path = final.parent / "pairs.jsonl"
        if not pairs_path.exists():
            raise SystemExit(f"{final} has no {pairs_path.name} next to it: rerun finalize for {version}")
        prob = defaultdict(dict)
        for pair in iter_jsonl(pairs_path):
            prob[pair["id"]][(pair["a"], pair["b"])] = pair["p_a"]
            prob[pair["id"]][(pair["b"], pair["a"])] = round(1 - pair["p_a"], 4)
        rows = list(iter_jsonl(final))
        for row in rows:
            if row["id"] in version_of:
                raise SystemExit(f"sample {row['id']} appears in the final rankings of {version_of[row['id']]} "
                                 f"and again in {version}: a sample must appear once, in one version only")
            version_of[row["id"]] = version
        ranked = [row for row in rows if row["status"] == "ranked"]
        for row in ranked:
            sample, order = requests[row["id"]], row["ranking"]
            if sample["original"] != "original.jpg" or sorted(edit["image"] for edit in sample["edits"]) != sorted(
                    f"edits/{key}.jpg" for key in order):
                raise SystemExit(f"{row['id']}: image names do not match the ranking")
            wanted = {(first, second) for first in order for second in order if first != second}
            if not wanted <= prob[row["id"]].keys():
                raise SystemExit(f"{row['id']}: {pairs_path} lacks some pairs of its ranking: rerun finalize for "
                                 f"{version}")
            out.append((sample, order, prob[row["id"]]))
        per_version[version] = len(ranked)
    out.sort(key=lambda first: first[0]["id"])
    return out, per_version


def final_lines(flagged: set[str]) -> tuple[list[dict], dict[str, set[str]], dict]:
    samples, per_version = ranked_samples()
    analysis = request_analysis()
    lines, keep, counts = [], {}, defaultdict(int)
    for sample, order, prob in samples:
        sample_id = sample["id"]
        edits = [key for key in order if f"{sample_id}/{key}" not in flagged]
        counts["edits_flagged"] += len(order) - len(edits)
        if f"{sample_id}/original" in flagged:
            counts["samples_dropped_original_flagged"] += 1
            keep[sample_id] = set()
            continue
        if len(edits) < 2:
            counts["samples_dropped_fewer_than_2_edits"] += 1
            keep[sample_id] = set()
            continue
        keep[sample_id] = {"original", *edits}
        for position, first in enumerate(edits):
            for second in edits[position + 1:]:
                better, worse = (first, second) if prob[(first, second)] >= 0.5 else (second, first)
                lines.append({"a": f"{sample_id}/{better}", "b": f"{sample_id}/{worse}", "p": prob[(better, worse)],
                              "request": sample["request"], **analysis.get(sample_id, {})})
    counts["samples"] = sum(bool(key) for key in keep.values())
    counts["with_instruction"] = sum(1 for sample_id, wanted in keep.items() if wanted and sample_id in analysis)
    return lines, keep, {"ranked_by_version": per_version, **counts}


def locate(sample_id: str, key: str) -> Path | None:
    for path in (SAMPLES_DIR / sample_id / f"{key}.jpg", FILTERED_DIR / sample_id / f"{key}.jpg",
                 UNRANKED_DIR / sample_id / ("original.jpg" if key == "original" else f"edits/{key}.jpg")):
        if path.exists():
            return path
    return None


def remove_empty(folder: Path) -> None:
    subfolders = sorted((path for path in folder.rglob("*") if path.is_dir()), key=lambda path: -len(path.parts))
    for directory in subfolders + [folder]:
        if directory.exists() and not any(directory.iterdir()):
            directory.rmdir()


def plan_moves(keep: dict[str, set[str]]) -> list[tuple[Path, Path]]:
    keys = {sample["id"]: ["original", *(Path(edit["image"]).stem for edit in sample["edits"])]
            for sample in iter_jsonl(SAMPLES_JSONL)}
    moves = []
    for sample_id, wanted in keep.items():
        for key in keys[sample_id]:
            source = locate(sample_id, key)
            if source is None:
                raise SystemExit(f"image {sample_id}/{key} not found")
            folder = SAMPLES_DIR if key in wanted else FILTERED_DIR
            target = folder / sample_id / f"{key}.jpg"
            if source != target:
                moves.append((source, target))
    present = [path.name for path in SAMPLES_DIR.iterdir() if path.is_dir()] if SAMPLES_DIR.exists() else []
    for sample_id in present:
        if sample_id not in keep:
            for image_file in sorted((SAMPLES_DIR / sample_id).glob("*.jpg")):
                relative = "original.jpg" if image_file.stem == "original" else f"edits/{image_file.name}"
                moves.append((image_file, UNRANKED_DIR / sample_id / relative))
    return moves


def export(dry_run: bool = False, use_filters: bool = True) -> dict:
    by_task = flagged_images() if use_filters else {}
    flagged = set().union(*by_task.values()) if by_task else set()
    lines, keep, counts = final_lines(flagged)
    moves = plan_moves(keep)
    summary = {**counts, "pairs": len(lines), "filters": {task_name: len(ids) for task_name, ids in by_task.items()},
               "images_to_move": len(moves)}
    if dry_run:
        return summary
    touched = set()
    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(source, target)
        touched.add(source.parents[1] if source.parent.name == "edits" else source.parent)
    for folder in touched:
        if folder.exists():
            remove_empty(folder)
    for root in (FILTERED_DIR, UNRANKED_DIR):
        if root.exists() and not any(root.iterdir()):
            root.rmdir()
    write_jsonl(FINAL_PAIRS, lines)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.rank export",
                                     description="Write the final dataset: data/pairs.jsonl and data/images/.")
    parser.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    parser.add_argument("--no-filters", action="store_true", help="ignore the image filters' decisions")
    args = parser.parse_args(argv)
    print(json.dumps(export(args.dry_run, not args.no_filters), indent=1))


if __name__ == "__main__":
    main()
