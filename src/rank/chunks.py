import argparse
import csv
import importlib.util
import itertools
import json
import random
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..common.io import read_jsonl
from ..paths import (
    FILTERED_DIR,
    RANKING_DIR,
    RANKING_REQUIREMENTS,
    SAMPLES_DIR,
    SAMPLES_JSONL,
    UNRANKED_DIR,
)
from ..paths import RANKING_APP as APP
from ..paths import RANKING_DIST as DIST


def earlier_ids(version: str) -> set[str]:
    ids = set()
    for manifest in RANKING_DIR.glob("v*/manifest.json"):
        if manifest.parent.name != version:
            for chunk in json.loads(manifest.read_text())["chunks"].values():
                ids.update(chunk)
    return ids


def split(samples: list[dict], n_chunks: int, rng: random.Random) -> list[list[str]]:
    rng.shuffle(samples)
    samples.sort(key=lambda sample: len(sample["edits"]), reverse=True)
    chunks = [[] for _ in range(n_chunks)]
    for index, sample in enumerate(samples):
        round_trip, pos = divmod(index, n_chunks)
        chunks[pos if round_trip % 2 == 0 else n_chunks - 1 - pos].append(sample["id"])
    for chunk in chunks:
        rng.shuffle(chunk)
    return chunks


def assign(n_chunks: int, n_annotators: int, per_sample: int) -> list[list[int]]:
    load, pairs, out = Counter(), Counter(), []
    for _ in range(n_chunks):
        best = min(itertools.combinations(range(n_annotators), per_sample),
                   key=lambda team: (max(load[member] for member in team), sum(load[member] for member in team),
                                  sum(pairs[pair] for pair in itertools.combinations(team, 2)), team))
        for member in best:
            load[member] += 1
        for pair in itertools.combinations(best, 2):
            pairs[pair] += 1
        out.append(list(best))
    return out


def passes(teams: list[list[int]]) -> list[dict[int, int]]:
    count, out = Counter(), []
    for team in teams:
        order, left = {}, list(team)
        for position in range(1, len(team) + 1):
            member = min(left, key=lambda candidate: (count[(candidate, position)], candidate))
            order[member] = position
            count[(member, position)] += 1
            left.remove(member)
        out.append(order)
    return out


def plan(args) -> None:
    out = RANKING_DIR / args.version
    if (out / "manifest.json").exists() and not args.force:
        sys.exit(f"{args.version} is frozen ({out / 'manifest.json'} exists); use --force to replace it")
    taken = earlier_ids(args.version)
    samples = [sample for sample in read_jsonl(SAMPLES_JSONL) if sample["id"] not in taken]
    if not samples:
        sys.exit("no samples left that earlier versions do not already contain")
    rng = random.Random(args.seed)
    chunks = split(samples, args.chunks, rng)
    names = [f"{args.version}_c{index:02d}" for index in range(1, args.chunks + 1)]
    teams = assign(args.chunks, args.annotators, args.per_sample)
    order = passes(teams)

    out.mkdir(parents=True, exist_ok=True)
    manifest = {"version": args.version, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": args.seed, "annotators": args.annotators, "per_sample": args.per_sample,
                "samples": len(samples), "chunks": dict(zip(names, chunks))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with open(out / "assignments.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["annotator", "pass", "chunk", "samples"])
        rows = [(f"R{member + 1}", position, name, len(chunk))
                for name, chunk, positions in zip(names, chunks, order) for member, position in positions.items()]
        writer.writerows(sorted(rows, key=lambda row: (int(row[0][1:]), row[1], row[2])))

    load = Counter(member for team in teams for member in team)
    pair = Counter(position for team in teams for position in itertools.combinations(team, 2))
    first = Counter(member for positions in order for member, position in positions.items() if position == 1)
    sizes = [len(chunk_ids) for chunk_ids in chunks]
    print(f"{len(samples)} samples -> {args.chunks} chunks of {min(sizes)}-{max(sizes)}; "
          f"each chunk ranked by {args.per_sample} of {args.annotators} annotators")
    print(f"chunks per annotator: {min(load.values())}-{max(load.values())}; "
          f"samples per annotator: about {len(samples) * args.per_sample // args.annotators}")
    print(f"shared chunks per annotator pair: {min(pair.values())}-{max(pair.values())}; "
          f"first-pass chunks per annotator: {min(first.values())}-{max(first.values())}")
    print(f"wrote {out / 'manifest.json'} and {out / 'assignments.csv'}")


def image_source(sample_id: str, relative: str) -> Path | None:
    file_name = Path(relative).name
    for path in (SAMPLES_DIR / sample_id / file_name, UNRANKED_DIR / sample_id / relative,
                 UNRANKED_DIR / sample_id / file_name, FILTERED_DIR / sample_id / file_name):
        if path.is_file():
            return path
    return None


def chunk_files(samples: list[dict]) -> tuple[list[tuple[Path, str]], list[str]]:
    files, missing = [], []
    for sample in samples:
        for relative in [sample["original"], *(edit["image"] for edit in sample["edits"])]:
            source = image_source(sample["id"], relative)
            if source is None:
                missing.append(f"{sample['id']}/{relative}")
            else:
                files.append((source, f"samples/{sample['id']}/{relative}"))
    return files, missing


def zip_chunks(args) -> None:
    manifest = json.loads((RANKING_DIR / args.version / "manifest.json").read_text())
    by_id = {sample["id"]: sample for sample in read_jsonl(SAMPLES_JSONL)}
    names = [name for name in manifest["chunks"] if not args.only or name in args.only]
    planned, missing = {}, []
    for name in names:
        planned[name], lost = chunk_files([by_id[sid] for sid in manifest["chunks"][name]])
        missing += [f"{name}: {image}" for image in lost]
    if missing:
        sys.exit(f"{len(missing)} images not found in {SAMPLES_DIR}, {UNRANKED_DIR} or {FILTERED_DIR}:\n"
                 + "\n".join(missing[:50]) + ("\n..." if len(missing) > 50 else ""))
    DIST.mkdir(exist_ok=True)
    for name in names:
        records = []
        for sid in manifest["chunks"][name]:
            sample = by_id[sid]
            records.append({"id": sid, "request": sample["request"], "original": f"samples/{sid}/{sample['original']}",
                            "edits": [{"key": Path(edit["image"]).stem, "image": f"samples/{sid}/{edit['image']}",
                                       "note": edit.get("note")} for edit in sample["edits"]]})
        target = DIST / f"{name}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
            for source, inside in planned[name]:
                archive.write(source, f"{name}/{inside}")
            archive.writestr(f"{name}/chunk.json", json.dumps(
                {"version": manifest["version"], "chunk": name, "samples": records}, ensure_ascii=False, indent=1))
        print(f"{target.name}: {len(records)} samples, {target.stat().st_size / 1e6:.0f} MB")


APP_ZIP = "ranking_app_v2.zip"

ANNOTATOR_README = """Edit ranking app
================

You rank community photo edits from best to worst. Full instructions are shown in the app.

Start
-----
1. Install Python 3.10 or newer if you do not have it (https://www.python.org/downloads/;
   on Windows, tick "Add python.exe to PATH" during the installation).
2. Put the chunk zip files you were given (e.g. v1_c07.zip) into chunks/. Do not unzip them.
3. Double-click the start file:
   - Windows: run_windows.bat
   - macOS: run_mac.command (if macOS blocks it, right-click it, choose Open, then Open again)
   - Linux: run "bash run_mac.command" in a terminal
   The first start installs the app into .venv/ (a few minutes, needs internet). The app opens in
   your browser; keep the black window open while you rank.
4. Enter your name (always the same), choose a chunk, and press Start.

Updating from an older version
------------------------------
Unzip the new version over the old ranking_app folder. chunks/ and results/ stay as they are.

Disk space
----------
The app makes smaller copies of large images in chunks/<chunk>/_display/. When a chunk is finished
and its result is sent, you can delete both its folder and its zip file in chunks/.

Sending results
---------------
Your work is saved after every sample in results/<chunk>__<your name>.json (your name in lower
case, without accents). When a chunk is finished, send that file to the coordinator, and keep it
until the coordinator confirms.

The photos come from community posts and include real people: do not share them outside the team.
"""


RANKING_APP_FILES = ("app.py", "assets.py", "display.py", "render.py", "store.py", "requirements.txt",
                     "run_mac.command", "run_windows.bat")


def write_app_zip(target: Path, readme: str) -> None:
    unshipped = sorted(path.name for path in APP.glob("*.py") if path.name not in RANKING_APP_FILES)
    if unshipped:
        raise ValueError(f"apps/ranking/ files missing from RANKING_APP_FILES: {', '.join(unshipped)}")
    stamp = time.localtime()[:6]

    def file_entry(name: str, mode: int) -> zipfile.ZipInfo:
        info = zipfile.ZipInfo(f"ranking_app/{name}", date_time=stamp)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = mode << 16
        return info

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(file_entry("README.txt", 0o644), readme.replace("\r\n", "\n").replace("\n", "\r\n"))
        for name in RANKING_APP_FILES:
            data = (RANKING_REQUIREMENTS if name == "requirements.txt" else APP / name).read_bytes()
            if name.endswith(".bat"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            archive.writestr(file_entry(name, 0o755 if name.startswith("run_") else 0o644), data)
        for folder in ("chunks", "results"):
            info = zipfile.ZipInfo(f"ranking_app/{folder}/", date_time=stamp)
            info.external_attr = (0o40755 << 16) | 0x10
            archive.writestr(info, "")


def zip_app(_args) -> None:
    DIST.mkdir(exist_ok=True)
    target = DIST / APP_ZIP
    write_app_zip(target, ANNOTATOR_README)
    print(f"wrote {target}")


def app_store():
    spec = importlib.util.spec_from_file_location("ranking_app_store", APP / "store.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def annotator_results(folder: Path, annotator: str) -> list[Path]:
    store = app_store()
    return sorted(path for path in folder.glob("*__*.json")
                  if store.name_matches(path.stem.split("__", 1)[1], annotator))


def zip_results(args) -> None:
    files = annotator_results(APP / "results", args.annotator_name)
    if not files:
        sys.exit(f"no results/<chunk>__<name>.json for {args.annotator_name!r}")
    label = app_store().safe_name(args.annotator_name)
    DIST.mkdir(exist_ok=True)
    target = DIST / f"results_{label}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, f"results_{label}/{path.name}")
    print(f"wrote {target} ({len(files)} files)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.rank",
                                     description="Plan, package and collect the team ranking chunks.")
    parser.add_argument("command", choices=["plan", "zip", "app", "results"])
    parser.add_argument("--version", default="v1")
    parser.add_argument("--chunks", type=int, default=39)
    parser.add_argument("--annotators", type=int, default=9)
    parser.add_argument("--per-sample", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--force", action="store_true", help="plan: replace an existing (frozen) version")
    parser.add_argument("--only", nargs="*", help="zip: chunk names to package (default: all)")
    parser.add_argument("--name", dest="annotator_name", help="results: annotator name in the result files")
    args = parser.parse_args(argv)
    {"plan": plan, "zip": zip_chunks, "app": zip_app, "results": zip_results}[args.command](args)


if __name__ == "__main__":
    main()
