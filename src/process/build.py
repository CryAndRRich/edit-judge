import hashlib
import json
import logging
import os
import shutil
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..paths import (INDEX_DIR, LEDGER, PROVENANCE, RAW_DIR, SAMPLES_DIR, SAMPLES_JSONL, from_stored_path,
                     to_stored_path)

from ..common.io import append_jsonl, read_jsonl, write_jsonl
from .adapters import ADAPTERS
from .imagecheck import ImageChecker
from .model import Candidate

log = logging.getLogger(__name__)

MIN_EDITS = 2
MIN_SIDE = 256
DELETE_FLAG = "--i-know-this-deletes-the-dataset"


class DatasetProtected(RuntimeError):
    pass


def has_final_layout(folder: Path | None = None) -> bool:
    folder = folder or SAMPLES_DIR
    if not folder.is_dir():
        return False
    for sample_dir in folder.iterdir():
        if sample_dir.is_dir() and not (sample_dir / "sample.json").exists() and any(sample_dir.glob("*.jpg")):
            return True
    return False


def check_build_allowed(full: bool, allow_full_rebuild: bool = False) -> None:
    if has_final_layout():
        raise DatasetProtected(f"{SAMPLES_DIR} holds the final dataset (<id>/<key>.jpg); building is closed and "
                               "would delete or corrupt it")
    if not full:
        return
    if not allow_full_rebuild:
        raise DatasetProtected(f"a full build deletes {SAMPLES_DIR} and truncates {SAMPLES_JSONL}, {PROVENANCE} and "
                               f"{LEDGER}; pass {DELETE_FLAG} to confirm")
    if not RAW_DIR.is_dir() or not any(RAW_DIR.iterdir()):
        raise DatasetProtected(f"{RAW_DIR} is empty or missing: a full build would have nothing to rebuild from")


def sample_id(candidate: Candidate) -> str:
    return hashlib.sha1(f"{candidate.source}:{candidate.key}".encode()).hexdigest()[:12]


def _ext(path: Path, fmt: str | None) -> str:
    if fmt:
        return {"JPEG": ".jpg", "MPO": ".jpg", "TIFF": ".tif"}.get(fmt, f".{fmt.lower()}")
    return path.suffix.lower() or ".bin"


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Builder:
    def __init__(self, min_edits: int = MIN_EDITS, min_side: int = MIN_SIDE, regenerate_mineo_pairing: bool = False):
        self.min_edits, self.min_side = min_edits, min_side
        self.regenerate_mineo_pairing = regenerate_mineo_pairing
        self.images = ImageChecker()
        self.rejected: dict[str, Counter] = defaultdict(Counter)
        self.edit_drops: dict[str, Counter] = defaultdict(Counter)
        self.seen: Counter = Counter()
        self.pending: Counter = Counter()
        self.decisions: list[dict] = []

    def _usable(self, path: Path | None) -> tuple[dict | None, str | None]:
        if path is None:
            return None, "not_downloaded"
        info = self.images.info(path)
        if not info.get("readable"):
            return None, info.get("reason", "unreadable")
        if min(info["width"], info["height"]) < self.min_side:
            return None, "too_small"
        return info, None

    def check(self, candidate: Candidate) -> tuple[dict | None, str | None]:
        if not candidate.request.strip():
            return None, "empty_request"
        if len(candidate.originals) == 0:
            return None, "no_original"
        if len(candidate.originals) > 1:
            return None, "multiple_originals"
        orig_info, why = self._usable(candidate.originals[0])
        if why:
            return None, f"original_{why}"
        kept, seen = [], {orig_info["sha256"]}
        for edit in candidate.edits:
            info, why = self._usable(edit.image)
            if why:
                self.edit_drops[candidate.source].update([f"edit_{why}"])
                continue
            if info["sha256"] in seen:
                self.edit_drops[candidate.source].update(
                    ["edit_identical_to_original" if info["sha256"] == orig_info["sha256"] else "edit_duplicate"])
                continue
            seen.add(info["sha256"])
            kept.append((edit, info))
        if len(kept) < self.min_edits:
            return None, f"fewer_than_{self.min_edits}_edits"
        return {"candidate": candidate, "original": (candidate.originals[0], orig_info), "edits": kept}, None

    def _decide(self, candidate: Candidate, decision: str, reason: str | None, sid: str | None = None,
                original_sha: str | None = None) -> None:
        if reason:
            self.rejected[candidate.source].update([reason])
        self.decisions.append({"source": candidate.source, "key": candidate.key, "decision": decision, "reason": reason,
                               "sample_id": sid, "original_sha256": original_sha,
                               "files": [to_stored_path(file) for file in candidate.files], "decided_at": _now(),
                               "pruned": False})

    def run(self, write: bool = True, rebuild: bool = False, allow_full_rebuild: bool = False) -> dict:
        ledger = [] if rebuild else read_jsonl(LEDGER)
        full = rebuild or not LEDGER.exists()
        if write:
            check_build_allowed(full, allow_full_rebuild)
        decided = {(decision["source"], decision["key"]) for decision in ledger}
        kept_sha = {decision["original_sha256"] for decision in ledger if decision["decision"] == "kept"}
        by_sha: dict[str, dict] = {}
        for name, adapter in ADAPTERS.items():
            candidates = adapter(regenerate_pairing=self.regenerate_mineo_pairing) if name == "mineo" else adapter()
            for candidate in candidates:
                if (candidate.source, candidate.key) in decided:
                    continue
                self.seen[candidate.source] += 1
                if not candidate.complete:
                    self.pending[candidate.source] += 1
                    continue
                checked, reason = self.check(candidate)
                if not checked:
                    self._decide(candidate, "rejected", reason)
                    continue
                sha = checked["original"][1]["sha256"]
                if sha in kept_sha:
                    self._decide(candidate, "rejected", "duplicate_original", original_sha=sha)
                elif sha in by_sha:
                    previous = by_sha[sha]
                    smaller = len(checked["edits"]) <= len(previous["edits"])
                    loser, by_sha[sha] = (checked, previous) if smaller else (previous, checked)
                    self._decide(loser["candidate"], "rejected", "duplicate_original", original_sha=sha)
                else:
                    by_sha[sha] = checked
        new_samples = list(by_sha.values())
        for sha, checked in by_sha.items():
            self._decide(checked["candidate"], "kept", None, sample_id(checked["candidate"]), sha)
        self.images.save()
        if write:
            self.write(sorted(new_samples, key=lambda checked: sample_id(checked["candidate"])), full)
            (write_jsonl if full else append_jsonl)(LEDGER, self.decisions)
        return self.run_stats(len(new_samples), full)

    def write(self, samples: list[dict], full: bool) -> None:
        out = SAMPLES_DIR
        out.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        if full and out.exists():
            shutil.rmtree(out)
        mode = "w" if full else "a"
        with open(SAMPLES_JSONL, mode, encoding="utf-8") as samples_file, \
             open(PROVENANCE, mode, encoding="utf-8") as provenance_file:
            for checked in samples:
                candidate, sid = checked["candidate"], sample_id(checked["candidate"])
                folder = out / sid
                original_path, original_info = checked["original"]
                orig_rel = f"original{_ext(original_path, original_info['format'])}"
                _link(original_path, folder / orig_rel)
                edits, prov_edits = [], []
                for number, (edit, info) in enumerate(checked["edits"], 1):
                    rel = f"edits/{number:02d}{_ext(edit.image, info['format'])}"
                    _link(edit.image, folder / rel)
                    edits.append({"image": rel, "note": edit.note})
                    prov_edits.append({"image": rel, "raw": to_stored_path(edit.image), "ref": edit.ref})
                record = {"id": sid, "request": candidate.request, "original": orig_rel, "edits": edits}
                (folder / "sample.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                samples_file.write(json.dumps({**record, "dir": f"samples/{sid}"}, ensure_ascii=False) + "\n")
                provenance_file.write(json.dumps({"id": sid, "source": candidate.source, "key": candidate.key,
                                                  "trainable": candidate.trainable,
                                                  "original_raw": to_stored_path(original_path), "edits": prov_edits},
                                                 ensure_ascii=False) + "\n")
        log.info("added %s samples to %s", len(samples), SAMPLES_DIR)

    def run_stats(self, added: int, full: bool) -> dict:
        return {
            "mode": "full rebuild" if full else "incremental",
            "added_samples": added,
            "this_run": {src: {"new_candidates": self.seen[src], "still_downloading": self.pending[src],
                               "rejected": dict(self.rejected[src].most_common()),
                               "edits_dropped": dict(self.edit_drops[src].most_common())}
                         for src in sorted(self.seen)},
            "dataset": dataset_stats(),
            "rules": {"min_edits": self.min_edits, "min_side_px": self.min_side},
        }


def dataset_stats() -> dict:
    samples = read_jsonl(SAMPLES_JSONL)
    prov = read_jsonl(PROVENANCE)
    n_edits = [len(sample["edits"]) for sample in samples]
    exts = Counter(Path(path).suffix.lstrip(".").upper() for sample in samples
                   for path in [sample["original"], *(edit["image"] for edit in sample["edits"])])
    return {"samples": len(samples), "edits": sum(n_edits),
            "edits_per_sample": dict(sorted(Counter(min(count, 6) for count in n_edits).items())),
            "image_formats": dict(exts.most_common()),
            "not_trainable_samples": sum(1 for path in prov if not path.get("trainable", True))}


def prune(sources: list[str] | None = None) -> dict:
    ledger = read_jsonl(LEDGER)
    freed = deleted = 0
    by_source: dict[str, list[str]] = defaultdict(list)
    for decision in ledger:
        if decision.get("pruned") or (sources and decision["source"] not in sources):
            continue
        for rel in decision["files"]:
            path = from_stored_path(rel)
            if path.exists():
                stats = path.stat()
                if stats.st_nlink == 1:
                    freed += stats.st_size
                path.unlink()
                deleted += 1
                by_source[decision["source"]].append(rel)
        decision["pruned"] = True
    write_jsonl(LEDGER, ledger)
    for src, rels in by_source.items():
        db_path = RAW_DIR / src / "crawl.sqlite"
        if db_path.exists():
            db = sqlite3.connect(db_path)
            db.executemany("UPDATE images SET status='pruned' WHERE local_path=?", [(stored,) for stored in rels])
            db.commit()
            db.close()
    log.info("pruned %s raw files, freed %.2f GB", deleted, freed / 1e9)
    return {"deleted_files": deleted, "freed_gb": round(freed / 1e9, 3),
            "by_source": {source: len(files) for source, files in by_source.items()}}
