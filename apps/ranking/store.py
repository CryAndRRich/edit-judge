import json
import os
import re
import shutil
import tempfile
import threading
import unicodedata
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

APP_VERSION = "1.4"
HERE = Path(__file__).resolve().parent
CHUNKS = HERE / "chunks"
RESULTS = HERE / "results"
STAGING_PREFIX = ".extract-"

_write_lock = threading.Lock()
_extract_lock = threading.Lock()


def zip_top_folder(archive: Path) -> str | None:
    with zipfile.ZipFile(archive) as zip_file:
        names = [name.replace("\\", "/").lstrip("/") for name in zip_file.namelist()]
    tops = {name.split("/", 1)[0] for name in names if name.strip("/")}
    if len(tops) != 1:
        return None
    top = tops.pop()
    if top in (".", "..") or top.startswith(STAGING_PREFIX) or f"{top}/chunk.json" not in names:
        return None
    return top


def extract_chunk(archive: Path, top: str) -> Path:
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=CHUNKS))
    try:
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(staging)
        target = CHUNKS / top
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging / top, target)
        return target
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def find_chunks() -> dict[str, Path]:
    CHUNKS.mkdir(exist_ok=True)
    with _extract_lock:
        for leftover in CHUNKS.glob(STAGING_PREFIX + "*"):
            shutil.rmtree(leftover, ignore_errors=True)
        for archive in sorted(CHUNKS.glob("*.zip")):
            try:
                top = zip_top_folder(archive)
            except zipfile.BadZipFile:
                print(f"Skipping {archive.name}: not a valid zip file (download it again).", flush=True)
                continue
            if top is None:
                print(f"Skipping {archive.name}: not a chunk zip (no single folder with a chunk.json).", flush=True)
                continue
            if not (CHUNKS / top / "chunk.json").exists():
                print(f"Extracting {archive.name} ...", flush=True)
                extract_chunk(archive, top)
    return {path.parent.name: path.parent for path in sorted(CHUNKS.glob("*/chunk.json"))
            if not path.parent.name.startswith(".")}


def safe_name(name: str) -> str:
    text = " ".join(str(name).split()).replace("\u0111", "d").replace("\u0110", "D")
    text = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9_-]+", "_", text.casefold()).strip("_")


def legacy_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_")


def name_matches(file_part: str, annotator: str) -> bool:
    return bool(file_part) and (safe_name(file_part) == safe_name(annotator) or file_part == legacy_name(annotator))


def result_path(chunk: str, annotator: str) -> Path:
    prefix = f"{chunk}__"
    exact = RESULTS / f"{prefix}{safe_name(annotator)}.json"
    if not RESULTS.is_dir():
        return exact
    matches = [path for path in sorted(RESULTS.iterdir()) if path.name.startswith(prefix) and path.suffix == ".json"
               and name_matches(path.stem[len(prefix):], annotator)]
    return next((path for path in matches if path.name == exact.name), matches[0] if matches else exact)


def read_records(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["records"] if path.exists() else {}


def write_record(sess: dict, sample_id: str, record: dict | None) -> None:
    with _write_lock:
        path = result_path(sess["chunk"], sess["annotator"])
        records = read_records(path)
        if record is None:
            records.pop(sample_id, None)
        else:
            records[sample_id] = record
        sess["records"] = records
        data = {"app_version": APP_VERSION, "version": sess["version"], "chunk": sess["chunk"],
                "annotator": sess["annotator"], "updated_at": now(), "n_samples": len(sess["samples"]),
                "n_ranked": sum(not entry["skipped"] for entry in records.values()),
                "n_skipped": sum(entry["skipped"] for entry in records.values()), "records": records}
        RESULTS.mkdir(exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
