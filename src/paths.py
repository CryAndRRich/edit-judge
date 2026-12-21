import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = REPO_ROOT / ".env"


def _settings() -> dict[str, str]:
    values = {}
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.is_file() else []
    for line in lines:
        key, separator, value = line.strip().partition("=")
        if separator and key.strip().startswith("EJ_"):
            values[key.strip()] = value.strip().strip('"').strip("'")
    values.update({key: value for key, value in os.environ.items() if key.startswith("EJ_")})
    return values


_SETTINGS = _settings()


def _setting(name: str) -> str | None:
    return _SETTINGS.get(name) or None


DATA_DIR = Path(_setting("EJ_DATA_DIR") or REPO_ROOT / "data")
WORK_DIR = Path(_setting("EJ_WORK_DIR") or REPO_ROOT / "work")
OUTPUT_DIR = Path(_setting("EJ_OUTPUT_DIR") or WORK_DIR)

FINAL_PAIRS = Path(_setting("EJ_PAIRS_FILE") or DATA_DIR / "pairs.jsonl")
SAMPLES_DIR = DATA_DIR / "images"
SAMPLES_JSONL = WORK_DIR / "samples.jsonl"
UNRANKED_DIR = WORK_DIR / "unranked"
FILTERED_DIR = WORK_DIR / "filtered"
RAW_DIR = WORK_DIR / "raw"
INDEX_DIR = WORK_DIR / "index"
PROVENANCE = INDEX_DIR / "provenance.jsonl"
LEDGER = INDEX_DIR / "ledger.jsonl"
RANKING_DIR = WORK_DIR / "ranking"
RANKING_DIST = RANKING_DIR / "dist"
RANKING_APP = REPO_ROOT / "apps" / "ranking"
RANKING_REQUIREMENTS = REPO_ROOT / "requirements" / "ranking.txt"

FILTERS_DIR = OUTPUT_DIR / "filters"
INSTRUCTIONS_DIR = OUTPUT_DIR / "instructions"
SCORER_DIR = OUTPUT_DIR / "scorer"
EDITORS_DIR = OUTPUT_DIR / "editors"
MODELS_DIR = Path(_setting("EJ_MODELS_DIR") or OUTPUT_DIR / "models")


def to_stored_path(path: Path) -> str:
    for base in (WORK_DIR, DATA_DIR):
        try:
            return Path(path).relative_to(base).as_posix()
        except ValueError:
            continue
    return str(Path(path).resolve())


def from_stored_path(stored: str) -> Path:
    path = Path(stored)
    if path.is_absolute():
        return path
    candidates = [WORK_DIR / path, DATA_DIR / path, RAW_DIR / path]
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])
