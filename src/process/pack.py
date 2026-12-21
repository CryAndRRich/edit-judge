import os
import zipfile
from pathlib import Path

from ..paths import FINAL_PAIRS, SAMPLES_DIR, WORK_DIR


def files_to_pack() -> list[Path]:
    return [FINAL_PAIRS] + sorted(path for path in SAMPLES_DIR.rglob("*.jpg") if path.is_file())


def archive_name(path: Path) -> str:
    if path == FINAL_PAIRS:
        return "pairs.jsonl"
    return f"images/{path.relative_to(SAMPLES_DIR).as_posix()}"


def pack(out: Path | None = None) -> dict:
    out = out or WORK_DIR / "exports" / "editjudge-data.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    files = files_to_pack()
    tmp = out.with_name(f".{out.name}.tmp")
    with zipfile.ZipFile(tmp, "w") as archive:
        for path in files:
            method = zipfile.ZIP_STORED if path.suffix == ".jpg" else zipfile.ZIP_DEFLATED
            archive.write(path, archive_name(path), compress_type=method)
    os.replace(tmp, out)
    images = sum(1 for path in files if path.suffix == ".jpg")
    return {"zip": str(out), "files": len(files), "images": images, "gb": round(out.stat().st_size / 1e9, 2)}
