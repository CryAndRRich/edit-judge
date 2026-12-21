import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait as futures_wait
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageOps

DISPLAY_SIDE = 1600
KEEP_BYTES = 1_500_000
AHEAD = 4

_now = ThreadPoolExecutor(max_workers=4)
_soon = ThreadPoolExecutor(max_workers=2)
_later = ThreadPoolExecutor(max_workers=1)
_jobs: dict[Path, tuple[Future, int]] = {}
_jobs_lock = threading.Lock()


def make_display(src: Path, out_base: Path) -> Path:
    for ext in (".jpg", ".png"):
        if out_base.with_suffix(ext).exists():
            return out_base.with_suffix(ext)
    try:
        with Image.open(src) as opened:
            if src.suffix.lower() == ".gif" or (max(opened.size) <= DISPLAY_SIDE and src.stat().st_size <= KEEP_BYTES):
                return src
            scale = DISPLAY_SIDE / max(opened.size)
            opened.draft("RGB", (round(opened.width * scale), round(opened.height * scale)))
            img = ImageOps.exif_transpose(opened)
            alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
            img = img.convert("RGBA" if alpha else "RGB")
            img.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE), Image.Resampling.LANCZOS)
            out = out_base.with_suffix(".png" if alpha else ".jpg")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp")
            img.save(tmp, "PNG" if alpha else "JPEG", quality=85)
            os.replace(tmp, out)
            return out
    except Exception:
        return src


def queue_display(base: Path, rel: str, level: int) -> Future:
    src = base / rel
    with _jobs_lock:
        fut, old = _jobs.get(src, (None, None))
        if fut is None or (level < old and fut.cancel()):
            fut = (_now, _soon, _later)[level].submit(make_display, src, base / "_display" / rel)
            _jobs[src] = (fut, level)
        return fut


def display_files(base: Path, rels: list[str], wait: float = 0.6) -> list[Path]:
    jobs = [queue_display(base, rel, 0) for rel in rels]
    futures_wait(jobs, timeout=wait)
    return [future.result() if future.done() else base / rel for future, rel in zip(jobs, rels)]


def ready_display_file(base: Path, rel: str) -> Path | None:
    fut = _jobs.get(base / rel, (None, None))[0]
    return fut.result() if fut is not None and fut.done() and not fut.cancelled() else None


def prepare(sess: dict) -> None:
    base, count = Path(sess["dir"]), len(sess["samples"])
    for step in [*range(1, AHEAD + 1), -1]:
        for rel in images(sess["samples"][(sess["idx"] + step) % count]):
            queue_display(base, rel, 1)


def prepare_chunk(sess: dict) -> None:
    base, count = Path(sess["dir"]), len(sess["samples"])
    with _jobs_lock:
        for src, (fut, level) in list(_jobs.items()):
            if level == 2 and fut.cancel():
                del _jobs[src]
    for step in range(count):
        for rel in images(sess["samples"][(sess["idx"] + step) % count]):
            queue_display(base, rel, 2)


def images(sample: dict) -> list[str]:
    return [sample["original"], *(edit["image"] for edit in sample["edits"])]


def file_url(path: Path) -> str:
    return "/gradio_api/file=" + quote(path.resolve().as_posix(), safe="/:")

