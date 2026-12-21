import io
import logging
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

from ..paths import SAMPLES_DIR

log = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = None
MAX_SIDE = 1024
QUALITY = 92
METADATA = ("exif", "icc_profile", "xmp", "XML:com.adobe.xmp", "photoshop", "comment")
SRGB = ImageCms.createProfile("sRGB")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".mpo"}


class TruncatedImage(OSError):
    pass


def _load(image: Image.Image) -> None:
    try:
        image.load()
    except OSError as exc:
        if "truncated" in str(exc).lower() or "broken data stream" in str(exc).lower():
            raise TruncatedImage(str(exc)) from exc
        raise


def is_normalized(path: Path, max_side: int) -> bool:
    if path.suffix != ".jpg":
        return False
    with Image.open(path) as image:
        if not (image.format == "JPEG" and image.mode == "RGB" and max(image.size) <= max_side
                and not any(key in image.info for key in METADATA)):
            return False
        _load(image)
        return True


def _grey_to_8bit(image: Image.Image) -> Image.Image:
    sixteen_bit = image.mode.startswith("I;16")
    work = (image.convert("I") if sixteen_bit else image).convert("F")
    low, high = work.getextrema()
    if sixteen_bit or (image.mode == "I" and low >= 0 and 255 < high <= 65535):
        scale, offset = 255 / 65535, 0.0
    elif low >= 0 and high <= (1.0 if image.mode == "F" else 255):
        scale, offset = (255.0 if image.mode == "F" else 1.0), 0.0
    elif image.mode == "F" and low >= 0 and high <= 255:
        scale, offset = 1.0, 0.0
    else:
        scale = 255 / (high - low) if high > low else 1.0
        offset = -low * scale
    return work.point(lambda value: value * scale + offset).convert("L")


def to_rgb(image: Image.Image, icc: bytes | None) -> Image.Image:
    if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        image = _grey_to_8bit(image)
    if image.mode in ("P", "PA", "LA", "La", "RGBa") or "transparency" in image.info:
        image = image.convert("RGBA")
    if icc:
        try:
            out = "RGBA" if image.mode == "RGBA" else "RGB"
            image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(icc)), SRGB, outputMode=out)
        except (ImageCms.PyCMSError, OSError, ValueError) as exc:
            log.debug("colour profile not applied: %s", exc)
    if image.mode == "RGBA":
        image = Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image)
    return image.convert("RGB")


def convert(path: Path, max_side: int, quality: int) -> Path:
    with Image.open(path) as image:
        image.seek(0)
        icc = image.info.get("icc_profile")
        scale = max_side / max(image.size)
        if image.format == "JPEG" and scale < 1:
            image.draft("RGB", (math.ceil(image.width * scale), math.ceil(image.height * scale)))
        _load(image)
        img = to_rgb(ImageOps.exif_transpose(image), icc)
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img.info = {}
    new = path.with_suffix(".jpg")
    tmp = new.with_name(f".{new.name}.tmp")
    img.save(tmp, "JPEG", quality=quality, optimize=True)
    os.replace(tmp, new)
    if new != path:
        path.unlink()
    return new


def image_files(sample_dir: Path) -> list[Path]:
    return sorted(path for path in sample_dir.iterdir()
                  if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES)


def normalize_sample(sample_dir: str, max_side: int, quality: int, dry_run: bool) -> dict:
    folder = Path(sample_dir)
    out = {"id": folder.name, "renamed": {}, "converted": 0, "kept": 0, "errors": [], "truncated": [],
           "before": Counter(), "bytes_before": 0, "bytes_after": 0}
    for path in image_files(folder):
        image_id = f"{folder.name}/{path.name}"
        try:
            size = path.stat().st_size
            if is_normalized(path, max_side):
                out["kept"] += 1
                continue
            with Image.open(path) as image:
                fmt = image.format or path.suffix
                if dry_run:
                    _load(image)
            new = path if dry_run else convert(path, max_side, quality)
            out["before"][fmt] += 1
            out["converted"] += 1
            out["bytes_before"] += size
            if dry_run:
                continue
            out["bytes_after"] += new.stat().st_size
            if new != path:
                out["renamed"][path.name] = new.name
        except TruncatedImage as exc:
            out["truncated"].append(image_id)
            out["errors"].append(f"{image_id}: truncated: {exc}")
        except Exception as exc:
            out["errors"].append(f"{image_id}: {exc}")
    return out


def normalize(max_side: int = MAX_SIDE, quality: int = QUALITY, workers: int | None = None,
              dry_run: bool = False) -> dict:
    dirs = sorted(str(path) for path in SAMPLES_DIR.iterdir() if path.is_dir()) if SAMPLES_DIR.is_dir() else []
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    total, before, errors, truncated = Counter(), Counter(), [], []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(normalize_sample, dirs, [max_side] * len(dirs), [quality] * len(dirs),
                        [dry_run] * len(dirs), chunksize=8)
        for done, result in enumerate(jobs, 1):
            total.update({key: result[key] for key in ("converted", "kept", "bytes_before", "bytes_after")})
            total["renamed"] += len(result["renamed"])
            before.update(result["before"])
            errors += result["errors"]
            truncated += result["truncated"]
            if done % 500 == 0 or done == len(dirs):
                rate = done / (time.monotonic() - started)
                log.info("%s/%s samples, %s images converted, about %.0f min left", done, len(dirs),
                         total["converted"], (len(dirs) - done) / rate / 60)
    return {"samples": len(dirs), "images_converted" if not dry_run else "images_to_convert": total["converted"],
            "images_already_normalized": total["kept"], "files_renamed_to_jpg": total["renamed"],
            "formats_converted": dict(before.most_common()),
            "gb_before": round(total["bytes_before"] / 1e9, 2),
            "gb_after": None if dry_run else round(total["bytes_after"] / 1e9, 2),
            "errors": errors, "truncated": truncated, "minutes": round((time.monotonic() - started) / 60, 1),
            "rules": {"max_side": max_side, "quality": quality, "format": "JPEG, sRGB, no metadata"}}
