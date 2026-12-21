import hashlib
import io
import mimetypes
from pathlib import Path

from PIL import Image

from ..paths import to_stored_path
from .net import PoliteSession

MIN_BYTES = 10_000

Image.MAX_IMAGE_PIXELS = None


def classify(data: bytes, ctype: str = "") -> dict:
    meta = {"filesize": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    try:
        with Image.open(io.BytesIO(data)) as image:
            meta.update(format=image.format, width=image.width, height=image.height)
        meta["status"] = "too_small" if len(data) < MIN_BYTES else "ok"
    except Exception:
        subtype = ctype.split(";")[0].split("/")[-1].strip().upper() if ctype.startswith("image/") else None
        meta.update(format=subtype or None, width=None, height=None)
        meta["status"] = "too_small" if len(data) < MIN_BYTES else "ok_unverified"
    return meta


def extension(fmt: str | None, ctype: str = "") -> str:
    if fmt:
        return {"JPEG": "jpg", "MPO": "jpg", "TIFF": "tif", "SVG+XML": "svg"}.get(fmt.upper(), fmt.lower())
    return (mimetypes.guess_extension(ctype.split(";")[0].strip()) or ".bin").lstrip(".")


def fetch_image(session: PoliteSession, url: str, dest_stem: Path) -> dict:
    resp = session.get(url)
    if resp.status_code != 200:
        return {"status": f"http_{resp.status_code}", "downloaded_url": url}
    ctype = resp.headers.get("Content-Type", "")
    if not ctype.startswith("image/"):
        return {"status": "not_an_image", "downloaded_url": url}
    data = resp.content
    meta = {"downloaded_url": resp.url, **classify(data, ctype)}
    path = dest_stem.with_suffix("." + extension(meta["format"], ctype))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    meta["local_path"] = to_stored_path(path)
    return meta
