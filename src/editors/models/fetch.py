import sys
import tarfile
import urllib.request
from pathlib import Path

from ...paths import MODELS_DIR


def repository_code(repo: str, commit: str):
    name = repo.split("/")[1]
    folder = MODELS_DIR / f"{name}-{commit}"
    if not folder.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        archive = MODELS_DIR / f"{name}-{commit[:7]}.tar.gz"
        urllib.request.urlretrieve(f"https://github.com/{repo}/archive/{commit}.tar.gz", archive)
        with tarfile.open(archive) as tar:
            try:
                tar.extractall(MODELS_DIR, filter="data")
            except TypeError:
                tar.extractall(MODELS_DIR)
        archive.unlink()
    return folder


def pipeline_files(repo: str, revision: str | None = None, variant: str | None = None, **passed) -> None:
    from diffusers import DiffusionPipeline
    DiffusionPipeline.download(repo, revision=revision, variant=variant, **passed)


def forget_modules(*packages: str) -> None:
    for name in [name for name in sys.modules if name in packages or name.split(".")[0] in packages]:
        del sys.modules[name]


def release_file(url: str, folder, size: int):
    path = Path(folder) / url.rsplit("/", 1)[1]
    if not path.exists() or path.stat().st_size != size:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        if partial.stat().st_size != size:
            raise RuntimeError(f"{url}: got {partial.stat().st_size} bytes, expected {size}")
        partial.replace(path)
    return path


def download(url: str, size: int):
    return release_file(url, MODELS_DIR, size)
