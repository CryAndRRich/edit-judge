import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ENVS_DIR = Path(os.environ.get("EJ_ENVS_DIR") or "/tmp/ej-envs")


def env_name(install: tuple[str, ...], isolated: bool = False) -> str | None:
    if not install:
        return None
    key = "\n".join(install) + ("\nisolated" if isolated else "")
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def ensure_env(install: tuple[str, ...], log=None, isolated: bool = False) -> str:
    name = env_name(install, isolated)
    if name is None:
        return sys.executable
    folder = ENVS_DIR / name
    python = folder / "bin" / "python"
    if (folder / ".ready").exists():
        return str(python)
    shutil.rmtree(folder, ignore_errors=True)
    uv = shutil.which("uv")

    def run_logged(command: list[str]) -> None:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, text=True)

    inherit = [] if isolated else ["--system-site-packages"]
    if uv:
        run_logged([uv, "venv", "--seed", *inherit, "--python", sys.executable, str(folder)])
    else:
        run_logged([sys.executable, "-m", "venv", *inherit, str(folder)])
    for pip_args in install:
        pip = ([uv, "pip", "install", "--python", str(python)] if uv and isolated
               else [str(python), "-m", "pip", "install", "-q", "--disable-pip-version-check"])
        run_logged(pip + pip_args.replace('"', "").split())
    (folder / ".ready").write_text("\n".join(install) + "\n")
    return str(python)
