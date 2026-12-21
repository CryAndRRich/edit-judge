import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .catalog import REPO_ROOT

RESULTS_DIR = Path(os.environ.get("EJ_WEB_RESULTS") or REPO_ROOT / "work" / "web" / "results")
CACHE_RESULTS = os.environ.get("EJ_WEB_CACHE_RESULTS", "1") != "0"


@dataclass
class EditContext:
    instruction: str
    op: str
    plan: dict | None = None
    mask: object = None
    boxes: list = field(default_factory=list)
    seconds: dict = field(default_factory=dict)
    degraded: bool = False

    def target(self) -> str | None:
        if not self.plan:
            return None
        things = self.plan.get("targets") or ([self.plan["anchor"]] if self.plan.get("anchor") else [])
        if self.op == "background":
            things = self.plan.get("keep") or self.plan.get("targets") or []
        return ", ".join(things) or None


class ResultCache:

    def __init__(self, folder: Path | None = None):
        self.folder = folder or RESULTS_DIR

    @staticmethod
    def key(image_path: Path, request: str, task: str, version: str = "") -> str:
        digest = hashlib.sha1(image_path.read_bytes())
        digest.update(f"|{' '.join(request.lower().split())}|{task}".encode())
        if version:
            digest.update(f"|{version}".encode())
        return digest.hexdigest()[:24]

    def load_context(self, key: str) -> EditContext | None:
        folder = self.folder / key
        try:
            data = json.loads((folder / "context.json").read_text())
            mask = None
            if data.pop("has_mask"):
                with Image.open(folder / "mask.png") as image:
                    mask = image.convert("L")
            return EditContext(**data, mask=mask)
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def save_context(self, key: str, context: EditContext) -> None:
        folder = self.folder / key
        folder.mkdir(parents=True, exist_ok=True)
        if context.mask is not None:
            context.mask.save(folder / "mask.png")
        data = {"instruction": context.instruction, "op": context.op, "plan": context.plan, "boxes": context.boxes,
                "seconds": context.seconds, "has_mask": context.mask is not None}
        (folder / "context.json").write_text(json.dumps(data, ensure_ascii=False))

    def cached_seconds(self, key: str, model: str, tag: str) -> float | None:
        try:
            return json.loads((self.folder / key / f"{model}.{tag}.json").read_text())["seconds"]
        except (OSError, ValueError, KeyError):
            return None

    def load_output(self, key: str, model: str, tag: str):
        folder = self.folder / key
        try:
            meta = json.loads((folder / f"{model}.{tag}.json").read_text())
            with Image.open(folder / f"{model}.{tag}.png") as image:
                image.load()
                return image.copy(), meta
        except (OSError, ValueError):
            return None

    def save_output(self, key: str, model: str, tag: str, image, meta: dict) -> None:
        folder = self.folder / key
        folder.mkdir(parents=True, exist_ok=True)
        image.save(folder / f"{model}.{tag}.png")
        (folder / f"{model}.{tag}.json").write_text(json.dumps(meta))


def output_tag(model: str, scorer: str) -> str:
    from src.editors import get_editor
    return f"v{get_editor(model).settings_version}-{scorer}"
