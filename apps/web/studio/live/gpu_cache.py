import gc
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

from ..catalog import REPO_ROOT
from .env import free_gb

log = logging.getLogger("studio.live")


EDITORS_GB = float(os.environ.get("EJ_WEB_EDITORS_GB", "24"))
FREE_MARGIN_GB = 2.0
RAM_GB = float(os.environ.get("EJ_WEB_RAM_GB", "40"))
DEFAULT_EDITOR_GB = 6.0
EDIT_WEIGHT = 0.3
STATS_FILE = REPO_ROOT / "work" / "web" / "editors.json"
MIN_CHECKED_GB = 0.05
FREED_SHARE = 0.5


class EditorStats:

    def __init__(self, path: Path | None = None):
        self.path = path or STATS_FILE
        try:
            self.rows = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.rows = {}
        self.lock = threading.Lock()

    def get(self, name: str, key: str, default=None):
        with self.lock:
            return self.rows.get(name, {}).get(key, default)

    def snapshot(self) -> dict:
        with self.lock:
            return {name: dict(row) for name, row in self.rows.items()}

    def record(self, name: str, mean: bool = True, **values) -> None:
        with self.lock:
            row = self.rows.setdefault(name, {})
            for key, value in values.items():
                if key == "edit_s" and mean and row.get("edit_s") is not None:
                    value = round(row["edit_s"] * (1 - EDIT_WEIGHT) + value * EDIT_WEIGHT, 2)
                row[key] = round(value, 2) if isinstance(value, float) else value
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.rows, indent=1, sort_keys=True))
            except OSError:
                log.warning("could not write %s", self.path)


STAYS_ON_CPU = "_stays_on_cpu"


def move_to(editor, device: str) -> None:
    import itertools
    import types

    import torch

    to_cpu = device == "cpu"
    stays = set() if to_cpu else set(getattr(editor, STAYS_ON_CPU, ()))
    seen = set()

    def current_device(value) -> str | None:
        if isinstance(value, torch.Tensor):
            return value.device.type
        if isinstance(value, torch.nn.Module):
            first = next(itertools.chain(value.parameters(), value.buffers()), None)
            return None if first is None else first.device.type
        return getattr(getattr(value, "device", None), "type", None)

    def visit(value, path: str, depth: int):
        if id(value) in seen:
            return value
        seen.add(id(value))
        movable = isinstance(value, (torch.nn.Module, torch.Tensor)) or (
            hasattr(value, "components") and hasattr(value, "to"))
        if movable:
            if to_cpu and current_device(value) == "cpu":
                stays.add(path)
                return value
            if path in stays:
                return value
            return value.to(device)
        if type(value) in (list, tuple):
            items = [visit(item, f"{path}[{index}]", depth) for index, item in enumerate(value)]
            changed = any(new is not old for new, old in zip(items, value))
            return type(value)(items) if changed else value
        if type(value) is dict:
            items = {key: visit(item, f"{path}[{key!r}]", depth) for key, item in value.items()}
            changed = any(items[key] is not item for key, item in value.items())
            return items if changed else value
        if depth < 2 and hasattr(value, "__dict__") and not isinstance(value, (type, types.ModuleType)):
            for key, item in list(vars(value).items()):
                moved = visit(item, f"{path}.{key}", depth + 1)
                if moved is not item:
                    setattr(value, key, moved)
        return value

    for key, item in list(vars(editor).items()):
        if key == STAYS_ON_CPU:
            continue
        moved = visit(item, key, 1)
        if moved is not item:
            setattr(editor, key, moved)
    if to_cpu:
        setattr(editor, STAYS_ON_CPU, stays)


class GpuEditors:

    def __init__(self, budget_gb: float = EDITORS_GB, ram_gb: float = RAM_GB, stats: EditorStats | None = None):
        self.budget_gb, self.ram_gb = budget_gb, ram_gb
        self.on_gpu: OrderedDict[str, tuple[object, float]] = OrderedDict()
        self.in_ram: OrderedDict[str, tuple[object, float]] = OrderedDict()
        self.stats = stats or EditorStats()
        self.pinned: set[str] = set()
        self.lock = threading.RLock()

    def used_gb(self) -> float:
        with self.lock:
            return sum(size for _, size in self.on_gpu.values())

    def ram_used_gb(self) -> float:
        with self.lock:
            return sum(size for _, size in self.in_ram.values())

    def where(self, name: str) -> str:
        with self.lock:
            return "gpu" if name in self.on_gpu else "ram" if name in self.in_ram else "disk"

    def to_ram(self, name: str, editor, size: float) -> None:
        with self.lock:
            while self.in_ram and self.ram_used_gb() + size > self.ram_gb:
                self.in_ram.popitem(last=False)
            self.in_ram[name] = (editor, size)

    def evict(self, name: str) -> None:
        import torch
        with self.lock:
            editor, size = self.on_gpu.pop(name)
        where = "dropped"
        if self.stats.get(name, "offload") and size <= self.ram_gb:
            before = torch.cuda.memory_allocated()
            try:
                move_to(editor, "cpu")
                freed = (before - torch.cuda.memory_allocated()) / 1e9
            except Exception:
                log.exception("moving %s to RAM failed", name)
                freed = None
            if freed is not None and (size < MIN_CHECKED_GB or freed >= size * FREED_SHARE):
                self.to_ram(name, editor, size)
                where = "moved to RAM"
            elif freed is not None:
                log.warning("%s: moving it to RAM freed %.2f of %.1f GB (tensors move_to does not reach); dropped",
                            name, freed, size)
        del editor
        gc.collect()
        torch.cuda.empty_cache()
        log.info("%s %s (%.1f GB)", name, where, size)

    def next_victim(self) -> str:
        with self.lock:
            unpinned = [name for name in self.on_gpu if name not in self.pinned]
            return unpinned[0] if unpinned else next(iter(self.on_gpu))

    def make_room(self, need_gb: float) -> None:
        while self.on_gpu and (self.used_gb() + need_gb > self.budget_gb or free_gb() < need_gb + FREE_MARGIN_GB):
            self.evict(self.next_victim())

    def make_free(self, need_gb: float) -> None:
        while self.on_gpu and free_gb() < need_gb + FREE_MARGIN_GB:
            self.evict(self.next_victim())

    def get(self, name: str):
        import torch

        from src.editors import get_editor

        with self.lock:
            if name in self.on_gpu:
                self.on_gpu.move_to_end(name)
                return self.on_gpu[name][0]
            from_ram = self.in_ram.pop(name, None)
        measured = self.stats.get(name, "gb")
        need = measured if measured is not None else max(DEFAULT_EDITOR_GB, get_editor(name).download_gb * 1.2)
        retried = False
        while True:
            try:
                editor, size = self.bring(name, need, from_ram)
                break
            except torch.cuda.OutOfMemoryError:
                if retried:
                    self.keep_in_ram(name, from_ram)
                    raise
                retried = True
                log.warning("%s ran out of GPU memory while loading; dropping the other editors and trying again",
                            name)
            except BaseException:
                self.keep_in_ram(name, from_ram)
                raise
            self.drop_all()
            gc.collect()
            torch.cuda.empty_cache()
        with self.lock:
            self.on_gpu[name] = (editor, size)
        log.info("%s on the GPU (%.1f GB; editors hold %.1f GB, %.1f GB free)", name, size, self.used_gb(), free_gb())
        return editor

    def bring(self, name: str, need: float, from_ram: tuple | None) -> tuple[object, float]:
        import torch

        from src.editors import get_editor

        self.make_room(need)
        started, before = time.monotonic(), torch.cuda.memory_allocated()
        if from_ram is not None:
            editor, size = from_ram
            move_to(editor, "cuda")
            self.stats.record(name, ram_load_s=time.monotonic() - started)
            return editor, size
        editor = get_editor(name)
        editor.load("cuda")
        editor.loaded_on = "cuda"
        size = max(0.0, (torch.cuda.memory_allocated() - before) / 1e9)
        self.stats.record(name, gb=size, disk_load_s=time.monotonic() - started)
        return editor, size

    def keep_in_ram(self, name: str, from_ram: tuple | None) -> None:
        if from_ram is None:
            return
        editor, size = from_ram
        try:
            move_to(editor, "cpu")
            self.to_ram(name, editor, size)
        except Exception:
            log.exception("%s could not go back to RAM; dropped (it loads from disk next time)", name)

    def estimate(self, name: str) -> float | None:
        edit = self.stats.get(name, "edit_s")
        if edit is None:
            return None
        load = {"gpu": 0.0, "ram": self.stats.get(name, "ram_load_s", 0.0),
                "disk": self.stats.get(name, "disk_load_s", 0.0)}[self.where(name)]
        return round(edit + (load or 0.0), 2)

    def drop_all(self, keep: str | None = None) -> None:
        with self.lock:
            names = [name for name in self.on_gpu if name != keep]
        for name in names:
            self.evict(name)

    def info(self) -> dict:
        with self.lock:
            on_gpu, in_ram = list(self.on_gpu.items()), list(self.in_ram.items())
        return {"on_gpu": {name: round(size, 1) for name, (_, size) in on_gpu},
                "in_ram": {name: round(size, 1) for name, (_, size) in in_ram},
                "editors_gb": round(sum(size for _, (_, size) in on_gpu), 1), "budget_gb": self.budget_gb,
                "ram_gb": round(sum(size for _, (_, size) in in_ram), 1), "ram_budget_gb": self.ram_gb}
