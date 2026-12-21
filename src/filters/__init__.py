import importlib

TASKS = ("nsfw", "watermark")


def registry(task: str) -> dict[str, str]:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    return importlib.import_module(f".{task}", __name__).DETECTORS


def get_detector(task: str, name: str):
    target = registry(task).get(name)
    if target is None:
        raise SystemExit(f"no detector {name!r} for {task}; registered: {sorted(registry(task)) or 'none yet'}")
    module, cls = target.split(":")
    return getattr(importlib.import_module(module, f"{__name__}.{task}"), cls)()
