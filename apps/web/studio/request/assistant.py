import itertools
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import cache

from ..catalog import (
    MODELS_BY_ID,
    NOT_LIVE,
    TASKS,
    editor_times,
    model_name,
    rankings,
    spread,
)
from .router import ROUTER

SCOPE = {"erasedraw": "add", "paint-by-inpaint": "add", "hvi-cidnet": "lowlight", "ddcolor": "colorize",
         "plain-code": "geometry", "ben2": "cutout", "birefnet": "cutout", "sdxl-outpaint": "extend"}
TASK_SCOPE = {("sdxl-inpaint", "change_color"): "recolor", ("realesrgan", "formatting"): "upscale"}
NO_SCOPE = {("realesrgan", "enhance"), ("sdxl-inpaint", "add_replace")}

GEOMETRY = {"crop", "rotate", "flip", "resize", "square", "bw"}
ENHANCE = {"brighten", "darken", "sharpen", "denoise", "deblur", "upscale", "contrast", "enhance", "warm", "cool"}
MASK_TASKS = {"remove", "add_replace", "change_color"}
TARGET_RE = re.compile(r"\b(?:remove|erase|delete|get rid of|add|put|insert|replace|recolou?r|make|change|turn|"
                       r"paint)\s+"
                       r"(?:the |a |an |all |this |that |his |her |their |my )?([a-z][a-z \-]{1,40}?)"
                       r"(?=\s+(?:with|into|to|in|on|from|at|for|by|and|red|orange|yellow|green|blue|purple|pink|"
                       r"black|white|brown|grey|gray)\b|[.,!?]|$)")


@dataclass
class Understanding:
    instruction: str
    task: str
    operations: list[str]
    english: str
    target: str | None
    vietnamese: bool
    params: dict = field(default_factory=dict)
    intents: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["task_label"] = TASKS[self.task]
        return data


VIETNAMESE_WORDS_RE = re.compile(r"\b(xoa|lam|anh|mau|thanh|cho|nen|them)\b")
VIETNAMESE_MARKS = {"\u0306", "\u031b", "\u0309", "\u0323"}
TONE_MARKS = {"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"}


def is_vietnamese(text: str) -> bool:
    for char in text:
        if char in "\u0111\u0110":
            return True
        marks = set(unicodedata.normalize("NFD", char)[1:])
        if marks & VIETNAMESE_MARKS or ("\u0302" in marks and marks & TONE_MARKS):
            return True
    return bool(VIETNAMESE_WORDS_RE.search(text.lower()))


WHOLE_IMAGE_RE = re.compile(r"^(make (it|him|her|them) (look )?like|transform\w*)$")


def task_of(intents: dict[str, list[str]]) -> str:
    if set(intents) == {"replace"} and all(WHOLE_IMAGE_RE.match(word) for word in intents["replace"]):
        return "open_ended"
    intents = set(intents)
    if intents & {"restore", "face"}:
        return "restore"
    if intents & (GEOMETRY | {"remove_bg", "extend"}):
        return "formatting"
    if "remove_object" in intents:
        return "remove"
    if intents & {"add", "replace", "replace_bg"}:
        return "add_replace"
    if intents & {"colorize", "recolor"}:
        return "change_color"
    if intents & ENHANCE:
        return "enhance"
    return "open_ended"


def operations_of(intents: set[str], task: str) -> list[str]:
    ops = set()
    if "add" in intents:
        ops.add("add")
    if "brighten" in intents:
        ops.add("lowlight")
    if "colorize" in intents:
        ops.add("colorize")
    elif task == "change_color":
        ops.add("recolor")
    if "upscale" in intents:
        ops.add("upscale")
    if intents & GEOMETRY:
        ops.add("geometry")
    if intents & {"remove_bg", "replace_bg"}:
        ops.add("cutout")
    if "extend" in intents:
        ops.add("extend")
    return sorted(ops)


def understand(instruction: str, task: str | None = None) -> Understanding:
    text = " ".join(instruction.split())
    route = ROUTER.route(text)
    intents = set(route.intents)
    chosen = task if task in TASKS else task_of(route.intents)
    vietnamese = is_vietnamese(text)
    english = text if vietnamese else (text[:1].upper() + text[1:]).rstrip(".!?") + "."
    match = TARGET_RE.search(english.lower()) if chosen in MASK_TASKS and not vietnamese else None
    target = match.group(1).strip() if match else None
    if target and target.split()[0] in ("it", "him", "her", "them", "this", "that", "everything"):
        target = None
    return Understanding(instruction=text, task=chosen, operations=operations_of(intents, chosen), english=english,
                         target=target, vietnamese=vietnamese,
                         params=route.params, intents=route.intents)


def scope_of(model: str, task: str) -> str | None:
    if (model, task) in NO_SCOPE:
        return None
    return TASK_SCOPE.get((model, task)) or SCOPE.get(model)


@cache
def speedup() -> float:
    if os.environ.get("EJ_WEB_SPEEDUP"):
        return float(os.environ["EJ_WEB_SPEEDUP"])
    t4_times = t4_seconds()
    ratios = sorted(times["edit_s"] / t4_times[model] for model, times in editor_times()["measured"].items()
                    if model in t4_times)
    return ratios[len(ratios) // 2] if ratios else 0.45


@cache
def t4_seconds() -> dict[str, float]:
    seconds: dict[str, list[float]] = {}
    for rows in rankings()["tasks"].values():
        for row in rows:
            seconds.setdefault(row["model"], []).append(row["seconds"])
    return {model: sum(values) / len(values) for model, values in seconds.items()}


def cold_seconds(model: str, measured: dict | None = None) -> float:
    row = (measured or {}).get(model) or {}
    shipped = editor_times()["measured"].get(model, {})
    edit = row.get("edit_s", shipped.get("edit_s"))
    load = row.get("disk_load_s", shipped.get("load_s", editor_times()["estimated_load_s"].get(model, 0.0)))
    if edit is None:
        edit = t4_seconds().get(model, 0.0) * speedup()
    return round(max(0.25, edit + (load or 0.0)), 1)


def live_rows(task: str) -> list[dict]:
    return [row for row in rankings()["tasks"][task] if row["model"] not in NOT_LIVE and row["model"] in MODELS_BY_ID]


def count_for(available: int) -> int:
    return 6 if available >= 6 else min(3, available)


def pick_models(task: str, operations: list[str] | set[str]) -> list[dict]:
    ops = set(operations)
    fits = [row for row in live_rows(task) if (scope_of(row["model"], task) or "") in ops | {""}]
    return [{"model": row["model"], "name": model_name(row["model"]), "score": row["score"],
             "seconds_t4": row["seconds"], "estimate": cold_seconds(row["model"])}
            for row in fits[:count_for(len(fits))]]


@cache
def live_models(task: str) -> frozenset[str]:
    scopes = sorted({scope_of(row["model"], task) for row in live_rows(task)} - {None})
    live = set()
    for size in range(len(scopes) + 1):
        for ops in itertools.combinations(scopes, size):
            live.update(row["model"] for row in pick_models(task, ops))
    return frozenset(live)


def downloadable_models() -> list[str]:
    return sorted(set().union(*(live_models(task) for task in TASKS)))


def rankings_view(measured: dict[str, dict] | None = None) -> dict:
    measured = measured or {}
    tasks = []
    for task, label in TASKS.items():
        live = live_models(task)
        rows = [{"place": index + 1, "model": row["model"], "name": model_name(row["model"]),
                 "score": spread(row["score"]), "seconds": row["seconds"],
                 "estimate": cold_seconds(row["model"], measured),
                 "measured": row["model"] in measured or row["model"] in editor_times()["measured"],
                 "live": row["model"] in live}
                for index, row in enumerate(rankings()["tasks"][task])]
        tasks.append({"task": task, "label": label, "rows": rows})
    return {"tasks": tasks, "samples_per_task": rankings()["samples_per_task"], "gpu": rankings()["gpu"],
            "speedup": round(speedup(), 3)}
