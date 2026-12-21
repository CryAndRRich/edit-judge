import json
import re
import time
from pathlib import Path
from string import Template

from ..common.device import check_heavy_run, pick_device
from ..common.io import append_jsonl, iter_jsonl
from ..paths import EDITORS_DIR, SAMPLES_DIR
from .samples import load_task_samples

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_CLIENT = "qwen2.5-vl-7b"
DEFAULT_VERSION = 3
TASK_VERSIONS = {"remove": 2, "add_replace": 3, "change_color": 4, "formatting": 4}
ACTIONS = ("crop", "rotate", "flip", "resize", "extend", "grayscale", "cutout", "other")
MAX_TARGETS = 5
MAX_TOKENS = 300
MIN_BOX = 8
BROKEN = ("no JSON object", "invalid JSON")
KEEP_PROMPT = "keep_v1"


BACKGROUND_NOUNS = {"background", "backgrounds", "backdrop", "backdrops", "surroundings", "scenery"}
PREPOSITIONS = {"against", "in", "on", "with", "near", "behind", "before", "under", "over", "at", "by", "from",
                "front", "beside", "next"}
LEGACY_PROMPTS = ("plan_v2",)


def is_background_phrase(phrase: str) -> bool:
    text = re.sub(r"\s+(of|in) (the|this) (photo|image|picture|scene)$", "", " ".join(phrase.lower().split()))
    words = re.findall(r"[a-z]+", text)
    return bool(words) and words[-1] in BACKGROUND_NOUNS and not any(word in PREPOSITIONS for word in words[:-1])


def keeps_in_targets(plan: dict) -> bool:
    if plan.get("plan"):
        return plan["plan"] in LEGACY_PROMPTS
    return '"keep"' not in (plan.get("raw") or "")


def keep_subjects(plan: dict) -> tuple[list[str], list]:
    phrases, boxes = plan.get("keep") or [], plan.get("keep_boxes")
    if plan["op"] == "background" and not phrases and keeps_in_targets(plan):
        phrases, boxes = plan.get("targets") or [], plan.get("target_boxes")
    boxes = list(boxes or [])
    boxes += [None] * (len(phrases) - len(boxes))
    pairs = [(phrase, box) for phrase, box in zip(phrases, boxes) if not is_background_phrase(phrase)]
    return [phrase for phrase, _ in pairs], [box for _, box in pairs]


def needs_keep_retry(row: dict) -> bool:
    return row["op"] == "background" and not keep_subjects(row)[0] and "keep_retry" not in row


def keep_retry(client, sample: dict, image, size: tuple[int, int], seen: tuple[int, int], row: dict) -> dict:
    template = Template((PROMPTS_DIR / f"{KEEP_PROMPT}.txt").read_text(encoding="utf-8"))
    prompt = template.substitute(instruction=" ".join(sample["instruction"].split()).replace('"', "'"))
    answer = client.generate(prompt, image, MAX_TOKENS)
    again = parse_plan(answer, sample, size, seen)
    row = {**row, "keep_retry": KEEP_PROMPT, "raw_keep": answer}
    keep, keep_boxes = keep_subjects({**again, "plan": KEEP_PROMPT})
    if keep:
        problems = [problem for problem in row["problems"] if problem != "nothing to keep"]
        problems += [problem for problem in again["problems"] if " keep" in f" {problem}"]
        row.update(keep=keep, keep_boxes=keep_boxes, problems=problems)
    return row


def plan_version(task: str) -> int:
    return TASK_VERSIONS.get(task, DEFAULT_VERSION)


def prompt_id(version: int = DEFAULT_VERSION) -> str:
    return f"plan_v{version}"


def plans_path(client_name: str = DEFAULT_CLIENT, version: int = DEFAULT_VERSION) -> Path:
    return EDITORS_DIR / "plans" / client_name / f"{prompt_id(version)}.jsonl"


def load_plans(client_name: str = DEFAULT_CLIENT, version: int = DEFAULT_VERSION) -> dict[str, dict]:
    return {row["id"]: row for row in iter_jsonl(plans_path(client_name, version))}


def build_prompt(sample: dict, version: int = DEFAULT_VERSION) -> str:
    template = Template((PROMPTS_DIR / f"{prompt_id(version)}.txt").read_text(encoding="utf-8"))
    return template.substitute(instruction=" ".join(sample["instruction"].split()).replace('"', "'"),
                               request=" ".join(sample["request"].split())[:600].replace('"', "'"),
                               operation=sample["op"])


def seen_size(processor, image) -> tuple[int, int]:
    out = processor.image_processor(images=[image], return_tensors="pt")
    _, grid_h, grid_w = (int(value) for value in out["image_grid_thw"][0])
    patch = processor.image_processor.patch_size
    return grid_w * patch, grid_h * patch


def map_box(raw, image_size: tuple[int, int], seen: tuple[int, int]) -> list[int] | None:
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list):
        raw = raw[0]
    try:
        left, top, right, bottom = (float(value) for value in raw)
    except (TypeError, ValueError):
        return None
    width, height = image_size
    scale_x, scale_y = width / seen[0], height / seen[1]
    left, right = sorted((max(0.0, min(width, left * scale_x)), max(0.0, min(width, right * scale_x))))
    top, bottom = sorted((max(0.0, min(height, top * scale_y)), max(0.0, min(height, bottom * scale_y))))
    if right - left < MIN_BOX or bottom - top < MIN_BOX:
        return None
    return [round(left), round(top), round(right), round(bottom)]


def number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def answer_object(text: str, problems: list[str]) -> dict:
    data = None
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            problems.append("invalid JSON")
    else:
        problems.append("no JSON object")
    return data if isinstance(data, dict) else {}


def list_field(data: dict, field: str, image_size: tuple[int, int], seen: tuple[int, int],
               problems: list[str]) -> tuple[list[str], list]:
    items = data.get(field) or []
    if isinstance(items, (str, dict)):
        items = [items]
    phrases, boxes = [], []
    for item in items:
        phrase = item.get("phrase") if isinstance(item, dict) else item
        phrase = " ".join(str(phrase or "").split())
        if phrase:
            phrases.append(phrase)
            boxes.append(map_box(item.get("bbox_2d") or item.get("bbox"), image_size, seen)
                         if isinstance(item, dict) else None)
    if len(phrases) > MAX_TARGETS:
        problems.append(f"{len(phrases)} {field}, first {MAX_TARGETS} kept")
    if any(box is None for box in boxes[:MAX_TARGETS]):
        problems.append(f"{field} without a box")
    return phrases[:MAX_TARGETS], boxes[:MAX_TARGETS]


def format_plan(data: dict, text: str, sample: dict, image_size: tuple[int, int], seen: tuple[int, int],
                prompt: str, problems: list[str]) -> dict:
    op = sample["op"]
    action = str(data.get("action") or "").strip().lower()
    if op == "cutout":
        action = "cutout"
    elif action not in ACTIONS:
        problems.append(f"unknown action {action!r}")
        action = "other"
    fields = {"action": action, "degrees": number(data.get("degrees")), "scale": number(data.get("scale")),
              "direction": (str(data["direction"]).strip().lower() if data.get("direction") else None)}
    box = None
    if action == "crop":
        box = map_box(data.get("box") or data.get("bbox_2d"), image_size, seen)
        if box is None:
            problems.append("crop without a box")
    for field, needed in (("degrees", "rotate"), ("direction", "flip"), ("scale", "resize")):
        if action == needed and fields[field] is None:
            problems.append(f"{action} without {field}")
    return {"id": sample["id"], "op": op, "targets": [], "target_boxes": [], "keep": [], "keep_boxes": [],
            "anchor": None, "anchor_box": None, "box": box, "prompt": prompt or sample["instruction"],
            **fields, "seen": list(seen), "raw": text, "problems": problems}


def parse_plan(text: str, sample: dict, image_size: tuple[int, int], seen: tuple[int, int] | None = None,
               version: int | None = None) -> dict:
    seen = seen or image_size
    problems = []
    data = answer_object(text, problems)
    stamp = {"plan": prompt_id(version)} if version is not None else {}
    targets, target_boxes = list_field(data, "targets", image_size, seen, problems)
    keep, keep_boxes = list_field(data, "keep", image_size, seen, problems)
    anchors, anchor_boxes = list_field(data, "anchor", image_size, seen, problems)
    op = sample["op"]
    prompt = " ".join(str(data.get("prompt") or "").split())
    if op in ("format", "cutout"):
        return {**format_plan(data, text, sample, image_size, seen, prompt, problems), **stamp}
    box = anchor = anchor_box = None
    if op == "add":
        targets, target_boxes = [], []
        if anchors:
            anchor, anchor_box = anchors[0], anchor_boxes[0]
        else:
            box = map_box(data.get("bbox_2d") or data.get("bbox") or data.get("box"), image_size, seen)
            if box is None:
                problems.append("no anchor and no box")
    elif op == "background":
        planned = {"op": op, "targets": targets, "target_boxes": target_boxes, "keep": keep,
                   "keep_boxes": keep_boxes, "raw": text, **stamp}
        if not keep_subjects(planned)[0]:
            problems.append("nothing to keep")
    elif op == "recolor" and not targets:
        problems.append("whole image")
    elif not targets:
        problems.append("no targets")
    if op != "remove" and not prompt:
        problems.append("no prompt")
        prompt = sample["instruction"]
    if op == "remove":
        prompt = ""
    return {"id": sample["id"], "op": op, "targets": targets, "target_boxes": target_boxes, "keep": keep,
            "keep_boxes": keep_boxes, "anchor": anchor, "anchor_box": anchor_box, "box": box, "prompt": prompt,
            **stamp, "seen": list(seen), "raw": text, "problems": problems}


def image_sizes(processor, image_path) -> tuple[tuple[int, int], tuple[int, int]]:
    from PIL import Image

    with Image.open(image_path) as image:
        return image.size, seen_size(processor, image.convert("RGB"))


def plan_one(client, sample: dict, image_path, version: int) -> dict:
    size, seen = image_sizes(client.processor, image_path)
    row = parse_plan(client.generate(build_prompt(sample, version), image_path, MAX_TOKENS), sample, size, seen,
                     version)
    if needs_keep_retry(row):
        row = keep_retry(client, sample, image_path, size, seen, row)
    return row


def run(task: str, client_name: str = DEFAULT_CLIENT, version: int | None = None, limit: int | None = None,
        device: str | None = None, allow_cpu: bool = False) -> dict:
    from ..instructions.clients import get_client

    version = version or plan_version(task)
    samples = load_task_samples(task, limit)
    out = plans_path(client_name, version)
    done = {row["id"] for row in load_plans(client_name, version).values() if not needs_keep_retry(row)}
    todo = [candidate for candidate in samples if candidate["id"] not in done]
    device = pick_device(device)
    check_heavy_run(device, len(todo), allow_cpu)
    if not todo:
        return {"task": task, "planned": 0, "already_done": len(samples)}
    client = get_client(client_name)
    started = time.monotonic()
    client.load(device)
    print(f"loaded {client_name} on {device} in {time.monotonic() - started:.0f} s", flush=True)
    started, problems = time.monotonic(), 0
    for start in range(0, len(todo), client.batch_size):
        batch = todo[start:start + client.batch_size]
        images = [SAMPLES_DIR / candidate["id"] / "original.jpg" for candidate in batch]
        prompts = [build_prompt(candidate, version) for candidate in batch]
        answers = client.generate_batch(prompts, images, MAX_TOKENS)
        rows = []
        for sample, prompt, image, answer in zip(batch, prompts, images, answers):
            size, seen = image_sizes(client.processor, image)
            row = parse_plan(answer, sample, size, seen, version)
            if len(batch) > 1 and any(problem in row["problems"] for problem in BROKEN):
                again = parse_plan(client.generate(prompt, image, MAX_TOKENS), sample, size, seen, version)
                row = again if len(again["problems"]) < len(row["problems"]) else row
            if needs_keep_retry(row):
                row = keep_retry(client, sample, image, size, seen, row)
            problems += bool(row["problems"])
            rows.append(row)
        append_jsonl(out, rows)
        print(f"planned {start + len(batch)}/{len(todo)}", flush=True)
    seconds = time.monotonic() - started
    return {"task": task, "planned": len(todo), "with_problems": problems,
            "seconds_per_sample": round(seconds / len(todo), 2), "output": str(out)}
