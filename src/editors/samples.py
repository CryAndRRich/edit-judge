import re
from collections import defaultdict

from ..common.dataset import text_of
from ..common.io import iter_jsonl, read_jsonl, write_jsonl
from ..paths import EDITORS_DIR, FINAL_PAIRS, SAMPLES_DIR
from ..scorer.data import sample_order, split_of
from . import TASKS

DEFAULT_SIZE = 30
EXCLUDED = {"Remove Background"}
OPERATIONS = {"remove": ("Remove",), "add_replace": ("Add", "Replace")}
UNSUITABLE = {
    "remove": ("cut out", "cutout", "cut-out", "transparent", "isolate", "extract", "png",
               "discolor", "discolour", "stain", "sweat", "acne", "blemish", "pimple", "wrinkle", "shine", "glare",
               "red eye", "red-eye", "redness", "dark circle", "bags under", "spots on", "skin",
               "crop", "keep only", "keeping only", "leave only", "leaving only", "onto", "restore"),
    "add_replace": ("longer", "shorter", "bigger", "larger", "smaller", "taller", "wider", "thinner", "slimmer",
                    "move", "resize", "stretch",
                    "swap", "transform", "turn", "themed", "style", "blend", "realistic", "clean version",
                    "watermark"),
}
OTHER_TASKS = {operation: {other for task, ops in OPERATIONS.items() if operation not in ops for other in ops}
               for ops in OPERATIONS.values() for operation in ops}

GENERIC = {
    "enhance": [("Enhance", "enhance")],
    "restore": [("Restore", "restore")],
    "change_color": [("Change-Color", "recolor")],
    "formatting": [("Image-Formatting", "format"), ("Remove Background", "cutout")],
    "open_ended": [("Open-Ended", "open"), ("Other", "open")],
}
GENERIC_UNSUITABLE = ("humorous",)
LOW_LIGHT = re.compile(r"\b(brighten\w*|brighter|brightness|lighten\w*|lighter|too dark|(is|was|looks?|so|very|"
                       r"quite|bit|little|rather|really) dark|dark (photo|picture|image|shot|areas?|parts?)|"
                       r"low[- ]light|underexpos\w*|poorly lit|dimly lit|exposure|night\w*|illuminat\w*|"
                       r"lighting|adjust (the )?light|more light)\b", re.I)
DARKEN = re.compile(r"\b(darken\w*|darker|dark (effect|mood|tone|theme|filter|look|atmosphere|vibe|edit)|"
                    r"dark circles?|dim(mer|med|ming)?|less bright|too bright|overexpos\w*|"
                    r"(reduce|lower|decrease|less|tone down)( the)? (exposure|brightness|light\w*)|"
                    r"(look|looks|like|into|to) (a |at )?night\w*|creepy|gloomy|moody|spooky)\b", re.I)
ADD_IN_BACKGROUND = re.compile(r"\badd(ing)?\b.*\b(in|to|into|on|onto)( the| its| my| this)? background\b", re.I)
GREY_SPREAD = 4


def is_greyscale(sample_id: str) -> bool:
    import numpy as np
    from PIL import Image

    with Image.open(SAMPLES_DIR / sample_id / "original.jpg") as opened:
        image = opened.convert("RGB")
    image.thumbnail((256, 256))
    pixels = np.asarray(image, dtype=np.int16)
    spread = np.abs(pixels[..., 0] - pixels[..., 1]) + np.abs(pixels[..., 1] - pixels[..., 2])
    return float(spread.mean()) < GREY_SPREAD


def wants_more_light(instruction: str) -> bool:
    return bool(LOW_LIGHT.search(instruction)) and not DARKEN.search(instruction)


def generic_op(task: str, op: str, sample_id: str, instruction: str) -> str:
    if task == "enhance" and wants_more_light(instruction):
        return "light"
    if task == "change_color" and is_greyscale(sample_id):
        return "colorize"
    return op


def taken_elsewhere(task: str) -> set[str]:
    return {row["id"] for other in TASKS if other != task for row in iter_jsonl(samples_path(other))}


def generic_candidates(requests: dict[str, dict], prefix: str, taken: set[str]) -> list[tuple[str, str]]:
    single, multi = defaultdict(list), defaultdict(list)
    for sample_id in sorted(requests, key=sample_order):
        if split_of(sample_id) != "dev" or sample_id in taken:
            continue
        categories = requests[sample_id]["categories"]
        instruction = " ".join((requests[sample_id]["instruction"] or "").lower().split())
        if re.sub(r"[^a-z]", "", instruction) in GENERIC_UNSUITABLE:
            continue
        matching = [category for category in categories if category == prefix or category.startswith(prefix + " ")]
        if prefix == "Remove Background":
            matching = [category for category in categories if category == prefix]
        if matching:
            subject = matching[0].split(" ", 1)[1] if " " in matching[0] else "Other"
            (single if len(categories) == 1 else multi)[subject].append((sample_id, matching[0]))
    return interleaved(single, multi)


def refill(groups: list[tuple[str, str]], found: list[list[tuple[str, str]]], shares: list[int], seen: set[str],
           wanted: int) -> list[tuple[str, str, str]]:
    extra, positions = [], list(shares)
    while len(extra) < wanted and any(position < len(found[group]) for group, position in enumerate(positions)):
        for group, (_, group_op) in enumerate(groups):
            while positions[group] < len(found[group]) and len(extra) < wanted:
                sample_id, category = found[group][positions[group]]
                positions[group] += 1
                if sample_id not in seen:
                    seen.add(sample_id)
                    extra.append((sample_id, category, group_op))
                    break
    return extra


def select_generic(task: str, requests: dict[str, dict], size: int) -> list[dict]:
    groups = GENERIC[task]
    taken = taken_elsewhere(task)
    shares = [size // len(groups) + (index < size % len(groups)) for index in range(len(groups))]
    found = [generic_candidates(requests, prefix, taken) for prefix, _ in groups]
    shares = [min(share, len(candidates_of)) for share, candidates_of in zip(shares, found)]
    leftover = size - sum(shares)
    for group in range(len(groups)):
        extra = min(leftover, len(found[group]) - shares[group])
        shares[group] += extra
        leftover -= extra
    chosen, seen = [], set()
    for index in range(max(shares)):
        for group, (_, op) in enumerate(groups):
            if index < shares[group] and found[group][index][0] not in seen:
                seen.add(found[group][index][0])
                chosen.append((*found[group][index], op))
    chosen += refill(groups, found, shares, seen, size - len(chosen))
    if len(chosen) < size:
        print(f"only {len(chosen)} dev samples for {task} (wanted {size})")
    rows = []
    for sample_id, category, op in chosen:
        request = requests[sample_id]
        instruction = text_of({**request, "id": sample_id}, "instruction")
        rows.append({"id": sample_id, "op": generic_op(task, op, sample_id, instruction), "category": category,
                     "categories": request["categories"], "instruction": instruction,
                     "request": request["request"]})
    return rows


def task_op(operation: str, category: str, instruction: str) -> str:
    if category.endswith(" Background") and operation != "Remove":
        if operation == "Add" and ADD_IN_BACKGROUND.search(instruction or ""):
            return "add"
        return "background"
    return operation.lower()


def samples_path(task: str):
    return EDITORS_DIR / "samples" / f"{task}.jsonl"


def load_task_samples(task: str, limit: int | None = None) -> list[dict]:
    rows = read_jsonl(samples_path(task))
    if not rows:
        raise SystemExit(f"no samples for {task}: run `python -m src.editors samples --task {task}` first")
    return rows[:limit] if limit is not None else rows


def dataset_requests() -> dict[str, dict]:
    requests = {}
    for pair in iter_jsonl(FINAL_PAIRS):
        sample_id = pair["a"].split("/")[0]
        if sample_id not in requests:
            requests[sample_id] = {"request": pair["request"], "instruction": pair.get("instruction"),
                                   "categories": pair.get("categories") or []}
    return requests


def round_robin(groups: dict[str, list[str]]) -> list[str]:
    order, queues = [], {subject: list(ids) for subject, ids in sorted(groups.items())}
    while any(queues.values()):
        for queue in queues.values():
            if queue:
                order.append(queue.pop(0))
    return order


def interleaved(single: dict, multi: dict) -> list[tuple[str, str]]:
    pick = {}
    for groups in (single, multi):
        for sample_id, category in round_robin(groups):
            pick.setdefault(sample_id, category)
    return list(pick.items())


def candidates(requests: dict[str, dict], operation: str) -> list[tuple[str, str]]:
    single, multi = defaultdict(list), defaultdict(list)
    for sample_id in sorted(requests, key=sample_order):
        if split_of(sample_id) != "dev":
            continue
        categories = requests[sample_id]["categories"]
        instruction = " ".join((requests[sample_id]["instruction"] or "").lower().split())
        if re.sub(r"[^a-z]", "", instruction) == "humorous":
            continue
        task = next(task for task, ops in OPERATIONS.items() if operation in ops)
        if any(re.search(rf"\b{re.escape(word)}", instruction) for word in UNSUITABLE[task]):
            continue
        if any(category.split(" ")[0] in OTHER_TASKS[operation] for category in categories):
            continue
        matching = [category for category in categories
                    if category.split(" ")[0] == operation and category not in EXCLUDED]
        if matching:
            subject = matching[0].split(" ", 1)[1] if " " in matching[0] else "Other"
            (single if len(categories) == 1 else multi)[subject].append((sample_id, matching[0]))
    return interleaved(single, multi)


def select(task: str, size: int = DEFAULT_SIZE) -> list[dict]:
    requests = dataset_requests()
    if not requests:
        raise SystemExit(f"no pairs in {FINAL_PAIRS}: set EJ_DATA_DIR to the final dataset")
    if not any(entry["categories"] for entry in requests.values()):
        raise SystemExit(f"{FINAL_PAIRS} has no categories: use the dataset version exported after the request "
                         "analysis (2026-11-07 or later)")
    if task in GENERIC:
        rows = select_generic(task, requests, size)
        write_jsonl(samples_path(task), rows)
        return rows
    operations = OPERATIONS[task]
    shares = [size // len(operations) + (index < size % len(operations)) for index in range(len(operations))]
    per_operation = []
    for operation, share in zip(operations, shares):
        found = candidates(requests, operation)
        if len(found) < share:
            print(f"only {len(found)} dev samples for {operation} (wanted {share})")
        per_operation.append([(sample_id, category, operation) for sample_id, category in found[:share]])
    chosen, seen = [], set()
    for index in range(max(map(len, per_operation))):
        for found in per_operation:
            if index < len(found) and found[index][0] not in seen:
                seen.add(found[index][0])
                chosen.append(found[index])
    rows = []
    for sample_id, category, operation in chosen:
        request = requests[sample_id]
        instruction = text_of({**request, "id": sample_id}, "instruction")
        rows.append({"id": sample_id, "op": task_op(operation, category, instruction), "category": category,
                     "categories": request["categories"], "instruction": instruction,
                     "request": request["request"]})
    write_jsonl(samples_path(task), rows)
    return rows
