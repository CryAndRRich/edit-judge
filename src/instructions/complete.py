import json
import time
from collections import Counter

from ..common.dataset import iter_samples
from ..common.io import iter_jsonl, write_json, write_jsonl
from ..paths import INSTRUCTIONS_DIR
from .realedit import realedit_instructions
from .run import best_rows, is_failed, result_files, run

PASSES = (("analyze", 2), ("categorize", 1))


def results_of(client_name: str, prompt_id: str) -> dict[str, dict]:
    return best_rows(result_files(client_name, prompt_id))


def seconds_per_request(client_name: str) -> dict[str, float]:
    speeds = {}
    for prompt_name, version in PASSES:
        meta_path = INSTRUCTIONS_DIR / client_name / f"{prompt_name}_v{version}.meta.json"
        speed = json.loads(meta_path.read_text()).get("seconds_per_request") if meta_path.exists() else None
        if speed:
            speeds[f"{prompt_name}_v{version}"] = speed
    return speeds


def merge(client_name: str, instructions: dict[str, str] | None = None) -> dict:
    instructions = realedit_instructions() if instructions is None else instructions
    full = results_of(client_name, "analyze_v2")
    categorized = results_of(client_name, "categorize_v1")
    manual = {row["id"]: row for row in iter_jsonl(INSTRUCTIONS_DIR / client_name / "manual.jsonl")}
    lines, left, problems, failed_parses = [], Counter(), Counter(), Counter()
    for sample in iter_samples():
        sample_id = sample["id"]
        if sample_id in instructions:
            instruction, source, pass_id = instructions[sample_id], "realedit", "categorize_v1"
            candidates = [row for row in (categorized.get(sample_id), full.get(sample_id)) if row is not None]
            label_row = next((row for row in candidates if not is_failed(row)), candidates[0] if candidates else None)
            row_problems = ([problem for problem in label_row["problems"] if problem != "no instruction"]
                            if label_row else [])
        else:
            pass_id, label_row = "analyze_v2", full.get(sample_id)
            instruction, source = (label_row["instruction"], "qwen") if label_row else ("", "qwen")
            row_problems = label_row["problems"] if label_row else []
        categories = ([f"{category['operation']} {category['subject']}" for category in label_row["categories"]]
                      if label_row else [])
        if sample_id in manual:
            fix = manual[sample_id]
            instruction, source = fix["instruction"], "manual"
            categories, row_problems = fix.get("categories") or categories, []
        elif label_row is not None and is_failed(label_row):
            failed_parses[pass_id] += 1
        if not (instruction and categories):
            left[pass_id] += 1
            continue
        problems.update(row_problems)
        lines.append({"id": sample_id, "instruction": instruction, "instruction_source": source,
                      "categories": categories, "problems": row_problems})
    folder = INSTRUCTIONS_DIR / client_name
    write_jsonl(folder / "final.jsonl", lines)
    speeds = seconds_per_request(client_name)
    slowest = max(speeds.values(), default=None)
    seconds_left = sum(count * speeds.get(prompt_id, slowest or 0) for prompt_id, count in left.items())
    total_left = sum(left.values())
    summary = {"client": client_name, "done": len(lines), "left": dict(left), "complete": total_left == 0,
               "failed_parses": dict(failed_parses),
               "instruction_source": dict(Counter(line["instruction_source"] for line in lines)),
               "with_problems": sum(bool(line["problems"]) for line in lines), "problems": dict(problems),
               "seconds_per_request": speeds,
               "hours_left": round(seconds_left / 3600, 1) if speeds else None}
    write_json(folder / "final.summary.json", summary)
    return summary


def complete(client, max_hours: float | None = None, device: str | None = None, allow_cpu: bool = False,
             max_tokens: int = 256, limit: int | None = None) -> dict:
    started = time.monotonic()
    instructions = realedit_instructions()
    sample_ids = {sample["id"] for sample in iter_samples()}
    groups = {"analyze": sample_ids - set(instructions), "categorize": sample_ids & set(instructions)}
    print(f"{len(sample_ids)} samples: {len(groups['categorize'])} with a RealEdit instruction (categories only), "
          f"{len(groups['analyze'])} without (instruction and categories)", flush=True)
    passes = {}
    for prompt_name, version in PASSES:
        hours_left = None if max_hours is None else max_hours - (time.monotonic() - started) / 3600
        if hours_left is not None and hours_left <= 0:
            break
        passes[f"{prompt_name}_v{version}"] = run(client, prompt_name, version, limit=limit, device=device,
                                                  allow_cpu=allow_cpu, max_tokens=max_tokens, max_hours=hours_left,
                                                  only=groups[prompt_name])
    return {"passes": passes, "merged": merge(client.name, instructions),
            "hours": round((time.monotonic() - started) / 3600, 2)}
