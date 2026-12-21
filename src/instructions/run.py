import json
import random
import time
from datetime import datetime, timezone

from ..common.dataset import iter_samples
from ..common.device import check_heavy_run, pick_device
from ..common.io import append_jsonl, iter_jsonl, read_jsonl, write_json, write_jsonl
from ..paths import INSTRUCTIONS_DIR, SAMPLES_DIR
from . import prompts
from .parse import parse_answer

BROKEN = ("no JSON object", "invalid JSON")
FAILED = BROKEN + ("no category",)


def is_failed(row: dict) -> bool:
    return any(problem in FAILED for problem in row["problems"])


def best_rows(paths) -> dict[str, dict]:
    rows = {}
    for path in paths:
        for row in iter_jsonl(path):
            if not is_failed(row) or row["sample_id"] not in rows or is_failed(rows[row["sample_id"]]):
                rows[row["sample_id"]] = row
    return rows


def output_path(client_name: str, prompt_id: str, shard: tuple[int, int] | None = None):
    name = f"{prompt_id}.part-{shard[0]}-of-{shard[1]}" if shard else prompt_id
    return INSTRUCTIONS_DIR / client_name / f"{name}.jsonl"


def result_files(client_name: str, prompt_id: str) -> list:
    folder = INSTRUCTIONS_DIR / client_name
    return sorted(folder.glob(f"{prompt_id}.jsonl")) + sorted(folder.glob(f"{prompt_id}.part-*.jsonl"))


def select(samples: list[dict], sample: int | None, seed: int) -> list[dict]:
    if sample is None:
        return samples
    ids = sorted(sample_row["id"] for sample_row in samples)
    keep = set(random.Random(seed).sample(ids, min(sample, len(ids))))
    return [sample_row for sample_row in samples if sample_row["id"] in keep]


def gpu_info() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {"gpus": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]}
    except ImportError:
        pass
    return {}


def run(client, prompt_name: str = "analyze", version: int | None = None, limit: int | None = None,
        sample: int | None = None, seed: int = 2026, device: str | None = None, allow_cpu: bool = False,
        max_tokens: int = 256, shard: tuple[int, int] | None = None, max_hours: float | None = None,
        only: set[str] | None = None) -> dict:
    device = pick_device(device)
    version = version or prompts.versions(prompt_name)[-1]
    template, prompt_id = prompts.load(prompt_name, version), f"{prompt_name}_v{version}"
    out = output_path(client.name, prompt_id, shard)
    done = {sample_id for sample_id, row in best_rows(result_files(client.name, prompt_id)).items()
            if not is_failed(row)}
    todo = select([sample_row for sample_row in iter_samples() if only is None or sample_row["id"] in only],
                  sample, seed)
    if shard:
        todo = todo[shard[0]::shard[1]]
    todo = [sample_row for sample_row in todo if sample_row["id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    check_heavy_run(device, len(todo), allow_cpu)
    summary = {"client": client.name, "prompt": prompt_id, "shard": f"{shard[0]}/{shard[1]}" if shard else None}
    if not todo:
        return {**summary, "analysed": 0, "already_done": len(done), "left": 0}
    print(f"{prompt_id}: {len(todo)} requests to analyse, {len(done)} done before", flush=True)
    client.load(device)
    started, analysed, failed, retried = time.monotonic(), 0, 0, 0
    for start in range(0, len(todo), client.batch_size):
        if max_hours is not None and time.monotonic() - started >= max_hours * 3600:
            print(f"{prompt_id}: time limit of {max_hours:.2f} h reached", flush=True)
            break
        batch = todo[start:start + client.batch_size]
        prompt_texts = [prompts.fill(template, sample_row["request"]) for sample_row in batch]
        images = [SAMPLES_DIR / sample_row["id"] / sample_row["original"] for sample_row in batch]
        answers = client.generate_batch(prompt_texts, images, max_tokens)
        rows = []
        for prompt, image, answer, sample_row in zip(prompt_texts, images, answers, batch):
            row = parse_answer(answer, sample_row["id"], client.name, prompt_id)
            if len(batch) > 1 and any(problem in row.problems for problem in BROKEN):
                retried += 1
                again = parse_answer(client.generate(prompt, image, max_tokens), sample_row["id"], client.name,
                                     prompt_id)
                row = again if len(again.problems) < len(row.problems) else row
            rows.append(row)
        analysed += len(batch)
        failed += sum(bool(row.problems) for row in rows)
        append_jsonl(out, (row.to_dict() for row in rows))
        if (start // client.batch_size + 1) % 25 == 0 or analysed == len(todo):
            rate = analysed / (time.monotonic() - started)
            print(f"[{time.strftime('%H:%M:%S')}] {prompt_id}: {analysed}/{len(todo)} "
                  f"({100 * analysed // len(todo)}%), {1 / rate:.2f} s/request, "
                  f"about {(len(todo) - analysed) / rate / 3600:.1f} h left, {failed} with problems", flush=True)
    seconds = time.monotonic() - started
    meta_path = out.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"requests": 0, "seconds": 0.0}
    meta.update(client=client.name, model_id=client.model_id, prompt=prompt_id, device=device, **gpu_info(),
                batch_size=client.batch_size, requests=meta["requests"] + analysed,
                seconds=round(meta["seconds"] + seconds, 1),
                updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    meta["seconds_per_request"] = round(meta["seconds"] / max(meta["requests"], 1), 3)
    write_json(meta_path, meta)
    return {**summary, "analysed": analysed, "with_problems": failed, "retried_alone": retried,
            "already_done": len(done), "left": len(todo) - analysed, "device": device,
            "seconds_per_request": round(seconds / max(analysed, 1), 3)}


def reparse(run_id: str) -> dict:
    client, prompt_id = run_id.split(":")
    before = after = 0
    for path in result_files(client, prompt_id):
        rows = read_jsonl(path)
        new = [parse_answer(row["raw"], row["sample_id"], row["model"], row["prompt"]).to_dict() for row in rows]
        before += sum(bool(row["instruction"] and row["categories"]) for row in rows)
        after += sum(bool(row["instruction"] and row["categories"]) for row in new)
        write_jsonl(path, new)
    return {"run": run_id, "usable_before": before, "usable_after": after}
