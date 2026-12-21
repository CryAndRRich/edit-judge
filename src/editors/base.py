import statistics
import time
import traceback
from datetime import datetime, timezone

from ..common.device import check_heavy_run, pick_device
from ..common.io import append_jsonl, iter_jsonl, write_json
from ..paths import EDITORS_DIR, SAMPLES_DIR
from . import get_editor
from .grounding import load_masks, mask_path
from .plan import DEFAULT_CLIENT, DEFAULT_VERSION, load_plans, plan_version, prompt_id
from .samples import load_task_samples

SEED = 0
FEATHER = 3
FINAL = ("ok", "no-mask", "n/a")
PLANNED_TASKS = ("remove", "add_replace", "change_color", "formatting")
STATUSES = ("ok", "failed", "black", "no-mask", "n/a")


class Editor:
    name: str = ""
    model_id: str = ""
    tasks: tuple[str, ...] = ()
    ops: tuple[str, ...] | None = None
    uses_mask: bool = True
    settings_version: int = 1
    op: str | None = None
    plan: dict | None = None
    keep_size: bool = True
    uses_plan: bool = False
    install: tuple[str, ...] = ()
    isolated: bool = False
    settings: dict = {}
    repos: tuple[str, ...] = ()
    local_dirs: tuple[str, ...] = ()
    download_gb: float = 0.0
    gpus: int = 1
    loaded_on: str | None = None

    def fetch(self) -> None:
        pass

    def applies(self, sample: dict, plan: dict | None) -> bool:
        return self.ops is None or sample["op"] in self.ops

    def load(self, device: str) -> None:
        raise NotImplementedError

    def edit(self, image, mask, prompt: str, seed: int = SEED):
        raise NotImplementedError


def output_dir(name: str):
    return EDITORS_DIR / name


def output_path(name: str, sample_id: str):
    return output_dir(name) / f"{sample_id}.png"


def runs_path(name: str):
    return output_dir(name) / "runs.jsonl"


def load_runs(name: str, version: int = DEFAULT_VERSION) -> dict[str, dict]:
    settings_version = get_editor(name).settings_version
    digests = {sid: row.get("digest") for sid, row in load_masks(version).items()}
    rows = {}
    for row in iter_jsonl(runs_path(name)):
        if row.get("plan") == prompt_id(version) and row.get("settings_version", 1) == settings_version:
            rows[row["id"]] = row
    return {sid: row for sid, row in rows.items()
            if not row.get("uses_mask", True) or row["status"] == "n/a"
            or (sid in digests and row.get("mask_digest") == digests[sid])}


def is_black(image) -> bool:
    low, high = zip(*image.getextrema())
    return max(high) <= 8 or all(highest - lowest <= 2 for lowest, highest in zip(low, high))


def paste_back(original, edited, mask):
    from PIL import Image, ImageFilter
    return Image.composite(edited, original, mask.filter(ImageFilter.GaussianBlur(FEATHER)))


def edit_one(editor: Editor, image, mask, prompt: str, seed: int = SEED):
    from PIL import Image

    edited = editor.edit(image, mask, prompt, seed).convert("RGB")
    if editor.keep_size and edited.size != image.size:
        edited = edited.resize(image.size, Image.Resampling.LANCZOS)
    status = "black" if is_black(edited) else "ok"
    if editor.uses_mask and editor.keep_size:
        edited = paste_back(image, edited, mask)
    return edited, status


def select_todo(editor: Editor, task: str, samples: list[dict], plans: dict, masks: dict, runs: dict,
                per_editor: int | None) -> tuple[list[dict], list[dict], list[dict]]:
    if editor.uses_mask or editor.uses_plan:
        unplanned = [sample["id"] for sample in samples if task in PLANNED_TASKS and sample["id"] not in plans]
        if unplanned:
            raise SystemExit(f"{len(unplanned)} samples have no plan yet (e.g. {unplanned[0]}): run `plan` first")
    if per_editor is not None:
        usable = [sample for sample in samples if editor.applies(sample, plans.get(sample["id"]))
                  and (not editor.uses_mask or masks.get(sample["id"], {}).get("status") == "ok")]
        chosen = {sample["id"] for sample in usable[:per_editor]}
        samples = [sample for sample in samples if sample["id"] in chosen]
    todo = [sample for sample in samples if runs.get(sample["id"], {}).get("status") not in FINAL]
    applies = [sample for sample in todo if editor.applies(sample, plans.get(sample["id"]))]
    if not editor.uses_mask:
        return samples, todo, applies
    missing = [sample["id"] for sample in applies if sample["id"] not in masks]
    if missing:
        raise SystemExit(f"{len(missing)} samples have no mask yet (e.g. {missing[0]}): run `masks` first")
    return samples, todo, [sample for sample in applies if masks[sample["id"]]["status"] == "ok"]


def recorder(editor: Editor, task: str, version: int, masks: dict):
    out = runs_path(editor.name)

    def record(sample, status, seconds=None, peak=None, error=None):
        digest = masks.get(sample["id"], {}).get("digest") if editor.uses_mask else None
        append_jsonl(out, [{"id": sample["id"], "task": task, "plan": prompt_id(version), "status": status,
                            "mask_digest": digest, "uses_mask": editor.uses_mask,
                            "settings_version": editor.settings_version, "seconds": seconds,
                            "gpu_peak_gb": peak, "model_id": editor.model_id,
                            "settings": {**editor.settings,
                                         "paste_back": editor.uses_mask and editor.keep_size,
                                         "keep_size": editor.keep_size, "feather": FEATHER},
                            "error": error, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}])
    return record


def record_skipped(editor: Editor, todo: list[dict], plans: dict, masks: dict, record) -> None:
    for sample in todo:
        if not editor.applies(sample, plans.get(sample["id"])):
            record(sample, "n/a")
        elif editor.uses_mask and masks[sample["id"]]["status"] != "ok":
            record(sample, "no-mask")


def edit_samples(editor: Editor, to_edit: list[dict], plans: dict, record) -> None:
    from PIL import Image

    from ..scorer.latency import gpu_peak_gb, reset_gpu_peak

    for index, sample in enumerate(to_edit):
        with Image.open(SAMPLES_DIR / sample["id"] / "original.jpg") as opened:
            image = opened.convert("RGB")
        if editor.uses_mask:
            with Image.open(mask_path(sample["id"])) as opened:
                mask = opened.convert("L")
            prompt = plans[sample["id"]]["prompt"] if sample["id"] in plans else sample["instruction"]
        else:
            mask, prompt = None, sample["instruction"]
        editor.op, editor.plan = sample["op"], plans.get(sample["id"])
        reset_gpu_peak()
        started = time.perf_counter()
        try:
            edited, status = edit_one(editor, image, mask, prompt)
        except Exception as error:
            seconds = round(time.perf_counter() - started, 2)
            record(sample, "failed", seconds, gpu_peak_gb(), f"{type(error).__name__}: {error}"[:500])
            print(f"{editor.name} {index + 1}/{len(to_edit)} {sample['id']} FAILED: {error}", flush=True)
            traceback.print_exc()
            if "out of memory" in str(error).lower():
                import torch
                torch.cuda.empty_cache()
            continue
        seconds = round(time.perf_counter() - started, 2)
        output_path(editor.name, sample["id"]).parent.mkdir(parents=True, exist_ok=True)
        edited.save(output_path(editor.name, sample["id"]))
        record(sample, status, seconds, gpu_peak_gb())
        print(f"{editor.name} {index + 1}/{len(to_edit)} {sample['id']} {status} {seconds:.1f} s", flush=True)


def run(editor: Editor, task: str, limit: int | None = None, device: str | None = None, allow_cpu: bool = False,
        client_name: str = DEFAULT_CLIENT, version: int | None = None, per_editor: int | None = None) -> dict:
    version = version or plan_version(task)
    if task not in editor.tasks:
        raise SystemExit(f"{editor.name} does not run on {task} (its tasks: {', '.join(editor.tasks)})")
    samples = load_task_samples(task, limit)
    plans, masks, runs = load_plans(client_name, version), load_masks(version), load_runs(editor.name, version)
    samples, todo, to_edit = select_todo(editor, task, samples, plans, masks, runs, per_editor)
    device = pick_device(device)
    check_heavy_run(device, len(to_edit), allow_cpu)
    record = recorder(editor, task, version, masks)
    record_skipped(editor, todo, plans, masks, record)
    if not to_edit:
        return summary(editor.name, task, samples, version)
    started = time.monotonic()
    if editor.loaded_on != device:
        editor.load(device)
        editor.loaded_on = device
        print(f"loaded {editor.name} on {device} in {time.monotonic() - started:.0f} s", flush=True)
    load_seconds = round(time.monotonic() - started, 1)
    edit_samples(editor, to_edit, plans, record)
    result = summary(editor.name, task, samples, version)
    write_json(output_dir(editor.name) / f"{task}.meta.json", {**result, "device": device,
                                                                "load_seconds": load_seconds})
    return result


def summary(name: str, task: str, samples: list[dict], version: int = DEFAULT_VERSION) -> dict:
    ids = {sample["id"] for sample in samples}
    rows = [row for row in load_runs(name, version).values() if row["task"] == task and row["id"] in ids]
    counts = {status: sum(row["status"] == status for row in rows) for status in STATUSES}
    seconds = [row["seconds"] for row in rows if row["status"] == "ok" and row["seconds"] is not None]
    peaks = [row["gpu_peak_gb"] for row in rows if row.get("gpu_peak_gb") is not None]
    return {"model": name, "task": task, **counts,
            "median_seconds": round(statistics.median(seconds), 2) if seconds else None,
            "gpu_peak_gb": max(peaks) if peaks else None}
