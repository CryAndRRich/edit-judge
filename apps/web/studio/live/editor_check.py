import gc
import logging
import time

from .env import add_repo_path
from .gpu_cache import GpuEditors, move_to

log = logging.getLogger("studio.live")


CHECK_PROMPTS = {
    "remove": "",
    "replace": "a red armchair",
    "add": "Add a red balloon in the sky.",
    "light": "Brighten this dark photo.",
    "enhance": "Make the photo sharper and clearer.",
    "restore": "Restore this old photo.",
    "colorize": "Colorize this black and white photo.",
    "cutout": "Remove the background.",
    "open": "Make it look like a winter day.",
}
CHECK_PLANS = {
    "plain-code": {"action": "flip", "direction": "horizontal"},
    "sdxl-outpaint": {"action": "extend", "direction": "right", "scale": 1.3,
                      "prompt": "the same scene, continued to the right"},
}


def check_op(editor) -> str:
    if editor.ops:
        return editor.ops[0]
    return {"remove": "remove", "add_replace": "replace", "enhance": "enhance", "restore": "restore",
            "change_color": "recolor", "formatting": "format"}.get(editor.tasks[0], "open")


def same_image(first, second, tolerance: float = 3.0) -> bool:
    import numpy as np
    if first.size != second.size:
        return False
    difference = np.abs(np.asarray(first, dtype=np.float32) - np.asarray(second, dtype=np.float32))
    return float(difference.mean()) <= tolerance


def check_editors(names: list[str], image) -> list[dict]:
    import torch
    from PIL import Image, ImageDraw

    add_repo_path()
    from src.editors.base import edit_one

    editors = GpuEditors(budget_gb=1e9)
    width, height = image.size
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rectangle([width * 0.35, height * 0.35, width * 0.65, height * 0.65], fill=255)
    results = []
    for name in names:
        row = {"model": name, "status": "ok", "offload": False, "error": None}
        started = time.monotonic()
        try:
            torch.cuda.reset_peak_memory_stats()
            editor = editors.get(name)
            row["load_s"] = round(time.monotonic() - started, 1)
            op = check_op(editor)
            plan = {"op": op, "prompt": CHECK_PROMPTS.get(op, "a natural scene"), **CHECK_PLANS.get(name, {})}
            editor.op, editor.plan = op, plan
            prompt = (plan["prompt"] if op != "remove" else "") if editor.uses_mask else CHECK_PROMPTS.get(op, "")
            edit_mask = mask if editor.uses_mask else None
            began = time.monotonic()
            first, status = edit_one(editor, image, edit_mask, prompt)
            row.update(status=status, first_edit_s=round(time.monotonic() - began, 1), size=list(first.size))
            try:
                began = time.monotonic()
                move_to(editor, "cpu")
                torch.cuda.empty_cache()
                move_to(editor, "cuda")
                row["ram_load_s"] = round(time.monotonic() - began, 1)
                began = time.monotonic()
                second, _ = edit_one(editor, image, edit_mask, prompt)
                row["edit_s"] = round(time.monotonic() - began, 1)
                row["offload"] = same_image(first, second)
            except Exception as error:
                row["offload_error"] = f"{type(error).__name__}: {error}"[:200]
            editors.stats.record(name, mean=False, offload=row["offload"],
                                 edit_s=row.get("edit_s", row["first_edit_s"]),
                                 ram_load_s=row.get("ram_load_s", 0.0))
        except Exception as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}"[:300])
            log.exception("check of %s failed", name)
        row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if name in editors.on_gpu:
            editors.on_gpu.pop(name)
        editor = None
        gc.collect()
        torch.cuda.empty_cache()
        results.append(row)
        print(f"{name:16} {row['status']:7} load {row.get('load_s', '-'):>5} s  edit {row.get('edit_s', '-'):>5} s  "
              f"RAM->GPU {row.get('ram_load_s', '-'):>4} s  offload {'yes' if row['offload'] else 'no':3}  "
              f"peak {row['peak_gb']:5.1f} GB  {row['error'] or row.get('offload_error') or ''}", flush=True)
    return results
