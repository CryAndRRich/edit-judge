import statistics

from ..common.dataset import iter_samples
from ..common.io import iter_jsonl
from ..paths import EDITORS_DIR, SAMPLES_DIR
from . import TASKS, editors_of, get_editor
from .base import PLANNED_TASKS, STATUSES, load_runs, output_path, summary
from .grounding import MASK_OPS, load_masks, mask_path
from .plan import DEFAULT_CLIENT, load_plans, plan_version
from .samples import load_task_samples, samples_path
from .score import load_scores, scores_path, top_human

TILE = 224
ROWS_PER_SHEET = 8
FAILED_SCORE = 0.0


def applied_scores(task: str, models: list[str], version: int | None = None) -> dict[str, dict[str, float | None]]:
    version = version or plan_version(task)
    scores = load_scores(task)
    runs = {name: {sid: row for sid, row in load_runs(name, version).items() if row.get("task", task) == task}
            for name in models}
    result = {}
    for sample_id, edits in scores.items():
        result[sample_id] = {name: edits.get(f"model:{name}") for name in models
                             if runs[name].get(sample_id, {}).get("status", "n/a") != "n/a"}
    return result


def model_scores(task: str, models: list[str], version: int | None = None) -> dict[str, dict]:
    scores = load_scores(task)
    top = {}
    for row in iter_jsonl(scores_path(task)):
        top[row["id"]] = row.get("top_tied") or [row["top_human"]]
    applied = applied_scores(task, models, version)
    result = {}
    for name in models:
        values, beats_top, beats_share, best_model, scored = [], [], [], [], 0
        for sample_id, by_model in applied.items():
            if name not in by_model:
                continue
            edits = scores[sample_id]
            mine = by_model[name]
            scored += mine is not None
            mine = FAILED_SCORE if mine is None else mine
            humans = [edit_score for edit_key, edit_score in edits.items() if edit_key.startswith("human:")]
            tops = [edits.get(f"human:{key}") for key in top.get(sample_id, [])]
            values.append(mine)
            beats_top.append(bool(tops) and all(value is not None and mine > value for value in tops))
            beats_share.append(sum(mine > edit_score for edit_score in humans) / len(humans) if humans else 0.0)
            rivals = [FAILED_SCORE if value is None else value for other, value in by_model.items() if other != name]
            if rivals:
                best_model.append(mine > FAILED_SCORE and all(mine > value for value in rivals))
        count = len(values)
        result[name] = {"scored": scored, "n": count, "rivals": len(best_model),
                        "mean_score": statistics.mean(values) if count else None,
                        "beats_top_human": sum(beats_top) / count if count else None,
                        "beats_humans": statistics.mean(beats_share) if count else None,
                        "best_model": sum(best_model) / len(best_model) if best_model else None}
    return result


def percent(value) -> str:
    return "-" if value is None else f"{value:.0%}"


def number(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def tile(path, label: str, mask=None):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (TILE, TILE + 16), (40, 40, 40))
    if path is not None and path.exists():
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        if mask is not None and mask.exists():
            with Image.open(mask) as opened_mask:
                red = Image.new("RGB", image.size, (255, 0, 0))
                overlay = opened_mask.convert("L").resize(image.size)
                image = Image.composite(Image.blend(image, red, 0.5), image, overlay)
        image.thumbnail((TILE, TILE))
        canvas.paste(image, ((TILE - image.width) // 2, 16 + (TILE - image.height) // 2))
    ImageDraw.Draw(canvas).text((4, 2), label[:34], fill=(255, 255, 255))
    return canvas


def best_human_edits(ids: set[str]) -> dict[str, str]:
    return {sample["id"]: top_human(sample["pairs"]) for sample in iter_samples() if sample["id"] in ids}


def contact_sheets(task: str, samples: list[dict], models: list[str], version: int) -> list:
    from PIL import Image

    masks = load_masks(version)
    runs = {name: load_runs(name, version) for name in models}
    if any(candidate["op"] in MASK_OPS for candidate in samples):
        samples = [candidate for candidate in samples if candidate["id"] in masks or candidate["op"] not in MASK_OPS]
    top = best_human_edits({candidate["id"] for candidate in samples})
    scores = load_scores(task)
    folder = EDITORS_DIR / task / "sheets"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("sheet-*.jpg"):
        old.unlink()
    columns = 3 + len(models)
    written = []
    for start in range(0, len(samples), ROWS_PER_SHEET):
        chunk = samples[start:start + ROWS_PER_SHEET]
        sheet = Image.new("RGB", (columns * TILE, len(chunk) * (TILE + 16)), (20, 20, 20))
        for row, sample in enumerate(chunk):
            sid = sample["id"]
            original = SAMPLES_DIR / sid / "original.jpg"
            human = top.get(sid)
            tiles = [tile(original, f"{sid} {sample['op']}"),
                     tile(original, f"mask {masks.get(sid, {}).get('status', '-')}",
                          mask_path(sid) if masks.get(sid, {}).get("status") == "ok" else None),
                     tile(SAMPLES_DIR / sid / f"{human}.jpg" if human else None,
                          f"best human {human or ''} {scores.get(sid, {}).get(f'human:{human}', '')}")]
            for name in models:
                value = scores.get(sid, {}).get(f"model:{name}")
                status = runs[name].get(sid, {}).get("status", "-")
                tiles.append(tile(output_path(name, sid) if status == "ok" else None,
                                  f"{name} {status if status != 'ok' else ''} {'' if value is None else value}"))
            for column, image in enumerate(tiles):
                sheet.paste(image, (column * TILE, row * (TILE + 16)))
        path = folder / f"sheet-{start // ROWS_PER_SHEET + 1:02d}.jpg"
        sheet.save(path, quality=85)
        written.append(path)
    return written


def plan_lines(plans: dict, masks: dict) -> list[str]:
    lines = ["## Plans and masks", "",
             "| Planned | With problems | Masks ok | No mask | Median share masked |", "|---|---|---|---|---|"]
    coverage = [mask_row["coverage"] for mask_row in masks.values() if mask_row["status"] == "ok"]
    ops = sorted({mask_row["op"] for mask_row in masks.values()})
    lines.append(f"| {len(plans)} | {sum(bool(plan_row['problems']) for plan_row in plans.values())} | "
                 f"{sum(mask_row['status'] == 'ok' for mask_row in masks.values())} | "
                 f"{sum(mask_row['status'] == 'no-mask' for mask_row in masks.values())} | "
                 f"{percent(statistics.median(coverage)) if coverage else '-'} |")
    by_source = {}
    for mask_row in masks.values():
        for source in {box[-1] for box in mask_row["boxes"]} or {"-"}:
            by_source[source] = by_source.get(source, 0) + 1
    by_op = {op: [mask_row for mask_row in masks.values() if mask_row["op"] == op] for op in ops}
    lines += ["", "Masks by op: " + ", ".join(f"{op} {sum(mask_row['status'] == 'ok' for mask_row in rows)}/{len(rows)}"
                                          for op, rows in by_op.items()),
              "Boxes from: " + ", ".join(f"{key} {value}" for key, value in sorted(by_source.items())) +
              " (dino: Grounding DINO inside Qwen's box; qwen: Qwen's box, DINO found nothing there; plan: add)"]
    actions = {}
    for plan in plans.values():
        if plan.get("action"):
            actions[plan["action"]] = actions.get(plan["action"], 0) + 1
    if actions:
        lines.append("Format actions: " + ", ".join(f"{key} {value}" for key, value in sorted(actions.items())))
    return lines + [""]


def report(task: str, client_name: str = DEFAULT_CLIENT, version: int | None = None, sheets: bool = True) -> str:
    version = version or plan_version(task)
    samples = load_task_samples(task)
    ids = {sample["id"] for sample in samples}
    plans = {key: value for key, value in load_plans(client_name, version).items() if key in ids}
    masks = {key: value for key, value in load_masks(version).items() if key in ids}
    models = editors_of(task)
    lines = [f"# Editing models: {task}", "",
             f"{len(samples)} dev samples ({', '.join(sorted({sample['op'] for sample in samples}))}); "
             f"plans by {client_name} "
             f"(plan_v{version}); masks by Grounding DINO + SAM 2.1 (add: the plan's box).", ""]
    if task in PLANNED_TASKS:
        lines += plan_lines(plans, masks)
    lines += ["## Runs", "",
              "| Model | Input | Ok | Failed | Black | No mask | n/a | Median s / image | Peak GPU GB |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name in models:
        counts = summary(name, task, samples, version)
        editor = get_editor(name)
        kind = ("mask" if editor.uses_mask else "instruction") + (f" ({', '.join(editor.ops)})" if editor.ops else "")
        lines.append(f"| {name} | {kind} | {counts['ok']} | {counts['failed']} | {counts['black']} | "
                     f"{counts['no-mask']} | {counts['n/a']} | "
                     f"{counts['median_seconds'] if counts['median_seconds'] is not None else '-'} | "
                     f"{counts['gpu_peak_gb'] if counts['gpu_peak_gb'] is not None else '-'} |")
    failures = [(name, row) for name in models for row in load_runs(name, version).values()
                if row["id"] in ids and row["status"] in ("failed", "black")]
    if failures:
        lines += ["", "Failures (last attempt):", ""]
        lines += [f"- {name} {row['id']}: {row['status']} {row.get('error') or ''}" for name, row in failures[:20]]
    if scores_path(task).exists():
        lines += ["", "## Scorer", "",
                  "| Model | Scored | n | Mean score | Above the best human edit | Share of human edits beaten | "
                  "Best model | Rivals |", "|---|---|---|---|---|---|---|---|"]
        for name, metrics in model_scores(task, models, version).items():
            lines.append(f"| {name} | {metrics['scored']} | {metrics['n']} | {number(metrics['mean_score'])} | "
                         f"{percent(metrics['beats_top_human'])} | {percent(metrics['beats_humans'])} | "
                         f"{percent(metrics['best_model'])} | {metrics['rivals']} |")
        lines += ["", "n: scored samples the model applies to; a failed, black or no-mask output counts as the worst "
                  "score (0). Best model: above every other model that applies to the sample, over the Rivals samples "
                  "that have one.",
                  "The scorer learned from human edits; check the contact sheets before trusting these shares."]
    if sheets:
        written = contact_sheets(task, samples, models, version)
        lines += ["", "## Contact sheets (team only)", ""]
        lines += [f"- `{path.relative_to(EDITORS_DIR)}`" for path in written]
    text = "\n".join(lines) + "\n"
    out = EDITORS_DIR / task / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def overview() -> str:
    counts = [len(load_task_samples(task)) for task in TASKS if samples_path(task).exists()]
    typical = round(statistics.median(counts)) if counts else 0
    interval = f"about +-{98 / typical ** 0.5:.0f} points at 50%" if typical else "unknown"
    lines = ["# Editing models: all tasks", "",
             "n: the scored samples the model applies to (not n/a); a failed, black or no-mask output counts as the "
             "worst score (0). Mean score: the mean of the scorer's (mlp-siglip) scores over those n, above 0 for a "
             "real output, higher is better. Shares from the scorer over the same n: Above best = the output beats "
             "the best human edit; Humans beaten = mean share of the human edits it beats; Best model = it beats "
             "every other model that applies to the sample, over the Rivals samples that have one. About "
             f"{typical} dev samples per task: 95% intervals are {interval}.", "",
             "| Task | Model | Ok | Failed | n/a | Median s / image | Peak GPU GB | Scored | n | Mean score | "
             "Above best | Humans beaten | Best model | Rivals |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for task in TASKS:
        if not samples_path(task).exists():
            continue
        samples = load_task_samples(task)
        version = plan_version(task)
        models = editors_of(task)
        scores = model_scores(task, models, version) if scores_path(task).exists() else {}
        for name in models:
            runs = summary(name, task, samples, version)
            if not any(runs[status] for status in STATUSES):
                continue
            score = scores.get(name, {})
            lines.append(f"| {task} | {name} | {runs['ok']} | {runs['failed'] + runs['black']} | {runs['n/a']} | "
                         f"{runs['median_seconds'] if runs['median_seconds'] is not None else '-'} | "
                         f"{runs['gpu_peak_gb'] if runs['gpu_peak_gb'] is not None else '-'} | "
                         f"{score.get('scored', '-')} | {score.get('n', '-')} | {number(score.get('mean_score'))} | "
                         f"{percent(score.get('beats_top_human'))} | "
                         f"{percent(score.get('beats_humans'))} | {percent(score.get('best_model'))} | "
                         f"{score.get('rivals', '-')} |")
    text = "\n".join(lines) + "\n"
    out = EDITORS_DIR / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text
