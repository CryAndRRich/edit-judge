import math

from ..common.dataset import iter_samples, text_of
from ..common.device import check_heavy_run, pick_device
from ..common.io import iter_jsonl, write_jsonl
from ..paths import EDITORS_DIR, SAMPLES_DIR
from . import editors_of
from .base import load_runs, output_path
from .plan import plan_version
from .samples import load_task_samples

DEFAULT_RUN = "mlp-siglip"


def scores_path(task: str):
    return EDITORS_DIR / task / "scores.jsonl"


def load_scores(task: str) -> dict[str, dict[str, float]]:
    scores = {}
    for row in iter_jsonl(scores_path(task)):
        scores.setdefault(row["id"], {})[row["edit"]] = row["score"]
    return scores


def top_humans(pairs: list[tuple[str, str, float]]) -> list[str]:
    wins, margin = {}, {}
    for winner, loser, prob in pairs:
        wins[winner] = wins.get(winner, 0) + 1
        wins.setdefault(loser, 0)
        margin[winner] = margin.get(winner, 0.0) + (prob - 0.5)
        margin[loser] = margin.get(loser, 0.0) - (prob - 0.5)
    if not wins:
        return []
    rank = {key: (wins[key], round(margin[key], 9)) for key in wins}
    best = max(rank.values())
    return sorted(key for key, value in rank.items() if value == best)


def top_human(pairs: list[tuple[str, str, float]]) -> str:
    return top_humans(pairs)[0]


def score(task: str, run_name: str = DEFAULT_RUN, device: str | None = None, allow_cpu: bool = False,
          version: int | None = None) -> dict:
    import torch

    from ..scorer.backbones import get_backbone
    from ..scorer.embed import square_image
    from ..scorer.latency import TrainedRun

    samples = load_task_samples(task)
    dataset = {sample["id"]: sample for sample in iter_samples()}
    version = version or plan_version(task)
    runs = {name: load_runs(name, version) for name in editors_of(task)}
    device = pick_device(device)
    check_heavy_run(device, len(samples), allow_cpu)
    run = TrainedRun(run_name, device)
    backbones = {name: get_backbone(name) for name in run.cfg["backbones"]}
    for backbone in backbones.values():
        backbone.load(device)
    rows = []
    for sample in samples:
        data = dataset.get(sample["id"])
        if data is None:
            continue
        tied = top_humans(data["pairs"])
        best, extra = tied[0], ({"top_tied": tied} if len(tied) > 1 else {})
        edits = [(f"human:{human_edit['image'].rsplit('.', 1)[0]}", SAMPLES_DIR / sample["id"] / human_edit["image"])
                 for human_edit in data["edits"]]
        edits += [(f"model:{name}", output_path(name, sample["id"])) for name, model_runs in runs.items()
                  if model_runs.get(sample["id"], {}).get("status") == "ok"]
        paths = [SAMPLES_DIR / sample["id"] / "original.jpg"] + [path for _, path in edits]
        batch = torch.stack([torch.from_numpy(square_image(path)).permute(2, 0, 1) for path in paths]).to(device)
        text = text_of(data, run.cfg["text"])
        encoded = {name: (backbone.encode_images(batch),
                          backbone.encode_text_batch([text]) if backbone.has_text else None)
                   for name, backbone in backbones.items()}
        for (edit, _), value in zip(edits, run.score(encoded)):
            rows.append({"id": sample["id"], "edit": edit, "score": round(math.exp(value), 4), "top_human": best,
                         **extra})
    write_jsonl(scores_path(task), rows)
    return {"task": task, "run": run_name, "samples": len({row["id"] for row in rows}), "edits": len(rows),
            "model_outputs": sum(row["edit"].startswith("model:") for row in rows)}
