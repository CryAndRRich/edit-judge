import importlib
import shutil
import subprocess
import time
from pathlib import Path

from ...common.envs import ensure_env
from ...common.gpus import log_progress, log_tail, stream
from ...common.io import write_json
from ...paths import REPO_ROOT, SCORER_DIR
from ..embed import part_suffix
from .base import edit_items, scored_ids

REWARD_MODELS: dict[str, str] = {
    "imagereward": ".imagereward:ImageRewardModel",
    "editreward": ".editreward:EditReward",
    "qwen-judge": ".vlm_judge:QwenJudge",
    "editscore": ".vlm_judge:EditScoreJudge",
}


def get_reward_model(name: str):
    target = REWARD_MODELS.get(name)
    if target is None:
        raise SystemExit(f"no reward model {name!r}; registered: {sorted(REWARD_MODELS)}")
    module, class_name = target.split(":")
    return getattr(importlib.import_module(module, __name__), class_name)()


def run_all(models: list[str], split: str = "test", text_kind: str = "instruction", max_hours: float = 10.0,
            limit: int | None = None, shard: tuple[int, int] | None = None) -> dict:
    started = time.monotonic()
    logs = SCORER_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    exit_codes = {}
    for name in models:
        hours_left = max_hours - (time.monotonic() - started) / 3600
        if hours_left < 0.05:
            log_progress(f"no time left for {name}")
            break
        model = get_reward_model(name)
        log_progress(f"environment for {name} (pip install, a few minutes the first time; log: env-{name}.log)")
        env_log = logs / f"env-{name}.log"
        try:
            with open(env_log, "a") as log:
                python = ensure_env(model.install, log, model.isolated)
        except subprocess.CalledProcessError as error:
            log_progress(f"FAILED environment for {name} ({' '.join(map(str, error.cmd))[:200]}), end of the log:")
            print(log_tail(env_log, 25), flush=True)
            exit_codes[name] = "environment failed"
            continue
        free = shutil.disk_usage("/tmp" if Path("/tmp").exists() else REPO_ROOT).free / 1e9
        log_progress(f"start {name} ({hours_left:.2f} h left, {free:.0f} GB free on disk)")
        command = [python, "-u", "-m", "src.scorer", "reward", "--model", name, "--split", split, "--text", text_kind,
                   "--max-hours", f"{hours_left:.3f}"] + (["--limit", str(limit)] if limit else [])
        command += ["--shard", f"{shard[0]}/{shard[1]}"] if shard else []
        exit_codes[name] = stream(command, REPO_ROOT)
        log_progress(f"{'done' if exit_codes[name] == 0 else 'FAILED'} {name}")
    items = edit_items(split, text_kind)
    wanted = {item.image_id for item in (items[shard[0]::shard[1]] if shard else items)}
    status = {name: {"scored": len(scored_ids(name) & wanted), "left": len(wanted - scored_ids(name)),
                     "exit_code": exit_codes.get(name)} for name in models}
    summary = {"split": split, "text": text_kind, "shard": f"{shard[0]}/{shard[1]}" if shard else None,
               "edits": len(wanted), "models": status,
               "complete": all(entry["left"] == 0 for entry in status.values()),
               "hours": round((time.monotonic() - started) / 3600, 2)}
    write_json(SCORER_DIR / "baselines" / f"summary-{'-'.join(models)}{part_suffix(shard)}.json", summary)
    return summary
