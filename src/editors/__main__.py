import argparse
import json
import subprocess
import sys

from ..common.envs import ensure_env
from ..common.gpus import stream
from ..paths import EDITORS_DIR, REPO_ROOT
from . import EDITORS, TASKS, editors_of, get_editor


def env_log(name: str):
    path = EDITORS_DIR / "logs" / f"env-{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def run_all(tasks: list[str], models: list[str], limit: int | None = None, extra: list[str] | None = None) -> dict:
    codes = {}
    for name in models:
        editor = get_editor(name)
        own_tasks = [task for task in tasks if task in editor.tasks]
        if not own_tasks:
            print(f"=== {name}: none of its tasks in {', '.join(tasks)}", flush=True)
            codes[name] = "no task"
            continue
        log_path = env_log(name)
        try:
            with open(log_path, "w") as log:
                python = ensure_env(editor.install, log, editor.isolated)
        except subprocess.CalledProcessError:
            print(f"FAILED environment for {name}; see {log_path}", flush=True)
            codes[name] = "environment failed"
            continue
        print(f"=== {name} ({', '.join(own_tasks)})", flush=True)
        command = [python, "-u", "-m", "src.editors", "run", "--tasks", ",".join(own_tasks), "--model", name]
        command += (["--limit", str(limit)] if limit is not None else []) + (extra or [])
        codes[name] = stream(command, REPO_ROOT)
        print(f"=== {'done' if codes[name] == 0 else 'FAILED'} {name}", flush=True)
    return codes


def setup(models: list[str]) -> dict:
    results = {}
    for name in models:
        editor = get_editor(name)
        log_path = env_log(name)
        print(f"=== {name} ({editor.download_gb} GB)", flush=True)
        try:
            with open(log_path, "w") as log:
                python = ensure_env(editor.install, log, editor.isolated)
        except subprocess.CalledProcessError:
            results[name] = f"environment failed; see {log_path}"
            continue
        try:
            editor.fetch()
        except Exception as error:
            results[name] = f"fetch failed: {error!r}"
            continue
        results[name] = "ok" + ("" if python == sys.executable else f" (own environment {python})")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.editors",
                                     description="Run and score the editing models per task.")
    parser.add_argument("command", choices=["list", "info", "fetch", "setup", "samples", "plan", "masks", "run",
                                                "runall", "score", "report", "summary"])
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--tasks", help="run, runall: comma-separated tasks, one after another in one process")
    parser.add_argument("--model", help="run: the editor")
    parser.add_argument("--models", help="runall, setup: comma-separated editors (default: every editor of the "
                                         "task; setup: every registered editor)")
    parser.add_argument("--size", type=int, default=30, help="samples: samples per task")
    parser.add_argument("--limit", type=int, help="plan, masks, run, runall: the first N samples only (smoke: 5)")
    parser.add_argument("--per-editor", type=int,
                        help="run, runall: the first N samples each editor applies to (quick test)")
    parser.add_argument("--client", default="qwen2.5-vl-7b", help="plan: the VLM (src/instructions/clients)")
    parser.add_argument("--prompt-version", type=int,
                        help="plan, masks, run, score, report: the plan prompt prompts/plan_v<k>.txt (default: the "
                             "task's, plan.TASK_VERSIONS: remove 2, add_replace 3, change_color and formatting 4). "
                             "With --tasks (and runall) it applies only to the tasks that have plans of that "
                             "version; the others keep their own")
    parser.add_argument("--run", default="mlp-siglip", help="score: the scorer run (work/scorer/runs/<run>)")
    parser.add_argument("--no-sheets", action="store_true", help="report: no contact sheets")
    parser.add_argument("--device")
    parser.add_argument("--allow-cpu", action="store_true", help="allow a large run without a GPU (approved only)")
    return parser


def task_version(task: str, requested: int | None, client_name: str, from_list: bool) -> int | None:
    from .plan import load_plans, plan_version
    from .samples import load_task_samples

    if requested is None or not from_list or requested == plan_version(task):
        return requested
    ids = {sample["id"] for sample in load_task_samples(task)}
    if ids & set(load_plans(client_name, requested)):
        return requested
    print(f"{task}: no plans of plan_v{requested}; it keeps plan_v{plan_version(task)}", flush=True)
    return None


def show_info() -> None:
    rows = []
    for name in EDITORS:
        editor = get_editor(name)
        rows.append({"name": name, "tasks": list(editor.tasks), "ops": editor.ops, "uses_mask": editor.uses_mask,
                     "uses_plan": editor.uses_plan, "repos": list(editor.repos),
                     "local_dirs": list(editor.local_dirs), "download_gb": editor.download_gb,
                     "gpus": editor.gpus, "install": list(editor.install), "isolated": editor.isolated})
    print(json.dumps(rows))


def show_list() -> None:
    for name in EDITORS:
        editor = get_editor(name)
        print(f"{name:14} {','.join(editor.tasks):12} {editor.model_id}"
              + (f"  [env: {'; '.join(editor.install)}]" if editor.install else ""))


def make_samples(task: str, size: int) -> None:
    from .samples import select
    rows = select(task, size)
    counts = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print(json.dumps({"task": task, "samples": len(rows), "categories": counts}, indent=1))


def run_model(args, tasks: list[str], common: dict) -> None:
    from .base import run
    editor, result, failed = get_editor(args.model), {}, False
    for task in tasks:
        try:
            version = task_version(task, args.prompt_version, args.client, bool(args.tasks))
            result[task] = run(editor, task, limit=args.limit, per_editor=args.per_editor, client_name=args.client,
                               version=version, **common)
        except SystemExit as stop:
            print(f"{args.model} {task}: {stop}", flush=True)
            result[task], failed = str(stop), True
        print(json.dumps(result[task], indent=1), flush=True)
    if failed:
        sys.exit(1)


def run_every_model(args, tasks: list[str]) -> dict:
    models = args.models.split(",") if args.models else \
        [name for name in EDITORS if any(name in editors_of(task) for task in tasks)]
    extra = (["--device", args.device] if args.device else []) + (["--allow-cpu"] if args.allow_cpu else [])
    extra += ["--per-editor", str(args.per_editor)] if args.per_editor is not None else []
    extra += ["--client", args.client]
    extra += ["--prompt-version", str(args.prompt_version)] if args.prompt_version else []
    result = run_all(tasks, models, args.limit, extra)
    if any(code != 0 for code in result.values()):
        print(json.dumps(result, indent=1))
        sys.exit(1)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        show_info()
        return
    if args.command == "fetch":
        if not args.model:
            parser.error("fetch needs --model")
        get_editor(args.model).fetch()
        print(f"fetched {args.model}")
        return
    if args.command == "setup":
        results = setup(args.models.split(",") if args.models else list(EDITORS))
        print(json.dumps(results, indent=1))
        if any(status != "ok" and not status.startswith("ok ") for status in results.values()):
            sys.exit(1)
        return
    if args.command == "summary":
        from .report import overview
        print(overview())
        return
    tasks = args.tasks.split(",") if args.tasks else [args.task] if args.task else []
    if any(task not in TASKS for task in tasks):
        parser.error(f"unknown task in {args.tasks}")
    if args.tasks and args.command not in ("run", "runall"):
        parser.error("--tasks is for run and runall; the other commands take --task")
    if args.command != "list" and not tasks:
        parser.error("--task is required")
    common = {"device": args.device, "allow_cpu": args.allow_cpu}
    plan_args = {"client_name": args.client, "version": args.prompt_version}
    if args.command == "list":
        show_list()
        return
    if args.command == "samples":
        make_samples(args.task, args.size)
        return
    if args.command == "run":
        if not args.model:
            parser.error("run needs --model")
        run_model(args, tasks, common)
        return
    if args.command == "plan":
        from .plan import run
        result = run(args.task, limit=args.limit, **plan_args, **common)
    elif args.command == "masks":
        from .grounding import run
        result = run(args.task, limit=args.limit, **plan_args, **common)
    elif args.command == "runall":
        result = run_every_model(args, tasks)
    elif args.command == "score":
        from .score import score
        result = score(args.task, args.run, version=args.prompt_version, **common)
    else:
        from .report import report
        print(report(args.task, sheets=not args.no_sheets, **plan_args))
        return
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
