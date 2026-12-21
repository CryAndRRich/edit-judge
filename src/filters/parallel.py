import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

from ..common.envs import ensure_env
from ..common.gpus import STATUS_SECONDS, gpu_count, last_line, log_progress
from ..paths import FILTERS_DIR, REPO_ROOT
from . import get_detector, registry

SLOW_FIRST = ["nemo", "opennsfw2", "ocr", "yolo", "nudenet", "clip", "laion", "efficientnet"]


def prepare_envs(task: str, models: list[str], logs) -> dict[str, str | Exception]:
    detectors = {model: get_detector(task, model) for model in models}
    installs = {model: (detector.install, detector.isolated) for model, detector in detectors.items()}
    unique = sorted(set(installs.values()))
    log_progress(f"building {sum(bool(install) for install, _ in unique)} environments for {', '.join(models)}")

    def build(spec):
        install, isolated = spec
        group = "-".join(model for model in models if installs[model] == spec)
        started = time.monotonic()
        with open(logs / f"env-{group}.log", "a") as log:
            python = ensure_env(install, log, isolated)
        if install:
            log_progress(f"environment for {group} ready in {time.monotonic() - started:.0f} s")
        return python

    with ThreadPoolExecutor(3) as pool:
        futures = {spec: pool.submit(build, spec) for spec in unique}
    pythons = {}
    for model in models:
        try:
            pythons[model] = futures[installs[model]].result()
        except Exception as error:  # noqa
            pythons[model] = error
            log_progress(f"environment for {model} FAILED: {error}")
    return pythons


def plan_jobs(models: list[str], n_workers: int, shard: bool) -> list[tuple[str, tuple[int, int] | None]]:
    if shard and n_workers > 1:
        return [(model, (index, n_workers)) for model in models for index in range(n_workers)]
    slow_first = sorted(models, key=lambda model: SLOW_FIRST.index(model) if model in SLOW_FIRST else 99)
    return [(model, None) for model in slow_first]


def job_command(python: str, task: str, model: str, on: str, part: tuple[int, int] | None, limit: int | None,
                latency: int, sets: list[str] | None) -> list[str]:
    command = [python, "-m", "src.filters", "run", "--task", task, "--model", model, "--on", on]
    command += ["--shard", f"{part[0]}/{part[1]}"] if part else []
    command += ["--limit", str(limit)] if limit else []
    command += ["--latency", str(latency)] if latency and not part else []
    command += ["--sets", ",".join(sets)] if sets else []
    return command


def text_since(path, offset: int) -> str:
    with open(path, "rb") as handle:
        handle.seek(offset)
        return handle.read().decode(errors="ignore")


def run_job(command: list[str], gpu: int | None, log_path, loaded: threading.Event) -> int:
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)) if gpu is not None else None
    offset = log_path.stat().st_size if log_path.exists() else 0
    with open(log_path, "a") as log:
        process = subprocess.Popen(command, cwd=REPO_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   text=True)
        while process.poll() is None:
            if not loaded.is_set() and "loaded " in text_since(log_path, offset):
                loaded.set()
            time.sleep(2)
    loaded.set()
    return process.returncode


def run_queue(task: str, on: str, jobs: list, pythons: dict, gpus: int, n_workers: int, logs, limit: int | None,
              latency: int, sets: list[str] | None) -> dict:
    queue: Queue = Queue()
    for job in jobs:
        queue.put(job)
    loaded = {model: threading.Event() for model, _ in jobs}
    results, lock, running = {}, threading.Lock(), {}

    def worker(gpu: int | None):
        while True:
            try:
                model, part = queue.get_nowait()
            except Empty:
                return
            if part and part[0] > 0:
                loaded[model].wait()
            name = f"{task}-{model}" + (f"-{part[0]}" if part else "")
            log_path = logs / f"{name}.log"
            job_started = time.monotonic()
            log_progress(f"start {name} on GPU {gpu}")
            with lock:
                running[name] = log_path
            returncode = run_job(job_command(pythons[model], task, model, on, part, limit, latency, sets), gpu,
                                 log_path, loaded[model])
            with lock:
                running.pop(name, None)
                results[name] = {"gpu": gpu, "returncode": returncode,
                                 "seconds": round(time.monotonic() - job_started), "log": str(log_path)}
            outcome = "done" if returncode == 0 else "FAILED"
            log_progress(f"{outcome} {name} on GPU {gpu} in {results[name]['seconds']} s"
                         + ("" if returncode == 0 else f": {last_line(log_path)}"))

    def monitor(stop: threading.Event):
        while not stop.wait(STATUS_SECONDS):
            with lock:
                snapshot = dict(running)
            for name, path in snapshot.items():
                log_progress(f"  {name}: {last_line(path) or 'starting'}")

    workers = [threading.Thread(target=worker, args=(gpu if gpus else None,)) for gpu in range(n_workers)]
    stop = threading.Event()
    threading.Thread(target=monitor, args=(stop,), daemon=True).start()
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    stop.set()
    return results


def multirun(task: str, on: str, models: list[str] | None = None, gpus: int | None = None, limit: int | None = None,
             latency: int = 0, sets: list[str] | None = None) -> dict:
    models = models or sorted(registry(task))
    gpus = gpu_count() if gpus is None else gpus
    logs = FILTERS_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    pythons = prepare_envs(task, models, logs)
    env_seconds = round(time.monotonic() - started)
    failed = {model: f"environment: {python}" for model, python in pythons.items() if isinstance(python, Exception)}
    n_workers = max(gpus, 1)
    jobs = plan_jobs([model for model in models if model not in failed], n_workers, on == "dataset")
    log_progress(f"{len(jobs)} jobs on {n_workers} {'GPU' if gpus else 'CPU worker'}{'s' if n_workers > 1 else ''}: "
                 + ", ".join(model + (f" {part[0]}/{part[1]}" if part else "") for model, part in jobs))
    results = run_queue(task, on, jobs, pythons, gpus, n_workers, logs, limit, latency, sets)
    failed.update({name: f"exit {result['returncode']}, see {result['log']}"
                   for name, result in results.items() if result["returncode"]})
    return {"task": task, "on": on, "gpus": gpus, "environments_seconds": env_seconds,
            "seconds": round(time.monotonic() - started), "jobs": results, "failed": failed}
