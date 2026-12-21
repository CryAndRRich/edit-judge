import asyncio
import io
import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import result_cache
from .catalog import WEB_DIR, spread
from .live import backend as live
from .live.env import use_real
from .models.editing_model import WORK_MAX_SIDE
from .models.imageops import limit_size
from .models.model_runner import ModelRunner
from .request.assistant import pick_models, understand
from .request.router import ROUTER
from .result_cache import EditContext, ResultCache, output_tag
from .scoring.scorer import ImageScorer

log = logging.getLogger("studio.pipeline")

WEB_ROOT = WEB_DIR / "studio"
UPLOAD_DIR = Path(os.environ.get("EJ_WEB_UPLOADS") or WEB_ROOT / "uploads")
OUTPUT_DIR = Path(os.environ.get("EJ_WEB_OUTPUTS") or WEB_ROOT / "outputs")
SAMPLES_DIR = WEB_DIR / "dev_split"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_PIXELS = 60_000_000
STORE_MAX_SIDE = 2048
KEEP_RUNS = int(os.environ.get("EJ_WEB_KEEP_RUNS", "40"))
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF", "MPO"}
ID_RE = re.compile(r"^[0-9a-f]{32}$")
WIDE_MODES = ("I", "I;16", "I;16B", "I;16L", "I;16N")

Image.MAX_IMAGE_PIXELS = MAX_UPLOAD_PIXELS


class PipelineError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def to_eight_bit(image: Image.Image) -> Image.Image:
    values = np.asarray(image, dtype=np.float64)
    scale = 257.0 if values.max(initial=0) > 255 else 1.0
    return Image.fromarray(np.clip(values / scale + 0.5, 0, 255).astype(np.uint8), "L")


def flatten_upload(image: Image.Image) -> Image.Image:
    if image.mode in WIDE_MODES:
        image = to_eight_bit(image)
    if image.mode in ("RGBA", "LA", "PA", "P", "RGBa", "La") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)
    return image.convert("RGB")


def save_upload(data: bytes, filename: str | None) -> dict:
    if not data:
        raise PipelineError(400, "the file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise PipelineError(413, f"the file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = probe.format
            if probe.width * probe.height > MAX_UPLOAD_PIXELS:
                raise PipelineError(413, "the image has too many pixels")
            probe.verify()
        image = Image.open(io.BytesIO(data))
        if image_format not in ALLOWED_FORMATS:
            raise PipelineError(415, f"unsupported image format {image_format}; use JPEG, PNG, WebP, BMP, TIFF or GIF")
        image.seek(0)
        transparency = image.info.get("transparency")
        image = ImageOps.exif_transpose(image)
        if transparency is not None:
            image.info["transparency"] = transparency
        image = limit_size(flatten_upload(image), STORE_MAX_SIDE)
    except PipelineError:
        raise
    except Image.DecompressionBombError:
        raise PipelineError(413, "the image has too many pixels") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise PipelineError(415, f"not a readable image ({type(error).__name__})") from error
    if min(image.size) < 16:
        raise PipelineError(422, "the image is too small (at least 16 x 16 pixels)")
    image_id = uuid.uuid4().hex
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{image_id}.jpg"
    image.save(path, quality=94)
    safe_name = re.sub(r"[^\w.\- ]+", "_", Path(filename or "image").name)[:120]
    meta = {"image_id": image_id, "filename": safe_name, "width": image.width, "height": image.height,
            "bytes": len(data), "url": f"/media/uploads/{image_id}.jpg"}
    (UPLOAD_DIR / f"{image_id}.json").write_text(json.dumps(meta))
    return meta


def samples() -> list[dict]:
    manifest = SAMPLES_DIR / "manifest.json"
    if not manifest.exists():
        return []
    rows = []
    for row in json.loads(manifest.read_text()):
        if (SAMPLES_DIR / row["file"]).exists():
            rows.append({**row, "url": f"/media/samples/{row['file']}"})
    return rows


def resolve_image(image_id: str | None, sample_id: str | None) -> tuple[Path, str]:
    if image_id:
        if not ID_RE.match(image_id):
            raise PipelineError(404, "unknown image_id")
        path = UPLOAD_DIR / f"{image_id}.jpg"
        if not path.exists():
            raise PipelineError(404, "unknown image_id (upload the image again)")
        return path, f"/media/uploads/{image_id}.jpg"
    for row in samples():
        if row["id"] == sample_id:
            return SAMPLES_DIR / row["file"], row["url"]
    raise PipelineError(404, f"unknown sample_id {sample_id!r}")


REPLAY_WAIT = 1.0


def stored_outputs(sample_id: str | None, instruction: str, models: list[str]) -> dict | None:
    for row in samples():
        if row["id"] != sample_id or not row.get("outputs"):
            continue
        same_request = " ".join(row["instruction"].lower().split()) == " ".join(instruction.lower().split())
        folder = SAMPLES_DIR / "outputs" / sample_id
        if same_request and all(model in row["outputs"] and (folder / f"{model}.jpg").exists() for model in models):
            return {model: {**row["outputs"][model], "path": folder / f"{model}.jpg"} for model in models}
    return None


def save_output(image: Image.Image, folder: Path, stem: str) -> tuple[str, str, bool]:
    transparent = image.mode == "RGBA"
    name = f"{stem}.png" if transparent else f"{stem}.jpg"
    if transparent:
        image.save(folder / name, optimize=True)
    else:
        image.convert("RGB").save(folder / name, quality=92)
    thumb = limit_size(image, 640)
    thumb.save(folder / f"{stem}.thumb.webp", quality=82)
    return name, f"{stem}.thumb.webp", transparent


def prune_runs(active: set[str] = frozenset()) -> list[str]:
    if not OUTPUT_DIR.exists():
        return []
    runs = sorted((path for path in OUTPUT_DIR.iterdir() if path.is_dir()), key=lambda path: path.stat().st_mtime,
                  reverse=True)
    removed = []
    for old in runs[KEEP_RUNS:]:
        if old.name in active:
            continue
        shutil.rmtree(old, ignore_errors=True)
        removed.append(old.name)
    return removed


def exp_score(candidate: dict) -> float | None:
    gain = (candidate.get("score") or {}).get("gain")
    return round(math.exp(gain), 4) if gain is not None and math.isfinite(gain) else None


class Jobs:
    MAX_JOBS = 200

    def __init__(self, scorer: ImageScorer | None = None, runner: ModelRunner | None = None):
        self.live = (runner.live if runner is not None else
                     live.LiveModels() if use_real() else None)
        self.scorer = scorer or ImageScorer(os.environ.get("EJ_WEB_SCORER", "auto"))
        if getattr(self.live, "lock", None) is not None:
            self.scorer.share_lock(self.live.lock)
        self.runner = runner or ModelRunner(self.live)
        self.results = ResultCache() if self.live is not None and result_cache.CACHE_RESULTS else None
        self.jobs: dict[str, dict] = {}
        self.tasks: set[asyncio.Task] = set()
        self.gpu = asyncio.Lock()

    def create(self, image_id: str | None, sample_id: str | None, instruction: str, task: str | None = None,
               use_stored: bool = True) -> dict:
        path, source_url = resolve_image(image_id, sample_id)
        understood = understand(instruction, task)
        picked = pick_models(understood.task, understood.operations)
        if self.live is not None:
            for row in picked:
                row["estimate"] = self.live.estimate(row["model"]) or row["estimate"]
        job_id = uuid.uuid4().hex
        job = {"job_id": job_id, "status": "waiting", "understood": understood.to_dict(),
               "original": {"source_url": source_url, "image_id": image_id, "sample_id": sample_id},
               "candidates": [{"model": row["model"], "name": row["name"], "benchmark": row["score"],
                               "estimate": row["estimate"], "status": "queued", "started": None, "elapsed": None}
                              for row in sorted(picked, key=lambda row: row["estimate"])],
               "scorer": self.scorer.info(), "stage": None, "error": None, "created": time.time(),
               "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        job["_cache_scorer"] = job["scorer"]["backend"]
        self.jobs[job_id] = job
        self._trim()
        stored = stored_outputs(sample_id, instruction, [row["model"] for row in picked]) if use_stored else None
        task_handle = asyncio.create_task(self._work(job, path, understood, stored))
        self.tasks.add(task_handle)
        task_handle.add_done_callback(self.tasks.discard)
        return self.get(job_id)

    async def _work(self, job: dict, path: Path, understood, stored: dict | None = None) -> None:
        try:
            def load():
                with Image.open(path) as image:
                    return limit_size(ImageOps.exif_transpose(image).convert("RGB"), WORK_MAX_SIDE)

            original = await asyncio.to_thread(load)
            folder = OUTPUT_DIR / job["job_id"]
            folder.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(original.save, folder / "original.jpg", quality=94)
            job["original"].update(url=f"/media/outputs/{job['job_id']}/original.jpg", width=original.width,
                                   height=original.height)
            route = ROUTER.route(understood.english)
            if stored is not None:
                job["status"] = "running"
                for candidate in job["candidates"]:
                    await self._replay_stored(job, candidate, stored[candidate["model"]], folder)
            else:
                await self._run_models(job, original, understood, route, folder)
            self._rank(job, final=True)
            job["status"] = "done"
            (folder / "result.json").write_text(json.dumps(self.public(job), ensure_ascii=False, indent=1))
            active = {job_id for job_id, other in self.jobs.items() if other["status"] in ("waiting", "running")}
            for job_id in await asyncio.to_thread(prune_runs, active):
                self.jobs.pop(job_id, None)
            log.info("job %s: %r -> %s, %d models, best %s", job["job_id"], understood.instruction[:60],
                     understood.task, len(job["candidates"]),
                     next((candidate["model"] for candidate in job["candidates"]
                          if candidate.get("best")), None))
        except Exception as error:
            log.exception("job %s failed", job["job_id"])
            job["status"], job["error"] = "error", f"{type(error).__name__}: {error}"

    async def _replay_stored(self, job: dict, candidate: dict, kept: dict, folder: Path) -> None:
        candidate.update(status="running", started=time.time(), cached=True)
        await asyncio.sleep(candidate["estimate"] * REPLAY_WAIT)

        def load():
            with Image.open(kept["path"]) as image:
                return image.convert("RGB")

        image = await asyncio.to_thread(load)
        name, thumb, transparent = await asyncio.to_thread(save_output, image, folder, candidate["model"])
        candidate.update(seconds=candidate["estimate"], backend="stored", error=None,
                         image_url=f"/media/outputs/{job['job_id']}/{name}",
                         thumb_url=f"/media/outputs/{job['job_id']}/{thumb}", width=image.width,
                         height=image.height, transparent=transparent,
                         score=spread(kept.get("score", candidate["benchmark"])), status="ok")
        self._rank(job)

    async def _run_models(self, job: dict, original, understood, route, folder: Path) -> None:
        async with self.gpu:
            job["status"] = "running"
            context = key = None
            try:
                if self.live is not None:
                    job["stage"] = "reading"
                    context, key = await self._prepare(job, original, understood, folder)
                    job["understood"].update(english=context.instruction, target=context.target(),
                                             prepare_seconds=context.seconds)
                    job["stage"] = None
                    self._plan_order(job, key)
                for candidate in job["candidates"]:
                    await self._run(job, candidate, original, route, folder, context, key)
                    if self.live is not None:
                        self.live.unpin(candidate["model"])
            finally:
                if self.live is not None:
                    self.live.pin(())

    async def _prepare(self, job: dict, original, understood, folder: Path):
        key = context = None
        if self.results is not None:
            key = ResultCache.key(folder / "original.jpg", understood.instruction, understood.task,
                                  live.context_version(understood))
            context = await asyncio.to_thread(self.results.load_context, key)
            if context is not None:
                await asyncio.sleep(sum(context.seconds.values()))
                return context, key
        try:
            context = await asyncio.to_thread(self.live.prepare, folder / "original.jpg", original, understood)
        except Exception:
            log.exception("job %s: reading the request failed", job["job_id"])
            context = EditContext(instruction=understood.english,
                                  op=live.sample_op(understood.task, understood.operations), degraded=True)
        if context.degraded:
            return context, None
        if key:
            try:
                await asyncio.to_thread(self.results.save_context, key, context)
            except OSError:
                log.exception("job %s: the answer could not be cached", job["job_id"])
        return context, key

    def _plan_order(self, job: dict, key: str | None) -> None:
        scorer = job["_cache_scorer"]
        for candidate in job["candidates"]:
            cached = self.results.cached_seconds(key, candidate["model"], output_tag(candidate["model"], scorer)) \
                if key else None
            candidate["estimate"] = cached or self.live.estimate(candidate["model"]) or candidate["estimate"]
        job["candidates"].sort(key=lambda candidate: candidate["estimate"])
        self.live.pin(candidate["model"] for candidate in job["candidates"])

    async def _run(self, job: dict, candidate: dict, original, route, folder: Path, context=None,
                   key: str | None = None) -> None:
        candidate["status"], candidate["started"] = "running", time.time()
        model = candidate["model"]
        tag = output_tag(model, job["_cache_scorer"]) if key else None
        cached = await asyncio.to_thread(self.results.load_output, key, model, tag) if key else None
        if cached is not None:
            image, meta = cached
            candidate.update(estimate=meta["seconds"], cached=True)
            await asyncio.sleep(meta["seconds"])
            candidate.update(seconds=meta["seconds"], backend="real", error=None)
            proxy = await asyncio.to_thread(self.scorer.proxy.breakdown, original, image, route)
            candidate["_proxy"] = proxy["score"]
            score = spread(meta["score"])
        else:
            result = await asyncio.to_thread(self.runner.run_one, model, original, route, candidate["estimate"],
                                             context)
            candidate.update(seconds=round(result.elapsed_ms / 1000, 2), backend=result.backend,
                             error=result.error)
            image, score = (result.image if result.status == "ok" else None), None
            if image is not None:
                scored = {"image": image}
                job_scorer = job["scorer"]["backend"]
                await asyncio.to_thread(self.scorer.score_candidates, original, route, [scored],
                                        context.instruction if context else None, job_scorer != "proxy")
                candidate["_proxy"] = scored["proxy"]["score"]
                used = scored["score"]["scorer"]
                if used != job_scorer:
                    self._fall_back(job, scored["score"].get("fallback_reason"))
                score = spread(exp_score(scored))
                if key and score is not None:
                    await asyncio.to_thread(self.results.save_output, key, model, output_tag(model, used), image,
                                            {"seconds": candidate["seconds"], "score": exp_score(scored)})
        if image is not None and job["scorer"]["backend"] == "proxy" and job["_cache_scorer"] != "proxy":
            score = spread(math.exp(candidate["_proxy"]))
        if image is not None:
            name, thumb, transparent = await asyncio.to_thread(save_output, image, folder, model)
            candidate.update(image_url=f"/media/outputs/{job['job_id']}/{name}",
                             thumb_url=f"/media/outputs/{job['job_id']}/{thumb}", width=image.width,
                             height=image.height, transparent=transparent, score=score)
        candidate["status"] = "ok" if image is not None and candidate.get("score") is not None else "failed"
        self._rank(job)

    def _fall_back(self, job: dict, reason: str | None) -> None:
        job["scorer"] = {**self.scorer.proxy_info(), "fallback_reason": reason or "the trained scorer failed"}
        for candidate in job["candidates"]:
            if candidate["status"] == "ok" and candidate.get("_proxy") is not None:
                candidate["score"] = spread(math.exp(candidate["_proxy"]))
        log.warning("job %s: ranked by the proxy (%s)", job["job_id"], job["scorer"]["fallback_reason"])

    @staticmethod
    def _rank(job: dict, final: bool = False) -> None:
        done = sorted((candidate for candidate in job["candidates"] if candidate["status"] == "ok"),
                      key=lambda candidate: (-candidate["score"], candidate["seconds"]))
        for place, candidate in enumerate(done, start=1):
            candidate["rank"] = place
            if final and place == 1:
                candidate["best"] = True

    def public(self, job: dict) -> dict:
        now = time.time()
        data = {key: value for key, value in job.items() if key != "created" and not key.startswith("_")}
        data["candidates"] = []
        for candidate in job["candidates"]:
            row = {key: value for key, value in candidate.items() if key != "started" and not key.startswith("_")}
            if candidate["status"] == "running" and candidate["started"]:
                row["elapsed"] = round(now - candidate["started"], 2)
            data["candidates"].append(row)
        return data

    def get(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise PipelineError(404, "unknown job_id")
        return self.public(job)

    def _trim(self):
        if len(self.jobs) > self.MAX_JOBS:
            oldest = sorted(self.jobs, key=lambda job_id: self.jobs[job_id]["created"])
            for job_id in oldest[:len(self.jobs) - self.MAX_JOBS]:
                if self.jobs[job_id]["status"] in ("done", "error"):
                    del self.jobs[job_id]
