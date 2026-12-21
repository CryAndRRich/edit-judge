import hashlib
import logging
import os
import time
from dataclasses import dataclass

from PIL import Image

from ..request.router import Route
from .imageops import limit_size
from .mock_models import make_model

log = logging.getLogger("studio.models")

MOCK_DELAY = os.environ.get("EJ_WEB_MOCK_DELAY", "1") != "0"


@dataclass
class RunResult:
    model_id: str
    status: str
    backend: str
    elapsed_ms: float
    image: Image.Image | None = None
    error: str | None = None


class ModelRunner:

    def __init__(self, live=None):
        self.live = live

    def run_one(self, model_id: str, image: Image.Image, route: Route, estimate: float = 0.0,
                context=None) -> RunResult:
        started = time.perf_counter()
        if self.live is not None and context is not None:
            try:
                output = self.live.edit(model_id, image.convert("RGB"), context)
                return RunResult(model_id, "ok", "real", (time.perf_counter() - started) * 1000, output)
            except Exception as error:
                log.exception("model %s failed", model_id)
                return RunResult(model_id, "failed", "real", (time.perf_counter() - started) * 1000,
                                 error=f"{type(error).__name__}: {error}"[:300])
        try:
            model = make_model(model_id)
        except KeyError:
            return RunResult(model_id, "failed", "mock", 0.0, error=f"unknown model {model_id!r}")
        try:
            work = limit_size(image.convert("RGB"), model.max_side)
            output = model.edit(work, route)
            if model.backend == "mock" and MOCK_DELAY and estimate:
                seed = int(hashlib.md5((model_id + route.instruction).encode()).hexdigest()[:8], 16)
                wait = estimate * (0.6 + 0.7 * (seed % 1000) / 1000) - (time.perf_counter() - started)
                if wait > 0:
                    time.sleep(wait)
            if output is None or output.width < 1 or output.height < 1:
                raise ValueError("the model returned an empty image")
            if output.mode not in ("RGB", "RGBA"):
                output = output.convert("RGB")
            return RunResult(model_id, "ok", model.backend, (time.perf_counter() - started) * 1000, output)
        except Exception as error:
            log.exception("model %s failed", model_id)
            return RunResult(model_id, "failed", model.backend, (time.perf_counter() - started) * 1000,
                             error=f"{type(error).__name__}: {error}"[:300])
