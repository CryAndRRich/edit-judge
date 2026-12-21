import logging
import os
import time

from PIL import Image

from ..request.router import Route
from .image_features import measure
from .model_scorers import (
    RewardModelScorer,
    SiglipScorer,
    cuda_memory_gb,
    free_cuda_cache,
)
from .proxy_scorer import ProxyScorer

log = logging.getLogger("studio.scorer")

LOAD_RETRY_S = 300.0


class ImageScorer:
    def __init__(self, mode: str | None = None):
        self.mode = (mode or os.environ.get("EJ_WEB_SCORER", "auto")).lower()
        self.proxy = ProxyScorer()
        self.backend = None
        self.fallback_reason = None
        self.retry_at = 0.0
        wanted = self.mode
        if wanted == "auto":
            wanted = "mlp-siglip" if cuda_memory_gb() > 0 else "proxy"
            if wanted == "proxy":
                self.fallback_reason = ("our scorer runs on the GPU server (CUDA); here the proxy scores the edits. "
                                        "Set EJ_WEB_SCORER=imagereward to use ImageReward on this machine.")
        if wanted == "mlp-siglip":
            try:
                self.backend = SiglipScorer()
            except BaseException as error:
                self.fallback_reason = f"mlp-siglip unavailable ({type(error).__name__}: {error}); proxy used"
                log.warning(self.fallback_reason)
        elif wanted in ("editreward", "imagereward"):
            try:
                self.backend = RewardModelScorer(wanted)
            except BaseException as error:
                self.fallback_reason = f"{wanted} unavailable ({type(error).__name__}: {error}); proxy used"
                log.warning(self.fallback_reason)
        elif wanted != "proxy":
            self.fallback_reason = f"unknown scorer {wanted!r}; proxy used"

    def active(self):
        if self.backend is None or time.monotonic() < self.retry_at:
            return None
        return self.backend

    def share_lock(self, lock) -> None:
        if self.backend is not None:
            self.backend.lock = lock

    def info(self) -> dict:
        active = self.active() or self.proxy
        return {"mode": self.mode, "backend": active.name, "label": active.label, "kind": active.kind,
                "fallback_reason": self.fallback_reason}

    def proxy_info(self) -> dict:
        return {"mode": self.mode, "backend": self.proxy.name, "label": self.proxy.label, "kind": self.proxy.kind}

    def load_backend(self) -> bool:
        backend = self.active()
        if backend is None:
            return False
        try:
            backend.load()
        except BaseException as error:
            if isinstance(error, KeyboardInterrupt):
                raise
            self.retry_at = time.monotonic() + LOAD_RETRY_S
            self.fallback_reason = (f"{backend.name} failed to load ({type(error).__name__}: {error}); proxy used, "
                                    f"loading again in {LOAD_RETRY_S / 60:.0f} min")
            log.exception("loading the scorer %s failed", backend.name)
            return False
        if self.retry_at:
            self.retry_at, self.fallback_reason = 0.0, None
        return True

    def backend_values(self, backend, original: Image.Image, text: str, edits: list[Image.Image]) -> list:
        for attempt in (1, 2):
            try:
                if backend.kind == "trained":
                    return [0.0] + backend.score(original, text, edits)
                return backend.score(original, text, [original] + edits)
            except Exception as error:
                if attempt == 2:
                    raise
                log.warning("scorer %s failed (%s: %s); trying once more", backend.name, type(error).__name__, error)
                free_cuda_cache()
        raise AssertionError

    def score_candidates(self, original: Image.Image, route: Route, candidates: list[dict],
                         text: str | None = None, use_backend: bool = True) -> list[dict]:
        original_features = measure(original)
        scored = [entry for entry in candidates if entry.get("image") is not None]
        for candidate in scored:
            candidate["proxy"] = self.proxy.breakdown(original, candidate["image"], route, original_features)

        backend = self.active() if use_backend else None
        failure = None
        if backend is not None and self.load_backend():
            try:
                values = self.backend_values(backend, original, text or route.instruction,
                                             [entry["image"] for entry in scored])
                baseline, raw = values[0], values[1:]
                for candidate, value in zip(scored, raw):
                    gain = None if value is None or baseline is None else round(value - baseline, 5)
                    candidate["score"] = {"gain": gain, "raw": value, "baseline": baseline, "scorer": backend.name}
                return candidates
            except BaseException as error:
                if isinstance(error, KeyboardInterrupt):
                    raise
                failure = f"{backend.name} failed ({type(error).__name__}: {error}); proxy used"
                log.exception("scorer %s failed twice; this call is scored by the proxy", backend.name)
        elif use_backend and self.backend is not None:
            failure = self.fallback_reason

        for candidate in scored:
            value = candidate["proxy"]["score"]
            candidate["score"] = {"gain": value, "raw": value, "baseline": 0.0, "scorer": "proxy"}
            if failure:
                candidate["score"]["fallback_reason"] = failure
        return candidates
