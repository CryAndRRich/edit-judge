import gc
import logging
import math
import sys
import threading
from pathlib import Path

from PIL import Image

from ..catalog import REPO_ROOT
from .image_features import flatten

log = logging.getLogger("studio.scorer")

HEAD = REPO_ROOT / "weights" / "mlp-siglip.pt"


class RewardModelScorer:
    kind = "reward_model"

    def __init__(self, name: str):
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.scorer.rewards import get_reward_model
        self.name = name
        self.model = get_reward_model(name)
        self.label = {"editreward": "EditReward (Qwen2.5-VL-7B)", "imagereward": "ImageReward (BLIP)"}[name]
        self.device = None
        self.lock = threading.RLock()

    def load(self) -> None:
        import torch
        with self.lock:
            if self.device:
                return
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            if self.name == "editreward" and device != "cuda":
                raise RuntimeError("EditReward needs CUDA GPUs with about 16 GB of memory (Qwen2.5-VL-7B in fp16)")
            self.model.load(device)
            self.device = device
            log.info("reward model %s loaded on %s", self.name, device)

    def score(self, original: Image.Image, text: str, edits: list[Image.Image]) -> list[float | None]:
        from src.scorer.rewards.base import EditItem, score_batch
        original = flatten(original)
        scores: list[float | None] = []
        with self.lock:
            self.load()
            items = [(EditItem(f"web/{index}", Path("original"), Path(f"edit-{index}"), text or "improve the photo"),
                      original, flatten(edit)) for index, edit in enumerate(edits)]
            for start in range(0, len(items), self.model.batch_size):
                results, _ = score_batch(self.model, items[start:start + self.model.batch_size])
                scores.extend(result.get("score") for result in results)
        return [score if score is not None and math.isfinite(score) else None for score in scores]


class SiglipScorer:
    kind = "trained"
    name = "mlp-siglip"
    label = "Our scorer (mlp-siglip)"

    def __init__(self):
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        if not HEAD.exists():
            raise FileNotFoundError(f"{HEAD} is missing")
        self.run = None
        self.backbones = {}
        self.lock = threading.RLock()

    def load(self) -> None:
        with self.lock:
            if self.run is not None:
                return
            from src.scorer.backbones import get_backbone
            from src.scorer.latency import TrainedRun
            run = TrainedRun(self.name, "cuda", HEAD)
            backbones = {name: get_backbone(name) for name in run.cfg["backbones"]}
            for backbone in backbones.values():
                backbone.load("cuda")
            self.run, self.backbones = run, backbones
            log.info("scorer %s loaded on cuda", self.name)

    def score(self, original: Image.Image, text: str, edits: list[Image.Image]) -> list[float | None]:
        import io

        import torch

        from src.scorer.embed import square_image

        def square(image: Image.Image):
            buffer = io.BytesIO()
            flatten(image).save(buffer, format="PNG")
            buffer.seek(0)
            return torch.from_numpy(square_image(buffer)).permute(2, 0, 1)

        with self.lock:
            self.load()
            batch = torch.stack([square(image) for image in [original, *edits]]).to("cuda")
            text = " ".join((text or "improve the photo").split())
            encoded = {name: (backbone.encode_images(batch),
                              backbone.encode_text_batch([text]) if backbone.has_text else None)
                       for name, backbone in self.backbones.items()}
            values = self.run.score(encoded)
        return [value if math.isfinite(value) else None for value in values]


def free_cuda_cache() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def cuda_memory_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            total = sum(torch.cuda.get_device_properties(index).total_memory
                        for index in range(torch.cuda.device_count()))
            return total / 1e9
    except Exception:
        pass
    return 0.0
