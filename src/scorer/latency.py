import gc
import io
import json
import time
from datetime import datetime, timezone

import numpy as np

from ..common.dataset import iter_samples, text_of
from ..common.device import check_heavy_run, pick_device
from ..common.io import iter_jsonl, write_json
from ..paths import SAMPLES_DIR, SCORER_DIR
from .backbones import get_backbone
from .data import load_pairs, sample_order
from .embed import square_image
from .evaluate import SIMILARITY_BASELINES
from .train import backbone_blocks

LATENCY_PAIRS = 50
WARMUP_PAIRS = 3
LATENCY_FILE = SCORER_DIR / "latency.json"


def latency_pairs(count: int, text_kind: str = "instruction", split: str = "test") -> list[dict]:
    first = {}
    for pair in load_pairs("all", split):
        first.setdefault(pair["id"], pair)
    samples = {sample["id"]: sample for sample in iter_samples() if sample["id"] in first}
    requests = []
    for sample_id in sorted(samples, key=sample_order)[:count]:
        keys = (first[sample_id]["a"], first[sample_id]["b"])
        requests.append({"id": sample_id, "keys": keys, "text": text_of(samples[sample_id], text_kind),
                         "bytes": {key: (SAMPLES_DIR / sample_id / f"{key}.jpg").read_bytes()
                                   for key in ("original", *keys)}})
    return requests


def timing_summary(seconds: list[float]) -> dict:
    values = np.asarray(seconds) * 1000
    return {"pairs": len(seconds), "median_ms": round(float(np.median(values)), 1),
            "p90_ms": round(float(np.percentile(values, 90)), 1), "mean_ms": round(float(values.mean()), 1)}


def initialized_torch():
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() and torch.cuda.is_initialized() else None


def reset_gpu_peak() -> None:
    torch = initialized_torch()
    for index in range(torch.cuda.device_count() if torch else 0):
        torch.cuda.reset_peak_memory_stats(index)


def gpus_used() -> int | None:
    torch = initialized_torch()
    if torch is None:
        return None
    return sum(torch.cuda.max_memory_allocated(index) > 0 for index in range(torch.cuda.device_count()))


def gpu_peak_gb() -> float | None:
    torch = initialized_torch()
    if torch is None:
        return None
    peak = sum(torch.cuda.max_memory_allocated(index) for index in range(torch.cuda.device_count()))
    return round(peak / 1e9, 2)


def gpu_name(device: str) -> str | None:
    if device != "cuda":
        return None
    import torch
    return torch.cuda.get_device_name(0)


def time_requests(requests: list[dict], answer) -> list[float]:
    seconds = []
    for index, request in enumerate(requests):
        started = time.perf_counter()
        answer(request)
        if index >= WARMUP_PAIRS:
            seconds.append(time.perf_counter() - started)
    return seconds


def encode_request(backbones: dict, request: dict, device: str, with_original: bool = True) -> dict:
    import torch

    keys = ("original", *request["keys"]) if with_original else tuple(request["keys"])
    batch = torch.stack([torch.from_numpy(square_image(io.BytesIO(request["bytes"][key]))).permute(2, 0, 1)
                         for key in keys]).to(device)
    return {name: (backbone.encode_images(batch),
                   backbone.encode_text_batch([request["text"]]) if backbone.has_text else None)
            for name, backbone in backbones.items()}


class TrainedRun:

    def __init__(self, name: str, device: str, path=None):
        import torch

        from .heads import ScoreHead

        saved = torch.load(path or SCORER_DIR / "runs" / name / "head.pt", map_location="cpu", weights_only=False)
        self.name, self.cfg, self.device = name, saved["config"], device
        self.feature_mean = saved["feature_mean"].to(device)
        self.feature_std = saved["feature_std"].to(device)
        self.heads = []
        for head in saved["heads"]:
            model = ScoreHead(len(saved["feature_mean"]), self.cfg["head"], self.cfg["hidden"], self.cfg["dropout"],
                              self.cfg["input_dropout"], self.cfg["loss"] == "uncertainty")
            model.load_state_dict(head["state_dict"])
            self.heads.append((model.to(device).eval(), head["score_mean"], head["score_std"]))

    def score(self, encoded: dict) -> list[float]:
        import torch

        blocks = []
        for name in self.cfg["backbones"]:
            images, text = encoded[name]
            firsts = [0] * (len(images) - 1)
            blocks += backbone_blocks(images[1:], images[firsts], None if text is None else text[firsts],
                                      self.cfg["inputs"])
        features = torch.from_numpy(np.concatenate(blocks, axis=1).astype(np.float32)).to(self.device)
        features = (features - self.feature_mean) / self.feature_std
        with torch.no_grad():
            scores = torch.stack([(model(features)[0] - mean) / std for model, mean, std in self.heads]).mean(0)
        return scores.cpu().tolist()


def similarity_score(encoded: dict, backbone: str, with_original: bool = True) -> list[float]:
    images, text = encoded[backbone]
    edits = images[1:] if with_original else images
    return (edits @ text[0]).tolist()


def scorer_latency(run_names: list[str] | None = None, count: int = LATENCY_PAIRS, device: str | None = None,
                   allow_cpu: bool = False, similarity: dict[str, str] | None = None,
                   text_kind: str = "instruction") -> dict:
    import torch

    device = pick_device(device)
    check_heavy_run(device, count, allow_cpu)
    names = run_names or sorted(path.parent.name for path in (SCORER_DIR / "runs").glob("*/head.pt"))
    similarity = SIMILARITY_BASELINES if similarity is None else similarity
    jobs = {}
    for name in names:
        run = TrainedRun(name, device)
        jobs.setdefault(tuple(run.cfg["backbones"]), []).append(("runs", name, run))
    for name, backbone in similarity.items():
        jobs.setdefault((backbone,), []).append(("baselines", name, backbone))
    requests = {}
    results = {"runs": {}, "baselines": {}}
    for backbone_names, group in jobs.items():
        backbones = {name: get_backbone(name) for name in backbone_names}
        for backbone in backbones.values():
            backbone.load(device)
        print(f"latency: {', '.join(backbone_names)} loaded", flush=True)
        reset_gpu_peak()
        for kind, name, target in group:
            text = target.cfg["text"] if kind == "runs" else text_kind
            if text not in requests:
                requests[text] = latency_pairs(count + WARMUP_PAIRS, text)
            given = {}

            def answer(request):
                if kind == "runs":
                    scores = target.score(encode_request(backbones, request, device))
                else:
                    scores = similarity_score(encode_request(backbones, request, device, with_original=False),
                                              target, with_original=False)
                for key, score in zip(request["keys"], scores):
                    given[f"{request['id']}/{key}"] = score

            result = {"backbones": list(backbone_names), "text": text,
                      **timing_summary(time_requests(requests[text], answer)), "device": device,
                      "gpu": gpu_name(device)}
            if kind == "runs":
                stored = {row["image_id"]: row["score"]
                          for row in iter_jsonl(SCORER_DIR / "runs" / name / "scores.jsonl")
                          if row["image_id"] in given}
                result["max_difference"] = round(max((abs(given[key] - value) for key, value in stored.items()),
                                                     default=0.0), 4)
            results[kind][name] = result
            print(f"latency: {name}: median {result['median_ms']} ms, p90 {result['p90_ms']} ms", flush=True)
        peak, used = gpu_peak_gb(), gpus_used()
        for kind, name, _ in group:
            results[kind][name].update(peak_gpu_memory_gb=peak, gpus_used=used)
        backbones.clear()
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    previous = load_latency(LATENCY_FILE)
    for kind in results:
        previous.setdefault(kind, {}).update(results[kind])
    previous.update(warmup_pairs=WARMUP_PAIRS, updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    write_json(LATENCY_FILE, previous)
    return results


def load_latency(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
