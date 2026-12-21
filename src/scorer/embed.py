import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageOps

from ..common.dataset import images_of, iter_samples, text_of
from ..common.device import check_heavy_run, pick_device
from ..common.gpus import run_shards
from ..common.io import write_json
from ..paths import REPO_ROOT, SCORER_DIR
from .backbones import BACKBONES, get_backbone
from .data import load_pairs

SQUARE_SIZE = 448
GREY = (127, 127, 127)
TEXT_KINDS = ("instruction", "request")
BATCH_SIZE = 64
PREPROCESSING = {"square_size": SQUARE_SIZE, "padding": list(GREY)}
LEGACY_PREPROCESSING = {"square_size": 448, "padding": [127, 127, 127]}


def embedding_dir(backbone_name: str):
    return SCORER_DIR / "embeddings" / backbone_name


def part_suffix(shard: tuple[int, int] | None) -> str:
    return f".part-{shard[0]}-of-{shard[1]}" if shard else ""


def texts_digests(samples: list[dict]) -> dict[str, str]:
    return {kind: hashlib.sha1("\n".join(f"{sample['id']}\t{text_of(sample, kind)}" for sample in samples)
                               .encode()).hexdigest() for kind in TEXT_KINDS}


def stored_digests(backbone_name: str) -> dict | None:
    path = embedding_dir(backbone_name) / "texts.json"
    return json.loads(path.read_text()) if path.exists() else None


def texts_current(backbone_name: str, digests: dict[str, str], model_id: str) -> bool:
    stored = stored_digests(backbone_name)
    if stored is None:
        return False
    stored = dict(stored)
    stored_model = stored.pop("model_id", model_id)
    return stored == digests and stored_model == model_id


def save_embeddings(backbone_name: str, kind: str, ids: list[str], vectors: np.ndarray) -> None:
    folder = embedding_dir(backbone_name)
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f".{kind}.npy.tmp"
    with open(temporary, "wb") as handle:
        np.save(handle, np.asarray(vectors, dtype=np.float16))
    os.replace(temporary, folder / f"{kind}.npy")
    write_json(folder / f"{kind}.json", ids)


def shard_count(path) -> int:
    stem = path.name.split(".part-")
    return int(stem[1].split(".")[0].split("-of-")[1]) if len(stem) > 1 else 1


def meta_signature(meta: dict) -> dict:
    return {"model_id": meta.get("model_id"), "preprocessing": meta.get("preprocessing", LEGACY_PREPROCESSING)}


def current_layout(backbone_name: str) -> dict | None:
    metas = []
    for path in embedding_dir(backbone_name).glob("meta*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        metas.append((meta.get("updated_at", ""), path.name, shard_count(path), meta_signature(meta)))
    if not metas:
        return None
    _, _, shards, signature = max(metas, key=lambda entry: (entry[0], entry[1]))
    parts = {name.removeprefix("meta").removesuffix(".json")
             for _, name, count, other in metas if count == shards and other == signature}
    return {"shards": shards, "signature": signature, "parts": parts}


def load_embeddings(backbone_name: str, kind: str) -> dict[str, np.ndarray]:
    folder = embedding_dir(backbone_name)
    layout = current_layout(backbone_name) if kind == "images" else None
    table = {}
    for vectors_path in sorted(folder.glob(f"{kind}.npy")) + sorted(folder.glob(f"{kind}.part-*.npy")):
        if layout is not None and vectors_path.name.removeprefix(kind).removesuffix(".npy") not in layout["parts"]:
            continue
        ids = json.loads(vectors_path.with_suffix(".json").read_text(encoding="utf-8"))
        table.update(zip(ids, np.load(vectors_path).astype(np.float32)))
    return table


def cache_matches(backbone_name: str, model_id: str) -> bool:
    layout = current_layout(backbone_name)
    return layout is None or layout["signature"] == {"model_id": model_id, "preprocessing": PREPROCESSING}


def scope_samples(version: str = "all", limit: int | None = None) -> list[dict]:
    ids = {pair["id"] for pair in load_pairs(version)}
    samples = [sample for sample in iter_samples() if sample["id"] in ids]
    return samples[:limit] if limit is not None else samples


def square_image(path, size: int = SQUARE_SIZE) -> np.ndarray:
    with Image.open(path) as image:
        image.draft("RGB", (size, size))
        image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), GREY)
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return np.array(canvas)


class SquareImages:

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch
        return torch.from_numpy(square_image(self.paths[index])).permute(2, 0, 1)


def embed(backbone_names: list[str] | None = None, version: str = "all", limit: int | None = None,
          device: str | None = None, allow_cpu: bool = False, workers: int | None = None,
          shard: tuple[int, int] | None = None, batch_size: int = BATCH_SIZE) -> dict:
    import torch
    from torch.utils.data import DataLoader

    device = pick_device(device)
    backbone_names = backbone_names or list(BACKBONES)
    samples = scope_samples(version, limit)
    refs = [ref for sample in samples for ref in images_of(sample)]
    if shard:
        refs = refs[shard[0]::shard[1]]
    wanted = {ref.image_id for ref in refs}
    todo = [name for name in backbone_names if not cache_matches(name, get_backbone(name).model_id)
            or not wanted <= set(load_embeddings(name, "images"))]
    with_texts = not shard or shard[0] == 0
    digests = texts_digests(samples)
    text_todo = [name for name in backbone_names if with_texts and get_backbone(name).has_text
                 and not texts_current(name, digests, get_backbone(name).model_id)]
    summary = {"images": len(refs), "samples": len(samples), "cached": sorted(set(backbone_names) - set(todo)),
               "shard": f"{shard[0]}/{shard[1]}" if shard else None}
    if not todo and not text_todo:
        return {**summary, "embedded": []}
    check_heavy_run(device, len(refs) if todo else len(samples), allow_cpu)
    backbones = {name: get_backbone(name) for name in sorted(set(todo) | set(text_todo))}
    print(f"loading {', '.join(backbones)} (weights downloaded on first use)", flush=True)
    started = time.monotonic()
    for backbone in backbones.values():
        backbone.load(device)
    print(f"loaded {', '.join(backbones)} on {device} in {time.monotonic() - started:.0f} s", flush=True)

    image_seconds = 0.0
    if todo:
        workers = (min(4, os.cpu_count() or 1) if device == "cuda" else 0) if workers is None else workers
        loader = DataLoader(SquareImages([ref.path for ref in refs]), batch_size=batch_size, num_workers=workers,
                            pin_memory=device == "cuda")
        vectors = {name: [] for name in todo}
        started, done = time.monotonic(), 0
        for index, batch in enumerate(loader):
            batch = batch.to(device, non_blocking=True)
            for name in todo:
                vectors[name].append(backbones[name].encode_images(batch))
            done += len(batch)
            if (index + 1) % 20 == 0 or done == len(refs):
                rate = done / max(time.monotonic() - started, 1e-9)
                print(f"embed: {done}/{len(refs)} images ({100 * done // len(refs)}%), {rate:.1f} img/s, "
                      f"about {(len(refs) - done) / rate / 60:.0f} min left", flush=True)
        image_seconds = time.monotonic() - started
        for name in todo:
            save_embeddings(name, f"images{part_suffix(shard)}", [ref.image_id for ref in refs],
                            np.concatenate(vectors[name]))

    for name in text_todo:
        for kind in TEXT_KINDS:
            texts = [text_of(sample, kind) for sample in samples]
            text_vectors = np.concatenate([backbones[name].encode_text_batch(texts[start:start + 256])
                                           for start in range(0, len(texts), 256)])
            save_embeddings(name, f"texts-{kind}", [sample["id"] for sample in samples], text_vectors)
        write_json(embedding_dir(name) / "texts.json", {**digests, "model_id": backbones[name].model_id})

    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    per_image = round(image_seconds / len(refs), 5) if todo and refs else None
    for name in todo:
        write_json(embedding_dir(name) / f"meta{part_suffix(shard)}.json",
                   {"backbone": name, "model_id": backbones[name].model_id, "preprocessing": PREPROCESSING,
                    "shard": list(shard) if shard else None, "images": len(refs),
                    "samples": len(samples), "version": version, "device": device, "gpu": gpu,
                    "backbones_together": len(todo), "seconds": round(image_seconds, 1),
                    "seconds_per_image_all_backbones": per_image,
                    "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return {**summary, "embedded": todo, "texts": text_todo, "device": device,
            "seconds_per_image_all_backbones": per_image}


def embed_on_gpus(backbone_names: list[str] | None = None, limit: int | None = None,
                  gpus: int | None = None) -> dict:
    command = [sys.executable, "-m", "src.scorer", "embed"]
    command += ["--backbones", ",".join(backbone_names)] if backbone_names else []
    command += ["--limit", str(limit)] if limit else []
    return run_shards(command, "embed", SCORER_DIR / "logs", gpus, cwd=REPO_ROOT)
