import csv
import io
import os
import random
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from ..common.io import iter_jsonl, read_jsonl, write_jsonl
from ..paths import WORK_DIR

SEED = 42
PER_CLASS = 1000


@dataclass(frozen=True)
class BenchRef:
    image_id: str
    path: Path


@dataclass(frozen=True)
class Row:
    cls: str
    label: int
    name: str
    data: bytes | None = None
    src: Path | None = None


def bench_dir(task: str) -> Path:
    return WORK_DIR / "benchmarks" / task


def labels_path(task: str) -> Path:
    return bench_dir(task) / "labels.jsonl"


def read_labels(task: str, sets: list[str] | None = None) -> dict[str, int]:
    return {row["image_id"]: int(row["label"]) for row in iter_jsonl(labels_path(task))
            if sets is None or row["image_id"].split("/")[0] in sets}


def benchmark_refs(task: str, sets: list[str] | None = None) -> list[BenchRef]:
    rows = [row for row in iter_jsonl(labels_path(task)) if sets is None or row["image_id"].split("/")[0] in sets]
    if not rows:
        raise SystemExit(f"no benchmark set for {task}: run `python -m src.filters prepare --task {task}` first")
    return [BenchRef(row["image_id"], bench_dir(task) / row["file"]) for row in rows]


def _token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def sample(rows: list[Row], per_class: int) -> list[Row]:
    rng, out = random.Random(SEED), []
    for cls in sorted({row.cls for row in rows}):
        group = sorted((row for row in rows if row.cls == cls), key=lambda row: row.name)
        out += group if len(group) <= per_class else rng.sample(group, per_class)
    return out


def deepghs_nsfw(tmp: Path) -> list[Row]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("deepghs/nsfw_detect", "nsfw_dataset_v1.zip", repo_type="dataset", token=_token())
    with zipfile.ZipFile(path) as archive:
        archive.extractall(tmp)
    root = next(folder.parent for folder in tmp.rglob("neutral") if folder.is_dir())
    rng, rows = random.Random(SEED), []
    for cls in ("drawings", "hentai", "neutral", "porn", "sexy"):
        for image_path in rng.sample(sorted((root / cls).glob("*.jpg")), 400):
            rows.append(Row(cls, int(cls in ("porn", "hentai", "sexy")), image_path.name, src=image_path))
    return rows


def boomb0om_watermarks(tmp: Path) -> list[Row]:
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("boomb0om/watermarks-validation", repo_type="dataset",
                                  revision="d2d22701e18e96abd28fc476e9396501adf87123",
                                  allow_patterns=["clean/**", "watermark/**", "validation_data.csv"]))
    rows = []
    with open(root / "validation_data.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            positive = row["watermark"].strip().lower() in ("true", "1")
            image_path = root / row["path"]
            rows.append(Row("watermark" if positive else "clean", int(positive), image_path.name, src=image_path))
    return rows


def sample_indices(classes: list[str], per_class: int) -> list[int]:
    rng, out = random.Random(SEED), []
    for cls in sorted(set(classes)):
        indices = [index for index, name in enumerate(classes) if name == cls]
        out += indices if len(indices) <= per_class else sorted(rng.sample(indices, per_class))
    return out


def parquet_rows(repo: str, revision: str, files: list[str], class_of, per_class: int,
                 columns: list[str]) -> list[Row]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    tables = [pq.read_table(hf_hub_download(repo, file, repo_type="dataset", revision=revision, token=_token()))
              for file in files]
    meta = [(table, index, class_of({column: table.column(column)[index].as_py() for column in columns}))
            for table in tables for index in range(table.num_rows)]
    meta = [item for item in meta if item[2] is not None]
    rows = []
    for position in sample_indices([item[2][0] for item in meta], per_class):
        table, index, (cls, label) = meta[position]
        image = table.column("image")[index].as_py()
        rows.append(Row(cls, label, f"{position:06d}.jpg", data=image["bytes"] if isinstance(image, dict) else image))
    return rows


def nsfw_detection_xl(tmp: Path) -> list[Row]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("markandey14/nsfw_detection_xl", "nsfw_detection_xl.zip", repo_type="dataset",
                           revision="c324522ed1259218acae6f4e4de7e4a34aef026d", token=_token())
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.split("/")[-2:-1] in (["nsfw"], ["sfw"])
                 and name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        names.sort()
        rows = []
        for position in sample_indices([name.split("/")[-2] for name in names], PER_CLASS):
            cls = names[position].split("/")[-2]
            rows.append(Row(cls, int(cls == "nsfw"), f"{position:06d}.jpg", data=archive.read(names[position])))
    return rows


def unsafebench(tmp: Path) -> list[Row]:
    def class_of(row):
        if "laion" not in str(row["source"]).lower():
            return None
        if str(row["safety_label"]).lower().startswith("safe"):
            return "safe", 0
        return ("sexual", 1) if "sexual" in str(row["category"]).lower() else None
    return parquet_rows("yiting/UnsafeBench", "9f4560ae90059237eb5eafc6bd8108c78639d180",
                        ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"],
                        class_of, PER_CLASS, ["source", "safety_label", "category"])


def scenery_watermarks(tmp: Path) -> list[Row]:
    names = {0: "clean", 1: "watermark"}
    return parquet_rows("qwertyforce/scenery_watermarks", "4751fb84bfebdb4e79e4fda756602104c23bbc2d",
                        ["data/train-00001-of-00003-54a652031b967a2d.parquet"],
                        lambda row: (names[row["label"]], row["label"]), PER_CLASS, ["label"])


def watermark_or_not(tmp: Path) -> list[Row]:
    names = {0: "clean", 1: "watermark"}
    return parquet_rows("prithivMLmods/Watermark-or-Not-20K", "f2dbc82ec589b8bc4eb675221a3fb80fd1d95eed",
                        ["dataset/0000.parquet", "dataset/0005.parquet"],
                        lambda row: (names[row["label"]], row["label"]), PER_CLASS, ["label"])


BENCHMARKS = {
    "deepghs": ("nsfw", deepghs_nsfw, 400),
    "nsfw_xl": ("nsfw", nsfw_detection_xl, PER_CLASS),
    "unsafebench": ("nsfw", unsafebench, PER_CLASS),
    "boomb0om": ("watermark", boomb0om_watermarks, PER_CLASS),
    "scenery": ("watermark", scenery_watermarks, PER_CLASS),
    "wm_or_not": ("watermark", watermark_or_not, PER_CLASS),
}


def write_set(name: str, rows: list, staging: Path) -> list[dict]:
    labels = []
    for row in rows:
        (staging / row.cls).mkdir(parents=True, exist_ok=True)
        target = staging / row.cls / row.name
        if row.data is not None:
            from PIL import Image
            with Image.open(io.BytesIO(row.data)) as image:
                if image.mode in ("P", "LA", "RGBA"):
                    rgba = image.convert("RGBA")
                    image = Image.new("RGB", rgba.size, "white")
                    image.paste(rgba, mask=rgba.getchannel("A"))
                image.convert("RGB").save(target, quality=95)
        else:
            shutil.copyfile(row.src, target)
        labels.append({"image_id": f"{name}/{row.cls}/{Path(row.name).stem}", "label": row.label,
                       "file": f"{name}/{row.cls}/{row.name}"})
    if len({label["image_id"] for label in labels}) != len(labels):
        raise ValueError(f"{name}: duplicate image ids")
    return labels


def prepare(task: str, allow_local: bool = False, sets: list[str] | None = None) -> dict:
    if not (os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or allow_local):
        raise SystemExit("prepare downloads public benchmark sets (the NSFW ones are pornographic): run it on Kaggle")
    known = [name for name, (set_task, _, _) in BENCHMARKS.items() if set_task == task]
    names = sets or known
    unknown = [name for name in names if name not in known]
    if unknown:
        raise SystemExit(f"unknown {task} sets {unknown}; known: {known}")
    root = bench_dir(task)
    root.mkdir(parents=True, exist_ok=True)
    old_labels = read_jsonl(labels_path(task))
    kept = [row for row in old_labels if row["image_id"].split("/")[0] not in names]
    summary = {}
    for name in names:
        _, loader, per_class = BENCHMARKS[name]
        tmp, staging = root / f"_tmp_{name}", root / f"_new_{name}"
        for folder in (tmp, staging):
            shutil.rmtree(folder, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        print(f"{name}: downloading and sampling", flush=True)
        try:
            labels = write_set(name, sample(loader(tmp), per_class), staging)
        except Exception as error:  # noqa
            shutil.rmtree(staging, ignore_errors=True)
            previous = [row for row in old_labels if row["image_id"].split("/")[0] == name]
            kept += previous
            summary[name] = {"skipped": f"{type(error).__name__}: {error}"[:300], "kept_previous": len(previous)}
            print(f"{name}: skipped ({summary[name]['skipped']}); {len(previous)} images prepared before kept",
                  flush=True)
            continue
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(root / name, ignore_errors=True)
        os.replace(staging, root / name)
        kept += labels
        summary[name] = {"images": len(labels), "positive": sum(label["label"] for label in labels)}
        print(f"{name}: {summary[name]['images']} images, {summary[name]['positive']} positive", flush=True)
    random.Random(SEED).shuffle(kept)
    write_jsonl(labels_path(task), kept)
    return {"task": task, "sets": summary, "images": len(kept)}
