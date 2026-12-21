import argparse
import json
import re
import sys
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

OUT = Path(__file__).resolve().parent / "dev_split"
HEADERS = {"User-Agent": "edit-judge-dev-split/1.0"}
MAX_SIDE = 1024

SAMPLES = [
    {"id": "cats", "kind": "coco", "coco_file": "000000039769.jpg", "task": "remove",
     "instruction": "Xóa con mèo bên phải"},
    {"id": "walrus", "kind": "picsum", "picsum_id": 1084, "task": "add_replace",
     "instruction": "Add a red Santa hat on the walrus on the right"},
    {"id": "fjord", "kind": "picsum", "picsum_id": 1015, "task": "change_color",
     "instruction": "Đổi màu bầu trời thành màu cam như hoàng hôn"},
    {"id": "lioness", "kind": "picsum", "picsum_id": 1074, "task": "enhance",
     "instruction": "Làm ảnh sáng hơn và rõ nét hơn"},
    {"id": "portrait", "kind": "commons", "commons_file": "Andreas Martinus Olesen.jpg", "task": "restore",
     "crop": 0.75,
     "instruction": "Phục hồi bức ảnh cũ này, xoá các vết xước và đốm"},
]


def get(url: str, retries: int = 3) -> requests.Response:
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=HEADERS, timeout=30)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} ({error})", flush=True)
            time.sleep(2 * (attempt + 1))
    raise AssertionError


def fetch(sample: dict) -> dict:
    if sample["kind"] == "picsum":
        info = get(f"https://picsum.photos/id/{sample['picsum_id']}/info").json()
        width, height = info["width"], info["height"]
        scale = min(1.0, MAX_SIDE / max(width, height))
        url = f"https://picsum.photos/id/{sample['picsum_id']}/{round(width * scale)}/{round(height * scale)}.jpg"
        meta = {"source": "Lorem Picsum (Unsplash)", "author": info.get("author"), "page": info.get("url"),
                "license": "Unsplash License (https://unsplash.com/license)"}
    elif sample["kind"] == "commons":
        answer = requests.get("https://commons.wikimedia.org/w/api.php", headers=HEADERS, timeout=30, params={
            "action": "query", "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlheight": MAX_SIDE,
            "titles": f"File:{sample['commons_file']}", "format": "json"}).json()
        info = next(iter(answer["query"]["pages"].values()))["imageinfo"][0]
        terms = {key: re.sub("<[^>]+>", "", str(value.get("value", ""))) for key, value in info["extmetadata"].items()}
        url = info["thumburl"]
        meta = {"source": "Wikimedia Commons", "author": terms.get("Artist"), "page": info["descriptionurl"],
                "license": terms.get("LicenseShortName")}
    else:
        url = f"http://images.cocodataset.org/val2017/{sample['coco_file']}"
        meta = {"source": "COCO val2017", "author": None, "page": "https://cocodataset.org",
                "license": "Creative Commons (per-image license in the COCO annotations)"}
    image = Image.open(BytesIO(get(url).content))
    image.load()
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    if sample.get("crop"):
        image = image.crop(centre_box(image.size, sample["crop"]))
    return {"image": image.convert("RGB"), "url": url, **meta}


def centre_box(size: tuple[int, int], share: float) -> tuple[int, int, int, int]:
    width, height = size
    left, top = round(width * (1 - share) / 2), round(height * (1 - share) / 2)
    return left, top, left + round(width * share), top + round(height * share)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the sample photos of the web app.")
    parser.add_argument("--force", action="store_true", help="download again even if the photo exists")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest = []
    for sample in SAMPLES:
        path = OUT / f"{sample['id']}.jpg"
        entry = {"id": sample["id"], "file": path.name, "task": sample["task"], "instruction": sample["instruction"]}
        old = {}
        manifest_path = OUT / "manifest.json"
        if manifest_path.exists():
            old = {row["id"]: row for row in json.loads(manifest_path.read_text())}
        previous = old.get(sample["id"])
        if path.exists() and not args.force and sample["id"] in old:
            print(f"keep {path.name}")
            manifest.append({**old[sample["id"]], "task": sample["task"], "instruction": sample["instruction"]})
            continue
        print(f"download {sample['id']} ...", flush=True)
        try:
            result = fetch(sample)
        except Exception as error:
            print(f"  FAILED: {error}", file=sys.stderr)
            if previous is not None and path.exists():
                manifest.append(previous)
            continue
        image = result.pop("image")
        image.save(path, quality=92)
        entry.update(result, width=image.width, height=image.height)
        if previous is not None and previous.get("outputs"):
            entry["outputs"] = previous["outputs"]
        manifest.append(entry)
        print(f"  saved {path.name} ({image.width}x{image.height})")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(manifest)}/{len(SAMPLES)} photos in {OUT}")
    return 0 if len(manifest) >= 3 else 1


if __name__ == "__main__":
    sys.exit(main())
