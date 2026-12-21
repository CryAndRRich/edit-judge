import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.paths import DATA_DIR  # noqa

OUT_DIR = Path(__file__).resolve().parent / "studio" / "static" / "backdrop"
SUBJECTS = {"Nature", "Animal", "Vehicle", "Manmade-Structure", "Text/Patterns", "Logo"}
NO_PEOPLE = {"Person", "Body-Part", "Clothing/Accessories"}
SKIP = {
        "022be83b2380", "0ef103d446fe", "101f89de357f", "10ebc534a87b", "27ccccfbddb5", "2a67c10aa38f",
        "2c6da323457b", "319c2db07261", "36db9d6efc78", "395ece86ab88", "3c1aedb99d2e", "3ef3652169cc",
        "4120e91b00d7", "4c77be77a7d0", "534036faf0db", "5f5fe5fea393", "63f0fffeecfc", "7d06024fe88a",
        "824759210d96", "8ff3401ee9a5", "95f013a914b7", "9794b5ff967c", "998b46b96dd3", "a31dab10781d",
        "b087a00e7db9", "b3485846cd0c", "bbf2c8e6bb39", "c27bae138e2c", "c82ac3d8dabb", "d93c3864c662",
        "e052654d5b6e", "e5ee7a167a5b", "e6843dfba7e3", "ff294d8a8e2a"}
WIDTH = 240
BLUR = 3.5
MARGIN = 8


def candidates() -> list[str]:
    labels: dict[str, set[str]] = {}
    with (DATA_DIR / "pairs.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            pair = json.loads(line)
            sample = pair["a"].split("/")[0]
            labels.setdefault(sample, set()).update(label.split(" ", 1)[-1] for label in pair["categories"])
    return sorted(sample for sample, subjects in labels.items()
                  if subjects and subjects <= SUBJECTS and not subjects & NO_PEOPLE
                  and (DATA_DIR / "images" / sample / "original.jpg").exists())


def blurred(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((WIDTH - 2 * MARGIN, (WIDTH - 2 * MARGIN) * 4 // 3))
    size = (image.width + 2 * MARGIN, image.height + 2 * MARGIN)
    canvas = image.resize(size)
    canvas.paste(image, (MARGIN, MARGIN))
    canvas = ImageEnhance.Color(canvas.filter(ImageFilter.GaussianBlur(BLUR))).enhance(1.05)
    alpha = Image.new("L", size, 0)
    alpha.paste(255, (MARGIN, MARGIN, MARGIN + image.width, MARGIN + image.height))
    canvas.putalpha(alpha.filter(ImageFilter.GaussianBlur(BLUR)))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the blurred background photos of the web app.")
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--sheet", type=Path, help="also write a contact sheet of the sharp picks, to check by eye")
    args = parser.parse_args()

    order = candidates()
    random.Random(7).shuffle(order)
    picks = [sample for sample in order if sample not in SKIP][:args.count]
    print(f"{len(order)} samples fit; {len(picks)} picked")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.webp"):
        old.unlink()
    for index, sample in enumerate(picks):
        blurred(DATA_DIR / "images" / sample / "original.jpg").save(OUT_DIR / f"{index:02d}.webp", quality=70)
    (OUT_DIR / "sources.txt").write_text("".join(f"{index:02d}.webp {sample}/original\n"
                                                 for index, sample in enumerate(picks)))
    total = sum(path.stat().st_size for path in OUT_DIR.glob("*.webp"))
    print(f"{OUT_DIR}: {len(picks)} photos, {total / 1024:.0f} KB")

    if args.sheet:
        cell = 200
        sheet = Image.new("RGB", (cell * 6, cell * ((len(picks) + 5) // 6)), "white")
        for index, sample in enumerate(picks):
            image = Image.open(DATA_DIR / "images" / sample / "original.jpg").convert("RGB")
            image.thumbnail((cell - 4, cell - 4))
            sheet.paste(image, ((index % 6) * cell + 2, (index // 6) * cell + 2))
        sheet.save(args.sheet, quality=85)
        print(f"contact sheet: {args.sheet}")


if __name__ == "__main__":
    main()
