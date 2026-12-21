from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str, version: int) -> str:
    return (HERE / f"{name}_v{version}.txt").read_text(encoding="utf-8").strip() + "\n"


def fill(template: str, request: str) -> str:
    return template.replace("{{INPUT}}", request.strip())


def versions(name: str) -> list[int]:
    return sorted(int(path.stem.rsplit("_v", 1)[1]) for path in HERE.glob(f"{name}_v*.txt"))
