import os
from pathlib import Path

from ..paths import ENV_FILE

PREFIXES = ("CRAWLER_", "PSG_", "REDDIT_", "EJ_", "HF_", "OPENAI_", "GEMINI_", "GOOGLE_", "ANTHROPIC_")


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip('"').strip("'")
    values.update({name: setting for name, setting in os.environ.items()
                   if name in values or name.startswith(PREFIXES)})
    return values


ENV = load_env()
