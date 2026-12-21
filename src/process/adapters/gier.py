import json
from collections import defaultdict
from collections.abc import Iterator

from ...paths import RAW_DIR

from ..model import Candidate, Edit

GIER_DIR = RAW_DIR / "gier"


def gier() -> Iterator[Candidate]:
    path = GIER_DIR / "GIER.json"
    if not path.exists():
        return
    groups: dict[str, list] = defaultdict(list)
    for rec in json.loads(path.read_text(encoding="utf-8")):
        groups[rec["input"]].append(rec)
    for original, recs in groups.items():
        request = next((record["request"] for record in recs if record.get("request", "").strip()), "")
        cand = Candidate(source="gier", key=original, request=request, originals=[GIER_DIR / "images" / original])
        for record in recs:
            summary = (record.get("expert_summary") or [None])[0]
            cand.edits.append(Edit(image=GIER_DIR / "images" / record["output"], note=summary, ref=record["output"]))
        yield cand
