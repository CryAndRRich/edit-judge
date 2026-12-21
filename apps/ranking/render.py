import json
import re
import time
from html import escape
from pathlib import Path

import gradio as gr

from display import display_files, file_url, images, prepare, ready_display_file

TAG = re.compile(r"^\s*(?:\[[^\]\n]{1,24}\]\s*)+")


def current(sess: dict) -> dict:
    return sess["samples"][sess["idx"]]


def sample_token(sess: dict) -> str:
    return f"{sess['chunk']}/{sess['idx']}/{current(sess)['id']}"


def counts(sess: dict) -> tuple[int, int, int]:
    total, recs = len(sess["samples"]), sess["records"]
    skipped = sum(record["skipped"] for record in recs.values())
    return len(recs) - skipped, skipped, total - len(recs)


def progress_html(sess: dict) -> str:
    ranked, skipped, left = counts(sess)
    total = ranked + skipped + left
    pct = [100 * count / total if total else 0 for count in (ranked, skipped, left)]
    return (f"<div class='progress-wrap'><div class='pg-ranked' style='width:{pct[0]:.2f}%'></div>"
            f"<div class='pg-skipped' style='width:{pct[1]:.2f}%'></div></div>"
            f"<div class='progress-text'>Ranked <b>{ranked}</b> ({pct[0]:.0f}%), skipped <b>{skipped}</b> "
            f"({pct[1]:.0f}%), unranked <b>{left}</b> ({pct[2]:.0f}%) of {total} | chunk <b>{sess['chunk']}</b> "
            f"| annotator <b>{sess['annotator']}</b></div>")


def grid_html(sess: dict) -> str:
    cells = []
    for index, sample in enumerate(sess["samples"]):
        rec = sess["records"].get(sample["id"])
        state = "skipped" if rec and rec["skipped"] else "ranked" if rec else "todo"
        here = " here" if index == sess["idx"] else ""
        cells.append(f"<button class='sq {state}{here}' data-idx='{index}'>{index + 1}</button>")
    return f"<div class='sq-grid'>{''.join(cells)}</div>"


def card_html(kind: str, label: str, shown: Path, full: Path, index: int | None = None) -> str:
    data = f" data-i='{index}'" if index is not None else ""
    return (f"<div class='card {kind}'{data} data-full='{escape(file_url(full))}'>"
            f"<div class='card-label'>{label}</div><div class='frame'>"
            f"<img src='{escape(file_url(shown))}' alt='' draggable='false'>"
            f"<button class='zoom' type='button'>Zoom</button></div></div>")


def gallery_html(sess: dict) -> str:
    sample, base = current(sess), Path(sess["dir"])
    shown = display_files(base, images(sample))
    cards = [card_html("original", "Original", shown[0], base / sample["original"])]
    for index, edit in enumerate(sample["edits"]):
        cards.append(card_html("edit unranked", "Not ranked (click to rank)", shown[index + 1], base / edit["image"],
                               index))
    nxt = sess["samples"][(sess["idx"] + 1) % len(sess["samples"])]
    early = [path for path in (ready_display_file(base, rel) for rel in images(nxt)) if path]
    preload = "".join(f"<img src='{escape(file_url(path))}' alt=''>" for path in early)
    return (f"<div class='gal' data-n='{len(sample['edits'])}' data-order='{json.dumps(sess['order'])}' "
            f"data-token='{escape(sample_token(sess))}' data-t='{time.monotonic():.3f}'><div class='gal-hint'></div>"
            f"<div class='gal-grid'>{''.join(cards)}</div><div class='preload'>{preload}</div></div>")


def full_outputs(sess: dict, status: str = "") -> list:
    sample = current(sess)
    rec = sess["records"].get(sample["id"])
    if not status and rec:
        status = ("Skipped earlier. Clear the reason and rank the edits to replace the skip." if rec["skipped"]
                  else "Already ranked. Changes are saved when you move to another sample.")
    header = f"#### Sample {sess['idx'] + 1} of {len(sess['samples'])} (ID {sample['id']})"
    request = TAG.sub("", sample["request"]).strip() or "(empty request)"
    reason = rec["skip_reason"] if rec and rec["skipped"] else ""
    gallery = gallery_html(sess)
    prepare(sess)
    return [gr.update(visible=False), gr.update(visible=True), progress_html(sess), grid_html(sess), header,
            request, gallery, reason, status]

