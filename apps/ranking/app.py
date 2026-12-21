import json
import time
from functools import partial

import gradio as gr

from assets import CSS, GRID_JS, GUIDE, HEAD, NAV_JS
from display import prepare_chunk
from render import current, full_outputs, sample_token
from store import CHUNKS, find_chunks, now, read_records, result_path, safe_name, write_record

NAV_GROUP = "nav"


def open_sample(sess: dict, idx: int) -> None:
    sess["idx"] = max(0, min(idx, len(sess["samples"]) - 1))
    sample = current(sess)
    rec = sess["records"].get(sample["id"])
    keys = [edit["key"] for edit in sample["edits"]]
    sess["order"] = [keys.index(key) for key in rec["ranking"]] if rec and not rec["skipped"] else []
    sess["t0"] = time.monotonic()


def next_unfinished(sess: dict, after: int) -> int | None:
    count = len(sess["samples"])
    for step in range(1, count + 1):
        index = (after + step) % count
        if sess["samples"][index]["id"] not in sess["records"]:
            return index
    return None


def parse_order(raw, count: int) -> list[int] | None:
    try:
        order = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if not isinstance(order, list) or not all(isinstance(index, int) and 0 <= index < count for index in order):
        return None
    return order if len(set(order)) == len(order) else None


def parse_leave(raw) -> tuple[str | None, object]:
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None, None
    if not isinstance(data, dict):
        return None, None
    token = data.get("token")
    return (token if isinstance(token, str) and token else None), data.get("order")


def is_current(sess: dict, token: str | None) -> bool:
    return token is not None and token == sample_token(sess)


def chunk_choices(annotator: str) -> list[tuple[str, str]]:
    out = []
    for name, folder in find_chunks().items():
        label = name
        if safe_name(annotator or ""):
            done = len(read_records(result_path(name, annotator)))
            total = len(json.loads((folder / "chunk.json").read_text(encoding="utf-8"))["samples"])
            label = f"{name} ({done}/{total} done)"
        out.append((label, name))
    return out


def refresh_chunks(annotator: str, selected: str | None = None):
    choices = chunk_choices(annotator)
    names = [name for _, name in choices]
    return gr.update(choices=choices, value=selected if selected in names else (names[0] if names else None))


def back_to_chunks(sess: dict | None, reason: str, leave: str):
    if not sess:
        return [None, gr.update(visible=True), gr.update(visible=False), gr.update(), ""]
    message = leave_current(sess, reason, leave) or ""
    return [None, gr.update(visible=True), gr.update(visible=False), refresh_chunks(sess["annotator"], sess["chunk"]),
            message]


def start(annotator: str, chunk: str):
    annotator = " ".join((annotator or "").split())
    chunks = find_chunks()
    if not safe_name(annotator):
        raise gr.Error("Enter your name first (use the same name every time).")
    if chunk not in chunks:
        raise gr.Error("Choose a chunk. Put the chunk .zip files in the chunks/ folder and press Refresh.")
    meta = json.loads((chunks[chunk] / "chunk.json").read_text(encoding="utf-8"))
    if meta.get("review") and " ".join(annotator.split()).casefold() != meta["reviewer"]:
        raise gr.Error(f"This chunk is assigned to {meta['reviewer']}. Enter that reviewer name.")
    sess = {"chunk": chunk, "dir": str(chunks[chunk]), "version": meta["version"], "annotator": annotator,
            "samples": meta["samples"], "records": read_records(result_path(chunk, annotator)), "order": []}
    first = next_unfinished(sess, -1)
    open_sample(sess, 0 if first is None else first)
    out = full_outputs(sess)
    prepare_chunk(sess)
    status = (f"Welcome back: {len(sess['records'])} samples already done." if sess["records"]
              else "Started. Your work is saved every time you move to another sample.")
    return [sess, *out[:-1], status]


def leave_current(sess: dict, reason: str, leave) -> str | None:
    token, order = parse_leave(leave)
    if not is_current(sess, token):
        return None
    sample, number = current(sess), sess["idx"] + 1
    count, reason = len(sample["edits"]), (reason or "").strip()
    parsed = parse_order(order, count)
    if parsed is not None:
        sess["order"] = parsed
    if reason:
        record, message = {"ranking": None, "skipped": True, "skip_reason": reason}, f"Sample {number} skipped."
    elif len(sess["order"]) == count:
        record = {"ranking": [sample["edits"][index]["key"] for index in sess["order"]], "skipped": False,
                  "skip_reason": None}
        message = f"Sample {number} saved."
    elif sample["id"] in sess["records"]:
        write_record(sess, sample["id"], None)
        return f"Sample {number} left unranked (its earlier result was removed)."
    else:
        return f"Sample {number} left unranked."
    old = sess["records"].get(sample["id"])
    if not old or any(old[key] != value for key, value in record.items()):
        write_record(sess, sample["id"], {**record, "seconds": round(time.monotonic() - sess["t0"], 1),
                                          "saved_at": now()})
    return message


def finished_note(sess: dict) -> str:
    if len(sess["records"]) < len(sess["samples"]):
        return ""
    return (f" All samples in this chunk are done: send results/"
            f"{result_path(sess['chunk'], sess['annotator']).name} to the coordinator.")


def move(delta: int, sess: dict, reason: str, leave: str):
    message = None if sess is None else leave_current(sess, reason, leave)
    if message is None:
        return [sess, *[gr.update()] * len(FULL)]
    target = sess["idx"] + delta
    if not 0 <= target < len(sess["samples"]):
        message += " This is the first sample." if delta < 0 else " This is the last sample."
    open_sample(sess, target)
    return [sess, *full_outputs(sess, message + finished_note(sess))]


def goto(sess: dict, reason: str, event: gr.EventData):
    idx = getattr(event, "idx", None)
    message = None if sess is None or idx is None else leave_current(sess, reason, getattr(event, "order", None))
    if message is None:
        return [sess, *[gr.update()] * len(FULL)]
    open_sample(sess, int(idx))
    return [sess, *full_outputs(sess, message + finished_note(sess))]


FULL: list = []


def build() -> gr.Blocks:
    with gr.Blocks(title="Edit ranking") as demo:
        sess = gr.State(None)
        leave = gr.Textbox(visible=False)

        with gr.Column(visible=True) as setup_col:
            with gr.Row(elem_classes="inline-row"):
                gr.Markdown("Your name", elem_classes="inline-label", scale=0, min_width=80)
                name = gr.Textbox(show_label=False, container=False, placeholder="e.g. Hai", scale=2)
                gr.Markdown("Chunk", elem_classes="inline-label", scale=0, min_width=50)
                names = list(find_chunks())
                chunk = gr.Dropdown(names, value=names[0] if names else None, show_label=False,
                                    container=False, scale=2)
                refresh = gr.Button("Refresh", scale=0, min_width=90)
                start_btn = gr.Button("Start", variant="primary", scale=0, min_width=150)
            setup_note = gr.Markdown(elem_classes="status-line")

        with gr.Column(visible=False) as work_col:
            progress = gr.HTML()
            with gr.Accordion("Detail", open=False, elem_classes="detail-acc"):
                grid = gr.HTML(js_on_load=GRID_JS)
            with gr.Row(elem_classes="inline-row"):
                header = gr.Markdown(elem_classes="sample-header")
                back_btn = gr.Button("Back to chunk list", size="sm", scale=0, min_width=170)
            with gr.Row(elem_classes="inline-row"):
                gr.Markdown("Edit request", elem_classes="inline-label", scale=0, min_width=100)
                request = gr.Textbox(show_label=False, container=False, interactive=False, lines=1, max_lines=8,
                                     scale=1)
            gallery = gr.HTML(elem_id="gallery")
            with gr.Row(elem_classes="inline-row"):
                gr.Markdown("Skipping reason", elem_classes="inline-label", scale=0, min_width=120)
                reason = gr.Textbox(show_label=False, container=False, elem_id="reason-box",
                                    placeholder="Only if this sample cannot be ranked", scale=4)
                prev_btn = gr.Button("< Previous", elem_id="prev-btn", scale=0, min_width=120)
                next_btn = gr.Button("Next >", variant="primary", elem_id="next-btn", scale=0, min_width=120)
            status = gr.Markdown(elem_classes="status-line")

        for title, text in GUIDE.items():
            with gr.Accordion(title, open=False, elem_classes="guide-acc"):
                gr.Markdown(text)

        FULL[:] = [setup_col, work_col, progress, grid, header, request, gallery, reason, status]
        one_at_a_time = {"concurrency_id": NAV_GROUP, "concurrency_limit": 1}
        nav_options = {"js": NAV_JS, "show_progress": "hidden", **one_at_a_time}

        refresh.click(refresh_chunks, [name, chunk], chunk)
        name.blur(refresh_chunks, [name, chunk], chunk)
        back_btn.click(back_to_chunks, [sess, reason, leave], [sess, setup_col, work_col, chunk, setup_note],
                       **nav_options)
        start_btn.click(start, [name, chunk], [sess, *FULL], **one_at_a_time)
        name.submit(start, [name, chunk], [sess, *FULL], **one_at_a_time)
        prev_btn.click(partial(move, -1), [sess, reason, leave], [sess, *FULL], **nav_options)
        next_btn.click(partial(move, 1), [sess, reason, leave], [sess, *FULL], **nav_options)
        reason.submit(partial(move, 1), [sess, reason, leave], [sess, *FULL], **nav_options)
        grid.click(goto, [sess, reason], [sess, *FULL], show_progress="hidden", **one_at_a_time)
    return demo


if __name__ == "__main__":
    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", radius_size="lg",
                           font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])
    build().launch(theme=theme, css=CSS, head=HEAD, allowed_paths=[str(CHUNKS)], inbrowser=True)

