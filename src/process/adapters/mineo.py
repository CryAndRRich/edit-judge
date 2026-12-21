import csv
import gzip
import re
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timedelta

from bs4 import BeautifulSoup

from ...crawl.store import PENDING_IMAGE, USABLE_STATUSES
from ...paths import RAW_DIR, from_stored_path

from ..model import Candidate, Edit

MINEO_DIR = RAW_DIR / "mineo"
PAIRING = MINEO_DIR / "pairing.csv"
REQUEST_CUES = re.compile(r"素材|元画像|元の画像|元写真|無編集|未加工|加工前|どうする|お願い|加工して|いじって|誰か|お題")
EDIT_CUES = re.compile(r"加工|してみ|触らせ|編集|いじっ|仕上|こんな感じ|やってみ|拝借|お借り|レタッチ|補正|変えてみ")
TUTORIAL = re.compile(r"画面|タップ|メニュ|【")
SELF = re.compile(r"自分で")
MENTION = re.compile(r"([^\s>＞、。！!？?「」()（）]{2,20}?)(?:さん|ちゃん|くん|様)")
WINDOW = timedelta(days=3)
FIELDS = ["comment_id", "created_at", "role", "request_id", "rule", "author", "n_images", "text"]


def _display_names() -> dict[str, str]:
    names = {}
    for page in sorted((MINEO_DIR / "raw" / "threads").glob("*/page-*.html.gz")):
        with gzip.open(page, "rt", encoding="utf-8") as stream:
            soup = BeautifulSoup(stream.read(), "html.parser")
        for body in soup.select("div[id^='comment-body-']"):
            box = body.find_parent("div", class_="my-4")
            link = box.select_one(".media-body a.text-body") if box else None
            names[body["id"].removeprefix("comment-body-")] = link.get("title") if link else None
    return names


def _matches(mention: str, name: str | None) -> bool:
    return bool(name) and (name == mention or name.startswith(mention) or name.split("@")[0] == mention)


def generate_pairing(db: sqlite3.Connection) -> list[dict]:
    names = _display_names()
    posts = db.execute("""SELECT p.post_id, p.created_at, p.author_hash, p.text,
                                 (SELECT COUNT(*) FROM images i WHERE i.post_id = p.post_id) AS n_images
                          FROM posts p WHERE p.post_id != 'report' ORDER BY p.created_at""").fetchall()
    rows, requests = [], []
    for post in posts:
        when = datetime.fromisoformat(post["created_at"]) if post["created_at"] else None
        text = post["text"] or ""
        row = {"comment_id": post["post_id"], "created_at": post["created_at"], "role": "other", "request_id": "",
               "rule": "", "author": (post["author_hash"] or "")[:8], "n_images": post["n_images"],
               "text": re.sub(r"\s+", " ", text)[:120]}
        if post["n_images"]:
            mentioned = MENTION.findall(text)
            if REQUEST_CUES.search(text) and not (EDIT_CUES.search(text) and mentioned):
                row.update(role="request", rule="request_cue")
                requests.append((post["post_id"], when, post["author_hash"], names.get(post["post_id"])))
            elif TUTORIAL.search(text):
                row.update(rule="tutorial_screenshot")
            else:
                target = None
                own = [request for request in requests if request[2] == post["author_hash"] and when and request[1]
                       and when - request[1] <= WINDOW]
                if SELF.search(text) and own:
                    row.update(role="self_edit", request_id=own[-1][0], rule="self_cue")
                    rows.append(row)
                    continue
                for mention in mentioned:
                    hits = [request for request in requests
                            if _matches(mention, request[3]) and request[2] != post["author_hash"]]
                    if hits:
                        target, rule = hits[-1], f"names {mention}"
                        break
                if target is None and EDIT_CUES.search(text):
                    recent = [request for request in requests if request[2] != post["author_hash"] and when
                              and request[1] and when - request[1] <= WINDOW]
                    if recent:
                        target, rule = recent[-1], "latest_request_within_3_days"
                    if target is None and own:
                        row.update(role="self_edit", request_id=own[-1][0], rule="own_request")
                if target is not None:
                    row.update(role="edit", request_id=target[0], rule=rule)
        rows.append(row)
    return rows


def _load_or_generate(db: sqlite3.Connection, regenerate: bool) -> list[dict]:
    if PAIRING.exists() and not regenerate:
        with open(PAIRING, newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    rows = generate_pairing(db)
    with open(PAIRING, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def mineo(regenerate_pairing: bool = False) -> Iterator[Candidate]:
    path = MINEO_DIR / "crawl.sqlite"
    if not path.exists():
        return
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    rows = _load_or_generate(db, regenerate_pairing)

    def files(post_id: str) -> list:
        return [from_stored_path(image["local_path"])
                if image["local_path"] and image["status"] in USABLE_STATUSES else None
                for image in db.execute("SELECT * FROM images WHERE post_id = ? ORDER BY idx", (post_id,))]

    def pending(post_id: str) -> int:
        return db.execute(f"SELECT COUNT(*) FROM images WHERE post_id = ? AND {PENDING_IMAGE.format(alias='')}",
                          (post_id,)).fetchone()[0]

    texts = {row["post_id"]: row["text"] for row in db.execute("SELECT post_id, text FROM posts")}
    for req in (row for row in rows if row["role"] == "request"):
        edit_rows = [row for row in rows if row["role"] == "edit" and row["request_id"] == req["comment_id"]]
        waiting = sum(pending(post_id)
                      for post_id in [req["comment_id"], *(edit_row["comment_id"] for edit_row in edit_rows)])
        cand = Candidate(source="mineo", key=req["comment_id"], request=texts.get(req["comment_id"]) or "",
                         originals=files(req["comment_id"]), complete=waiting == 0)
        for edit_row in edit_rows:
            for path in files(edit_row["comment_id"]):
                if path is not None:
                    cand.edits.append(Edit(image=path, note=texts.get(edit_row["comment_id"]) or None,
                                           ref=edit_row["comment_id"]))
        yield cand
    db.close()
