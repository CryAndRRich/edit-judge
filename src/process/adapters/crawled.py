import sqlite3
from collections.abc import Iterator

from ...crawl.store import PENDING_IMAGE, USABLE_STATUSES
from ...paths import RAW_DIR, from_stored_path

from ..model import Candidate, Edit

SOURCES = ("dprevived", "voz", "fotokto", "photoshopgurus", "zhopped", "reddit", "realedit", "photoshopcontest", "b3ta")
NOT_TRAINABLE = {"voz"}


def _request_text(title: str | None, body: str | None) -> str:
    parts = [part.strip() for part in (title, body) if part and part.strip()]
    return "\n\n".join(parts)


def crawled_sources() -> Iterator[Candidate]:
    for name in SOURCES:
        path = RAW_DIR / name / "crawl.sqlite"
        if not path.exists():
            continue
        db = sqlite3.connect(path)
        db.row_factory = sqlite3.Row
        for thread in db.execute("SELECT * FROM threads WHERE fetch_status = 'ok'"):
            posts = db.execute("SELECT * FROM posts WHERE thread_id = ? ORDER BY position",
                               (thread["thread_id"],)).fetchall()
            if not posts or posts[0]["role"] != "request":
                continue
            req = posts[0]
            req_images = db.execute("SELECT * FROM images WHERE post_id = ? ORDER BY idx", (req["post_id"],)).fetchall()
            originals = [from_stored_path(image["local_path"])
                         if image["local_path"] and image["status"] in USABLE_STATUSES else None
                         for image in req_images]
            pending = db.execute(f"""SELECT COUNT(*) FROM images i JOIN posts p ON p.post_id = i.post_id
                                     WHERE p.thread_id = ? AND {PENDING_IMAGE.format(alias='i.')}""",
                                 (thread["thread_id"],)).fetchone()[0]
            cand = Candidate(source=name, key=thread["thread_id"], request=_request_text(thread["title"], req["text"]),
                             originals=originals, trainable=name not in NOT_TRAINABLE,
                             complete=pending == 0)
            for post in posts:
                if post["role"] != "edit":
                    continue
                for image in db.execute("SELECT * FROM images WHERE post_id = ? ORDER BY idx", (post["post_id"],)):
                    if image["local_path"] and image["status"] in USABLE_STATUSES:
                        cand.edits.append(Edit(image=from_stored_path(image["local_path"]), note=post["text"] or None,
                                               ref=f"{post['post_id']}_{image['idx']}"))
            yield cand
        db.close()
