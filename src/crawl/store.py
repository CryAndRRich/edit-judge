import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 2

USABLE_STATUSES = ("ok", "ok_unverified")
PENDING_IMAGE = "({alias}status IS NULL OR {alias}status = 'needs_login')"

TRANSIENT_THREAD_FAILURE = (r"(fetch_status IN ('host_unreachable', 'http_429')"
                            r" OR fetch_status LIKE 'gave\_up%' ESCAPE '\' OR fetch_status LIKE 'http\_5%' ESCAPE '\')")

DOWNLOAD_COLUMNS = ("local_path", "downloaded_url", "is_thumbnail", "sha256", "filesize", "format", "width", "height",
                    "status", "fetched_at")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS listing_pages (
    listing     TEXT NOT NULL,
    page        TEXT NOT NULL,
    fetched_at  TEXT NOT NULL,
    PRIMARY KEY (listing, page)
);
CREATE TABLE IF NOT EXISTS threads (
    thread_id     TEXT PRIMARY KEY,
    section       TEXT,
    url           TEXT NOT NULL,
    title         TEXT,
    prefix        TEXT,
    author_hash   TEXT,
    created_at    TEXT,
    reply_count   INTEGER,
    view_count    INTEGER,
    last_post_at  TEXT,
    is_sticky     INTEGER NOT NULL DEFAULT 0,
    meta          TEXT,
    listed_at     TEXT NOT NULL,
    fetched_at    TEXT,
    num_pages     INTEGER,
    fetch_status  TEXT
);
CREATE TABLE IF NOT EXISTS posts (
    post_id           TEXT PRIMARY KEY,
    thread_id         TEXT NOT NULL REFERENCES threads(thread_id),
    position          INTEGER NOT NULL,
    role              TEXT,
    author_hash       TEXT,
    created_at        TEXT,
    text              TEXT,
    quoted_post_ids   TEXT,
    reaction_count    INTEGER NOT NULL DEFAULT 0,
    reactor_hashes    TEXT,
    reactors_complete INTEGER NOT NULL DEFAULT 1,
    meta              TEXT,
    fetched_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    post_id        TEXT NOT NULL REFERENCES posts(post_id),
    idx            INTEGER NOT NULL,
    full_url       TEXT,
    thumb_url      TEXT,
    alt            TEXT,
    local_path     TEXT,
    downloaded_url TEXT,
    is_thumbnail   INTEGER,
    sha256         TEXT,
    filesize       INTEGER,
    format         TEXT,
    width          INTEGER,
    height         INTEGER,
    status         TEXT,
    fetched_at     TEXT,
    PRIMARY KEY (post_id, idx)
);
CREATE INDEX IF NOT EXISTS posts_thread ON posts(thread_id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _assign_role(position: int, author: str | None, op: str | None, has_images: bool) -> str:
    if position == 0:
        return "request"
    if author is not None and author == op:
        return "requester_reply"
    return "edit" if has_images else "comment"


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    def commit(self) -> None:
        self.db.commit()

    def listing_page_done(self, listing: str, page: str | int) -> bool:
        return self.db.execute("SELECT 1 FROM listing_pages WHERE listing=? AND page=?",
                               (listing, str(page))).fetchone() is not None

    def mark_listing_page(self, listing: str, page: str | int) -> None:
        self.db.execute("INSERT OR REPLACE INTO listing_pages VALUES (?,?,?)", (listing, str(page), now()))

    def get_meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def upsert_thread(self, thread: dict) -> None:
        row = {"section": None, "title": None, "prefix": None, "author_hash": None, "created_at": None,
               "reply_count": None, "view_count": None, "last_post_at": None, **thread,
               "thread_id": str(thread["thread_id"]), "is_sticky": int(bool(thread.get("is_sticky"))),
               "meta": json.dumps(thread["meta"]) if thread.get("meta") is not None else None, "listed_at": now()}
        self.db.execute(
            """INSERT INTO threads (thread_id, section, url, title, prefix, author_hash, created_at, reply_count,
                                    view_count, last_post_at, is_sticky, meta, listed_at)
               VALUES (:thread_id, :section, :url, :title, :prefix, :author_hash, :created_at, :reply_count,
                       :view_count, :last_post_at, :is_sticky, :meta, :listed_at)
               ON CONFLICT(thread_id) DO UPDATE SET
                   title=COALESCE(excluded.title, title), prefix=COALESCE(excluded.prefix, prefix),
                   reply_count=COALESCE(excluded.reply_count, reply_count),
                   view_count=COALESCE(excluded.view_count, view_count),
                   last_post_at=COALESCE(excluded.last_post_at, last_post_at),
                   is_sticky=excluded.is_sticky, meta=COALESCE(excluded.meta, meta), listed_at=excluded.listed_at""",
            row,
        )

    def threads_to_fetch(self, limit: int | None, refetch: bool, section: str | None) -> list[sqlite3.Row]:
        sql, args = "SELECT * FROM threads WHERE is_sticky = 0", []
        if not refetch:
            sql += f" AND (fetched_at IS NULL OR {TRANSIENT_THREAD_FAILURE})"
        if section:
            sql += " AND section = ?"
            args.append(section)
        sql += " ORDER BY listed_at, rowid"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.db.execute(sql, args).fetchall()

    def save_thread(self, thread_id: str, num_pages: int, posts: list[dict], meta: dict | None = None) -> None:
        stamp = now()
        op = posts[0]["author_hash"] if posts else None
        new_ids = {str(post["post_id"]) for post in posts}
        stale = [row[0] for row in self.db.execute("SELECT post_id FROM posts WHERE thread_id=?", (str(thread_id),))
                 if row[0] not in new_ids]
        self.db.executemany("DELETE FROM images WHERE post_id=?", [(post_id,) for post_id in stale])
        self.db.executemany("DELETE FROM posts WHERE post_id=?", [(post_id,) for post_id in stale])
        same_url = "full_url IS excluded.full_url AND thumb_url IS excluded.thumb_url"
        reset = ", ".join(f"{column}=CASE WHEN {same_url} THEN {column} ELSE NULL END" for column in DOWNLOAD_COLUMNS)
        for position, post in enumerate(posts):
            role = post.get("role") or _assign_role(position, post["author_hash"], op, bool(post["images"]))
            self.db.execute(
                """INSERT OR REPLACE INTO posts VALUES
                   (:post_id, :thread_id, :position, :role, :author_hash, :created_at, :text, :quoted_post_ids,
                    :reaction_count, :reactor_hashes, :reactors_complete, :meta, :fetched_at)""",
                {"post_id": str(post["post_id"]), "thread_id": str(thread_id), "position": position, "role": role,
                 "author_hash": post["author_hash"], "created_at": post.get("created_at"), "text": post.get("text"),
                 "quoted_post_ids": json.dumps([str(quoted) for quoted in post.get("quoted_post_ids", [])]),
                 "reaction_count": post.get("reaction_count") or 0,
                 "reactor_hashes": json.dumps(post.get("reactor_hashes", [])),
                 "reactors_complete": int(post.get("reactors_complete", True)),
                 "meta": json.dumps(post["meta"]) if post.get("meta") else None, "fetched_at": stamp},
            )
            for index, img in enumerate(post["images"]):
                self.db.execute(
                    f"""INSERT INTO images (post_id, idx, full_url, thumb_url, alt) VALUES (?,?,?,?,?)
                        ON CONFLICT(post_id, idx) DO UPDATE SET {reset}, full_url=excluded.full_url,
                            thumb_url=excluded.thumb_url, alt=excluded.alt""",
                    (str(post["post_id"]), index, img.get("full_url"), img.get("thumb_url"), img.get("alt")),
                )
            self.db.execute("DELETE FROM images WHERE post_id=? AND idx>=?",
                            (str(post["post_id"]), len(post["images"])))
        sets, args = "fetched_at=?, num_pages=?, fetch_status='ok'", [stamp, num_pages]
        if meta is not None:
            sets += ", meta=?"
            args.append(json.dumps(meta))
        self.db.execute(f"UPDATE threads SET {sets} WHERE thread_id=?", (*args, str(thread_id)))

    def mark_thread_failed(self, thread_id: str, reason: str) -> None:
        self.db.execute("UPDATE threads SET fetched_at=?, fetch_status=? WHERE thread_id=?",
                        (now(), reason, str(thread_id)))

    def posts_needing_reactors(self, limit: int | None) -> list[sqlite3.Row]:
        sql = "SELECT post_id FROM posts WHERE reactors_complete = 0 ORDER BY rowid"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.db.execute(sql).fetchall()

    def set_reactors(self, post_id: str, hashes: list[str]) -> None:
        self.db.execute("UPDATE posts SET reactor_hashes=?, reactors_complete=1, reaction_count=? WHERE post_id=?",
                        (json.dumps(hashes), len(hashes), str(post_id)))

    def images_to_download(self, limit: int | None, retry_thumbnails: bool,
                           min_edit_images: int = 0) -> list[sqlite3.Row]:
        pending = PENDING_IMAGE.format(alias="i.")
        if retry_thumbnails:
            pending = f"({pending} OR (i.is_thumbnail = 1 AND i.full_url IS NOT NULL))"
        sql = f"""
            WITH edit_counts AS (
                SELECT p.thread_id, COUNT(*) AS n FROM images i JOIN posts p ON p.post_id = i.post_id
                WHERE p.role = 'edit' GROUP BY p.thread_id)
            SELECT i.*, p.thread_id, p.position, p.role
            FROM images i JOIN posts p ON p.post_id = i.post_id
            LEFT JOIN edit_counts e ON e.thread_id = p.thread_id
            WHERE {pending} AND COALESCE(e.n, 0) >= ?
            ORDER BY p.thread_id, p.position, i.idx"""
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.db.execute(sql, (min_edit_images,)).fetchall()

    def save_image_result(self, post_id: str, idx: int, result: dict) -> None:
        self.db.execute(
            """UPDATE images SET local_path=:local_path, downloaded_url=:downloaded_url, is_thumbnail=:is_thumbnail,
                   sha256=:sha256, filesize=:filesize, format=:format, width=:width, height=:height,
                   status=:status, fetched_at=:fetched_at WHERE post_id=:post_id AND idx=:idx""",
            {"local_path": None, "downloaded_url": None, "is_thumbnail": None, "sha256": None, "filesize": None,
             "format": None, "width": None, "height": None, **result,
             "fetched_at": now(), "post_id": str(post_id), "idx": idx},
        )

    def status(self) -> dict:
        def count(sql: str) -> int:
            return self.db.execute(sql).fetchone()[0]

        return {
            "threads_listed": count("SELECT COUNT(*) FROM threads WHERE is_sticky=0"),
            "threads_fetched": count("SELECT COUNT(*) FROM threads WHERE fetch_status='ok'"),
            "threads_failed": count("SELECT COUNT(*) FROM threads "
                                    "WHERE fetch_status IS NOT NULL AND fetch_status!='ok'"),
            "posts": count("SELECT COUNT(*) FROM posts"),
            "edit_posts": count("SELECT COUNT(*) FROM posts WHERE role='edit'"),
            "threads_with_2plus_edit_images": count(
                """SELECT COUNT(*) FROM (SELECT p.thread_id FROM images i JOIN posts p ON p.post_id=i.post_id
                   WHERE p.role='edit' GROUP BY p.thread_id HAVING COUNT(*) >= 2)"""),
            "images": count("SELECT COUNT(*) FROM images"),
            "images_ok": count("SELECT COUNT(*) FROM images WHERE status IN ('ok','ok_unverified')"),
            "images_ok_full_size": count("SELECT COUNT(*) FROM images WHERE status IN ('ok','ok_unverified') "
                                     "AND COALESCE(is_thumbnail,0)=0"),
            "images_pending": count("SELECT COUNT(*) FROM images WHERE " + PENDING_IMAGE.format(alias="")),
        }
