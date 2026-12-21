import gzip
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import logging
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

from ...paths import from_stored_path
from ..config import RAW_DIR, user_agent, username_salt
from ..images import classify, fetch_image
from ..net import Blocked, Disallowed, GaveUp, PoliteSession
from ..resolve import looks_like_image, resolve
from ..store import USABLE_STATUSES, Store, now

log = logging.getLogger(__name__)

THUMBNAIL_FALLBACK = {"http_404", "http_410", "not_an_image"}
CHALLENGE_MARKERS = ("<title>Just a moment...</title>", "Checking your browser", "\u767e\u5ea6\u5b89\u5168\u9a8c\u8bc1",
                     "cf-browser-verification", "challenge-platform")


class SourceUnavailable(Exception):
    pass


class Source:
    name: str = ""
    label: str = ""
    base_url: str = ""
    delay: float = 3.0
    suspended_reason: str | None = None
    workers: int = 4

    def __init__(self, delay: float | None = None):
        self.out_dir: Path = RAW_DIR / self.name
        self.store = Store(self.out_dir / "crawl.sqlite")
        self.http = PoliteSession(user_agent(), delay=delay or self.delay, **self.session_options())
        self.salt = username_salt()

    def session_options(self) -> dict:
        return {}

    def check_runnable(self) -> None:
        if self.suspended_reason:
            raise SourceUnavailable(f"{self.name} is suspended: {self.suspended_reason}")

    def discover(self, **opts) -> None:
        raise NotImplementedError

    def fetch_thread(self, row) -> tuple[list[dict], int, dict | None]:
        raise NotImplementedError

    def image_choice(self, row) -> tuple[str | None, bool, str | None]:
        if row["full_url"]:
            url = row["full_url"]
            if not url.startswith(self.base_url) and not looks_like_image(url):
                direct, method = resolve(url, self.http)
                if not direct:
                    return None, False, method
                url = direct
            return url, False, None
        if row["thumb_url"]:
            return row["thumb_url"], True, None
        return None, False, "no_url"

    def probe_targets(self) -> list[tuple[str, str]]:
        return [("home", self.base_url)]

    def hash_name(self, name: str | None) -> str | None:
        if not name:
            return None
        return hashlib.sha256((self.salt + name).encode("utf-8")).hexdigest()[:16]

    def save_raw(self, rel: str, text: str) -> None:
        path = self.out_dir / "raw" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(text)

    def get_page(self, url: str) -> requests.Response:
        resp = self.http.get(url)
        if resp.status_code == 200 and any(marker in resp.text[:5000] for marker in CHALLENGE_MARKERS[:3]):
            raise Blocked(f"bot challenge page at {url}")
        return resp

    def crawl_threads(self, limit: int | None = None, refetch: bool = False, section: str | None = None) -> None:
        self.check_runnable()
        todo = self.store.threads_to_fetch(limit, refetch, section)
        log.info("[%s] threads to fetch: %s", self.name, len(todo))
        for number, row in enumerate(todo, 1):
            try:
                posts, num_pages, meta = self.fetch_thread(row)
            except (KeyError, IndexError):
                raise
            except (LookupError, Disallowed) as exc:
                reason = "robots_disallowed" if isinstance(exc, Disallowed) else str(exc)
                self.store.mark_thread_failed(row["thread_id"], reason)
                self.store.commit()
                log.warning("[%s] thread %s: %s", self.name, row["thread_id"], reason)
                continue
            self.store.save_thread(row["thread_id"], num_pages, posts, meta)
            self.store.commit()
            log.info("[%s] thread %s (%s/%s): %s posts, %s images", self.name, row["thread_id"], number, len(todo),
                     len(posts), sum(len(post["images"]) for post in posts))

    def _download_one(self, row) -> tuple[dict, bool, Exception | None]:
        try:
            url, is_thumb, skip_status = self.image_choice(row)
        except Disallowed:
            return {"status": "robots_disallowed"}, False, None
        except GaveUp as exc:
            return {"status": str(exc)}, False, None
        except Blocked as exc:
            log.warning("[%s] share-link host refused for %s: %s", self.name, row["post_id"], exc)
            return {"status": "blocked_host"}, False, None
        if not url:
            return {"status": skip_status}, False, None
        stem = self.out_dir / "images" / f"{row['post_id']}_{row['idx']}"
        result, refusal = self._fetch(url, stem)
        thumb = row["thumb_url"]
        if not is_thumb and thumb and thumb != url and (refusal or self._worth_thumbnail(result["status"])):
            log.warning("[%s] full size failed for %s (%s); using the thumbnail", self.name, row["post_id"],
                        refusal or result["status"])
            thumb_result, thumb_refusal = self._fetch(thumb, stem)
            if thumb_refusal:
                return {}, True, thumb_refusal
            if refusal or thumb_result["status"] in USABLE_STATUSES:
                return thumb_result, True, None
            return result, False, None
        if refusal:
            return {}, is_thumb, refusal
        return result, is_thumb, None

    def _fetch(self, url: str, stem: Path) -> tuple[dict, Exception | None]:
        try:
            return fetch_image(self.http, url, stem), None
        except Disallowed:
            return {"status": "robots_disallowed", "downloaded_url": url}, None
        except GaveUp as exc:
            return {"status": str(exc), "downloaded_url": url}, None
        except Blocked as exc:
            if urlsplit(url).netloc != urlsplit(self.base_url).netloc:
                log.warning("[%s] image host refused %s: %s", self.name, urlsplit(url).netloc, exc)
                return {"status": "blocked_host", "downloaded_url": url}, None
            return {"status": "blocked", "downloaded_url": url}, exc

    @staticmethod
    def _worth_thumbnail(status: str | None) -> bool:
        return status in THUMBNAIL_FALLBACK or str(status).startswith("gave_up") or status == "host_unreachable"

    def download_images(self, limit: int | None = None, retry_thumbnails: bool = False,
                        min_edit_images: int = 0, max_minutes: float | None = None) -> None:
        self.check_runnable()
        self.before_images()
        todo = self.store.images_to_download(limit, retry_thumbnails, min_edit_images)
        log.info("[%s] images to download: %s (threads with >= %s edit images)", self.name, len(todo), min_edit_images)
        groups: dict[str, list] = {}
        for row in todo:
            groups.setdefault(row["thread_id"], []).append(row)
        started, done, nbytes, threads, refusal = time.monotonic(), 0, 0, set(), None

        def record(row, result, is_thumb) -> None:
            nonlocal done, nbytes
            usable = result.get("status") not in (None, "no_url", "needs_login")
            result["is_thumbnail"] = int(is_thumb) if usable else None
            self.store.save_image_result(row["post_id"], row["idx"], result)
            self.store.commit()
            done += 1
            nbytes += result.get("filesize") or 0
            threads.add(row["thread_id"])
            log.info("[%s] image %s_%s (thread %s, %s): %s %sx%s %.2f MB%s", self.name, row["post_id"], row["idx"],
                     row["thread_id"], row["role"], result.get("status"), result.get("width"), result.get("height"),
                     (result.get("filesize") or 0) / 1e6, " (thumbnail)" if is_thumb else "")

        in_flight = {}

        def collect(finished) -> None:
            nonlocal refusal
            for future in finished:
                result, is_thumb, error = future.result()
                row = in_flight.pop(future)
                if error:
                    refusal = error
                else:
                    record(row, result, is_thumb)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for rows in groups.values():
                if refusal or (max_minutes is not None and time.monotonic() - started >= max_minutes * 60):
                    log.info("[%s] time budget of %s min reached; finishing threads already started",
                             self.name, max_minutes)
                    break
                for row in rows:
                    in_flight[pool.submit(self._download_one, row)] = row
                while len(in_flight) >= 2 * self.workers:
                    collect(wait(in_flight, return_when=FIRST_COMPLETED)[0])
            collect(list(in_flight))
        elapsed = time.monotonic() - started
        log.info("[%s] downloaded %s images (%.1f MB) from %s threads in %.1f min", self.name, done, nbytes / 1e6,
                 len(threads), elapsed / 60)
        if refusal:
            raise refusal

    def before_images(self) -> None:
        pass

    def restatus(self) -> dict:
        db, changes = self.store.db, {}
        for row in db.execute("SELECT post_id, idx, status, local_path FROM images "
                              "WHERE status IS NOT NULL").fetchall():
            path = from_stored_path(row["local_path"]) if row["local_path"] else None
            if path and path.exists():
                meta = classify(path.read_bytes())
                new = meta["status"]
                db.execute("UPDATE images SET status=?, format=?, width=?, height=?, filesize=?, sha256=? "
                           "WHERE post_id=? AND idx=?", (new, meta["format"], meta["width"], meta["height"],
                                                         meta["filesize"], meta["sha256"], row["post_id"], row["idx"]))
            elif row["status"] in ("unreadable", "unsupported_format"):
                new = None
                db.execute("UPDATE images SET status=NULL WHERE post_id=? AND idx=?", (row["post_id"], row["idx"]))
            else:
                continue
            if new != row["status"]:
                key = f"{row['status']} -> {new or 'pending'}"
                changes[key] = changes.get(key, 0) + 1
        self.store.commit()
        log.info("[%s] restatus: %s", self.name, changes or "no changes")
        return changes

    def export(self) -> Path:
        db, out = self.store.db, self.out_dir / "export"
        out.mkdir(parents=True, exist_ok=True)
        img_cols = ("full_url", "thumb_url", "downloaded_url", "is_thumbnail", "local_path", "sha256", "filesize",
                    "format", "width", "height", "status")
        n_posts = n_edits = 0
        with open(out / "posts.jsonl", "w", encoding="utf-8") as posts_file, \
                open(out / "edits.jsonl", "w", encoding="utf-8") as edits_file:
            for thread in db.execute("SELECT * FROM threads WHERE fetch_status='ok' ORDER BY rowid"):
                posts = db.execute("SELECT * FROM posts WHERE thread_id=? ORDER BY position",
                                   (thread["thread_id"],)).fetchall()
                if not posts:
                    continue
                imgs = {post["post_id"]: [{column: image[column] for column in img_cols} | {"idx": image["idx"]}
                                          for image in db.execute(
                    "SELECT * FROM images WHERE post_id=? ORDER BY idx", (post["post_id"],))] for post in posts}
                req = posts[0]
                op = req["author_hash"]
                replies, edit_posts = [], 0
                for post in posts[1:]:
                    if post["role"] == "requester_reply":
                        replies.append({"reply_id": post["post_id"], "created_at": post["created_at"],
                                        "text": post["text"],
                                        "quoted_post_ids": json.loads(post["quoted_post_ids"] or "[]"),
                                        "images": imgs[post["post_id"]]})
                    elif post["role"] in ("edit", "image_post"):
                        edit_posts += 1
                        reactors = json.loads(post["reactor_hashes"] or "[]")
                        for img in imgs[post["post_id"]]:
                            edits_file.write(json.dumps({
                                "edit_id": f"{post['post_id']}_{img['idx']}", "post_id": thread["thread_id"],
                                "comment_id": post["post_id"],
                                "source": f"{self.name}/{thread['section'] or ''}".rstrip("/"),
                                "author": post["author_hash"], "created_at": post["created_at"],
                                "score": post["reaction_count"], "requester_reacted": op in reactors if op else None,
                                "role": post["role"], "is_top_level": True, "text": post["text"],
                                "quoted_post_ids": json.loads(post["quoted_post_ids"] or "[]"),
                                "meta": json.loads(post["meta"]) if post["meta"] else None, "image": img,
                            }, ensure_ascii=False) + "\n")
                            n_edits += 1
                posts_file.write(json.dumps({
                    "post_id": thread["thread_id"], "source": f"{self.name}/{thread['section'] or ''}".rstrip("/"),
                    "url": thread["url"], "author": op, "created_at": req["created_at"] or thread["created_at"],
                    "title": thread["title"], "prefix": thread["prefix"], "body": req["text"],
                    "num_comments": thread["reply_count"] if thread["reply_count"] is not None else len(posts) - 1,
                    "num_views": thread["view_count"], "num_edit_comments": edit_posts,
                    "requester_replies": replies, "op_selected_edit_id": None,
                    "meta": json.loads(thread["meta"]) if thread["meta"] else None, "images": imgs[req["post_id"]],
                }, ensure_ascii=False) + "\n")
                n_posts += 1
        log.info("[%s] exported %s posts and %s edits to %s", self.name, n_posts, n_edits, out)
        return out

    def status(self) -> dict:
        return {"source": self.name, **self.store.status()}

    def probe(self) -> dict:
        report = {"source": self.name, "label": self.label, "checked_at": now(), "suspended": self.suspended_reason,
                  "checks": []}
        if self.suspended_reason:
            report["verdict"] = "suspended (no requests sent)"
            return report
        for what, url in self.probe_targets():
            entry = {"what": what, "url": url}
            try:
                allowed = self.http.allowed(url)
                entry["robots_status"] = self.http.robots_status.get("{0.scheme}://{0.netloc}".format(urlsplit(url)))
                entry["robots_allows"] = allowed
                if allowed:
                    resp = self.http.request("GET", url)
                    entry["http_status"] = resp.status_code
                    entry["content_type"] = resp.headers.get("Content-Type", "")[:40]
                    entry["bot_challenge"] = any(marker in resp.text[:6000] for marker in CHALLENGE_MARKERS)
                    entry.update(self.probe_extra(what, resp))
            except Blocked as exc:
                entry["blocked"] = str(exc)[:120]
            except (GaveUp, requests.RequestException) as exc:
                entry["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
            report["checks"].append(entry)
        report["verdict"] = self.probe_verdict(report["checks"])
        return report

    def probe_extra(self, what: str, resp: requests.Response) -> dict:
        out = {}
        if resp.headers.get("Content-Type", "").startswith("image/"):
            out["image_bytes"] = len(resp.content)
        return out

    @staticmethod
    def probe_verdict(checks: list[dict]) -> str:
        if any(check.get("error") for check in checks):
            return "error"
        if any(check.get("bot_challenge") or check.get("blocked") or check.get("http_status") in (401, 403, 429)
               for check in checks):
            return "blocked"
        if any(check.get("robots_allows") is False for check in checks):
            return "disallowed by robots.txt"
        if any(check.get("login_required") for check in checks):
            return "login required"
        return "crawlable"
