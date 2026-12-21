import logging
import re
import time

from ..config import ENV
from ..net import Blocked
from ..resolve import looks_like_image
from .base import Source, SourceUnavailable

log = logging.getLogger(__name__)

API = "https://oauth.reddit.com"
TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
LINK = re.compile(r"https?://[^\s)\]]+")
IMAGE_HOSTS = ("i.redd.it", "imgur.com", "i.imgur.com", "ibb.co", "postimg.cc", "dropbox.com", "drive.google.com",
               "preview.redd.it")


def _image_links(text: str) -> list[str]:
    links = [link.rstrip(".,") for link in LINK.findall(text or "")]
    return [link for link in links if looks_like_image(link) or any(host in link for host in IMAGE_HOSTS)]


def _utc(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _media_images(thing: dict) -> list[str]:
    out = []
    for item in (thing.get("media_metadata") or {}).values():
        src = (item.get("s") or {}).get("u") or (item.get("s") or {}).get("gif")
        if src:
            out.append(src.replace("&amp;", "&"))
    return out


class Reddit(Source):
    name = "reddit"
    label = "Reddit r/PhotoshopRequest and r/estoration (official API)"
    base_url = "https://www.reddit.com"
    delay = 1.0
    subreddits = ("PhotoshopRequest", "estoration")

    def __init__(self, delay=None):
        super().__init__(delay)
        self._token, self._token_expiry = None, 0.0

    def check_runnable(self) -> None:
        super().check_runnable()
        if not (ENV.get("REDDIT_CLIENT_ID") and ENV.get("REDDIT_CLIENT_SECRET")):
            raise SourceUnavailable(
                "Reddit API credentials are missing. API access needs prior approval since 2025-11-11 "
                "(Reddit for Researchers); add REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET to .env once approved.")

    def _auth(self) -> dict:
        if not self._token or time.time() > self._token_expiry - 60:
            resp = self.http.request("POST", TOKEN_URL, data={"grant_type": "client_credentials"},
                                     auth=(ENV["REDDIT_CLIENT_ID"], ENV["REDDIT_CLIENT_SECRET"]))
            if resp.status_code != 200:
                raise Blocked(f"token request failed: HTTP {resp.status_code}")
            data = resp.json()
            self._token, self._token_expiry = data["access_token"], time.time() + data.get("expires_in", 3600)
        return {"Authorization": f"bearer {self._token}"}

    def api(self, path: str, **params):
        resp = self.http.get(API + path, robots=False, headers=self._auth(), params={"raw_json": 1, **params})
        if resp.status_code != 200:
            raise LookupError(f"api_http_{resp.status_code}")
        return resp.json()

    def discover(self, section: str | None = None, max_pages: int = 10, **_) -> None:
        self.check_runnable()
        for subreddit in ([section] if section else self.subreddits):
            after, pages = None, 0
            while pages < max_pages:
                data = self.api(f"/r/{subreddit}/new", limit=100, **({"after": after} if after else {}))
                children = data["data"]["children"]
                for child in children:
                    submission = child["data"]
                    self.store.upsert_thread({
                        "thread_id": submission["id"], "section": subreddit,
                        "url": "https://www.reddit.com" + submission["permalink"],
                        "title": submission.get("title"), "prefix": submission.get("link_flair_text"),
                        "author_hash": self.hash_name(submission.get("author")),
                        "created_at": _utc(submission["created_utc"]),
                        "reply_count": submission.get("num_comments"),
                        "meta": {"score": submission.get("score"), "over_18": submission.get("over_18"),
                                 "is_gallery": submission.get("is_gallery")}})
                self.store.mark_listing_page(subreddit, after or "first")
                self.store.commit()
                pages += 1
                after = data["data"].get("after")
                log.info("[%s] r/%s page %s: %s submissions", self.name, subreddit, pages, len(children))
                if not after:
                    break

    def fetch_thread(self, row):
        post_listing, comment_listing = self.api(f"/comments/{row['thread_id']}", limit=500, depth=2, sort="top")
        submission = post_listing["data"]["children"][0]["data"]
        op = submission.get("author")
        url_image = [submission["url"]] if looks_like_image(submission.get("url", "")) else []
        req_imgs = _media_images(submission) or url_image \
            or _image_links(submission.get("selftext", ""))
        posts = [{"post_id": submission["id"], "author": op, "created_at": row["created_at"],
                  "text": f"{submission.get('title', '')}\n{submission.get('selftext', '')}".strip(),
                  "quoted_post_ids": [],
                  "reaction_count": submission.get("score", 0), "role": "request",
                  "images": [{"full_url": link, "thumb_url": None, "alt": None} for link in req_imgs]}]
        for child in comment_listing["data"]["children"]:
            if child["kind"] != "t1":
                continue
            comment = child["data"]
            imgs = _media_images(comment) or _image_links(comment.get("body", ""))
            posts.append({"post_id": comment["id"], "author": comment.get("author"),
                          "created_at": _utc(comment["created_utc"]),
                          "text": comment.get("body"), "quoted_post_ids": [], "reaction_count": comment.get("score", 0),
                          "images": [{"full_url": link, "thumb_url": None, "alt": None} for link in imgs]})
            nested = comment.get("replies")
            replies = nested.get("data", {}).get("children", []) if isinstance(nested, dict) else []
            for reply in replies:
                reply_data = reply.get("data", {})
                if reply.get("kind") == "t1" and reply_data.get("author") == op:
                    posts.append({"post_id": reply_data["id"], "author": op,
                                  "created_at": _utc(reply_data["created_utc"]),
                                  "text": reply_data.get("body"), "quoted_post_ids": [comment["id"]],
                                  "reaction_count": reply_data.get("score", 0), "images": [],
                                  "role": "requester_reply"})
        for post in posts:
            post["author_hash"] = self.hash_name(post.pop("author"))
        return posts, 1, {"score": submission.get("score"), "link_flair_text": submission.get("link_flair_text")}

    def probe_targets(self):
        return [("unauthenticated_json", self.base_url + "/r/PhotoshopRequest/new.json?limit=1")]

    def probe(self):
        report = super().probe()
        has_creds = bool(ENV.get("REDDIT_CLIENT_ID") and ENV.get("REDDIT_CLIENT_SECRET"))
        report["api_credentials_present"] = has_creds
        if not has_creds:
            report["verdict"] = f"{report['verdict']}; API credentials missing (approval required since 2025-11-11)"
        return report
