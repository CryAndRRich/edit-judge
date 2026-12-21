import gzip
import logging
import re
from datetime import datetime
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .base import Source

log = logging.getLogger(__name__)

KEYWORDS = re.compile(r"помог|помощ|прошу|обработ|отретуш|ретуш|реставр|восстанов|исправ|отредакт|фотошоп|photoshop",
                      re.I)
MONTHS = {"янв": 1, "фев": 2, "мар": 3, "апр": 4, "май": 5, "мая": 5, "июн": 6, "июл": 7, "авг": 8, "сен": 9,
          "окт": 10, "ноя": 11, "дек": 12}
DATE = re.compile(r"(\d{1,2})\s+([а-яё]{3})[а-яё]*\s+(\d{4}),?\s+(\d{1,2}):(\d{2})", re.I)


def parse_ru_date(text: str) -> str | None:
    match = DATE.search(text)
    if not match or match.group(2).lower() not in MONTHS:
        return None
    day_number, month, year = int(match.group(1)), MONTHS[match.group(2).lower()], int(match.group(3))
    hour, minute = int(match.group(4)), int(match.group(5))
    return datetime(year, month, day_number, hour, minute).isoformat()


def parse_forum(html: str, base_url: str) -> tuple[list[dict], int]:
    soup = BeautifulSoup(html, "html.parser")
    topics = []
    for link in soup.select("a.topictitle"):
        match = re.search(r"[?&;]t=(\d+)", link.get("href", ""))
        if match:
            row = link.find_parent("dl") or link.find_parent("li")
            replies = row.select_one("dd.posts") if row else None
            topics.append({"thread_id": match.group(1), "url": f"{base_url}/forum/viewtopic.php?t={match.group(1)}",
                           "title": link.get_text(strip=True),
                           "reply_count": int(re.sub(r"\D", "", replies.get_text()) or 0) if replies else None})
    starts = [int(start) for start in re.findall(r"start=(\d+)", html)]
    return topics, max(starts, default=0)


def parse_topic(html: str, base_url: str) -> tuple[list[dict], list[int]]:
    soup = BeautifulSoup(html, "html.parser")
    posts = []
    for div in soup.select("div.post[id^='p']"):
        author_box = div.select_one(".author")
        author = div.select_one(".author a.username, .author a.username-coloured") or \
            (author_box.select("a")[-1] if author_box and author_box.select("a") else None)
        content = div.select_one("div.content")
        if content:
            for quote in content.select("blockquote"):
                quote.decompose()
        imgs = []
        candidates = [image for image in (content.select("img") if content else [])
                      if image.get("src", "").startswith(("http://", "https://"))
                      and "smilies" not in image.get("src", "")]
        for img in candidates + div.select("dl.attachbox img"):
            src = urljoin(base_url + "/forum/", img.get("src", ""))
            parent = img.find_parent("a")
            full = urljoin(base_url + "/forum/", parent["href"]) if parent and parent.get("href") else src
            imgs.append({"full_url": full, "thumb_url": src if full != src else None, "alt": img.get("alt")})
        posts.append({"post_id": div["id"].removeprefix("p"), "author": author.get_text(strip=True) if author else None,
                      "created_at": parse_ru_date(author_box.get_text(" ", strip=True)) if author_box else None,
                      "text": re.sub(r"\s+", " ", content.get_text(" ", strip=True)) if content else "",
                      "quoted_post_ids": [], "reaction_count": 0, "images": imgs})
    starts = sorted({int(start) for start in re.findall(r"start=(\d+)", html)})
    return posts, starts


class Fotokto(Source):
    name = "fotokto"
    label = "fotokto.ru retouching forum (Russia)"
    base_url = "https://fotokto.ru"
    forum_id = 30

    def discover(self, max_pages: int = 30, **_) -> None:
        self.check_runnable()
        listing, last_key = f"f{self.forum_id}", f"last_start:f{self.forum_id}"
        start, pages, last_start = 0, 0, 0
        while pages < max_pages and start <= last_start:
            stored_last = self.store.get_meta(last_key)
            if start and stored_last is not None and self.store.listing_page_done(listing, start):
                last_start = max(last_start, int(stored_last))
                start += 25
                continue
            url = f"{self.base_url}/forum/viewforum.php?f={self.forum_id}" + (f"&start={start}" if start else "")
            resp = self.get_page(url)
            if resp.status_code != 200:
                break
            topics, last_start = parse_forum(resp.text, self.base_url)
            self.save_raw(f"listing/f{self.forum_id}/start-{start}.html.gz", resp.text)
            kept = [topic for topic in topics if KEYWORDS.search(topic["title"])]
            for topic in kept:
                self.store.upsert_thread({**topic, "section": f"f{self.forum_id}"})
            self.store.mark_listing_page(listing, start)
            self.store.set_meta(last_key, str(max(last_start, int(self.store.get_meta(last_key) or 0))))
            self.store.commit()
            log.info("[%s] forum page start=%s: %s topics, %s kept", self.name, start, len(topics), len(kept))
            pages += 1
            start += 25

    def fetch_thread(self, row):
        posts, start, seen_starts = [], 0, {0}
        while True:
            resp = self.get_page(row["url"] + (f"&start={start}" if start else ""))
            if resp.status_code != 200:
                raise LookupError(f"http_{resp.status_code}")
            page_posts, starts = parse_topic(resp.text, self.base_url)
            self.save_raw(f"threads/{row['thread_id']}/start-{start}.html.gz", resp.text)
            posts.extend(page_posts)
            nxt = [next_start for next_start in starts if next_start > start and next_start not in seen_starts]
            if not nxt:
                break
            start = nxt[0]
            seen_starts.add(start)
        for post in posts:
            post["author_hash"] = self.hash_name(post.pop("author"))
        return posts, len(seen_starts), None

    def reparse(self) -> None:
        count = 0
        for row in self.store.db.execute("SELECT thread_id FROM threads WHERE fetch_status='ok'").fetchall():
            pages = sorted((self.out_dir / "raw" / "threads" / row["thread_id"]).glob("start-*.html.gz"),
                           key=lambda page_path: int(page_path.name.split("-")[1].split(".")[0]))
            posts = []
            for page in pages:
                with gzip.open(page, "rt", encoding="utf-8") as stream:
                    posts.extend(parse_topic(stream.read(), self.base_url)[0])
            for post in posts:
                post["author_hash"] = self.hash_name(post.pop("author"))
            self.store.save_thread(row["thread_id"], len(pages), posts)
            count += 1
        self.store.commit()
        log.info("[%s] re-parsed %s threads from the raw cache", self.name, count)

    def probe_targets(self):
        return [("forum", f"{self.base_url}/forum/viewforum.php?f={self.forum_id}"),
                ("topic", f"{self.base_url}/forum/viewtopic.php?f=30&t=5296")]
