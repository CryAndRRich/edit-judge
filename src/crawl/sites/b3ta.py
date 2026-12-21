import logging
import re
from html import unescape
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .base import Source

log = logging.getLogger(__name__)

SLUG = re.compile(r'href="/challenge/([a-z0-9_]+)/?"')
ENTRY_PAGES = 5
IMAGE_LINK = re.compile(r"\.(?:jpe?g|png|gif)(?:\?|$)", re.I)


def _text(tag) -> str:
    return re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip() if tag else ""


def parse_challenge(html: str, base_url: str) -> dict:
    def meta(prop: str) -> str:
        return (re.search(rf'<meta property="{prop}" content="([^"]*)"', html) or [None, ""])[1]

    desc_html = unescape(meta("og:description"))
    desc = BeautifulSoup(desc_html, "html.parser")
    links = [link["href"] for link in desc.find_all("a", href=True) if IMAGE_LINK.search(link["href"])]
    header = re.search(r'<img[^>]+src="(/images/challenge/[^"]+)"', html)
    source = links[0] if links else (urljoin(base_url, header.group(1)) if header else None)
    api = re.search(r"loadMoreFromChallenge\.php\?id=(\d+)", html)
    return {"title": meta("og:title").removeprefix("From the B3ta challenge").strip(" #"), "text": _text(desc),
            "source": source, "api_id": api.group(1) if api else None}


def parse_entries(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for div in soup.select("div[id^='post']"):
        post_id = div["id"].removeprefix("post")
        imgs = []
        for img in div.find_all("img"):
            src = img.get("src", "")
            if "board_posticon" in src or not src:
                continue
            parent = img.find_parent("a")
            full = parent["href"] if parent and parent.get("href") and IMAGE_LINK.search(parent["href"]) else src
            imgs.append({"full_url": full, "thumb_url": src if full != src else None, "alt": None})
        for link in div.find_all("a", href=IMAGE_LINK):
            if not link.find("img") and link["href"] not in [image["full_url"] for image in imgs]:
                imgs.append({"full_url": link["href"], "thumb_url": None, "alt": None})
        user = div.select_one("a.username")
        title = _text(div.find("b"))
        when = re.search(r",\s*([A-Z][a-z]{2} \d+ [A-Z][a-z]{2} \d{4}, \d+:\d+)", _text(div))
        out.append({"post_id": post_id, "title": title, "images": imgs,
                    "author": user.get("href") if user else None, "created_at": when.group(1) if when else None})
    return out


class B3ta(Source):
    name = "b3ta"
    label = "b3ta.com image challenges"
    base_url = "https://b3ta.com"
    delay = 2.0
    workers = 3
    entries_per_page = 20

    def discover(self, max_pages: int = 70, **_) -> None:
        self.check_runnable()
        total = 0
        for page in [None] + list(range(max_pages, 0, -1)):
            path = "/challenge/" if page is None else f"/challenge/page{page}/"
            if page is not None and self.store.listing_page_done("challenges", path):
                continue
            resp = self.get_page(self.base_url + path)
            if resp.status_code != 200:
                if page is not None:
                    continue
                raise LookupError(f"http_{resp.status_code}")
            slugs = [slug for slug in dict.fromkeys(SLUG.findall(resp.text)) if not re.fullmatch(r"page\d+", slug)]
            for slug in slugs:
                self.store.upsert_thread({"thread_id": slug, "section": "challenge",
                                          "url": f"{self.base_url}/challenge/{slug}/", "title": slug})
            total += len(slugs)
            if page is not None:
                self.store.mark_listing_page("challenges", path)
            self.store.commit()
            log.info("[%s] %s: %s challenges", self.name, path, len(slugs))

    def fetch_thread(self, row):
        resp = self.get_page(row["url"])
        if resp.status_code != 200:
            raise LookupError(f"http_{resp.status_code}")
        self.save_raw(f"threads/{row['thread_id']}/page-1.html.gz", resp.text)
        challenge = parse_challenge(resp.text, self.base_url)
        if not challenge["source"] or not challenge["api_id"]:
            raise LookupError("no_source_image")
        text = (challenge["title"] + ". " + challenge["text"]).strip()
        posts = [{"post_id": f"{row['thread_id']}-source", "author_hash": None, "text": text[:2000], "role": "request",
                  "images": [{"full_url": challenge["source"], "thumb_url": None, "alt": challenge["title"]}]}]
        for page in range(1, ENTRY_PAGES + 1):
            entries_page = self.get_page(f"{self.base_url}/challenge/loadMoreFromChallenge.php"
                                         f"?id={challenge['api_id']}&page_id={page}"
                              f"&page_order=popular&challenge_entries_per_page={self.entries_per_page}&infinite_scrolling=0")
            entries = parse_entries(entries_page.text) if entries_page.status_code == 200 else []
            self.save_raw(f"threads/{row['thread_id']}/entries-{page}.html.gz", entries_page.text)
            if not entries:
                break
            for rank, entry in enumerate(entries, (page - 1) * self.entries_per_page + 1):
                if not entry["images"]:
                    continue
                posts.append({"post_id": f"{row['thread_id']}-{entry['post_id']}",
                              "author_hash": self.hash_name(entry["author"]),
                              "created_at": entry["created_at"], "text": entry["title"] or None, "role": "edit",
                              "meta": {"popular_rank": rank}, "images": entry["images"][:1]})
        return posts, ENTRY_PAGES, {"title": challenge["title"]}

    def probe_targets(self):
        return [("challenge_list", self.base_url + "/challenge/"),
                ("challenge", self.base_url + "/challenge/royalphotoshopdisasters/")]
