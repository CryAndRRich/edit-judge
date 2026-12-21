import logging
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .base import Source

log = logging.getLogger(__name__)

THREAD_LINK = re.compile(r"^/t/([^/]+)/(\d+)/?$")
ATTACHMENT_ID = re.compile(r"/a/(?:thumb/)?[^/]+/(\d+)/")
LIKES = re.compile(r"favorite\s*(\d+)")
OTHERS = re.compile(r"and\s+(\d+)\s+other", re.I)


def _text(tag) -> str:
    return re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip() if tag else ""


def parse_category(html: str, base_url: str, category_path: str) -> tuple[list[dict], str | None]:
    soup = BeautifulSoup(html, "html.parser")
    threads, seen = [], set()
    for link in soup.select("a[href^='/t/']"):
        match = THREAD_LINK.match(link.get("href", ""))
        title = _text(link)
        if not match or match.group(2) in seen or not title:
            continue
        seen.add(match.group(2))
        threads.append({"thread_id": match.group(2), "url": urljoin(base_url, f"/t/{match.group(1)}/{match.group(2)}/"),
                        "title": title})
    nxt = [link["href"] for link in soup.select(f"a[href^='{category_path}?page=']")]
    return threads, (urljoin(base_url, nxt[-1]) if nxt else None)


def parse_thread_page(html: str, base_url: str) -> tuple[list[dict], int]:
    soup = BeautifulSoup(html, "html.parser")
    posts = []
    for item in soup.select("li.post[id^='post-']"):
        body = item.select_one("article.misago-markup")
        quoted_authors = []
        if body:
            for quote in body.select("aside.quote-block"):
                author = quote.select_one("blockquote.quote-body")
                if author and author.get("data-author"):
                    quoted_authors.append(author["data-author"].lstrip("@"))
                quote.decompose()
        images, seen = [], set()

        def add(full: str | None, thumb: str | None, alt: str | None) -> None:
            key_m = ATTACHMENT_ID.search(full or thumb or "")
            key = key_m.group(1) if key_m else (full or thumb)
            if key and key not in seen:
                seen.add(key)
                images.append({"full_url": full, "thumb_url": thumb, "alt": alt})

        for img in (body.select("img") if body else []):
            src = urljoin(base_url, img.get("src", ""))
            parent = img.find_parent("a")
            href = urljoin(base_url, parent["href"]).split("?")[0] if parent and parent.get("href") else ""
            if src.startswith(base_url + "/a/thumb/"):
                full = href if "/a/" in href else src.replace("/a/thumb/", "/a/")
                add(full.split("?")[0], src.split("?")[0], img.get("alt"))
            elif src.startswith(base_url + "/a/"):
                full = src.split("?")[0]
                add(full, full.replace("/a/", "/a/thumb/", 1), img.get("alt"))
            elif src and not src.startswith("data:"):
                add(src, None, img.get("alt"))
        for attachment in item.select(".post-attachments a.attachment-name"):
            href = urljoin(base_url, attachment["href"]).split("?")[0]
            add(href, href.replace("/a/", "/a/thumb/", 1), _text(attachment))
        footer = _text(item.select_one(".post-footer"))
        likes = LIKES.search(footer)
        others = OTHERS.search(footer)
        liked_by = re.match(r"(.*?)\s+likes?\s+this", footer)
        shown = []
        if liked_by:
            names = re.split(r",\s*|\s+and\s+", liked_by.group(1))
            shown = [name.strip() for name in names
                     if name.strip() and not OTHERS.search(f"and {name}") and "other" not in name]
        count = int(likes.group(1)) if likes else 0
        posted = item.select_one(".post-heading time")
        author = item.select_one(".media-heading .item-title") or item.select_one(".media-heading")
        posts.append({
            "post_id": item["id"].removeprefix("post-"),
            "author": _text(author) or None,
            "created_at": posted.get("datetime") if posted else None,
            "text": _text(body),
            "quoted_post_ids": [],
            "reaction_count": count,
            "reactors_shown": shown,
            "reactors_complete": len(shown) >= count and not others,
            "meta": {"quoted_authors": quoted_authors} if quoted_authors else None,
            "images": images,
        })
    pages = [int(match.group(1)) for link in soup.select("a[href^='/t/']")
             for match in [re.search(r"/t/[^/]+/\d+/(\d+)/?$", link.get("href", ""))] if match]
    return posts, max(pages, default=1)


class Dprevived(Source):
    name = "dprevived"
    label = "dprevived.com: Edit Me An Image challenges"
    base_url = "https://dprevived.com"
    categories = {"edit-me-an-image": "/c/edit-me-an-image/198/", "challenges": "/c/challenges/197/"}
    title_filter = re.compile(r"edit(\s+me)?\s+an\s+image|edit\s+challenge", re.I)

    def discover(self, section: str | None = None, max_pages: int = 50, **_) -> None:
        self.check_runnable()
        for name in ([section] if section else list(self.categories)):
            path = self.categories[name]
            first = self.base_url + path
            url, pages, visited = first, 0, set()
            while url and pages < max_pages and url not in visited:
                visited.add(url)
                next_key = f"next:{name}:{url}"
                stored_next = self.store.get_meta(next_key)
                if url != first and stored_next is not None and self.store.listing_page_done(name, url):
                    url = stored_next or None
                    continue
                resp = self.get_page(url)
                if resp.status_code != 200:
                    log.warning("[%s] %s: HTTP %s", self.name, url, resp.status_code)
                    break
                threads, nxt = parse_category(resp.text, self.base_url, path)
                self.save_raw(f"listing/{name}/page-{pages + 1}.html.gz", resp.text)
                kept = 0
                for thread in threads:
                    if self.title_filter.search(thread["title"]):
                        winner = re.search(r"winner[^a-z0-9]*(?:selected|congrats(?:ulations)?)?[\s,:!-]*(.*)$",
                                           thread["title"], re.I)
                        thread["meta"] = {"title_announces_winner": bool(winner)}
                        self.store.upsert_thread({**thread, "section": name})
                        kept += 1
                self.store.mark_listing_page(name, url)
                self.store.set_meta(next_key, nxt if nxt and nxt != url else "")
                self.store.commit()
                pages += 1
                log.info("[%s] %s page %s: %s threads, %s challenge threads", self.name, name, pages, len(threads),
                         kept)
                url = nxt if nxt and nxt != url else None

    def fetch_thread(self, row):
        posts, page, last = [], 1, 1
        while page <= last:
            url = row["url"] if page == 1 else f"{row['url'].rstrip('/')}/{page}/"
            resp = self.get_page(url)
            if resp.status_code != 200:
                raise LookupError(f"http_{resp.status_code}")
            page_posts, last = parse_thread_page(resp.text, self.base_url)
            self.save_raw(f"threads/{row['thread_id']}/page-{page}.html.gz", resp.text)
            posts.extend(page_posts)
            page += 1
        for post in posts:
            post["author_hash"] = self.hash_name(post.pop("author"))
            post["reactor_hashes"] = [self.hash_name(reactor) for reactor in post.pop("reactors_shown")]
            if post.get("meta") and post["meta"].get("quoted_authors"):
                post["meta"]["quoted_authors"] = [self.hash_name(author) for author in post["meta"]["quoted_authors"]]
        return posts, last, None

    def probe_targets(self):
        return [("category", self.base_url + self.categories["edit-me-an-image"]),
                ("thread", self.base_url + "/t/edit-me-an-image-57-the-nobbies-winner-congrats-softmarmotte/7936/"),
                ("full_image",
                 self.base_url + "/a/23PsK38sqxbE7DMbLcj3N0A0QnOWpSL4RN4GA50req5sZXR3ZKFMFsgEM4UBJOb1/40073/")]
