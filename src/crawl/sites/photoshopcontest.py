import logging
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .base import Source

log = logging.getLogger(__name__)

CONTEST = re.compile(r"/photoshop-contest/(\d+)/([^/?#]+)\.html")
PAGE_SIZE = 16


def _text(tag) -> str:
    return re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip() if tag else ""


def parse_archive(html: str, base_url: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    out, seen = [], set()
    for img in soup.select("a[href*='/photoshop-contest/'] img[alt]"):
        link = img.find_parent("a")
        match = CONTEST.search(link["href"])
        alt = re.match(r"(.*),\s*(\d+)\s+entr", img["alt"])
        if not match or match.group(1) in seen:
            continue
        seen.add(match.group(1))
        out.append({"thread_id": match.group(1), "title": alt.group(1) if alt else img["alt"],
                    "url": urljoin(base_url, f"/photoshop-contest/{match.group(1)}/{match.group(2)}.html"),
                    "entries": int(alt.group(2)) if alt else None})
    return out


def parse_contest(html: str, base_url: str) -> dict | None:
    if "has not yet opened for viewing" in html:
        return None
    soup = BeautifulSoup(html, "html.parser")
    link = soup.select_one("a[href*='/images/queue/large/']")
    original = urljoin(base_url, link["href"]) if link else None
    entries = []
    for cell in soup.select("td[valign='middle'][align='center']"):
        link = cell.select_one("a[href*='/view-entry/']")
        img = cell.select_one("img[src*='/images/thumbs/']")
        if not link or not img:
            continue
        entry_id = re.search(r"/view-entry/(\d+)", link["href"]).group(1)
        thumb = urljoin(base_url, img["src"])
        votes = re.search(r"(\d+)\s+votes?", _text(cell))
        author = cell.select_one("a[href*='viewprofile']")
        entries.append({"entry_id": entry_id, "title": img.get("alt") or "", "thumb": thumb,
                        "full": thumb.replace("/images/thumbs/", "/images/fullsize/"),
                        "votes": int(votes.group(1)) if votes else 0, "author": _text(author) or None})
    return {"original": original, "entries": entries}


class PhotoshopContest(Source):
    name = "photoshopcontest"
    label = "photoshopcontest.com contests"
    base_url = "https://photoshopcontest.com"
    delay = 4.0
    workers = 2

    def discover(self, max_pages: int = 20, min_entries: int = 2, **_) -> None:
        self.check_runnable()
        for page in range(max_pages):
            path = ("/archives/photoshop-contests.html" if page == 0
                    else f"/archives/{page * PAGE_SIZE}/photoshop-contests.html")
            if self.store.listing_page_done("archive", path):
                continue
            resp = self.get_page(self.base_url + path)
            if resp.status_code != 200:
                log.warning("[%s] %s: HTTP %s", self.name, path, resp.status_code)
                break
            self.save_raw(f"listing/archive-{page + 1}.html.gz", resp.text)
            contests = parse_archive(resp.text, self.base_url)
            kept = 0
            for contest in contests:
                if contest["entries"] is not None and contest["entries"] < min_entries:
                    continue
                self.store.upsert_thread({"thread_id": contest["thread_id"], "section": "contest",
                                          "url": contest["url"],
                                          "title": contest["title"], "meta": {"entries_listed": contest["entries"]}})
                kept += 1
            self.store.mark_listing_page("archive", path)
            self.store.commit()
            log.info("[%s] archive page %s: %s contests, %s with >= %s entries", self.name, page + 1, len(contests),
                     kept, min_entries)
            if not contests:
                break

    def fetch_thread(self, row):
        resp = self.get_page(row["url"])
        if resp.status_code != 200:
            raise LookupError(f"http_{resp.status_code}")
        self.save_raw(f"threads/{row['thread_id']}/page-1.html.gz", resp.text)
        parsed = parse_contest(resp.text, self.base_url)
        if not parsed or not parsed["original"]:
            raise LookupError("not_viewable")
        posts = [{"post_id": f"{row['thread_id']}-source", "author_hash": None, "text": row["title"], "role": "request",
                  "images": [{"full_url": parsed["original"], "thumb_url": None, "alt": row["title"]}]}]
        for rank, entry in enumerate(sorted(parsed["entries"], key=lambda item: -item["votes"]), 1):
            posts.append({"post_id": f"{row['thread_id']}-e{entry['entry_id']}",
                          "author_hash": self.hash_name(entry["author"]),
                          "text": entry["title"], "role": "edit", "reaction_count": entry["votes"],
                          "meta": {"votes": entry["votes"], "vote_rank": rank},
                          "images": [{"full_url": entry["full"], "thumb_url": entry["thumb"], "alt": entry["title"]}]})
        return posts, 1, {"note": "the contest title is the only request text"}

    def probe_targets(self):
        return [("archive", self.base_url + "/archives/photoshop-contests.html"),
                ("contest", self.base_url + "/photoshop-contest/1006029/container-homes.html")]
