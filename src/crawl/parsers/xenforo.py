import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

_THREAD_ID = re.compile(r"\.(\d+)/?$")
_POST_ID = re.compile(r"post-(\d+)")
_OTHERS = re.compile(r"and\s+([\d,]+)\s+others?", re.I)


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def _text(tag: Tag | None) -> str:
    return re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip() if tag else ""


def _count(value: str) -> int | None:
    value = value.strip().replace(",", "")
    match = re.fullmatch(r"([\d.]+)\s*([KkMm]?)", value)
    if not match:
        return None
    return int(float(match.group(1)) * {"": 1, "k": 1_000, "m": 1_000_000}[match.group(2).lower()])


def last_page(soup: BeautifulSoup) -> int:
    pages = [int(link.get_text(strip=True)) for link in soup.select(".pageNav-page a")
             if link.get_text(strip=True).isdigit()]
    return max(pages, default=1)


def is_logged_in(html: str) -> bool:
    match = re.search(r'data-logged-in="(\w+)"', html)
    return bool(match and match.group(1) == "true")


def parse_listing(html: str, base_url: str) -> tuple[list[dict], int]:
    soup = _soup(html)
    threads = []
    for item in soup.select("div.structItem--thread"):
        link = (item.select_one(".structItem-title a[data-tp-primary]")
                or item.select_one(".structItem-title a[href*='/threads/']"))
        if not link:
            continue
        url = urljoin(base_url, link["href"])
        match = _THREAD_ID.search(link["href"])
        if not match:
            continue
        prefix = item.select_one(".structItem-title .label")
        start = item.select_one(".structItem-startDate time")
        latest = item.select_one("time.structItem-latestDate")
        meta = {term.get_text(strip=True): detail.get_text(strip=True)
                for term, detail in zip(item.select(".structItem-cell--meta dt"),
                                        item.select(".structItem-cell--meta dd"))}
        threads.append({
            "thread_id": int(match.group(1)),
            "url": url,
            "title": _text(link),
            "prefix": _text(prefix) or None,
            "author": item.get("data-author"),
            "created_at": start.get("datetime") if start else None,
            "reply_count": _count(meta.get("Replies", "")),
            "view_count": _count(meta.get("Views", "")),
            "last_post_at": latest.get("datetime") if latest else None,
            "is_sticky": bool(item.select_one(".structItem-status--sticky")),
        })
    return threads, last_page(soup)


def _images(article: Tag, body: Tag | None, base_url: str) -> list[dict]:
    found: list[dict] = []
    seen: set[str] = set()

    def add(full: str | None, thumb: str | None, alt: str | None) -> None:
        key = full or thumb
        if key and key not in seen:
            seen.add(key)
            found.append({"full_url": full, "thumb_url": thumb, "alt": alt})

    for img in (body.select("img.bbImage") if body else []):
        src = img.get("data-src") or img.get("src") or ""
        if src.startswith("data:"):
            src = img.get("data-src", "")
        src = urljoin(base_url, src) if src else ""
        parent = img.find_parent("a")
        href = urljoin(base_url, parent["href"]) if parent and parent.get("href") else ""
        if "/attachments/" in href:
            add(href, src or None, img.get("alt"))
        elif src:
            add(src, None, img.get("alt"))
    for link in article.select(".attachmentList a.file-preview, .attachmentList .file-name a"):
        href = urljoin(base_url, link.get("href", ""))
        thumb = link.select_one("img")
        add(href, urljoin(base_url, thumb["src"]) if thumb and thumb.get("src") else None,
            thumb.get("alt") if thumb else None)
    return found


def parse_thread_page(html: str, base_url: str) -> tuple[list[dict], int]:
    soup = _soup(html)
    posts = []
    for article in soup.select("article.message--post"):
        match = _POST_ID.search(article.get("data-content", ""))
        if not match:
            continue
        body = article.select_one(".message-body .bbWrapper")
        quoted = []
        if body:
            for quote in body.select("blockquote.bbCodeBlock--quote"):
                src = quote.get("data-source", "")
                quote_match = re.search(r"post:\s*(\d+)", src)
                if quote_match:
                    quoted.append(int(quote_match.group(1)))
        images = _images(article, body, base_url)
        if body:
            for quote in body.select("blockquote"):
                quote.decompose()
        posted = article.select_one(".message-attribution-main time") or article.select_one("time.u-dt")
        bar = article.select_one(".reactionsBar-link")
        shown = [name_tag.get_text(strip=True) for name_tag in bar.select("bdi")] if bar else []
        others = _OTHERS.search(_text(bar)) if bar else None
        count_meta = article.select_one('meta[itemprop="userInteractionCount"]')
        reaction_count = int(count_meta["content"]) if count_meta and count_meta.get("content", "").isdigit() else 0
        reaction_count = max(reaction_count, len(shown) + (int(others.group(1).replace(",", "")) if others else 0))
        posts.append({
            "post_id": int(match.group(1)),
            "author": article.get("data-author"),
            "created_at": posted.get("datetime") if posted else None,
            "text": _text(body),
            "quoted_post_ids": quoted,
            "reaction_count": reaction_count,
            "reactors_shown": shown,
            "reactors_complete": len(shown) >= reaction_count,
            "images": images,
        })
    return posts, last_page(soup)


def parse_reactions(html: str) -> list[str]:
    soup = _soup(html)
    names = []
    for row in soup.select(".block-row"):
        user = row.select_one(".username")
        if user:
            names.append(user.get_text(strip=True))
    return names
