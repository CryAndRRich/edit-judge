import html as htmlmod
import json
import logging
import re
from collections import defaultdict

from .base import Source

log = logging.getLogger(__name__)

CDX = "https://web.archive.org/cdx/search/cdx"
ZPAGE = re.compile(r"zhopped\.com(?::80)?/z/(\w+)-(\w+)")
IMG = re.compile(r"(?:https?:)?//(?:www\.)?zhopped\.com(?::80)?/(350|gz_960|t180)/(\w+)\.(jpe?g|png|gif)", re.I)


def wayback(timestamp: str, url: str, mode: str = "id_") -> str:
    return f"https://web.archive.org/web/{timestamp}{mode}/{url}"


class Zhopped(Source):
    name = "zhopped"
    label = "Zhopped (archived on the Wayback Machine)"
    base_url = "https://web.archive.org"
    delay = 5.0

    def discover(self, limit: int | None = None, **_) -> None:
        self.check_runnable()
        params = {"url": "zhopped.com/z/*", "output": "json", "fl": "timestamp,original",
                  "filter": "statuscode:200", "collapse": "urlkey"}
        if limit:
            params["limit"] = str(limit)
        resp = self.http.get(CDX + "?" + "&".join(f"{name}={value}" for name, value in params.items()))
        if resp.status_code != 200:
            raise LookupError(f"cdx_http_{resp.status_code}")
        rows = json.loads(resp.text)[1:] if resp.text.strip() else []
        groups: dict[str, list] = defaultdict(list)
        for timestamp, original in rows:
            match = ZPAGE.search(original)
            if match:
                groups[match.group(1)].append({"zhop": match.group(2), "ts": timestamp, "original": original})
        for req, zhops in groups.items():
            first = min(zhops, key=lambda zhop: zhop["ts"])
            self.store.upsert_thread({"thread_id": req, "section": "z",
                                      "url": wayback(first["ts"], first["original"], ""),
                                      "meta": {"zhops": zhops}})
        self.store.mark_listing_page("cdx", "z")
        self.store.commit()
        log.info("[%s] CDX: %s archived pages, %s requests", self.name, len(rows), len(groups))

    def fetch_thread(self, row):
        meta = json.loads(row["meta"] or "{}")
        zhops = meta.get("zhops", [])
        req_id = row["thread_id"]
        request = {"post_id": req_id, "author_hash": None, "created_at": None, "text": None,
                   "quoted_post_ids": [], "reaction_count": 0, "images": [], "role": "request"}
        edits, title = [], None
        for zhop in sorted(zhops, key=lambda item: item["ts"]):
            resp = self.get_page(wayback(zhop["ts"], zhop["original"]))
            if resp.status_code != 200:
                log.warning("[%s] %s: HTTP %s", self.name, zhop["original"], resp.status_code)
                continue
            self.save_raw(f"threads/{req_id}/{zhop['zhop']}.html.gz", resp.text)
            title_match = re.search(r"<title>(.*?)</title>", resp.text, re.S)
            if title_match and not title:
                title = htmlmod.unescape(title_match.group(1)).replace("Zhopped - ", "").strip()
            found = {(match.group(1), match.group(2)) for match in IMG.finditer(resp.text)}
            if not request["images"] and any(image_id == req_id for _, image_id in found):
                size = "gz_960" if ("gz_960", req_id) in found else "350"
                request["images"].append({"full_url": wayback(zhop["ts"], f"http://zhopped.com/{size}/{req_id}.jpg",
                                                              "im_"),
                                          "thumb_url": wayback(zhop["ts"], f"http://zhopped.com/350/{req_id}.jpg",
                                                               "im_"),
                                          "alt": "request"})
            zhop_id = zhop["zhop"]
            edits.append({"post_id": f"{req_id}-{zhop_id}", "author_hash": None, "created_at": zhop["ts"], "text": None,
                          "quoted_post_ids": [], "reaction_count": 0, "role": "edit",
                          "images": [{"full_url": wayback(zhop["ts"], f"http://zhopped.com/gz_960/{zhop_id}.jpg",
                                                          "im_"),
                                      "thumb_url": wayback(zhop["ts"], f"http://zhopped.com/350/{zhop_id}.jpg", "im_"),
                                      "alt": "zhop"}]})
        request["text"] = title
        if not edits:
            raise LookupError("no_archived_pages")
        self.store.db.execute("UPDATE threads SET title=? WHERE thread_id=?", (title, req_id))
        return [request] + edits, len(zhops), meta

    def image_choice(self, row):
        if row["full_url"]:
            return row["full_url"], False, None
        if row["thumb_url"]:
            return row["thumb_url"], True, None
        return None, False, "no_url"

    def probe_targets(self):
        return [("cdx", CDX + "?url=zhopped.com/z/*&output=json&limit=3"),
                ("archived_page", wayback("20190525132325", "http://zhopped.com:80/z/2WQ1n-4BSzC"))]

    def probe(self):
        report = super().probe()
        report["note"] = "zhopped.com itself now hosts a gambling site and is never requested."
        return report
