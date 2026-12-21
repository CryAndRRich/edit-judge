import csv
import logging

from ..config import RAW_DIR
from .base import Source

log = logging.getLogger(__name__)

CSV = RAW_DIR / "realedit" / "RealEdit_train_split_urls.csv"
MIN_EDITS = 2


def _edits(row: dict) -> list[str]:
    return [row[f"edited_image_{number}_url"] for number in range(1, 6) if row.get(f"edited_image_{number}_url")]


class RealEdit(Source):
    name = "realedit"
    label = "RealEdit dataset (Reddit URLs)"
    base_url = "https://i.redd.it"
    delay = 1.0
    workers = 6

    def __init__(self, delay=None):
        super().__init__(delay)
        self._rows: dict[str, dict] | None = None

    def rows(self) -> dict[str, dict]:
        if self._rows is None:
            with open(CSV, newline="", encoding="utf-8") as stream:
                self._rows = {record["input_image_name"].rsplit(".", 1)[0]: record for record in csv.DictReader(stream)
                              if len(_edits(record)) >= MIN_EDITS}
        return self._rows

    def discover(self, **_) -> None:
        rows = self.rows()
        for post_id, record in rows.items():
            self.store.upsert_thread({"thread_id": post_id, "section": record["subreddit"], "url": record["input_url"],
                                      "title": record["title"], "meta": {"split": record["split"]}})
        self.store.mark_listing_page("csv", CSV.name)
        self.store.commit()
        log.info("[%s] %s posts with >= %s edits registered", self.name, len(rows), MIN_EDITS)

    def fetch_thread(self, row):
        record = self.rows()[row["thread_id"]]
        posts = [{"post_id": f"{row['thread_id']}-req", "author_hash": None, "text": record["selftext"],
                  "role": "request", "images": [{"full_url": record["input_url"], "thumb_url": None, "alt": None}]}]
        for rank, url in enumerate(_edits(record), 1):
            posts.append({"post_id": f"{row['thread_id']}-e{rank}", "author_hash": None, "text": None,
                          "role": "edit", "meta": {"upvote_rank": rank},
                          "images": [{"full_url": url, "thumb_url": None, "alt": None}]})
        return posts, 1, None

    def probe_targets(self):
        return [("reddit_image_host", "https://i.redd.it/m5f1xktbfh311.jpg"),
                ("imgur_image_host", "https://i.imgur.com/7nlk852.jpg")]
