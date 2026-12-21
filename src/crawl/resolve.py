import re

from .net import Blocked, Disallowed, PoliteSession

IMAGE_EXT = re.compile(r"\.(jpe?g|png|gif|webp|bmp|tiff?)(\?.*)?$", re.I)
IMGUR_ALBUM = re.compile(r"https?://(?:www\.|m\.)?imgur\.com/(?:a|gallery)/(\w+)")
IMGUR_PAGE = re.compile(r"https?://(?:www\.|m\.)?imgur\.com/(\w{5,8})(?:[?#].*)?$")
GDRIVE = re.compile(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:export=\w+&)?id=)([\w-]+)")
OG_IMAGE = re.compile(r'<meta[^>]+(?:property|name)="(?:og:image|twitter:image)"[^>]+content="([^"]+)"')


def looks_like_image(url: str) -> bool:
    return bool(IMAGE_EXT.search(url)) or "i.redd.it/" in url or "i.imgur.com/" in url


def resolve(url: str, http: PoliteSession | None = None) -> tuple[str | None, str]:
    if IMGUR_ALBUM.match(url):
        if http is None:
            return None, "imgur_album_unresolved"
        try:
            page = http.get(url).text
        except (Blocked, Disallowed):
            return None, "imgur_album_blocked"
        match = OG_IMAGE.search(page)
        if not match:
            return None, "imgur_album_unresolved"
        direct = re.sub(r"https://i\.imgur\.com/(\w{7})[hlmtsb]?\.(\w+).*", r"https://i.imgur.com/\1.\2",
                        match.group(1))
        return direct, "imgur_album_cover"
    match = IMGUR_PAGE.match(url)
    if match:
        return f"https://i.imgur.com/{match.group(1)}.jpg", "imgur_page"
    if "dropbox.com" in url:
        return re.sub(r"[?&]dl=\d", "", url) + ("&" if "?" in url else "?") + "raw=1", "dropbox_raw"
    match = GDRIVE.search(url)
    if match:
        return f"https://drive.usercontent.google.com/download?id={match.group(1)}&export=download", "gdrive"
    return url, "direct"
