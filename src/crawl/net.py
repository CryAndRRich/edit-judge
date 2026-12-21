import logging
import threading
import time
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests

log = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER = 300.0
MAX_REDIRECTS = 5


class Blocked(Exception):
    pass


class Disallowed(Exception):
    pass


class GaveUp(LookupError):
    pass


class PoliteSession:
    def __init__(self, user_agent: str, delay: float = 3.0, cookies: dict[str, str] | None = None,
                 cookie_domain: str | None = None, max_retries: int = 3, timeout: float = 30.0):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent
        for name, value in (cookies or {}).items():
            self.session.cookies.set(name, value, domain=cookie_domain, path="/")
        self.user_agent = user_agent
        self.delay = delay
        self.max_retries = max_retries
        self.timeout = timeout
        self._main = threading.get_ident()
        self._local = threading.local()
        self._lock = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}
        self._last: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser] = {}
        self.robots_status: dict[str, int | None] = {}

    def _session(self) -> requests.Session:
        if threading.get_ident() == self._main:
            return self.session
        if not hasattr(self._local, "session"):
            session = requests.Session()
            session.headers.update(self.session.headers)
            session.cookies.update(self.session.cookies)
            self._local.session = session
        return self._local.session

    def _host_lock(self, host: str) -> threading.Lock:
        with self._lock:
            return self._host_locks.setdefault(host, threading.Lock())

    def _send(self, method: str, url: str, **kwargs) -> requests.Response:
        host = urlsplit(url).netloc
        with self._host_lock(host):
            wait = self._last.get(host, 0.0) + self.delay - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()
        return self._session().request(method, url, timeout=self.timeout, **kwargs)

    def _pause(self, resp: requests.Response | None, attempt: int) -> float:
        retry_after = resp.headers.get("Retry-After", "").strip() if resp is not None else ""
        if retry_after.isdigit():
            return min(float(retry_after), MAX_RETRY_AFTER)
        return self.delay * 2 ** attempt

    def _fetch_robots(self, origin: str) -> RobotFileParser:
        parser = RobotFileParser()
        status = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._send("GET", origin + "/robots.txt")
            except requests.RequestException as exc:
                raise GaveUp("host_unreachable") from exc
            status = resp.status_code
            if resp.ok:
                parser.parse(resp.text.splitlines())
                break
            if status in (401, 403):
                parser.disallow_all = True
                break
            if status in RETRY_STATUSES or status >= 500:
                if attempt < self.max_retries:
                    pause = self._pause(resp, attempt)
                    log.warning("robots.txt for %s: HTTP %s (%s/%s); waiting %.0fs", origin, status, attempt,
                                self.max_retries, pause)
                    time.sleep(pause)
                    continue
                parser.disallow_all = True
                break
            parser.allow_all = True
            break
        self.robots_status[origin] = status
        return parser

    def _robots_for(self, url: str) -> RobotFileParser:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._host_lock("robots:" + origin):
            if origin not in self._robots:
                self._robots[origin] = self._fetch_robots(origin)
        return self._robots[origin]

    def allowed(self, url: str) -> bool:
        return self._robots_for(url).can_fetch(self.user_agent, url)

    def get(self, url: str, *, robots: bool = True, max_redirects: int = MAX_REDIRECTS, **kwargs) -> requests.Response:
        kwargs.pop("allow_redirects", None)
        host = urlsplit(url).netloc
        for _hop in range(max_redirects + 1):
            if robots and not self.allowed(url):
                raise Disallowed(url)
            resp = self.request("GET", url, allow_redirects=False, **kwargs)
            location = resp.headers.get("Location")
            if not (resp.is_redirect and location):
                return resp
            url = urljoin(url, location)
            kwargs.pop("params", None)
            if urlsplit(url).netloc != host:
                kwargs.pop("headers", None)
        raise GaveUp("too_many_redirects")

    def request(self, method: str, url: str, **kwargs) -> requests.Response:
        for attempt in range(1, self.max_retries + 1):
            last = attempt == self.max_retries
            try:
                resp = self._send(method, url, **kwargs)
            except requests.RequestException as exc:
                log.warning("request error (%s/%s) %s: %s", attempt, self.max_retries, url, exc)
                if not last:
                    time.sleep(self._pause(None, attempt))
                continue
            if resp.status_code in (401, 403) or "<title>Just a moment...</title>" in resp.text[:2000]:
                raise Blocked(f"HTTP {resp.status_code} for {url}")
            if resp.status_code in RETRY_STATUSES:
                if not last:
                    pause = self._pause(resp, attempt)
                    log.warning("HTTP %s (%s/%s) %s; waiting %.0fs", resp.status_code, attempt, self.max_retries,
                                url, pause)
                    time.sleep(pause)
                continue
            return resp
        raise GaveUp(f"gave_up_after_{self.max_retries}_attempts")
