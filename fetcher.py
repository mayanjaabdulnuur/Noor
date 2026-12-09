"""Controlled internet access. The ONLY way NOOR X touches the internet.
Rules: https only, approved hosts only (also across redirects), size cap, content-type allowlist,
hourly rate limit, every request logged. Downloaded content is data and is never executed."""
import time
import urllib.request
from urllib.parse import urlparse

OK_TYPES = ("text/xml", "application/xml", "application/atom+xml", "application/json", "text/html", "text/plain")
UA = "NOOR-X/0.3 (local research assistant; contact: owner)"


class FetchError(Exception):
    pass


class _Redirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed):
        self.allowed = allowed

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlparse(newurl)
        if u.scheme != "https" or u.hostname not in self.allowed:
            raise FetchError(f"blocked: redirect to unapproved host {u.hostname}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def default_opener(url, timeout, max_bytes, allowed):
    opener = urllib.request.build_opener(_Redirect(allowed))
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": ", ".join(OK_TYPES)})
    with opener.open(req, timeout=timeout) as r:
        body = r.read(max_bytes + 1)
        return r.status, r.headers.get_content_type(), body


class ControlledFetcher:
    def __init__(self, allowed_hosts, conn=None, opener=None, max_bytes=2_000_000, timeout=20, max_per_hour=60):
        self.allowed = set(allowed_hosts)
        self.conn, self.opener = conn, opener
        self.max_bytes, self.timeout, self.max_per_hour = max_bytes, timeout, max_per_hour

    def _log(self, url, host, status, nbytes, ok, note):
        if self.conn is not None:
            self.conn.execute("INSERT INTO research_access_log(url,host,status,bytes,ok,note) VALUES (?,?,?,?,?,?)",
                              (url[:500], host or "", status, nbytes, 1 if ok else 0, note))
            self.conn.commit()

    def _recent_ok(self):
        if self.conn is None:
            return 0
        return self.conn.execute("SELECT COUNT(*) FROM research_access_log WHERE ok=1 AND created_at >= datetime('now','-1 hour')").fetchone()[0]

    def get(self, url) -> bytes:
        u = urlparse(url)
        if u.scheme != "https":
            self._log(url, u.hostname, None, 0, False, "blocked: not https"); raise FetchError("blocked: only https is allowed")
        if u.hostname not in self.allowed:
            self._log(url, u.hostname, None, 0, False, "blocked: host not approved")
            raise FetchError(f"blocked: host '{u.hostname}' is not an approved source")
        if self._recent_ok() >= self.max_per_hour:
            self._log(url, u.hostname, None, 0, False, "blocked: hourly limit"); raise FetchError("blocked: hourly request limit reached")
        try:
            op = self.opener or default_opener
            status, ctype, body = op(url, self.timeout, self.max_bytes, self.allowed)
        except FetchError as e:
            self._log(url, u.hostname, None, 0, False, str(e)); raise
        except Exception as e:
            self._log(url, u.hostname, None, 0, False, f"error: {str(e)[:150]}"); raise FetchError(f"request failed: {str(e)[:100]}")
        if len(body) > self.max_bytes:
            self._log(url, u.hostname, status, len(body), False, "blocked: too large"); raise FetchError("blocked: response too large")
        if ctype not in OK_TYPES:
            self._log(url, u.hostname, status, len(body), False, f"blocked: content-type {ctype}"); raise FetchError(f"blocked: content-type {ctype}")
        if status != 200:
            self._log(url, u.hostname, status, len(body), False, f"http {status}"); raise FetchError(f"http status {status}")
        self._log(url, u.hostname, status, len(body), True, "ok")
        return body
