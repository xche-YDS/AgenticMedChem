"""Patent PDF + biblio fetcher with two backends.

  1. EPO Open Patent Services (OPS) — official, free 4 GB/week, requires
     OAuth client credentials at https://developers.epo.org. Set
     EPO_OPS_KEY / EPO_OPS_SECRET to enable. Authoritative biblio.

  2. Google Patents — public web pages, no auth. Scrapes
     `patents.google.com/patent/{number}/en` for the `citation_pdf_url`
     meta tag, then downloads the PDF from
     `patentimages.storage.googleapis.com`. Use when OPS credentials are
     not available. Lighter biblio (title + date + assignee + inventors).

The public entry points pick a backend automatically:

    fetch_patent_pdf("WO2024123456")          # OPS if creds, else Google
    fetch_biblio_summary_auto("WO2024123456") # same selection

Force a specific backend with `backend="ops"` or `backend="google"`.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

OPS_BASE = "https://ops.epo.org/3.2"
AUTH_URL = f"{OPS_BASE}/auth/accesstoken"
PUB_BASE = f"{OPS_BASE}/rest-services/published-data/publication/epodoc"
IMG_BASE = f"{OPS_BASE}/rest-services/published-data/images"

CACHE_DIR = Path(__file__).parent / "cache"
TOKEN_PATH = CACHE_DIR / ".ops_token.json"
QUOTA_PATH = CACHE_DIR / ".ops_quota.json"

WEEKLY_QUOTA_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB free tier
RATE_LIMIT_S = 0.5  # 2 req/s ceiling (OPS allows ~2.5/s; stay below)


class OPSError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Number parsing
# --------------------------------------------------------------------------

_NUM_RE = re.compile(
    r"^\s*(?P<country>[A-Z]{2})\s*(?P<number>\d+)\s*(?P<kind>[A-Z]\d?)?\s*$"
)


@dataclass
class PatentNumber:
    country: str        # 'WO','US','EP','CN','JP'
    number: str         # '2024123456' (without country / kind)
    kind: str | None    # 'A1','A2','B1', ...

    @property
    def epodoc(self) -> str:
        """OPS' canonical 'epodoc' format: COUNTRY+NUMBER (no slashes)."""
        return f"{self.country}{self.number}"

    @property
    def full(self) -> str:
        return f"{self.country}{self.number}{self.kind or ''}"


def parse_number(s: str) -> PatentNumber:
    """Parse a patent number like 'WO2024123456A1' or 'US 11,123,456 B2'.

    Strips commas/spaces; accepts trailing kind code.
    """
    cleaned = s.replace(",", "").upper().strip()
    m = _NUM_RE.match(cleaned)
    if not m:
        raise ValueError(f"unrecognized patent number: {s!r}")
    return PatentNumber(
        country=m.group("country"),
        number=m.group("number"),
        kind=m.group("kind"),
    )


# --------------------------------------------------------------------------
# OAuth token (20-minute TTL; cached on disk)
# --------------------------------------------------------------------------

def _load_token() -> dict | None:
    if not TOKEN_PATH.exists():
        return None
    try:
        data = json.loads(TOKEN_PATH.read_text())
    except Exception:
        return None
    if data.get("expires_at", 0) - time.time() < 30:
        return None  # treat near-expiry as miss
    return data


def _save_token(token: str, expires_in: int) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "access_token": token,
        "expires_at": int(time.time()) + int(expires_in),
    }
    TOKEN_PATH.write_text(json.dumps(payload))


def _fetch_token(key: str, secret: str) -> str:
    creds = base64.b64encode(f"{key}:{secret}".encode()).decode()
    req = urllib.request.Request(
        AUTH_URL,
        data=b"grant_type=client_credentials",
        method="POST",
        headers={
            "Authorization": f"Basic {creds}",
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise OPSError(f"OPS auth failed: {e.code} {e.reason}") from e
    token = body.get("access_token")
    expires_in = int(body.get("expires_in", 1200))
    if not token:
        raise OPSError(f"OPS auth no access_token in body: {body}")
    _save_token(token, expires_in)
    logger.info("OPS auth ok (expires in %ds)", expires_in)
    return token


def get_token() -> str:
    """Return a valid access_token, fetching anew if needed."""
    cached = _load_token()
    if cached:
        return cached["access_token"]
    key = os.environ.get("EPO_OPS_KEY")
    secret = os.environ.get("EPO_OPS_SECRET")
    if not key or not secret:
        raise OPSError(
            "EPO_OPS_KEY / EPO_OPS_SECRET not set — register a free OPS key "
            "at https://developers.epo.org and export both env vars."
        )
    return _fetch_token(key, secret)


# --------------------------------------------------------------------------
# Quota tracking
# --------------------------------------------------------------------------

def _quota_load() -> dict:
    if not QUOTA_PATH.exists():
        return {"week_start": int(time.time()), "bytes": 0}
    try:
        data = json.loads(QUOTA_PATH.read_text())
    except Exception:
        return {"week_start": int(time.time()), "bytes": 0}
    # Roll over weekly
    if time.time() - data.get("week_start", 0) > 7 * 86400:
        return {"week_start": int(time.time()), "bytes": 0}
    return data


def _quota_add(n_bytes: int) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    q = _quota_load()
    q["bytes"] = int(q.get("bytes", 0)) + int(n_bytes)
    QUOTA_PATH.write_text(json.dumps(q))
    used_pct = 100.0 * q["bytes"] / WEEKLY_QUOTA_BYTES
    if used_pct > 80:
        logger.warning(
            "OPS weekly quota at %.1f%% (%.1f MB / 4 GB)",
            used_pct, q["bytes"] / 1e6,
        )


def quota_status() -> dict:
    q = _quota_load()
    used_pct = 100.0 * q.get("bytes", 0) / WEEKLY_QUOTA_BYTES
    return {
        "week_start": q.get("week_start"),
        "bytes_used": q.get("bytes", 0),
        "bytes_limit": WEEKLY_QUOTA_BYTES,
        "used_pct": round(used_pct, 2),
    }


# --------------------------------------------------------------------------
# HTTP wrapper (token refresh + rate limit + retry on 429/5xx)
# --------------------------------------------------------------------------

_last_call_ts: float = 0.0


def _rate_limit() -> None:
    global _last_call_ts
    elapsed = time.time() - _last_call_ts
    if elapsed < RATE_LIMIT_S:
        time.sleep(RATE_LIMIT_S - elapsed)
    _last_call_ts = time.time()


def _request(url: str, *, accept: str, retries: int = 3) -> bytes:
    """GET `url` with bearer auth + rate limit + retry on 401/429/5xx."""
    last_err: Exception | None = None
    for attempt in range(retries):
        _rate_limit()
        token = get_token()
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": accept,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read()
            _quota_add(len(body))
            return body
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 401:
                # Token may have expired mid-flight; force refresh
                if TOKEN_PATH.exists():
                    TOKEN_PATH.unlink()
                logger.info("OPS 401 — refreshing token (attempt %d)", attempt + 1)
                continue
            if e.code in (429, 500, 502, 503, 504):
                backoff = 2 ** attempt
                logger.warning(
                    "OPS %d on %s — retry in %ds", e.code, url, backoff,
                )
                time.sleep(backoff)
                continue
            if e.code == 404:
                raise OPSError(f"OPS 404: not found at {url}") from e
            raise OPSError(f"OPS HTTP {e.code} {e.reason}: {url}") from e
        except urllib.error.URLError as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise OPSError(f"OPS request failed after {retries} attempts: {last_err}")


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def fetch_biblio(number: str) -> dict:
    """Fetch the bibliographic record. Returns parsed JSON dict.

    Use this to recover publication_date, applicant, inventor, CPC codes, etc.
    """
    pn = parse_number(number)
    url = f"{PUB_BASE}/{pn.epodoc}/biblio"
    body = _request(url, accept="application/json")
    return json.loads(body.decode())


def fetch_fulltext(number: str) -> dict:
    """Fetch claims + description + abstract as JSON."""
    pn = parse_number(number)
    url = f"{PUB_BASE}/{pn.epodoc}/full-cycle"
    body = _request(url, accept="application/json")
    return json.loads(body.decode())


def fetch_patent_pdf_via_ops(number: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Download the patent PDF via EPO OPS. Requires EPO_OPS_KEY/SECRET."""
    pn = parse_number(number)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{pn.epodoc}.pdf"
    if out.exists() and out.stat().st_size > 1024:
        logger.info("PDF cache hit: %s", out.name)
        return out

    # OPS PDFs are served per-page; the /fullimage endpoint streams the
    # full document. URL pattern:
    #   /images/{country}/{number_no_country}/{kind}/fullimage.pdf
    kind = pn.kind or "A1"
    url = f"{IMG_BASE}/{pn.country}/{pn.number}/{kind}/fullimage.pdf"
    body = _request(url, accept="application/pdf")
    if len(body) < 1024:
        raise OPSError(f"PDF too small ({len(body)}B) — likely wrong kind code")
    out.write_bytes(body)
    logger.info("PDF saved: %s (%.1f MB)", out.name, len(body) / 1e6)
    return out


def fetch_patent_pdf(
    number: str,
    cache_dir: Path = CACHE_DIR,
    *,
    backend: str = "auto",
) -> Path:
    """Fetch a patent PDF. Auto-selects OPS if credentials are set, else
    falls back to Google Patents scraping. Forces a backend with
    `backend='ops'` or `backend='google'`.
    """
    if backend == "ops":
        return fetch_patent_pdf_via_ops(number, cache_dir)
    if backend == "google":
        return fetch_patent_pdf_via_google(number, cache_dir)
    if backend != "auto":
        raise ValueError(f"unknown backend: {backend!r}")

    if os.environ.get("EPO_OPS_KEY") and os.environ.get("EPO_OPS_SECRET"):
        try:
            return fetch_patent_pdf_via_ops(number, cache_dir)
        except OPSError as e:
            logger.warning("OPS fetch failed (%s), falling back to Google Patents", e)
    return fetch_patent_pdf_via_google(number, cache_dir)


def extract_biblio_summary(biblio: dict) -> dict:
    """Flatten the OPS biblio response into the fields we store in `papers`.

    OPS returns deeply nested OPS-XML-as-JSON; this digs out the few fields
    we actually want. All keys may be missing if OPS has thin metadata.
    """
    out: dict = {
        "publication_number": None,
        "kind_code": None,
        "publication_date": None,
        "priority_date": None,
        "assignee": None,
        "family_id": None,
        "inventor_names": [],
        "cpc_codes": [],
        "title": None,
    }
    try:
        wpd = biblio["ops:world-patent-data"]
        exch = wpd.get("exchange-documents", {}).get("exchange-document")
        doc = exch[0] if isinstance(exch, list) else exch
        if doc is None:
            return out

        out["family_id"] = doc.get("@family-id")
        out["publication_number"] = (
            doc.get("@country", "") + doc.get("@doc-number", "")
        )
        out["kind_code"] = doc.get("@kind")

        bib = doc.get("bibliographic-data", {})

        # Publication date
        pub_ref = bib.get("publication-reference", {}).get("document-id", [])
        pub_ref = pub_ref if isinstance(pub_ref, list) else [pub_ref]
        for d in pub_ref:
            if d.get("@document-id-type") == "epodoc":
                out["publication_date"] = (d.get("date") or {}).get("$")
                break

        # Priority date — earliest
        prio_block = (
            bib.get("priority-claims", {}) or {}
        ).get("priority-claim", [])
        prio_block = prio_block if isinstance(prio_block, list) else [prio_block]
        dates: list[str] = []
        for pc in prio_block:
            ids = pc.get("document-id", [])
            ids = ids if isinstance(ids, list) else [ids]
            for d in ids:
                v = (d.get("date") or {}).get("$")
                if v:
                    dates.append(v)
        if dates:
            out["priority_date"] = min(dates)

        # Title (prefer English)
        titles = bib.get("invention-title", [])
        titles = titles if isinstance(titles, list) else [titles]
        for t in titles:
            if t.get("@lang") == "en":
                out["title"] = t.get("$")
                break
        if not out["title"] and titles:
            out["title"] = titles[0].get("$")

        # Assignee
        parties = bib.get("parties", {})
        applicants = parties.get("applicants", {}).get("applicant", [])
        applicants = applicants if isinstance(applicants, list) else [applicants]
        names = []
        for ap in applicants:
            name = (ap.get("applicant-name") or {}).get("name", {}).get("$")
            if name:
                names.append(name)
        if names:
            out["assignee"] = "; ".join(names)

        # Inventors
        inventors = parties.get("inventors", {}).get("inventor", [])
        inventors = inventors if isinstance(inventors, list) else [inventors]
        inv_names = []
        for inv in inventors:
            n = (inv.get("inventor-name") or {}).get("name", {}).get("$")
            if n:
                inv_names.append(n)
        out["inventor_names"] = inv_names

        # CPC codes
        cpcs = (bib.get("classifications-cpc") or {}).get(
            "classification-cpc", []
        )
        cpcs = cpcs if isinstance(cpcs, list) else [cpcs]
        codes: list[str] = []
        for c in cpcs:
            section = (c.get("section") or {}).get("$", "")
            cls = (c.get("class") or {}).get("$", "")
            subc = (c.get("subclass") or {}).get("$", "")
            mg = (c.get("main-group") or {}).get("$", "")
            sg = (c.get("subgroup") or {}).get("$", "")
            if section and cls:
                codes.append(f"{section}{cls}{subc}{mg}/{sg}".rstrip("/"))
        out["cpc_codes"] = codes
    except Exception as e:
        logger.warning("biblio parse partial failure: %s", e)
    return out


# --------------------------------------------------------------------------
# Google Patents backend (no auth, scrapes patents.google.com)
# --------------------------------------------------------------------------

GOOGLE_BASE = "https://patents.google.com/patent"
GOOGLE_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Safari/605.1.15"
)
# Override at runtime by setting GOOGLE_RATE_LIMIT_S in env (e.g. 5.0 for
# bulk fetches that hit the rate-limiter harder).
GOOGLE_RATE_LIMIT_S = float(os.environ.get("GOOGLE_RATE_LIMIT_S", "2.0"))
_last_google_call: float = 0.0


class GooglePatentsError(RuntimeError):
    pass


def _google_request(url: str, *, accept: str = "text/html", retries: int = 5) -> bytes:
    """GET `url` with a real-browser UA, rate limit, and retry on 429/503.

    Retries with exponential backoff up to `retries` attempts. Backoff
    sequence: 30s, 60s, 120s, 240s, 480s — enough headroom for Google's
    typical rate-limit windows.
    """
    global _last_google_call
    backoffs = [30, 60, 120, 240, 480]
    last_err: Exception | None = None
    for attempt in range(retries):
        elapsed = time.time() - _last_google_call
        if elapsed < GOOGLE_RATE_LIMIT_S:
            time.sleep(GOOGLE_RATE_LIMIT_S - elapsed)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": GOOGLE_UA,
                "Accept": accept,
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read()
            _last_google_call = time.time()
            return body
        except urllib.error.HTTPError as e:
            last_err = e
            _last_google_call = time.time()
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait_s = backoffs[min(attempt, len(backoffs) - 1)]
                logger.warning(
                    "Google %d (attempt %d/%d) — backing off %ds: %s",
                    e.code, attempt + 1, retries, wait_s, url,
                )
                time.sleep(wait_s)
                continue
            raise GooglePatentsError(
                f"Google HTTP {e.code} {e.reason}: {url}"
            ) from e
        except urllib.error.URLError as e:
            last_err = e
            _last_google_call = time.time()
            if attempt < retries - 1:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            raise GooglePatentsError(f"Google connection failed: {e}") from e
    raise GooglePatentsError(f"Google request failed after {retries} attempts: {last_err}")


_PDF_URL_RE = re.compile(
    r'<meta\s+name=["\']citation_pdf_url["\']\s+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_TITLE_RE = re.compile(
    r'<meta\s+name=["\']DC\.title["\']\s+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_PUBDATE_RE = re.compile(
    r'<meta\s+name=["\']citation_publication_date["\']\s+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_PRIODATE_RE = re.compile(
    r'<meta\s+name=["\']DC\.date["\']\s+scheme=["\']priority["\']'
    r'\s+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_INVENTOR_RE = re.compile(
    r'<meta\s+name=["\']DC\.contributor["\']\s+scheme=["\']inventor["\']'
    r'\s+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_ASSIGNEE_RE = re.compile(
    r'<dd\s+itemprop=["\']assigneeCurrent["\'][^>]*>([^<]+)</dd>',
    re.IGNORECASE,
)
_CPC_RE = re.compile(
    r'<span\s+itemprop=["\']Code["\'][^>]*>([A-Z]\d+[A-Z]\s*\d+/\d+)</span>',
    re.IGNORECASE,
)


def _parse_google_page(html: str) -> dict:
    """Pull PDF URL + minimal biblio out of the Google Patents HTML."""
    pdf_url = None
    m = _PDF_URL_RE.search(html)
    if m:
        pdf_url = m.group(1)

    title = None
    m = _TITLE_RE.search(html)
    if m:
        # Google often appends " - Google Patents" — strip
        title = m.group(1).replace(" - Google Patents", "").strip()

    pub_date = None
    m = _PUBDATE_RE.search(html)
    if m:
        # Google emits 'YYYY/MM/DD'; normalize to 'YYYY-MM-DD'
        pub_date = m.group(1).replace("/", "-")

    prio_date = None
    m = _PRIODATE_RE.search(html)
    if m:
        prio_date = m.group(1).replace("/", "-")

    inventors = [m.group(1) for m in _INVENTOR_RE.finditer(html)]
    assignees = [m.group(1).strip() for m in _ASSIGNEE_RE.finditer(html)]
    cpc_codes = list({m.group(1).replace(" ", "") for m in _CPC_RE.finditer(html)})

    return {
        "pdf_url": pdf_url,
        "title": title,
        "publication_date": pub_date,
        "priority_date": prio_date,
        "inventor_names": inventors,
        "assignee": "; ".join(assignees) if assignees else None,
        "cpc_codes": cpc_codes,
    }


def _google_patent_url(number: str) -> str:
    pn = parse_number(number)
    # Google accepts the country+number form (with or without kind code).
    # The /en suffix forces English language.
    return f"{GOOGLE_BASE}/{pn.full}/en"


# Publication-number-shaped token used inside the family region scrape.
_PN_TOKEN_RE = re.compile(r"\b([A-Z]{2}\d{4,}[A-Z]\d?)\b")
# Google marks family / equivalents with these headings. We bound the
# scrape to the region between the first such marker and the next major
# section so citations / NPL don't pollute the family list.
_FAMILY_START_RE = re.compile(
    r"(Also\s+Published\s+As|Worldwide\s+applications|"
    r"Similar\s+Documents|Family\s+Cites\s+Families|"
    r'itemprop=["\']application["\'])',
    re.IGNORECASE,
)
_FAMILY_END_RE = re.compile(
    r"(Patent\s+Citations|Cited\s+By|Non-Patent\s+Citations|"
    r"Legal\s+Events|Concepts|Similar\s+Documents)",
    re.IGNORECASE,
)


def fetch_family_members(number: str) -> list[dict]:
    """Scrape a Google Patents page for its patent-family siblings
    ("Also published as" / "Worldwide applications").

    Returns [{publication_number, country}] EXCLUDING the queried pub.
    Empty list if the family region can't be located (caller should then
    fall back to a heuristic family key). Reuses the rate-limited
    `_google_request`; cheap when the page is already cached upstream.
    """
    pn = parse_number(number)
    try:
        html = _google_request(
            _google_patent_url(number)
        ).decode("utf-8", errors="replace")
    except GooglePatentsError as e:
        logger.warning("family scrape fetch failed %s: %s", number, e)
        return []

    m0 = _FAMILY_START_RE.search(html)
    if not m0:
        return []
    region = html[m0.start():]
    m1 = _FAMILY_END_RE.search(region, 1)
    if m1:
        region = region[: m1.start()]

    self_full = pn.full
    self_epodoc = pn.epodoc
    seen: set[str] = set()
    out: list[dict] = []
    for tok in _PN_TOKEN_RE.findall(region):
        if tok in (self_full, self_epodoc) or tok in seen:
            continue
        try:
            cc = parse_number(tok).country
        except ValueError:
            continue
        seen.add(tok)
        out.append({"publication_number": tok, "country": cc})
    return out


def heuristic_family_key(biblio: dict) -> str:
    """Fallback grouping key when the family scrape yields nothing:
    earliest priority date + normalized first applicant. ~90% accurate;
    misses some continuations/divisionals.
    """
    appl = (biblio.get("assignee") or "").split(";")[0].strip().lower()
    appl = re.sub(r"[^a-z0-9]+", "", appl)[:24]
    prio = (biblio.get("priority_date") or
            biblio.get("publication_date") or "nodate")
    return f"H:{prio}:{appl or 'unknown'}"


def fetch_patent_pdf_via_google(
    number: str,
    cache_dir: Path = CACHE_DIR,
) -> Path:
    """Download the patent PDF via Google Patents.

    Hits the public HTML page, extracts the `citation_pdf_url` meta tag,
    and fetches the PDF from patentimages.storage.googleapis.com. No auth.
    """
    pn = parse_number(number)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{pn.epodoc}.pdf"
    if out.exists() and out.stat().st_size > 1024:
        logger.info("PDF cache hit: %s", out.name)
        return out

    page_url = _google_patent_url(number)
    logger.info("Google Patents page: %s", page_url)
    html = _google_request(page_url).decode("utf-8", errors="replace")
    parsed = _parse_google_page(html)
    pdf_url = parsed.get("pdf_url")
    if not pdf_url:
        raise GooglePatentsError(
            f"no citation_pdf_url meta tag on Google page for {number}"
        )

    body = _google_request(pdf_url, accept="application/pdf")
    if len(body) < 1024:
        raise GooglePatentsError(
            f"PDF too small ({len(body)}B) from {pdf_url}"
        )
    out.write_bytes(body)
    logger.info("PDF saved (google): %s (%.1f MB)", out.name, len(body) / 1e6)
    return out


def fetch_biblio_via_google(number: str) -> dict:
    """Fetch a minimal biblio summary by scraping the Google Patents page.

    Returns the same flat shape as `extract_biblio_summary` so it's a drop-in.
    """
    pn = parse_number(number)
    page_url = _google_patent_url(number)
    html = _google_request(page_url).decode("utf-8", errors="replace")
    parsed = _parse_google_page(html)
    return {
        "publication_number": pn.full,
        "kind_code": pn.kind,
        "publication_date": parsed.get("publication_date"),
        "priority_date": parsed.get("priority_date"),
        "assignee": parsed.get("assignee"),
        "family_id": None,  # Google Patents doesn't expose INPADOC family id directly
        "inventor_names": parsed.get("inventor_names") or [],
        "cpc_codes": parsed.get("cpc_codes") or [],
        "title": parsed.get("title"),
    }


def fetch_biblio_summary_auto(number: str) -> dict:
    """Return a flat biblio summary using whichever backend is available.

    OPS if credentials are set, else Google Patents. Same shape both ways.
    """
    if os.environ.get("EPO_OPS_KEY") and os.environ.get("EPO_OPS_SECRET"):
        try:
            return extract_biblio_summary(fetch_biblio(number))
        except OPSError as e:
            logger.warning("OPS biblio failed (%s), falling back to Google", e)
    return fetch_biblio_via_google(number)


# --------------------------------------------------------------------------
# Discovery — search Google Patents by assignee
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Discovery — Google Patents XHR search endpoint
# --------------------------------------------------------------------------

# The page HTML loads results via JS; the XHR endpoint returns clean JSON.
# Format:
#   GET /xhr/query?url=<urlencoded query string>&exp=
#   → { "results": { "total_num_results": N, "total_num_pages": M,
#                    "cluster": [{"result": [{"patent": {...}}, ...]}, ...] } }
_XHR_BASE = "https://patents.google.com/xhr/query"


def _xhr_query(params: dict, *, page: int = 0) -> dict:
    """Hit the Google Patents XHR search endpoint and return parsed JSON.

    `params` mirrors the human-search query string, e.g.
        {"assignee": "Monte Rosa Therapeutics", "num": "100"}
    Returned JSON shape:
        results.cluster[i].result[j].patent.{publication_number, pdf, ...}
    """
    inner = urllib.parse.urlencode(params)
    if page:
        inner = f"{inner}&page={page}"
    url = f"{_XHR_BASE}?url={urllib.parse.quote(inner, safe='')}&exp="
    body = _google_request(url, accept="application/json")
    try:
        return json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as e:
        raise GooglePatentsError(
            f"XHR response not JSON: {body[:200]!r}"
        ) from e


def _iter_results(payload: dict):
    """Yield {publication_number, title, pdf, priority_date, ...} per hit."""
    results = (payload.get("results") or {})
    for cluster in results.get("cluster", []) or []:
        for item in cluster.get("result", []) or []:
            patent = item.get("patent") or {}
            if patent:
                yield patent


def search_assignee_publications(
    assignee: str,
    *,
    query: str = "",
    max_pages: int = 5,
    page_size: int = 100,
) -> list[dict]:
    """List patents from a Google Patents search by assignee.

    Returns a list of dicts (one per hit) with at least:
      - publication_number
      - title
      - priority_date (when available)
      - publication_date (when available)
      - pdf  (relative path on patentimages.storage.googleapis.com)
      - assignee
    Deduped on publication_number in encounter order.
    """
    found: list[dict] = []
    seen: set[str] = set()

    base_params = {"assignee": assignee, "num": str(page_size)}
    if query:
        base_params["q"] = query

    for page in range(max_pages):
        try:
            payload = _xhr_query(base_params, page=page)
        except GooglePatentsError as e:
            if page == 0:
                raise  # crawl did not happen — let caller mark it failed
            logger.warning("XHR failed on page %d: %s", page + 1, e)
            break

        results = (payload.get("results") or {})
        total = results.get("total_num_results", "?")
        n_pages_total = results.get("total_num_pages", 1)

        added = 0
        for patent in _iter_results(payload):
            pn = patent.get("publication_number")
            if not pn or pn in seen:
                continue
            seen.add(pn)
            found.append({
                "publication_number": pn,
                "title": (patent.get("title") or "").strip(),
                "priority_date": patent.get("priority_date"),
                "publication_date": patent.get("publication_date"),
                "pdf": patent.get("pdf"),
                "assignee": (patent.get("assignee") or "").replace("<b>", "").replace("</b>", "").strip(),
            })
            added += 1

        logger.info(
            "page %d/%s: +%d (running total %d, server total %s)",
            page + 1, n_pages_total, added, len(found), total,
        )
        # Stop if no new results or we've hit the server's reported page count
        if added == 0 or (isinstance(n_pages_total, int) and page + 1 >= n_pages_total):
            break

    return found


def search_publications(
    query: str,
    *,
    assignee: str | None = None,
    country: str | None = None,
    after: str | None = None,
    before: str | None = None,
    date_field: str = "priority",
    max_pages: int = 5,
    page_size: int = 100,
) -> list[dict]:
    """General Google-Patents search over `_xhr_query`.

    Thin sibling of `search_assignee_publications` for target/chemotype
    watches. Supports Google's `country=` and `after=`/`before=` filters:

      - `query`     free-text (target gene, chemotype phrase, …)
      - `assignee`  optional assignee narrowing
      - `country`   single jurisdiction, e.g. 'CN' (omit for all)
      - `after`/`before`  'YYYYMMDD' or 'YYYY-MM-DD'; combined with
        `date_field` ('priority'|'publication'|'filing') into Google's
        `after=priority:YYYYMMDD` form so monitor can pull only recent.

    Returns the same hit-dict shape as `search_assignee_publications`.
    """
    def _fmt(d: str | None) -> str | None:
        if not d:
            return None
        return d.replace("-", "")

    # An empty `q=` alongside assignee+country+date filters makes Google's
    # XHR endpoint 500. Only send `q` when there's an actual query.
    base: dict[str, str] = {"num": str(page_size)}
    if query:
        base["q"] = query
    if assignee:
        base["assignee"] = assignee
    if country:
        base["country"] = country
    a, b = _fmt(after), _fmt(before)
    if a:
        base["after"] = f"{date_field}:{a}"
    if b:
        base["before"] = f"{date_field}:{b}"

    found: list[dict] = []
    seen: set[str] = set()
    for page in range(max_pages):
        try:
            payload = _xhr_query(base, page=page)
        except GooglePatentsError as e:
            # First-page failure = the crawl did not happen. Re-raise so
            # the caller (corpus) marks the cursor cell `failed` and
            # retries it next run — NOT `done` (which would silently lose
            # this slice forever). A later-page failure means we already
            # have partial results: log + keep what we have.
            if page == 0:
                raise
            logger.warning("search_publications XHR failed p%d: %s", page + 1, e)
            break
        results = payload.get("results") or {}
        n_pages_total = results.get("total_num_results", "?")
        added = 0
        for patent in _iter_results(payload):
            pn = patent.get("publication_number")
            if not pn or pn in seen:
                continue
            seen.add(pn)
            found.append({
                "publication_number": pn,
                "title": (patent.get("title") or "").strip(),
                "priority_date": patent.get("priority_date"),
                "publication_date": patent.get("publication_date"),
                "pdf": patent.get("pdf"),
                "assignee": (patent.get("assignee") or "")
                            .replace("<b>", "").replace("</b>", "").strip(),
            })
            added += 1
        logger.info(
            "search_publications q=%r p%d: +%d (total %d, server %s)",
            query, page + 1, added, len(found), n_pages_total,
        )
        tot_pages = results.get("total_num_pages", 1)
        if added == 0 or (isinstance(tot_pages, int) and page + 1 >= tot_pages):
            break
    return found

