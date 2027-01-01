"""Fetch and cache daily RSS news articles normalised to IST dates."""

from __future__ import annotations

import calendar
import html
import json
import os
import re
import tempfile
from datetime import date as date_cls
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import feedparser
import requests

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = Path("data/days")
BODY_MAX_CHARS = 2000
BODY_MIN_CHARS = 200
MIN_LINE_CHARS = 40
REQUEST_TIMEOUT = 10
USER_AGENT = "crossword-engine/0.1 (+https://github.com/t-s-8/crossword)"

# At least two feeds per topic; topic comes strictly from the feed mapping.
FEEDS: dict[str, tuple[str, ...]] = {
    "sports": (
        "https://feeds.bbci.co.uk/sport/rss.xml",
        "https://www.espn.com/espn/rss/news",
    ),
    "entertainment": (
        "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
        "https://variety.com/feed/",
    ),
    "current_affairs": (
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://feeds.bbci.co.uk/news/business/rss.xml",
    ),
    "other": (
        "https://feeds.bbci.co.uk/news/technology/rss.xml",
        "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    ),
}

_SKIP_TAGS = {
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "head",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "menu",
    "figcaption",
}
_BLOCK_TAGS = {
    "p",
    "div",
    "br",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "article",
    "section",
    "blockquote",
}

_CHARSET_RE = re.compile(r"charset=([^\s;\"']+)", re.IGNORECASE)
_CHROME_MARKER_RE = re.compile(
    r"^\s*(?:image source|image caption|figure caption|share page|related topics|"
    r"published\b|what information do we collect|watch:|read more\b|more on this story|"
    r"sign up for|follow\s+bbc)",
    re.IGNORECASE,
)
_RELATIVE_TIME_RE = re.compile(
    r"\b(?:about\s+)?\d+\s+(?:second|minute|hour|day|week|month|year)s?\s+ago\b",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*$")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clean_unicode(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = _ZERO_WIDTH_RE.sub("", text)
    return text


def _decode_response(resp: requests.Response) -> str:
    """Decode HTTP bytes using header charset when present, else utf-8 replace."""
    content_type = ""
    headers = getattr(resp, "headers", None)
    if headers is not None:
        content_type = str(headers.get("content-type") or headers.get("Content-Type") or "")
    match = _CHARSET_RE.search(content_type)
    encoding = match.group(1).strip() if match else "utf-8"

    raw_bytes = getattr(resp, "content", None)
    if isinstance(raw_bytes, (bytes, bytearray)):
        try:
            return bytes(raw_bytes).decode(encoding, errors="replace")
        except LookupError:
            return bytes(raw_bytes).decode("utf-8", errors="replace")

    # Fallback for mock responses that only set .text
    return str(getattr(resp, "text", ""))


class _TextExtractor(HTMLParser):
    def __init__(self, *, article_only: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._article_depth = 0
        self._article_only = article_only
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("article", "main"):
            self._article_depth += 1
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            if not self._article_only or self._article_depth > 0:
                self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            if not self._article_only or self._article_depth > 0:
                self._parts.append("\n\n")
        if t in ("article", "main"):
            self._article_depth = max(0, self._article_depth - 1)

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and (not self._article_only or self._article_depth > 0):
            self._parts.append(data)

    def get_text(self, *, filter_chrome: bool) -> str:
        raw = _clean_unicode(html.unescape("".join(self._parts)))
        paragraphs = []
        for chunk in re.split(r"\n\s*\n+", raw):
            cleaned = re.sub(r"[ \t\r\f\v]+", " ", chunk).strip()
            if not cleaned:
                continue
            if filter_chrome:
                if _CHROME_MARKER_RE.search(cleaned):
                    continue
                if _RELATIVE_TIME_RE.search(cleaned) and len(cleaned) < 80:
                    continue
                if len(cleaned) < MIN_LINE_CHARS and not _SENTENCE_END_RE.search(cleaned):
                    continue
            paragraphs.append(cleaned)
        return "\n\n".join(paragraphs)


def strip_html(raw_html: str, *, filter_chrome: bool = True) -> str:
    """Strip tags, invisible characters, and page chrome while keeping paragraphs."""
    if not raw_html:
        return ""
    article_parser = _TextExtractor(article_only=True)
    article_parser.feed(raw_html)
    article_parser.close()
    article_text = article_parser.get_text(filter_chrome=filter_chrome)
    if len(article_text) >= BODY_MIN_CHARS:
        return article_text

    parser = _TextExtractor(article_only=False)
    parser.feed(raw_html)
    parser.close()
    return parser.get_text(filter_chrome=filter_chrome)


def normalise_date_to_ist(raw_value: Any, parsed_struct: Any = None) -> str | None:
    """Normalise an RSS/Atom date string or time tuple to YYYY-MM-DD in IST."""
    dt: datetime | None = None

    if isinstance(raw_value, datetime):
        dt = raw_value
    elif isinstance(raw_value, str) and raw_value.strip():
        text = raw_value.strip()
        iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso_candidate)
        except ValueError:
            pass

        if dt is None:
            try:
                dt = parsedate_to_datetime(text)
            except (TypeError, ValueError, IndexError):
                pass

        if dt is None:
            for fmt in (
                "%Y/%m/%d %H:%M:%S %Z",
                "%Y/%m/%d %H:%M:%S",
                "%Y/%m/%d",
                "%d %b %Y %H:%M:%S %Z",
                "%d %b %Y %H:%M:%S",
                "%B %d, %Y %H:%M:%S",
                "%B %d, %Y",
            ):
                try:
                    dt = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue

    if dt is None and parsed_struct is not None:
        try:
            ts = calendar.timegm(parsed_struct)
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return None

    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST).date().isoformat()


def _fetch_body(url: str, fallback_html: str, session: requests.Session) -> str:
    try:
        resp = session.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        )
        if resp.status_code == 200:
            decoded = _decode_response(resp)
            text = strip_html(decoded, filter_chrome=True)
            if len(text) >= BODY_MIN_CHARS:
                return text[:BODY_MAX_CHARS]
    except requests.RequestException:
        pass

    fallback = strip_html(fallback_html, filter_chrome=False)
    return fallback[:BODY_MAX_CHARS]


def _entry_description(entry: Any) -> str:
    if entry.get("content"):
        first = entry["content"][0]
        if isinstance(first, dict) and first.get("value"):
            return str(first["value"])
    return str(entry.get("summary") or entry.get("description") or "")


def fetch_day(
    date: str,
    *,
    feeds: dict[str, tuple[str, ...]] | None = None,
    cache_dir: Path | str | None = None,
    session: requests.Session | None = None,
) -> list[dict]:
    """Fetch articles published on `date` (IST), caching to data/days/<date>.json."""
    date_cls.fromisoformat(date)
    base_dir = Path(cache_dir) if cache_dir is not None else DATA_DIR
    cache_path = base_dir / f"{date}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    feed_map = feeds if feeds is not None else FEEDS
    http = session if session is not None else requests.Session()
    articles: list[dict] = []
    seen_urls: set[str] = set()

    for topic, urls in feed_map.items():
        for feed_url in urls:
            try:
                resp = http.get(
                    feed_url,
                    timeout=REQUEST_TIMEOUT,
                    headers={"User-Agent": USER_AGENT},
                )
                if resp.status_code != 200:
                    continue
                parsed = feedparser.parse(resp.content)
            except requests.RequestException:
                continue

            for entry in parsed.entries:
                raw_date = entry.get("published") or entry.get("updated") or ""
                parsed_struct = entry.get("published_parsed") or entry.get("updated_parsed")
                pub_date = normalise_date_to_ist(raw_date, parsed_struct)
                if pub_date != date:
                    continue

                url = str(entry.get("link") or "").strip()
                title = strip_html(str(entry.get("title") or ""), filter_chrome=False).strip()
                if not url.startswith("http") or not title:
                    continue
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                description_html = _entry_description(entry)
                body = _fetch_body(url, description_html, http)
                articles.append(
                    {
                        "title": title,
                        "url": url,
                        "published_date": pub_date,
                        "source_feed": feed_url,
                        "topic": topic,
                        "body": body,
                    }
                )

    atomic_write_text(
        cache_path,
        json.dumps(articles, indent=2, ensure_ascii=False) + "\n",
    )
    return articles
