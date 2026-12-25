"""Helpers for reading uploaded CVs and fetching job posts from a URL."""

import io
import json
import re
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer"}
BLOCK_TAGS = {"p", "div", "section", "article", "li", "br", "h1", "h2", "h3", "h4", "tr"}
MAX_JOB_TEXT = 12000


class _PageParser(HTMLParser):
    """Pull readable text, basic meta tags and JSON-LD blocks out of HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.in_title = False
        self.in_ld_json = False
        self.title_parts: list[str] = []
        self.ld_parts: list[str] = []
        self.ld_blocks: list[str] = []
        self.meta: dict[str, str] = {}
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        attr_map = {key.lower(): (value or "").strip() for key, value in attrs}

        if tag == "script" and "ld+json" in attr_map.get("type", "").lower():
            self.in_ld_json = True
            self.ld_parts = []
            return
        if tag in SKIP_TAGS:
            self.skip_depth += 1
            return
        if tag == "title":
            self.in_title = True
        if tag == "meta":
            name = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "")
            if name and content:
                self.meta.setdefault(name, content)
        if tag in BLOCK_TAGS and not self.skip_depth:
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "script" and self.in_ld_json:
            self.in_ld_json = False
            raw = "".join(self.ld_parts).strip()
            if raw:
                self.ld_blocks.append(raw)
            return
        if tag in SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if tag == "title":
            self.in_title = False
        if tag in BLOCK_TAGS and not self.skip_depth:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self.in_ld_json:
            self.ld_parts.append(data)
            return
        if self.in_title:
            self.title_parts.append(data)
        if not self.skip_depth:
            self.chunks.append(data)


def _clean_text(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)[:MAX_JOB_TEXT]


def _strip_html(raw: str) -> str:
    parser = _PageParser()
    parser.feed(raw)
    return _clean_text("".join(parser.chunks))


def _find_job_posting_ld(blocks: list[str]) -> dict | None:
    """Look for a schema.org JobPosting object in JSON-LD script blocks."""
    stack: list = []
    for block in blocks:
        try:
            stack.append(json.loads(block))
        except ValueError:
            continue

    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
            continue
        if not isinstance(item, dict):
            continue
        item_type = item.get("@type", "")
        types = item_type if isinstance(item_type, list) else [item_type]
        if "JobPosting" in types:
            return item
        graph = item.get("@graph")
        if isinstance(graph, list):
            stack.extend(graph)
    return None


def parse_job_html(html: str, url: str) -> tuple[str, str, str]:
    """Turn a job page's HTML into (title, company, text)."""
    parser = _PageParser()
    parser.feed(html)

    host = urlparse(url).netloc.removeprefix("www.") or "Unknown company"
    title = ""
    company = ""
    text = ""

    ld_job = _find_job_posting_ld(parser.ld_blocks)
    if ld_job:
        title = str(ld_job.get("title") or "").strip()
        org = ld_job.get("hiringOrganization")
        if isinstance(org, dict):
            company = str(org.get("name") or "").strip()
        elif isinstance(org, str):
            company = org.strip()
        desc = str(ld_job.get("description") or "").strip()
        if desc:
            text = _strip_html(desc)

    if not title:
        raw_title = parser.meta.get("og:title") or "".join(parser.title_parts).strip()
        title = re.sub(r"\s+", " ", raw_title).strip()
    if not company:
        company = parser.meta.get("og:site_name") or host
    if not text:
        text = _clean_text("".join(parser.chunks))

    if len(text) < 40:
        raise ValueError("Could not pull enough text from that URL. Paste the job description instead.")

    if not title:
        title = "Job Posting"
    return title, company, text


def fetch_job_from_url(url: str) -> tuple[str, str, str]:
    """Download a job post page and return (title, company, text)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Enter a valid http:// or https:// job posting URL.")

    try:
        response = httpx.get(
            cleaned,
            follow_redirects=True,
            timeout=15.0,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
                )
            },
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise RuntimeError(
            f"The site returned HTTP {error.response.status_code}. Paste the job description instead."
        ) from error
    except httpx.HTTPError as error:
        raise RuntimeError(f"Could not reach that URL: {error}") from error

    content_type = response.headers.get("content-type", "").lower()
    if "text/plain" in content_type:
        text = _clean_text(response.text)
        if len(text) < 40:
            raise ValueError("That URL returned very little text. Paste the job description instead.")
        host = parsed.netloc.removeprefix("www.") or "Unknown company"
        return "Job Posting", host, text

    return parse_job_html(response.text, str(response.url))


def read_uploaded_cv(filename: str, data: bytes) -> str:
    """Decode an uploaded CV file (.txt, .md, or .pdf when pypdf is installed)."""
    if not data:
        raise ValueError("The uploaded CV file is empty.")

    lower = (filename or "").lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise ValueError(
                "PDF support needs pypdf. Install `pip install -e \".[ui]\"` or upload a .txt file."
            ) from error
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if not text:
            raise ValueError("Could not read any text from that PDF. Upload a .txt version instead.")
        return text

    try:
        text = data.decode("utf-8").strip()
    except UnicodeDecodeError:
        text = data.decode("latin-1").strip()
    if not text:
        raise ValueError("The uploaded CV file is empty.")
    return text
