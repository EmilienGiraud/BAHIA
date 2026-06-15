from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup


BASE_URL = "https://www.berose.fr/"
SITEMAP_URL = urljoin(BASE_URL, "sitemap.xml")
DEFAULT_OUTPUT = Path("files/berose/indexes/keywords.json")
DEFAULT_USER_AGENT = "openedition-keyword-scraper/0.1 (+keyword research; polite crawl)"
ARTICLE_RE = re.compile(r"/article(?P<id>\d+)\.html$")
SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ArticleKeywords:
    article_id: int
    url: str
    title: str
    year: str
    language: str
    authors: list[str]
    doi: str
    raw_subjects: list[str]
    keywords: list[str]


def parse_args():
    parser = argparse.ArgumentParser(description="Extract Bérose article keywords into a standalone JSON file.")
    parser.add_argument("--sitemap-url", default=SITEMAP_URL, help="Bérose sitemap URL.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON path.")
    parser.add_argument("--limit", type=int, default=None, help="Optional article limit for a quick test.")
    parser.add_argument(
        "--order",
        choices=["oldest", "newest", "sitemap"],
        default="newest",
        help="Article order before applying --limit.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between article requests. Bérose robots.txt asks for Crawl-delay: 1.",
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    parser.add_argument("--progress-every", type=int, default=50, help="Print progress every N articles.")
    return parser.parse_args()


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value)).replace("\xa0", " ")
    return SPACE_RE.sub(" ", text).strip(" \t\r\n,;")


def normalize_label(label: str) -> str:
    text = clean_text(label).casefold()
    text = "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )
    text = re.sub(r"[’']", "'", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return SPACE_RE.sub(" ", text).strip()


def stable_keyword_id(normalized_label: str) -> str:
    digest = hashlib.sha1(normalized_label.encode("utf-8")).hexdigest()[:12]
    return f"berose_kw_{digest}"


def split_subject_keywords(raw: str) -> list[str]:
    """Split Bérose subject metadata while keeping the raw field available.

    Bérose exposes subjects as a compact text field, often mixing commas and
    taxonomy separators. This function keeps the split conservative: hyphen
    groups are always separated, and commas are separated only when they look
    like list separators.
    """
    raw = clean_text(raw)
    if not raw:
        return []

    terms: list[str] = []
    for group in re.split(r"\s+-\s+", raw):
        group = clean_text(group)
        if not group:
            continue
        terms.extend(split_comma_list(group))
    return unique_preserve_order(terms)


def split_comma_list(value: str) -> list[str]:
    pieces = [clean_text(piece) for piece in value.split(",")]
    pieces = [piece for piece in pieces if piece]
    if len(pieces) <= 1:
        return pieces

    terms: list[str] = []
    index = 0
    while index < len(pieces):
        current = pieces[index]
        following = pieces[index + 1] if index + 1 < len(pieces) else ""
        if following and looks_like_inverted_person_name(current, following):
            terms.append(f"{current}, {following}")
            index += 2
        else:
            terms.append(current)
            index += 1
    return terms


def looks_like_inverted_person_name(left: str, right: str) -> bool:
    left_words = left.split()
    right_words = right.replace("(", " ").split()
    if not re.search(r"\(\d{3,4}", right):
        return False
    if not (1 <= len(left_words) <= 2 and 1 <= len(right_words) <= 3):
        return False
    if any(word[:1].islower() for word in left_words + right_words if word):
        return False
    if re.search(r"\b(et|and|of|de|des|du|la|le|les|d')\b", f"{left} {right}", flags=re.I):
        return False
    return True


def unique_preserve_order(values: list[str]) -> list[str]:
    seen = set()
    output = []
    for value in values:
        cleaned = clean_text(value)
        normalized = normalize_label(cleaned)
        if not cleaned or not normalized or normalized in seen:
            continue
        seen.add(normalized)
        output.append(cleaned)
    return output


def fetch_text(session: requests.Session, url: str, timeout: float, *, stop_after_head: bool = False) -> str:
    if not stop_after_head:
        response = session.get(url, timeout=timeout)
        response.raise_for_status()
        return response.text

    response = session.get(url, timeout=timeout, stream=True)
    response.raise_for_status()
    chunks: list[bytes] = []
    for chunk in response.iter_content(chunk_size=8192):
        if not chunk:
            continue
        chunks.append(chunk)
        joined = b"".join(chunks)
        if b"</head>" in joined.lower() or len(joined) > 700_000:
            response.close()
            return joined.decode(response.encoding or "utf-8", errors="replace")
    return b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")


def article_urls_from_sitemap(sitemap_xml: str, *, order: str = "newest") -> list[str]:
    root = ElementTree.fromstring(sitemap_xml)
    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = []
    for loc in root.findall(".//sm:loc", namespace):
        url = (loc.text or "").strip()
        if ARTICLE_RE.search(url):
            urls.append(url)
    urls = list(dict.fromkeys(urls))
    if order == "oldest":
        return sorted(urls, key=article_sort_key)
    if order == "newest":
        return sorted(urls, key=article_sort_key, reverse=True)
    return urls


def article_sort_key(url: str) -> int:
    match = ARTICLE_RE.search(url)
    return int(match.group("id")) if match else 0


def meta_values(soup: BeautifulSoup, name: str) -> list[str]:
    wanted = name.casefold()
    values = []
    for meta in soup.find_all("meta"):
        meta_name = meta.get("name") or meta.get("property")
        if meta_name and meta_name.casefold() == wanted:
            content = clean_text(meta.get("content"))
            if content:
                values.append(content)
    return values


def first_meta(soup: BeautifulSoup, name: str) -> str:
    values = meta_values(soup, name)
    return values[0] if values else ""


def parse_article(url: str, html_text: str) -> ArticleKeywords:
    soup = BeautifulSoup(html_text, "html.parser")
    match = ARTICLE_RE.search(url)
    article_id = int(match.group("id")) if match else 0

    raw_subjects = unique_preserve_order(
        meta_values(soup, "citation_keywords") + meta_values(soup, "DC.Subject")
    )
    keywords: list[str] = []
    for raw in raw_subjects:
        keywords.extend(split_subject_keywords(raw))

    authors = unique_preserve_order(meta_values(soup, "citation_author") + meta_values(soup, "DC.Creator"))
    return ArticleKeywords(
        article_id=article_id,
        url=url,
        title=first_meta(soup, "citation_title") or first_meta(soup, "DC.title"),
        year=first_meta(soup, "citation_year") or first_meta(soup, "DC.Date"),
        language=first_meta(soup, "citation_language") or first_meta(soup, "DC.language"),
        authors=authors,
        doi=first_meta(soup, "citation_doi"),
        raw_subjects=raw_subjects,
        keywords=unique_preserve_order(keywords),
    )


def build_payload(articles: list[ArticleKeywords], *, sitemap_url: str, article_url_count: int) -> dict:
    label_counts: dict[str, Counter] = defaultdict(Counter)
    article_ids_by_keyword: dict[str, set[int]] = defaultdict(set)
    article_urls_by_keyword: dict[str, set[str]] = defaultdict(set)

    article_rows = []
    for article in articles:
        article_rows.append(
            {
                "id": article.article_id,
                "url": article.url,
                "title": article.title,
                "year": article.year,
                "language": article.language,
                "authors": article.authors,
                "doi": article.doi,
                "keywords": article.keywords,
                "raw_subjects": article.raw_subjects,
            }
        )
        for keyword in article.keywords:
            normalized = normalize_label(keyword)
            if not normalized:
                continue
            label_counts[normalized][keyword] += 1
            article_ids_by_keyword[normalized].add(article.article_id)
            article_urls_by_keyword[normalized].add(article.url)

    keyword_rows = []
    for normalized, labels in sorted(label_counts.items(), key=lambda item: most_common_label(item[1]).casefold()):
        label = most_common_label(labels)
        article_ids = sorted(article_ids_by_keyword[normalized])
        article_urls = sorted(article_urls_by_keyword[normalized], key=article_sort_key)
        keyword_rows.append(
            {
                "id": stable_keyword_id(normalized),
                "label": label,
                "normalized_label": normalized,
                "kind": "berose_keyword",
                "article_ids": article_ids,
                "article_count": len(article_ids),
                "article_urls": article_urls,
                "label_variants": [label for label, _ in labels.most_common()],
            }
        )

    return {
        "schema": "berose_keywords_v1",
        "meta": {
            "source": "Bérose",
            "site_url": BASE_URL,
            "sitemap_url": sitemap_url,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "article_urls_in_sitemap": article_url_count,
            "articles_crawled": len(articles),
            "articles_with_keywords": sum(1 for article in articles if article.keywords),
            "keyword_count": len(keyword_rows),
            "note": "Standalone Bérose export. It does not read or write files/terrain.",
        },
        "keywords": keyword_rows,
        "articles": sorted(article_rows, key=lambda row: row["id"]),
    }


def most_common_label(counter: Counter) -> str:
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], len(item[0]), item[0].casefold()))[0][0]


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(args) -> dict:
    session = requests.Session()
    session.headers.update({"User-Agent": args.user_agent})

    sitemap_text = fetch_text(session, args.sitemap_url, args.timeout)
    article_urls = article_urls_from_sitemap(sitemap_text, order=args.order)
    total_article_urls = len(article_urls)
    if args.limit is not None:
        article_urls = article_urls[: args.limit]

    articles = []
    errors = []
    for index, url in enumerate(article_urls, start=1):
        try:
            article_html = fetch_text(session, url, args.timeout, stop_after_head=True)
            articles.append(parse_article(url, article_html))
        except Exception as exc:  # pragma: no cover - network dependent
            errors.append({"url": url, "error": str(exc)})
        if args.progress_every and (index == 1 or index % args.progress_every == 0 or index == len(article_urls)):
            print(
                f"[berose] {index}/{len(article_urls)} articles fetched, "
                f"{sum(1 for article in articles if article.keywords)} with keywords, {len(errors)} errors",
                file=sys.stderr,
                flush=True,
            )
        if args.delay > 0 and index < len(article_urls):
            time.sleep(args.delay)

    payload = build_payload(articles, sitemap_url=args.sitemap_url, article_url_count=total_article_urls)
    if errors:
        payload["meta"]["errors"] = errors
        payload["meta"]["error_count"] = len(errors)
    else:
        payload["meta"]["error_count"] = 0

    output_path = Path(args.output)
    write_json(output_path, payload)
    return {"output": str(output_path), **payload["meta"]}


def main():
    args = parse_args()
    summary = run(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
