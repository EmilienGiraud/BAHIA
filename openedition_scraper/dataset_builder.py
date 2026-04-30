import argparse
import json
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from requests import RequestException

from openedition_scraper.html_utils import clean_text, extract_document_id
from openedition_scraper.http_client import DEFAULT_HEADERS, fetch_page
from openedition_scraper.reviews import get_review_config


YEAR_RE = re.compile(r"(19|20)\d{2}")
_THREAD_LOCAL = threading.local()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", default="terrain")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-index-fetch", action="store_true")
    parser.add_argument("--output", choices=["json", "mongo", "both"], default="json")
    return parser.parse_args()


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def get_session():
    import requests

    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update(DEFAULT_HEADERS)
        _THREAD_LOCAL.session = session
    return session


def parse_year(raw_value):
    if not raw_value:
        return None
    match = YEAR_RE.search(raw_value)
    return int(match.group(0)) if match else None


def get_term_links(review, kind):
    spec = review.index_specs[kind]
    root_url = urljoin(review.base_url, str(spec["root_id"]))
    response = fetch_page(get_session(), root_url)
    soup = BeautifulSoup(response.text, "html.parser")
    links = []

    for anchor in soup.select("#main #pageBody a[href]"):
        href = anchor.get("href")
        if not href or not href.isdigit():
            continue
        term_id = int(href)
        if term_id in spec["skip_ids"]:
            continue
        label = clean_text(anchor)
        if not label:
            continue
        links.append({"id": term_id, "label": label})

    deduped = {}
    for item in links:
        deduped[item["id"]] = item["label"]
    return [{"id": term_id, "label": label} for term_id, label in sorted(deduped.items())]


def parse_term_page(review, kind, term_id, fallback_label):
    url = urljoin(review.base_url, str(term_id))
    response = fetch_page(get_session(), url)
    soup = BeautifulSoup(response.text, "html.parser")
    heading = clean_text(soup.select_one("#pageHeader h1"))
    label = fallback_label

    if heading and "–" in heading:
        label = heading.split("–", 1)[1].strip()
    elif heading and "-" in heading:
        label = heading.split("-", 1)[1].strip()

    article_ids = []
    for item in soup.select("#pageBody ul.summary li.textes"):
        for title_link in item.select("div.title a[href]"):
            article_id = extract_document_id(title_link.get("href"))
            if article_id is not None:
                article_ids.append(article_id)

    return {
        "id": term_id,
        "label": label,
        "kind": kind,
        "article_ids": sorted(set(article_ids)),
        "article_count": len(set(article_ids)),
        "url": url,
    }


def fetch_terms(review, kind, workers):
    term_links = get_term_links(review, kind)
    terms = []
    failures = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(parse_term_page, review, kind, item["id"], item["label"]): item
            for item in term_links
        }
        total = len(futures)
        for index, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            try:
                term = future.result()
            except RequestException as exc:
                failures.append({"id": item["id"], "label": item["label"], "error": str(exc)})
                print(f"[index {kind}] skip term {item['id']} ({item['label']}): {exc}")
                continue
            terms.append(term)
            if index % 100 == 0 or index == total:
                print(f"[index {kind}] {index}/{total}")

    terms.sort(key=lambda item: item["id"])
    if failures:
        print(f"[index {kind}] completed with {len(failures)} skipped term(s)")
    return terms


def build_reverse_index(terms):
    mapping = defaultdict(list)
    for term in terms:
        for article_id in term["article_ids"]:
            mapping[article_id].append(term["label"])
    return {article_id: sorted(set(labels)) for article_id, labels in mapping.items()}


def build_dataset(review, journals, articles, authors, source_terms):
    journal_lookup = {int(key): value for key, value in journals.items()}
    author_lookup = {int(key): value for key, value in authors.items()}
    reverse_terms = {kind: build_reverse_index(terms) for kind, terms in source_terms.items()}

    dataset_articles = []
    by_year = defaultdict(list)
    by_journal = defaultdict(list)
    by_author = defaultdict(list)
    source_keyword_counter = Counter()

    for article_id in sorted(int(key) for key in articles):
        article = articles[str(article_id)]
        journal_id = article.get("journals")
        journal = journal_lookup.get(journal_id, {})
        year = parse_year(journal.get("date"))
        author_ids = article.get("authors") or []
        author_rows = []
        for author_id in author_ids:
            author = author_lookup.get(author_id)
            if author is None:
                continue
            author_rows.append({"id": author_id, **author})

        source_keywords = reverse_terms.get("keyword", {}).get(article_id, [])
        source_themes = reverse_terms.get("theme", {}).get(article_id, [])
        source_places = reverse_terms.get("place", {}).get(article_id, [])

        for label in source_keywords:
            source_keyword_counter[label] += 1

        row = {
            "review_slug": review.slug,
            "review_name": review.name,
            "article_id": article_id,
            "url": article.get("url"),
            "lang": article.get("lang"),
            "title": article.get("title"),
            "subtitle": article.get("subtitle"),
            "category": article.get("categorie"),
            "pages": article.get("pages"),
            "license": article.get("license"),
            "translation_from": article.get("traduction_from"),
            "abstracts": article.get("resume"),
            "fulltext": article.get("fulltext"),
            "fulltext_paragraphs": article.get("fulltext_paragraphs", []),
            "authors": author_rows,
            "journal": {
                "id": journal_id,
                "url": journal.get("url"),
                "number": journal.get("num"),
                "date": journal.get("date"),
                "year": year,
                "title": journal.get("title"),
            },
            "source_keywords": source_keywords,
            "source_themes": source_themes,
            "source_places": source_places,
        }
        dataset_articles.append(row)

        by_journal[str(journal_id)].append(article_id)
        if year is not None:
            by_year[str(year)].append(article_id)
        for author_id in author_ids:
            by_author[str(author_id)].append(article_id)

    dataset_journals = []
    for journal_id in sorted(journal_lookup):
        journal = journal_lookup[journal_id]
        dataset_journals.append(
            {
                "review_slug": review.slug,
                "review_name": review.name,
                "journal_id": journal_id,
                "url": journal.get("url"),
                "number": journal.get("num"),
                "date": journal.get("date"),
                "year": parse_year(journal.get("date")),
                "title": journal.get("title"),
                "isbn": journal.get("isbn"),
                "intro": journal.get("intro"),
                "direction": [
                    {"id": author_id, **author_lookup[author_id]}
                    for author_id in journal.get("direction", [])
                    if author_id in author_lookup
                ],
                "article_ids": journal.get("articles", []),
                "article_count": len(journal.get("articles", [])),
            }
        )

    dataset_authors = []
    for author_id in sorted(author_lookup):
        author = author_lookup[author_id]
        dataset_authors.append(
            {
                "review_slug": review.slug,
                "review_name": review.name,
                "author_id": author_id,
                **author,
                "article_ids": by_author.get(str(author_id), []),
                "article_count": len(by_author.get(str(author_id), [])),
            }
        )

    manifest = {
        "review_slug": review.slug,
        "review_name": review.name,
        "journal_count": len(dataset_journals),
        "article_count": len(dataset_articles),
        "author_count": len(dataset_authors),
        "year_min": min(
            (article["journal"]["year"] for article in dataset_articles if article["journal"]["year"] is not None),
            default=None,
        ),
        "year_max": max(
            (article["journal"]["year"] for article in dataset_articles if article["journal"]["year"] is not None),
            default=None,
        ),
        "articles_with_source_keywords": sum(1 for article in dataset_articles if article["source_keywords"]),
        "articles_with_themes": sum(1 for article in dataset_articles if article["source_themes"]),
        "articles_with_places": sum(1 for article in dataset_articles if article["source_places"]),
        "articles_with_fulltext": sum(1 for article in dataset_articles if article.get("fulltext")),
    }

    keyword_stats = {
        "review_slug": review.slug,
        "review_name": review.name,
        "top_source_keywords": [
            {"label": label, "article_count": count}
            for label, count in source_keyword_counter.most_common(50)
        ],
        "articles_per_year": {
            year: len(article_ids) for year, article_ids in sorted(by_year.items(), key=lambda item: int(item[0]))
        },
    }

    return {
        "articles": dataset_articles,
        "journals": dataset_journals,
        "authors": dataset_authors,
        "by_year": {year: sorted(article_ids) for year, article_ids in sorted(by_year.items(), key=lambda item: int(item[0]))},
        "by_journal": {journal_id: sorted(article_ids) for journal_id, article_ids in sorted(by_journal.items(), key=lambda item: int(item[0]))},
        "by_author": {author_id: sorted(article_ids) for author_id, article_ids in sorted(by_author.items(), key=lambda item: int(item[0]))},
        "manifest": manifest,
        "keyword_stats": keyword_stats,
    }


def run_build_dataset(review_slug, *, workers=6, skip_index_fetch=False, output="json"):
    review = get_review_config(review_slug)
    journals = load_json(review.journals_path)
    articles = load_json(review.articles_path)
    authors = load_json(review.authors_path)

    if skip_index_fetch:
        source_terms = {
            kind: load_json(review.indexes_dir / f"{kind}s.json") for kind in review.index_specs
        }
    else:
        source_terms = {}
        for kind in review.index_specs:
            print(f"[index {kind}] start")
            source_terms[kind] = fetch_terms(review, kind, workers)
            dump_json(review.indexes_dir / f"{kind}s.json", source_terms[kind])

    dataset = build_dataset(review, journals, articles, authors, source_terms)

    if output in {"json", "both"}:
        dump_json(review.dataset_dir / "manifest.json", dataset["manifest"])
        dump_json(review.dataset_dir / "indices" / "by_year.json", dataset["by_year"])
        dump_json(review.dataset_dir / "indices" / "by_journal.json", dataset["by_journal"])
        dump_json(review.dataset_dir / "indices" / "by_author.json", dataset["by_author"])
        dump_json(review.dataset_dir / "keyword_stats.json", dataset["keyword_stats"])
        dump_json(review.dataset_dir / "articles.json", dataset["articles"])
        dump_json(review.dataset_dir / "journals.json", dataset["journals"])
        dump_json(review.dataset_dir / "authors.json", dataset["authors"])

    if output in {"mongo", "both"}:
        from openedition_scraper.db import MongoBackend

        backend = MongoBackend()
        try:
            backend.ping()
            backend.write_dataset(review, dataset, source_terms)
        finally:
            backend.close()

    return dataset


def main():
    args = parse_args()
    dataset = run_build_dataset(
        args.review,
        workers=args.workers,
        skip_index_fetch=args.skip_index_fetch,
        output=args.output,
    )
    print(json.dumps(dataset["manifest"], ensure_ascii=False, indent=2))
