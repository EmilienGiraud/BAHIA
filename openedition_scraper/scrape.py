import argparse
import json
from urllib.parse import urljoin

from openedition_scraper.authors import AuthorRegistry
from openedition_scraper.db import MongoBackend
from openedition_scraper.extractors import extract_article, extract_journal
from openedition_scraper.html_utils import extract_document_id
from openedition_scraper.http_client import build_session, fetch_page
from openedition_scraper.reviews import get_review_config


def get_urls(data_file):
    with data_file.open(encoding="utf-8") as handle:
        return json.load(handle)


def build_direct_journal_url(base_url, url):
    document_id = extract_document_id(url)
    if document_id is None:
        return url
    return urljoin(base_url, str(document_id))


def scrape_data(kind, url_list, session, review, authors_manager):
    data = {}

    if kind == "a":
        total = len(url_list)
        for index, item in enumerate(url_list, start=1):
            print(f"[article {index}/{total}] {item['url']}")
            page = fetch_page(session, item["url"])
            article_id = item["url"].rstrip("/").split("/")[-1]
            extracted, identifier = extract_article(page.content, item["lang"], article_id, authors_manager, page.url)
            data[identifier] = extracted
    elif kind == "j":
        total = len(url_list)
        for index, url in enumerate(url_list, start=1):
            target_url = build_direct_journal_url(review.base_url, url)
            print(f"[journal {index}/{total}] {target_url}")
            page = fetch_page(session, target_url)
            extracted, identifier = extract_journal(page.content, authors_manager, review, page.url)
            data[identifier] = extracted
    else:
        raise ValueError(f"Unknown scrape_data kind: {kind}")

    return data


def dump_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def run_scrape(review_slug, *, max_journals=None, max_articles=None, output="json"):
    review = get_review_config(review_slug)
    review.data_dir.mkdir(parents=True, exist_ok=True)
    authors_manager = AuthorRegistry()
    session = build_session()

    journal_urls = get_urls(review.journal_urls_path)
    if max_journals is not None:
        journal_urls = journal_urls[:max_journals]

    journals = scrape_data("j", journal_urls, session, review, authors_manager)
    articles_to_fetch = []
    for journal in journals.values():
        articles_to_fetch.extend(journal.get("_articles", []))
        journal.pop("_articles", None)

    if max_articles is not None:
        articles_to_fetch = articles_to_fetch[:max_articles]

    articles = scrape_data("a", articles_to_fetch, session, review, authors_manager)
    authors = authors_manager.get_authors()

    if output in {"json", "both"}:
        dump_json(review.journals_path, journals)
        dump_json(review.articles_path, articles)
        dump_json(review.authors_path, authors)

    if output in {"mongo", "both"}:
        backend = MongoBackend()
        try:
            backend.ping()
            backend.write_raw_scrape(review, journals, articles, authors)
        finally:
            backend.close()

    return {"journals": journals, "articles": articles, "authors": authors}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", default="terrain")
    parser.add_argument("--max-journals", type=int, default=None)
    parser.add_argument("--max-articles", type=int, default=None)
    parser.add_argument("--output", choices=["json", "mongo", "both"], default="json")
    return parser.parse_args()


def main():
    args = parse_args()
    run_scrape(args.review, max_journals=args.max_journals, max_articles=args.max_articles, output=args.output)
