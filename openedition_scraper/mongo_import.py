import argparse
import json

from openedition_scraper.db import MongoBackend
from openedition_scraper.reviews import get_review_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", required=True)
    parser.add_argument("--kind", choices=["raw", "dataset", "all"], default="all")
    return parser.parse_args()


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def import_raw(backend, review):
    journals = load_json(review.journals_path)
    articles = load_json(review.articles_path)
    authors = load_json(review.authors_path)
    backend.write_raw_scrape(review, journals, articles, authors)


def import_dataset(backend, review):
    dataset = {
        "articles": load_json(review.dataset_dir / "articles.json"),
        "journals": load_json(review.dataset_dir / "journals.json"),
        "authors": load_json(review.dataset_dir / "authors.json"),
        "by_year": load_json(review.dataset_dir / "indices" / "by_year.json"),
        "by_journal": load_json(review.dataset_dir / "indices" / "by_journal.json"),
        "by_author": load_json(review.dataset_dir / "indices" / "by_author.json"),
        "manifest": load_json(review.dataset_dir / "manifest.json"),
        "keyword_stats": load_json(review.dataset_dir / "keyword_stats.json"),
    }
    source_terms = {}
    for kind in review.index_specs:
        path = review.indexes_dir / f"{kind}s.json"
        if path.exists():
            source_terms[kind] = load_json(path)
    backend.write_dataset(review, dataset, source_terms)


def main():
    args = parse_args()
    review = get_review_config(args.review)
    backend = MongoBackend()
    backend.ping()

    if args.kind in {"raw", "all"}:
        import_raw(backend, review)
    if args.kind in {"dataset", "all"}:
        import_dataset(backend, review)

    backend.close()
    print(f"Mongo import completed for review={review.slug}, kind={args.kind}")


if __name__ == "__main__":
    main()
