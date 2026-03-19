import os
from pathlib import Path

from pymongo import MongoClient, ReplaceOne
from pymongo.errors import PyMongoError


def load_env_file():
    root_dir = Path(__file__).resolve().parents[2]
    env_path = root_dir / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def get_mongodb_uri():
    return os.getenv("MONGODB_URI", "mongodb://localhost:27017")


def get_database_name():
    return os.getenv("MONGODB_DB_NAME", "openedition_scraper")


class MongoBackend:
    def __init__(self, uri=None, database_name=None):
        load_env_file()
        self.uri = uri or get_mongodb_uri()
        self.database_name = database_name or get_database_name()
        self.client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
        self.db = self.client[self.database_name]

    def ping(self):
        self.client.admin.command("ping")

    def ensure_indexes(self):
        self.db.reviews.create_index("slug", unique=True)

        self.db.raw_journals.create_index([("review_slug", 1), ("journal_id", 1)], unique=True)
        self.db.raw_articles.create_index([("review_slug", 1), ("article_id", 1)], unique=True)
        self.db.raw_authors.create_index([("review_slug", 1), ("author_id", 1)], unique=True)

        self.db.dataset_journals.create_index([("review_slug", 1), ("journal_id", 1)], unique=True)
        self.db.dataset_articles.create_index([("review_slug", 1), ("article_id", 1)], unique=True)
        self.db.dataset_authors.create_index([("review_slug", 1), ("author_id", 1)], unique=True)
        self.db.review_terms.create_index([("review_slug", 1), ("kind", 1), ("term_id", 1)], unique=True)
        self.db.dataset_manifests.create_index("review_slug", unique=True)
        self.db.dataset_keyword_stats.create_index("review_slug", unique=True)
        self.db.dataset_article_indices.create_index([("review_slug", 1), ("kind", 1), ("key", 1)], unique=True)

        self.db.dataset_articles.create_index([("review_slug", 1), ("journal.year", 1)])
        self.db.dataset_articles.create_index([("review_slug", 1), ("source_keywords", 1)])
        self.db.dataset_articles.create_index([("review_slug", 1), ("source_places", 1)])
        self.db.dataset_articles.create_index([("review_slug", 1), ("source_themes", 1)])
        self.db.dataset_articles.create_index([("review_slug", 1), ("authors.id", 1)])

    def close(self):
        self.client.close()

    def upsert_review_metadata(self, review):
        self.db.reviews.replace_one(
            {"slug": review.slug},
            {
                "slug": review.slug,
                "name": review.name,
                "base_url": review.base_url,
                "index_kinds": sorted(review.index_specs),
            },
            upsert=True,
        )

    def write_raw_scrape(self, review, journals, articles, authors):
        self.upsert_review_metadata(review)
        self.ensure_indexes()

        journal_ops = []
        for journal_id, journal in journals.items():
            doc = {
                "_id": f"{review.slug}:journal:{journal_id}",
                "review_slug": review.slug,
                "review_name": review.name,
                "journal_id": int(journal_id),
                **journal,
            }
            journal_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        article_ops = []
        for article_id, article in articles.items():
            doc = {
                "_id": f"{review.slug}:article:{article_id}",
                "review_slug": review.slug,
                "review_name": review.name,
                "article_id": int(article_id),
                **article,
            }
            article_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        author_ops = []
        for author_id, author in authors.items():
            doc = {
                "_id": f"{review.slug}:author:{author_id}",
                "review_slug": review.slug,
                "review_name": review.name,
                "author_id": int(author_id),
                **author,
            }
            author_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        if journal_ops:
            self.db.raw_journals.bulk_write(journal_ops, ordered=False)
        if article_ops:
            self.db.raw_articles.bulk_write(article_ops, ordered=False)
        if author_ops:
            self.db.raw_authors.bulk_write(author_ops, ordered=False)

    def write_dataset(self, review, dataset, source_terms):
        self.upsert_review_metadata(review)
        self.ensure_indexes()

        journal_ops = []
        for journal in dataset["journals"]:
            doc = {"_id": f"{review.slug}:dataset_journal:{journal['journal_id']}", **journal}
            journal_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        article_ops = []
        for article in dataset["articles"]:
            doc = {"_id": f"{review.slug}:dataset_article:{article['article_id']}", **article}
            article_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        author_ops = []
        for author in dataset["authors"]:
            doc = {"_id": f"{review.slug}:dataset_author:{author['author_id']}", **author}
            author_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        term_ops = []
        for kind, terms in source_terms.items():
            for term in terms:
                doc = {
                    "_id": f"{review.slug}:term:{kind}:{term['id']}",
                    "review_slug": review.slug,
                    "review_name": review.name,
                    "kind": kind,
                    "term_id": term["id"],
                    **term,
                }
                term_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        index_ops = []
        for kind, mapping in (
            ("by_year", dataset.get("by_year", {})),
            ("by_journal", dataset.get("by_journal", {})),
            ("by_author", dataset.get("by_author", {})),
        ):
            for key, article_ids in mapping.items():
                doc = {
                    "_id": f"{review.slug}:dataset_index:{kind}:{key}",
                    "review_slug": review.slug,
                    "review_name": review.name,
                    "kind": kind,
                    "key": str(key),
                    "article_ids": article_ids,
                    "article_count": len(article_ids),
                }
                index_ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))

        self.db.dataset_manifests.replace_one(
            {"review_slug": review.slug},
            {"review_slug": review.slug, **dataset["manifest"]},
            upsert=True,
        )
        self.db.dataset_keyword_stats.replace_one(
            {"review_slug": review.slug},
            {"review_slug": review.slug, **dataset["keyword_stats"]},
            upsert=True,
        )

        if journal_ops:
            self.db.dataset_journals.bulk_write(journal_ops, ordered=False)
        if article_ops:
            self.db.dataset_articles.bulk_write(article_ops, ordered=False)
        if author_ops:
            self.db.dataset_authors.bulk_write(author_ops, ordered=False)
        if term_ops:
            self.db.review_terms.bulk_write(term_ops, ordered=False)
        if index_ops:
            self.db.dataset_article_indices.bulk_write(index_ops, ordered=False)


def mongodb_available():
    try:
        backend = MongoBackend()
        backend.ping()
        backend.close()
        return True
    except PyMongoError:
        return False
