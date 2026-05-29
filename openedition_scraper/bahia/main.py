from __future__ import annotations

import argparse
import json
from pathlib import Path

from openedition_scraper.bahia.diagnostic import build_diagnostic, load_json, write_diagnostic_outputs
from openedition_scraper.reviews import get_review_config


def parse_args():
    parser = argparse.ArgumentParser(description="Build BAHIA keyword diagnostics from an LLM result file.")
    parser.add_argument("--review", default="terrain", help="Review slug defined in reviews.py.")
    parser.add_argument("--articles", help="Path to dataset articles JSON.")
    parser.add_argument("--llm-result", help="Path to Gemma 4 V5 result JSON.")
    parser.add_argument("--output-dir", help="Directory where diagnostic files will be written.")
    parser.add_argument(
        "--semantic-backend",
        choices=["auto", "sentence-transformers", "tfidf", "none"],
        default="auto",
        help="Legacy name for the TF-IDF proximity backend. Use 'tfidf' for the current diagnostic.",
    )
    parser.add_argument(
        "--semantic-model",
        default="paraphrase-multilingual-MiniLM-L12-v2",
        help="Legacy argument kept for compatibility.",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=["none", "sentence-transformers"],
        default="none",
        help="Optional embeddings backend for a KeyBERT-like similarity score.",
    )
    parser.add_argument(
        "--embedding-model",
        default="paraphrase-multilingual-MiniLM-L12-v2",
        help="Sentence-transformers model used for the embeddings similarity score.",
    )
    parser.add_argument("--variant-threshold", type=int, default=88)
    parser.add_argument("--distant-threshold", type=float, default=0.7)
    parser.add_argument("--limit", type=int, default=None, help="Optional article limit for quick checks.")
    return parser.parse_args()


def default_llm_result_path(review_slug: str) -> Path:
    review = get_review_config(review_slug)
    return review.data_dir / "resultats" / "selected" / "llm" / (
        f"{review_slug}_gemma4_v5_general_specialized_8p20k_full_dataset.json"
    )


def main():
    args = parse_args()
    review = get_review_config(args.review)
    articles_path = Path(args.articles).resolve() if args.articles else review.dataset_dir / "articles.json"
    llm_result_path = Path(args.llm_result).resolve() if args.llm_result else default_llm_result_path(args.review)
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else review.data_dir / "resultats" / "bahia" / "diagnostic"
    )

    articles = load_json(articles_path)
    llm_payload = load_json(llm_result_path)
    if args.limit is not None:
        allowed_ids = {
            str(article.get("article_id") or article.get("id"))
            for article in articles[: args.limit]
        }
        articles = articles[: args.limit]
        llm_payload = {
            **llm_payload,
            "results": [
                result
                for result in llm_payload.get("results", [])
                if str(result.get("article_id")) in allowed_ids
            ],
        }

    payload = build_diagnostic(
        articles,
        llm_payload,
        review_slug=args.review,
        semantic_backend=args.semantic_backend,
        semantic_model=args.semantic_model,
        embedding_backend=args.embedding_backend,
        embedding_model=args.embedding_model,
        variant_threshold=args.variant_threshold,
        distant_threshold=args.distant_threshold,
    )
    paths = write_diagnostic_outputs(payload, output_dir, review_slug=args.review)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "tfidf_backend_used": payload["meta"]["tfidf_backend_used"],
                "embedding_backend_used": payload["meta"]["embedding_backend_used"],
                "summary": payload["summary"],
                "files": {key: str(path) for key, path in paths.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
