from __future__ import annotations

import argparse
import json
from pathlib import Path

from openedition_scraper.nlp.extractor import DEFAULT_KEYBERT_MODEL
from openedition_scraper.nlp.pipeline import process_articles
from openedition_scraper.nlp.preprocess import INPUT_MODES
from openedition_scraper.reviews import get_review_config


def parse_df_value(raw: str) -> int | float:
    value = float(raw)
    if value.is_integer() and "." not in raw:
        return int(value)
    return value


def parse_args():
    parser = argparse.ArgumentParser(description="Run keyword extraction NLP on dataset articles.")
    parser.add_argument("--review", help="Review slug defined in reviews.py")
    parser.add_argument("--input", help="Path to a dataset articles JSON file")
    parser.add_argument("--output", help="Output path for the NLP result JSON")
    parser.add_argument("--method", choices=["simple", "tfidf", "keybert"], default="simple")
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--min-ngram", type=int, default=1)
    parser.add_argument("--max-ngram", type=int, default=2)
    parser.add_argument("--input-mode", choices=sorted(INPUT_MODES), default="title_subtitle_abstract")
    parser.add_argument("--max-fulltext-paragraphs", type=int, default=8)
    parser.add_argument("--min-df", type=parse_df_value, default=1)
    parser.add_argument("--max-df", type=parse_df_value, default=1.0)
    parser.add_argument("--keybert-model", default=DEFAULT_KEYBERT_MODEL)
    parser.add_argument("--keybert-batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fuzzy-threshold", type=int, default=None)
    return parser.parse_args()


def load_articles(args) -> tuple[list[dict], str | None, Path]:
    if args.input:
        input_path = Path(args.input).resolve()
        review_slug = args.review
    elif args.review:
        review = get_review_config(args.review)
        input_path = review.dataset_dir / "articles.json"
        review_slug = review.slug
    else:
        raise ValueError("Provide either --review or --input.")

    with input_path.open(encoding="utf-8") as handle:
        articles = json.load(handle)

    if args.limit is not None:
        articles = articles[: args.limit]

    return articles, review_slug, input_path


def build_output_path(args, review_slug: str | None, input_path: Path) -> Path:
    if args.output:
        return Path(args.output).resolve()

    stem = input_path.stem
    slug = review_slug or stem
    filename = f"{slug}_nlp_{args.method}.json"

    if args.review:
        review = get_review_config(args.review)
        return (review.data_dir / "resultats" / args.method / filename).resolve()

    return (input_path.parent / "resultats" / args.method / filename).resolve()


def dump_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main():
    args = parse_args()
    if args.min_ngram > args.max_ngram:
        raise ValueError("--min-ngram must be lower than or equal to --max-ngram.")
    if args.min_df <= 0:
        raise ValueError("--min-df must be strictly positive.")
    if args.max_df <= 0:
        raise ValueError("--max-df must be strictly positive.")
    if args.max_df > 1 and args.min_df > 1 and args.min_df > args.max_df:
        raise ValueError("--min-df must be lower than or equal to --max-df when both are document counts.")
    if args.max_df <= 1 and args.min_df <= 1 and args.min_df > args.max_df:
        raise ValueError("--min-df must be lower than or equal to --max-df when both are corpus proportions.")
    if args.keybert_batch_size <= 0:
        raise ValueError("--keybert-batch-size must be strictly positive.")

    max_fulltext_paragraphs = args.max_fulltext_paragraphs
    if max_fulltext_paragraphs is not None and max_fulltext_paragraphs <= 0:
        max_fulltext_paragraphs = None

    articles, review_slug, input_path = load_articles(args)
    payload = process_articles(
        articles,
        method=args.method,
        top_n=args.top_n,
        ngram_range=(args.min_ngram, args.max_ngram),
        input_mode=args.input_mode,
        max_fulltext_paragraphs=max_fulltext_paragraphs,
        min_df=args.min_df,
        max_df=args.max_df,
        keybert_model=args.keybert_model,
        keybert_batch_size=args.keybert_batch_size,
        fuzzy_threshold=args.fuzzy_threshold,
    )
    payload["meta"]["input_path"] = str(input_path)
    payload["meta"]["review_slug"] = review_slug

    output_path = build_output_path(args, review_slug, input_path)
    dump_json(output_path, payload)
    print(
        json.dumps(
            {
                "output_path": str(output_path),
                **payload["summary"]["strict"],
                "relaxed_mean_f1": payload["summary"]["relaxed"]["mean_f1"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
