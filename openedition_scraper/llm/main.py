from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from openedition_scraper.llm.client import DEFAULT_LITELLM_URL, DEFAULT_LLM_MODEL, DEFAULT_OLLAMA_URL
from openedition_scraper.llm.pipeline import process_articles
from openedition_scraper.nlp.preprocess import INPUT_MODES
from openedition_scraper.reviews import get_review_config


def load_env_file():
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def parse_args():
    load_env_file()
    parser = argparse.ArgumentParser(description="Run local LLM keyword extraction on dataset articles.")
    parser.add_argument("--review", help="Review slug defined in reviews.py")
    parser.add_argument("--input", help="Path to a dataset articles JSON file")
    parser.add_argument("--output", help="Output path for the LLM result JSON")
    parser.add_argument("--provider", choices=["ollama", "litellm"], default="ollama")
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--api-base-url", default=os.getenv("LITELLM_API_BASE_URL", DEFAULT_LITELLM_URL))
    parser.add_argument("--api-key-env", default="LITELLM_API_KEY")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--input-mode", choices=sorted(INPUT_MODES), default="title_subtitle_abstract")
    parser.add_argument("--max-fulltext-paragraphs", type=int, default=8)
    parser.add_argument("--max-input-chars", type=int, default=8000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-predict", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fuzzy-threshold", type=int, default=None)
    parser.add_argument("--rerank-with-tfidf", action="store_true")
    parser.add_argument("--tfidf-candidate-count", type=int, default=8)
    parser.add_argument("--controlled-vocab-fuzzy-threshold", type=int, default=90)
    parser.add_argument(
        "--controlled-vocabulary-path",
        type=Path,
        help="External controlled vocabulary JSON, for example the French PACTOLS export.",
    )
    parser.add_argument(
        "--strict-controlled-vocabulary",
        action="store_true",
        help="Discard every final keyword that cannot be aligned to the controlled vocabulary.",
    )
    parser.add_argument("--controlled-vocabulary-candidate-count", type=int, default=120)
    parser.add_argument(
        "--controlled-vocabulary",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable controlled-vocabulary alignment for LLM outputs.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full-output", action="store_true")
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


def slugify_model_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"


def build_output_path(args, review_slug: str | None, input_path: Path) -> Path:
    if args.output:
        return Path(args.output).resolve()

    stem = input_path.stem
    slug = review_slug or stem
    filename = f"{slug}_llm_{args.provider}_{slugify_model_name(args.model)}.json"

    if args.review:
        review = get_review_config(args.review)
        return (review.data_dir / "resultats" / "llm" / filename).resolve()

    return (input_path.parent / "resultats" / "llm" / filename).resolve()


def dump_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main():
    args = parse_args()
    if args.top_n <= 0:
        raise ValueError("--top-n must be strictly positive.")
    if args.max_input_chars <= 0:
        raise ValueError("--max-input-chars must be strictly positive.")
    if args.num_predict <= 0:
        raise ValueError("--num-predict must be strictly positive.")
    if args.tfidf_candidate_count <= 0:
        raise ValueError("--tfidf-candidate-count must be strictly positive.")
    if args.controlled_vocab_fuzzy_threshold <= 0:
        raise ValueError("--controlled-vocab-fuzzy-threshold must be strictly positive.")
    if args.controlled_vocabulary_candidate_count <= 0:
        raise ValueError("--controlled-vocabulary-candidate-count must be strictly positive.")
    if args.controlled_vocabulary_path and not args.controlled_vocabulary_path.exists():
        raise FileNotFoundError(f"Controlled vocabulary file not found: {args.controlled_vocabulary_path}")
    if args.provider == "litellm" and not args.dry_run and not os.environ.get(args.api_key_env):
        raise ValueError(f"--provider litellm requires the {args.api_key_env} environment variable.")

    max_fulltext_paragraphs = args.max_fulltext_paragraphs
    if max_fulltext_paragraphs is not None and max_fulltext_paragraphs <= 0:
        max_fulltext_paragraphs = None

    articles, review_slug, input_path = load_articles(args)
    payload = process_articles(
        articles,
        input_mode=args.input_mode,
        max_fulltext_paragraphs=max_fulltext_paragraphs,
        top_n=args.top_n,
        max_input_chars=args.max_input_chars,
        provider=args.provider,
        model=args.model,
        ollama_url=args.ollama_url,
        api_base_url=args.api_base_url,
        api_key=os.environ.get(args.api_key_env),
        temperature=args.temperature,
        num_predict=args.num_predict,
        timeout=args.timeout,
        fuzzy_threshold=args.fuzzy_threshold,
        rerank_with_tfidf=args.rerank_with_tfidf,
        tfidf_candidate_count=args.tfidf_candidate_count,
        controlled_vocabulary=args.controlled_vocabulary,
        controlled_vocab_fuzzy_threshold=args.controlled_vocab_fuzzy_threshold,
        controlled_vocabulary_path=args.controlled_vocabulary_path,
        strict_controlled_vocabulary=args.strict_controlled_vocabulary,
        controlled_vocabulary_candidate_count=args.controlled_vocabulary_candidate_count,
        dry_run=args.dry_run,
        compact=not args.full_output,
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
