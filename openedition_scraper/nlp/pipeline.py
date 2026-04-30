from __future__ import annotations

from datetime import datetime, timezone

from openedition_scraper.nlp.evaluator import compare_keywords, summarize_results
from openedition_scraper.nlp.extractor import DEFAULT_KEYBERT_MODEL, extract_keywords_batch
from openedition_scraper.nlp.preprocess import build_input_text, normalize_text


def prepare_article(
    article: dict,
    *,
    input_mode: str = "title_subtitle_abstract",
    max_fulltext_paragraphs: int | None = 8,
) -> dict:
    input_text = build_input_text(
        article,
        mode=input_mode,
        max_fulltext_paragraphs=max_fulltext_paragraphs,
    )
    return {
        "article_id": article.get("article_id") or article.get("id"),
        "review_slug": article.get("review_slug"),
        "lang": article.get("lang"),
        "title": article.get("title"),
        "subtitle": article.get("subtitle"),
        "input_text": input_text,
        "normalized_input_text": normalize_text(input_text),
        "reference_keywords": article.get("source_keywords", []) or [],
        "source_article": article,
    }


def process_article(
    article: dict,
    *,
    method: str = "simple",
    top_n: int = 8,
    ngram_range: tuple[int, int] = (1, 2),
    input_mode: str = "title_subtitle_abstract",
    max_fulltext_paragraphs: int | None = 8,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    keybert_batch_size: int = 16,
    fuzzy_threshold: int | None = None,
) -> dict:
    result = process_articles(
        [article],
        method=method,
        top_n=top_n,
        ngram_range=ngram_range,
        input_mode=input_mode,
        max_fulltext_paragraphs=max_fulltext_paragraphs,
        min_df=min_df,
        max_df=max_df,
        keybert_model=keybert_model,
        keybert_batch_size=keybert_batch_size,
        fuzzy_threshold=fuzzy_threshold,
    )
    return result["results"][0]


def process_articles(
    articles: list[dict],
    *,
    method: str = "simple",
    top_n: int = 8,
    ngram_range: tuple[int, int] = (1, 2),
    input_mode: str = "title_subtitle_abstract",
    max_fulltext_paragraphs: int | None = 8,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    keybert_batch_size: int = 16,
    fuzzy_threshold: int | None = None,
) -> dict:
    prepared_articles = [
        prepare_article(
            article,
            input_mode=input_mode,
            max_fulltext_paragraphs=max_fulltext_paragraphs,
        )
        for article in articles
    ]
    predicted_keywords_by_article = extract_keywords_batch(
        prepared_articles,
        method=method,
        top_n=top_n,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        keybert_model=keybert_model,
        keybert_batch_size=keybert_batch_size,
    )

    processed_at = datetime.now(timezone.utc).isoformat()
    results = []
    for prepared_article, predicted_keywords in zip(prepared_articles, predicted_keywords_by_article):
        comparison = compare_keywords(
            predicted_keywords,
            prepared_article["reference_keywords"],
            language=(prepared_article.get("lang") or "").lower() or None,
            fuzzy_threshold=fuzzy_threshold,
        )
        results.append(
            {
                "article_id": prepared_article["article_id"],
                "review_slug": prepared_article["review_slug"],
                "lang": prepared_article["lang"],
                "title": prepared_article["title"],
                "subtitle": prepared_article["subtitle"],
                "input_text": prepared_article["input_text"],
                "normalized_input_text": prepared_article["normalized_input_text"],
                "predicted_keywords": predicted_keywords,
                "reference_keywords": prepared_article["reference_keywords"],
                "comparison": comparison["strict"],
                "comparison_strict": comparison["strict"],
                "comparison_relaxed": comparison["relaxed"],
                "model_name": f"{method}_v2",
                "processed_at_utc": processed_at,
            }
        )

    return {
        "meta": {
            "method": method,
            "top_n": top_n,
            "ngram_range": list(ngram_range),
            "input_mode": input_mode,
            "max_fulltext_paragraphs": max_fulltext_paragraphs,
            "min_df": min_df,
            "max_df": max_df,
            "keybert_model": keybert_model if method == "keybert" else None,
            "keybert_batch_size": keybert_batch_size if method == "keybert" else None,
            "fuzzy_threshold": fuzzy_threshold,
            "processed_at_utc": processed_at,
        },
        "summary": summarize_results(results),
        "results": results,
    }
