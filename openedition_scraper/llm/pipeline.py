from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from openedition_scraper.llm.client import (
    DEFAULT_LITELLM_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_OLLAMA_URL,
    LiteLLMClient,
    OllamaClient,
)
from openedition_scraper.llm.prompts import PROMPT_VERSION, build_keyword_prompt
from openedition_scraper.llm.vocabulary import (
    align_keyword_to_vocabulary,
    build_controlled_vocabulary,
    build_vocabulary_subset,
    load_controlled_vocabulary,
    rank_vocabulary_candidates,
)
from openedition_scraper.nlp.extractor import extract_keywords_batch
from openedition_scraper.nlp.evaluator import compare_keywords, summarize_results
from openedition_scraper.nlp.preprocess import build_input_text, normalize_keyword, normalize_text, select_abstract


LLM_GENERIC_KEYWORDS = {
    "analyse",
    "article",
    "chapitre",
    "chimie",
    "conclusion",
    "contexte",
    "document",
    "etude",
    "exemple",
    "introduction",
    "probleme",
    "question",
    "recherche",
    "science",
    "texte",
    "theme",
}


def _dedupe_keywords(
    keywords: Iterable[str],
    *,
    language: str | None = None,
) -> list[str]:
    cleaned = []
    seen = set()
    for item in keywords:
        if not isinstance(item, str):
            continue
        keyword = item.strip().strip("-•0123456789. )(")
        if not keyword:
            continue
        normalized = normalize_keyword(keyword, aggressive=True, language=language)
        if not normalized:
            continue
        if normalized in LLM_GENERIC_KEYWORDS:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(keyword)
    return cleaned


def extract_keywords_from_response(
    payload: dict,
    *,
    top_n: int,
    language: str | None = None,
) -> tuple[list[str], list[str]]:
    category_keywords = []
    for key in ("general_keywords", "specialized_keywords"):
        values = payload.get(key, [])
        if isinstance(values, list):
            category_keywords.extend(item for item in values if isinstance(item, str))

    keywords = category_keywords or payload.get("keywords", [])
    if not isinstance(keywords, list):
        return [], []

    raw_keywords = [item for item in keywords if isinstance(item, str)]
    keyword_limit = get_keyword_limit_from_response(payload, top_n=top_n)
    cleaned = _dedupe_keywords(raw_keywords, language=language)
    return raw_keywords, cleaned[:keyword_limit]


def get_keyword_limit_from_response(payload: dict, *, top_n: int) -> int:
    has_general = isinstance(payload.get("general_keywords"), list)
    has_specialized = isinstance(payload.get("specialized_keywords"), list)
    if has_general or has_specialized:
        return max(1, top_n) * 2
    return max(1, top_n)


def align_response_categories_to_vocabulary(
    payload: dict,
    *,
    vocabulary: dict,
    language: str | None,
    fuzzy_threshold: int,
    allowed_keywords: set[str] | None = None,
) -> dict[str, list[str]]:
    categories = {}
    seen = set()
    for key in ("general_keywords", "specialized_keywords"):
        matched_keywords = []
        values = payload.get(key, [])
        if not isinstance(values, list):
            categories[key] = matched_keywords
            continue
        for keyword in values:
            if not isinstance(keyword, str):
                continue
            detail = align_keyword_to_vocabulary(
                keyword,
                vocabulary=vocabulary,
                language=language,
                fuzzy_threshold=fuzzy_threshold,
            )
            matched_keyword = detail.get("matched_keyword")
            normalized = normalize_keyword(matched_keyword or "", aggressive=True, language=language)
            if not matched_keyword or not normalized or normalized in seen:
                continue
            if allowed_keywords is not None and normalized not in allowed_keywords:
                continue
            seen.add(normalized)
            matched_keywords.append(matched_keyword)
        categories[key] = matched_keywords
    return categories


def _count_occurrences(text: str, keyword: str, *, language: str | None = None) -> int:
    normalized_text = normalize_text(text)
    normalized_keyword = normalize_keyword(keyword, aggressive=False, language=language)
    if not normalized_text or not normalized_keyword:
        return 0
    return normalized_text.count(normalized_keyword)


def _compute_keyword_score(
    keyword: str,
    *,
    language: str | None,
    title: str | None,
    subtitle: str | None,
    abstract: str | None,
    fulltext: str | None,
    tfidf_candidates: set[str],
    alignment_detail: dict | None,
) -> tuple[float, dict]:
    normalized_strict = normalize_keyword(keyword, aggressive=False, language=language)
    normalized_aggressive = normalize_keyword(keyword, aggressive=True, language=language)

    score = 0.0
    signals = {
        "keyword": keyword,
        "normalized_strict": normalized_strict,
        "normalized_aggressive": normalized_aggressive,
        "aligned": bool(alignment_detail and alignment_detail.get("matched_keyword")),
        "alignment_type": (alignment_detail or {}).get("match_type"),
        "in_tfidf_candidates": normalized_aggressive in tfidf_candidates if normalized_aggressive else False,
        "title_hits": _count_occurrences(title or "", keyword, language=language),
        "subtitle_hits": _count_occurrences(subtitle or "", keyword, language=language),
        "abstract_hits": _count_occurrences(abstract or "", keyword, language=language),
        "fulltext_hits": _count_occurrences(fulltext or "", keyword, language=language),
    }

    if signals["aligned"]:
        score += 5.0
        if signals["alignment_type"] == "strict":
            score += 2.0
        elif signals["alignment_type"] == "aggressive":
            score += 1.5
        elif signals["alignment_type"] == "fuzzy":
            score += 1.0

    if signals["in_tfidf_candidates"]:
        score += 2.0

    score += min(signals["title_hits"], 2) * 1.5
    score += min(signals["subtitle_hits"], 2) * 1.0
    score += min(signals["abstract_hits"], 3) * 1.2
    score += min(signals["fulltext_hits"], 5) * 0.5

    if normalized_aggressive in LLM_GENERIC_KEYWORDS:
        score -= 3.0

    return score, signals


def _classify_error_type(
    *,
    top_n: int,
    final_keywords: list[str],
    strict_comparison: dict,
    relaxed_comparison: dict,
    aligned_keywords: list[str],
) -> str:
    if len(final_keywords) < top_n:
        return "empty_or_short_output"
    if relaxed_comparison.get("matched_count", 0) > strict_comparison.get("matched_count", 0):
        return "near_match_documentary"
    if strict_comparison.get("matched_count", 0) == 0 and aligned_keywords:
        return "general_but_relevant"
    return "no_overlap"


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
        "raw_article": article,
        "article_id": article.get("article_id") or article.get("id"),
        "review_slug": article.get("review_slug"),
        "lang": article.get("lang"),
        "title": article.get("title"),
        "subtitle": article.get("subtitle"),
        "abstract": select_abstract(article),
        "fulltext": article.get("fulltext") or "",
        "input_text": input_text,
        "normalized_input_text": normalize_text(input_text),
        "reference_keywords": article.get("source_keywords", []) or [],
    }


def process_articles(
    articles: list[dict],
    *,
    provider: str = "ollama",
    input_mode: str = "title_subtitle_abstract",
    max_fulltext_paragraphs: int | None = 8,
    top_n: int = 5,
    max_input_chars: int = 8000,
    model: str = DEFAULT_LLM_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    api_base_url: str = DEFAULT_LITELLM_URL,
    api_key: str | None = None,
    temperature: float = 0.0,
    num_predict: int = 256,
    timeout: int = 120,
    fuzzy_threshold: int | None = None,
    rerank_with_tfidf: bool = False,
    tfidf_candidate_count: int = 8,
    controlled_vocabulary: bool = True,
    controlled_vocab_fuzzy_threshold: int = 90,
    controlled_vocabulary_path: str | Path | None = None,
    strict_controlled_vocabulary: bool = False,
    controlled_vocabulary_candidate_count: int = 120,
    dry_run: bool = False,
    compact: bool = True,
) -> dict:
    prepared_articles = [
        prepare_article(
            article,
            input_mode=input_mode,
            max_fulltext_paragraphs=max_fulltext_paragraphs,
        )
        for article in articles
    ]
    if controlled_vocabulary_path:
        vocabulary = load_controlled_vocabulary(controlled_vocabulary_path)
    else:
        vocabulary = build_controlled_vocabulary(articles) if controlled_vocabulary else None
    if strict_controlled_vocabulary and vocabulary is None:
        raise ValueError("strict_controlled_vocabulary requires a controlled vocabulary.")
    tfidf_candidates_by_article: list[list[str]] = [[] for _ in prepared_articles]
    if rerank_with_tfidf and prepared_articles:
        tfidf_candidates_by_article = extract_keywords_batch(
            prepared_articles,
            method="tfidf",
            top_n=tfidf_candidate_count,
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0,
        )

    client = None
    if not dry_run:
        if provider == "ollama":
            client = OllamaClient(base_url=ollama_url, model=model, timeout=timeout)
        elif provider == "litellm":
            if not api_key:
                raise ValueError("LiteLLM provider requires an API key.")
            client = LiteLLMClient(base_url=api_base_url, model=model, api_key=api_key, timeout=timeout)
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

    processed_at = datetime.now(timezone.utc).isoformat()
    results = []
    summary_results = []
    for index, prepared_article in enumerate(prepared_articles):
        language = (prepared_article.get("lang") or "").lower() or None
        article_vocabulary = vocabulary
        vocabulary_candidates = []
        allowed_keywords = None
        if vocabulary is not None and controlled_vocabulary_path:
            candidate_entries = rank_vocabulary_candidates(
                prepared_article["input_text"],
                vocabulary=vocabulary,
                language=language,
                limit=controlled_vocabulary_candidate_count,
            )
            if candidate_entries:
                article_vocabulary = build_vocabulary_subset(vocabulary, candidate_entries)
                vocabulary_candidates = [entry["original"] for entry in candidate_entries]
                allowed_keywords = vocabulary_candidates

        prompt = build_keyword_prompt(
            title=prepared_article["title"],
            subtitle=prepared_article["subtitle"],
            language=prepared_article["lang"],
            input_text=prepared_article["input_text"],
            top_n=top_n,
            max_input_chars=max_input_chars,
            allowed_keywords=allowed_keywords,
        )

        parse_error = None
        raw_response = None
        if dry_run:
            llm_payload = {"keywords": []}
            llm_raw_keywords = []
            llm_cleaned_keywords = []
            keyword_limit = top_n
        else:
            raw_response = client.generate(
                prompt,
                temperature=temperature,
                num_predict=num_predict,
                json_mode=True,
            )
            try:
                from openedition_scraper.llm.client import parse_json_response

                llm_payload = parse_json_response(raw_response)
            except ValueError as exc:
                llm_payload = {"keywords": []}
                parse_error = str(exc)
            keyword_limit = get_keyword_limit_from_response(llm_payload, top_n=top_n)
            llm_raw_keywords, llm_cleaned_keywords = extract_keywords_from_response(
                llm_payload,
                top_n=top_n,
                language=(prepared_article.get("lang") or "").lower() or None,
            )
        alignment_details = []
        aligned_keywords = []
        aligned_seen = set()
        for keyword in llm_cleaned_keywords:
            detail = {
                "input_keyword": keyword,
                "match_type": "none",
                "matched_keyword": None,
                "similarity": None,
            }
            if article_vocabulary is not None:
                detail = align_keyword_to_vocabulary(
                    keyword,
                    vocabulary=article_vocabulary,
                    language=language,
                    fuzzy_threshold=controlled_vocab_fuzzy_threshold,
                )
            if strict_controlled_vocabulary and not detail.get("matched_keyword"):
                continue
            alignment_details.append(detail)
            matched_keyword = detail.get("matched_keyword")
            if not matched_keyword:
                continue
            normalized_matched = normalize_keyword(matched_keyword, aggressive=True, language=language)
            if not normalized_matched or normalized_matched in aligned_seen:
                continue
            aligned_seen.add(normalized_matched)
            aligned_keywords.append(matched_keyword)

        tfidf_candidates = tfidf_candidates_by_article[index]
        tfidf_candidate_set = {
            normalize_keyword(keyword, aggressive=True, language=language)
            for keyword in tfidf_candidates
            if normalize_keyword(keyword, aggressive=True, language=language)
        }

        scored_candidates = []
        aligned_inputs = {detail["input_keyword"] for detail in alignment_details if detail.get("matched_keyword")}
        for detail in alignment_details:
            if detail.get("matched_keyword"):
                candidate_keyword = detail["matched_keyword"]
            else:
                candidate_keyword = detail["input_keyword"]
            score, signals = _compute_keyword_score(
                candidate_keyword,
                language=language,
                title=prepared_article.get("title"),
                subtitle=prepared_article.get("subtitle"),
                abstract=prepared_article.get("abstract"),
                fulltext=prepared_article.get("fulltext"),
                tfidf_candidates=tfidf_candidate_set,
                alignment_detail=detail,
            )
            scored_candidates.append(
                {
                    "keyword": candidate_keyword,
                    "score": score,
                    "signals": signals,
                    "source": "aligned" if detail.get("matched_keyword") else "llm_cleaned",
                    "alignment_detail": detail,
                }
            )

        fallback_candidates = []
        if not strict_controlled_vocabulary:
            fallback_candidates = [
                keyword
                for keyword in llm_cleaned_keywords
                if keyword not in aligned_inputs
            ]
        for keyword in fallback_candidates:
            score, signals = _compute_keyword_score(
                keyword,
                language=language,
                title=prepared_article.get("title"),
                subtitle=prepared_article.get("subtitle"),
                abstract=prepared_article.get("abstract"),
                fulltext=prepared_article.get("fulltext"),
                tfidf_candidates=tfidf_candidate_set,
                alignment_detail=None,
            )
            scored_candidates.append(
                {
                    "keyword": keyword,
                    "score": score,
                    "signals": signals,
                    "source": "llm_fallback",
                }
            )

        scored_candidates.sort(key=lambda item: (item["score"], item["signals"]["aligned"]), reverse=True)

        final_keywords = []
        final_seen = set()
        rerank_signals = []
        for candidate in scored_candidates:
            normalized_final = normalize_keyword(candidate["keyword"], aggressive=True, language=language)
            if not normalized_final or normalized_final in final_seen:
                continue
            final_seen.add(normalized_final)
            final_keywords.append(candidate["keyword"])
            rerank_signals.append(candidate)
            if len(final_keywords) >= keyword_limit:
                break

        if strict_controlled_vocabulary and article_vocabulary is not None:
            final_normalized = {
                normalize_keyword(keyword, aggressive=True, language=language)
                for keyword in final_keywords
            }
            llm_payload.update(
                align_response_categories_to_vocabulary(
                    llm_payload,
                    vocabulary=article_vocabulary,
                    language=language,
                    fuzzy_threshold=controlled_vocab_fuzzy_threshold,
                    allowed_keywords=final_normalized,
                )
            )
        llm_payload["keywords"] = final_keywords

        controlled_concepts = []
        for item in rerank_signals:
            detail = item.get("alignment_detail") or {}
            if not detail.get("matched_keyword"):
                continue
            controlled_concepts.append(
                {
                    "keyword": detail["matched_keyword"],
                    "source": detail.get("matched_source"),
                    "thesaurus_id": detail.get("matched_thesaurus_id"),
                    "thesaurus_name": detail.get("matched_thesaurus_name"),
                    "concept_id": detail.get("matched_concept_id"),
                    "ark_id": detail.get("matched_ark_id"),
                    "ark_uri": detail.get("matched_ark_uri"),
                    "uri": detail.get("matched_uri"),
                }
            )

        comparison = compare_keywords(
            final_keywords,
            prepared_article["reference_keywords"],
            language=language,
            fuzzy_threshold=fuzzy_threshold,
        )
        error_type = _classify_error_type(
            top_n=keyword_limit,
            final_keywords=final_keywords,
            strict_comparison=comparison["strict"],
            relaxed_comparison=comparison["relaxed"],
            aligned_keywords=aligned_keywords,
        )
        summary_results.append(
            {
                "lang": prepared_article["lang"],
                "predicted_keywords": final_keywords,
                "reference_keywords": prepared_article["reference_keywords"],
                "comparison_strict": comparison["strict"],
                "comparison_relaxed": comparison["relaxed"],
                "llm_raw_keywords": llm_raw_keywords,
                "final_keywords": final_keywords,
                "alignment_summary": {
                    "aligned_count": len(aligned_keywords),
                    "final_aligned_count": sum(1 for item in rerank_signals if item["signals"]["aligned"]),
                    "final_unaligned_count": sum(1 for item in rerank_signals if not item["signals"]["aligned"]),
                },
                "error_type": error_type,
            }
        )
        result = {
            "article_id": prepared_article["article_id"],
            "review_slug": prepared_article["review_slug"],
            "lang": prepared_article["lang"],
            "title": prepared_article["title"],
            "subtitle": prepared_article["subtitle"],
            "input_text": prepared_article["input_text"],
            "llm_response": llm_payload,
            "reference_keywords": prepared_article["reference_keywords"],
            "comparison": {
                "matched": comparison["strict"]["matched"],
                "matched_count": comparison["strict"]["matched_count"],
            },
        }
        if parse_error:
            result["parse_error"] = parse_error

        if not compact:
            result.update(
                {
                    "normalized_input_text": prepared_article["normalized_input_text"],
                    "prompt": prompt,
                    "raw_llm_response": raw_response,
                    "predicted_keywords": final_keywords,
                    "llm_raw_keywords": llm_raw_keywords,
                    "llm_cleaned_keywords": llm_cleaned_keywords,
                    "aligned_keywords": aligned_keywords,
                    "alignment_details": alignment_details,
                    "controlled_concepts": controlled_concepts,
                    "controlled_vocabulary_candidates": vocabulary_candidates,
                    "tfidf_candidates": tfidf_candidates,
                    "rerank_signals": rerank_signals,
                    "final_keywords": final_keywords,
                    "error_type": error_type,
                    "comparison_strict": comparison["strict"],
                    "comparison_relaxed": comparison["relaxed"],
                    "model_name": f"{provider}_{model}_{PROMPT_VERSION}",
                    "processed_at_utc": processed_at,
                }
            )

        results.append(result)

    return {
        "meta": {
            "method": "llm",
            "provider": provider,
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "top_n": top_n,
            "keyword_output_mode": "general_specialized",
            "max_final_keywords": top_n * 2,
            "input_mode": input_mode,
            "max_fulltext_paragraphs": max_fulltext_paragraphs,
            "max_input_chars": max_input_chars,
            "api_base_url": api_base_url if provider == "litellm" else None,
            "temperature": temperature,
            "num_predict": num_predict,
            "timeout": timeout,
            "fuzzy_threshold": fuzzy_threshold,
            "rerank_with_tfidf": rerank_with_tfidf,
            "tfidf_candidate_count": tfidf_candidate_count,
            "controlled_vocabulary": controlled_vocabulary,
            "controlled_vocab_size": vocabulary["size"] if vocabulary else 0,
            "controlled_vocab_fuzzy_threshold": controlled_vocab_fuzzy_threshold if controlled_vocabulary else None,
            "controlled_vocabulary_path": str(controlled_vocabulary_path) if controlled_vocabulary_path else None,
            "controlled_vocabulary_source": vocabulary.get("source") if vocabulary else None,
            "strict_controlled_vocabulary": strict_controlled_vocabulary,
            "controlled_vocabulary_candidate_count": controlled_vocabulary_candidate_count,
            "dry_run": dry_run,
            "compact": compact,
            "processed_at_utc": processed_at,
        },
        "summary": summarize_results(summary_results),
        "results": results,
    }
