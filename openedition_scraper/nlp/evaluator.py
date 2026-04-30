from __future__ import annotations

from collections import defaultdict

from openedition_scraper.nlp.preprocess import normalize_keyword


def _optional_fuzzy_match(left: str, right: str, threshold: int) -> bool:
    try:
        from rapidfuzz.fuzz import ratio
    except ModuleNotFoundError:
        return False
    return ratio(left, right) >= threshold


def _normalize_keywords(
    keywords: list[str],
    *,
    aggressive: bool = False,
    language: str | None = None,
) -> list[str]:
    normalized_keywords = []
    for keyword in keywords:
        normalized = normalize_keyword(keyword, aggressive=aggressive, language=language)
        if normalized:
            normalized_keywords.append(normalized)
    return normalized_keywords


def _compare_normalized_keywords(
    predicted: list[str],
    reference: list[str],
    *,
    fuzzy_threshold: int | None = None,
) -> dict:
    predicted_set = set(predicted)
    reference_set = set(reference)
    matched = predicted_set & reference_set

    fuzzy_matches = []
    if fuzzy_threshold is not None:
        remaining_predicted = sorted(predicted_set - matched)
        remaining_reference = sorted(reference_set - matched)
        used_predictions = set()
        for reference_keyword in remaining_reference:
            for predicted_keyword in remaining_predicted:
                if predicted_keyword in used_predictions:
                    continue
                if _optional_fuzzy_match(reference_keyword, predicted_keyword, fuzzy_threshold):
                    fuzzy_matches.append(
                        {
                            "reference": reference_keyword,
                            "predicted": predicted_keyword,
                        }
                    )
                    used_predictions.add(predicted_keyword)
                    break

    matched_reference = set(matched)
    matched_predicted = set(matched)
    for item in fuzzy_matches:
        matched_reference.add(item["reference"])
        matched_predicted.add(item["predicted"])

    missing = sorted(reference_set - matched_reference)
    extra = sorted(predicted_set - matched_predicted)
    precision = len(matched_reference) / len(predicted_set) if predicted_set else 0.0
    recall = len(matched_reference) / len(reference_set) if reference_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0

    return {
        "matched": sorted(matched),
        "matched_count": len(matched_reference),
        "missing": missing,
        "extra": extra,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": recall,
        "fuzzy_matches": fuzzy_matches,
    }


def compare_keywords(
    predicted: list[str],
    reference: list[str],
    *,
    language: str | None = None,
    fuzzy_threshold: int | None = None,
) -> dict:
    strict_predicted = _normalize_keywords(predicted, aggressive=False, language=language)
    strict_reference = _normalize_keywords(reference, aggressive=False, language=language)
    strict = _compare_normalized_keywords(
        strict_predicted,
        strict_reference,
        fuzzy_threshold=None,
    )

    relaxed_predicted = _normalize_keywords(predicted, aggressive=True, language=language)
    relaxed_reference = _normalize_keywords(reference, aggressive=True, language=language)
    relaxed = _compare_normalized_keywords(
        relaxed_predicted,
        relaxed_reference,
        fuzzy_threshold=fuzzy_threshold,
    )

    result = dict(strict)
    result["strict"] = strict
    result["relaxed"] = relaxed
    return result


def _summarize_for_key(results: list[dict], comparison_key: str) -> dict:
    article_count = len(results)
    total_reference_keywords = sum(len(item.get("reference_keywords", [])) for item in results)
    total_predicted_keywords = sum(len(item.get("predicted_keywords", [])) for item in results)
    total_matched_keywords = sum(item.get(comparison_key, {}).get("matched_count", 0) for item in results)

    articles_with_reference = sum(1 for item in results if item.get("reference_keywords"))
    articles_with_matches = sum(1 for item in results if item.get(comparison_key, {}).get("matched_count", 0) > 0)

    mean_precision = (
        sum(item.get(comparison_key, {}).get("precision", 0.0) for item in results) / article_count
        if article_count
        else 0.0
    )
    mean_recall = (
        sum(item.get(comparison_key, {}).get("recall", 0.0) for item in results) / article_count
        if article_count
        else 0.0
    )
    mean_f1 = (
        sum(item.get(comparison_key, {}).get("f1", 0.0) for item in results) / article_count
        if article_count
        else 0.0
    )

    return {
        "article_count": article_count,
        "articles_with_reference_keywords": articles_with_reference,
        "articles_with_matches": articles_with_matches,
        "total_reference_keywords": total_reference_keywords,
        "total_predicted_keywords": total_predicted_keywords,
        "total_matched_keywords": total_matched_keywords,
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "mean_f1": mean_f1,
    }


def summarize_results(results: list[dict]) -> dict:
    strict_results = []
    relaxed_results = []
    grouped_by_language: dict[str, list[dict]] = defaultdict(list)

    for item in results:
        strict_results.append(
            {
                "reference_keywords": item.get("reference_keywords", []),
                "predicted_keywords": item.get("predicted_keywords", []),
                "comparison": item.get("comparison_strict", {}),
            }
        )
        relaxed_results.append(
            {
                "reference_keywords": item.get("reference_keywords", []),
                "predicted_keywords": item.get("predicted_keywords", []),
                "comparison": item.get("comparison_relaxed", {}),
            }
        )
        grouped_by_language[(item.get("lang") or "unknown").lower()].append(item)

    strict_summary = _summarize_for_key(strict_results, "comparison")
    relaxed_summary = _summarize_for_key(relaxed_results, "comparison")

    by_language = {}
    for language, language_results in sorted(grouped_by_language.items()):
        language_strict = []
        language_relaxed = []
        for item in language_results:
            language_strict.append(
                {
                    "reference_keywords": item.get("reference_keywords", []),
                    "predicted_keywords": item.get("predicted_keywords", []),
                    "comparison": item.get("comparison_strict", {}),
                }
            )
            language_relaxed.append(
                {
                    "reference_keywords": item.get("reference_keywords", []),
                    "predicted_keywords": item.get("predicted_keywords", []),
                    "comparison": item.get("comparison_relaxed", {}),
                }
            )
        by_language[language] = {
            "strict": _summarize_for_key(language_strict, "comparison"),
            "relaxed": _summarize_for_key(language_relaxed, "comparison"),
        }

    raw_keyword_total = sum(len(item.get("llm_raw_keywords", [])) for item in results)
    final_keyword_total = sum(len(item.get("final_keywords", item.get("predicted_keywords", []))) for item in results)
    aligned_total = sum(item.get("alignment_summary", {}).get("aligned_count", 0) for item in results)
    final_aligned_total = sum(item.get("alignment_summary", {}).get("final_aligned_count", 0) for item in results)
    final_unaligned_total = sum(item.get("alignment_summary", {}).get("final_unaligned_count", 0) for item in results)

    error_types: dict[str, int] = defaultdict(int)
    for item in results:
        error_type = item.get("error_type")
        if error_type:
            error_types[error_type] += 1

    summary = dict(strict_summary)
    summary["strict"] = strict_summary
    summary["relaxed"] = relaxed_summary
    summary["by_language"] = by_language
    summary["pipeline"] = {
        "controlled_alignment_rate": aligned_total / raw_keyword_total if raw_keyword_total else 0.0,
        "final_aligned_share": final_aligned_total / final_keyword_total if final_keyword_total else 0.0,
        "final_unaligned_share": final_unaligned_total / final_keyword_total if final_keyword_total else 0.0,
        "noise_reduction_rate": (
            (raw_keyword_total - final_keyword_total) / raw_keyword_total if raw_keyword_total else 0.0
        ),
        "raw_keyword_total": raw_keyword_total,
        "final_keyword_total": final_keyword_total,
        "aligned_keyword_total": aligned_total,
    }
    summary["error_types"] = dict(sorted(error_types.items()))
    return summary
