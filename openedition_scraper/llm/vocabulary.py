from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from openedition_scraper.nlp.preprocess import normalize_keyword, normalize_text


_VOCABULARY_CACHE: dict[tuple[str, tuple[tuple[str, int], ...]], dict] = {}

_CANDIDATE_STOPWORDS = {
    "a",
    "au",
    "aux",
    "autour",
    "aime",
    "an",
    "ans",
    "ce",
    "ces",
    "carnet",
    "comme",
    "dans",
    "de",
    "des",
    "du",
    "en",
    "et",
    "la",
    "le",
    "les",
    "lieu",
    "jour",
    "mais",
    "par",
    "place",
    "pour",
    "que",
    "qui",
    "raison",
    "region",
    "son",
    "terme",
    "terre",
    "titre",
    "un",
    "une",
    "vie",
    "y",
}

_WEAK_OVERLAP_TOKENS = {
    "a",
    "aime",
    "au",
    "aux",
    "culture",
    "contemporain",
    "contemporaine",
    "de",
    "des",
    "du",
    "ensemble",
    "homme",
    "journal",
    "jour",
    "la",
    "le",
    "les",
    "lieu",
    "mais",
    "par",
    "pays",
    "petit",
    "revue",
    "terre",
    "temp",
    "temps",
    "titre",
    "vivant",
    "vie",
}

_WEAK_PLACE_OVERLAP_TOKENS = {
    "a",
    "aime",
    "culture",
    "de",
    "des",
    "du",
    "homme",
    "la",
    "le",
    "les",
    "lieu",
    "par",
    "pays",
    "petit",
    "terre",
    "territoire",
}

_AMBIGUOUS_PLACE_SINGLE_TOKENS = {
    "aime",
    "an",
    "ans",
    "culture",
    "homme",
    "y",
}

_TERRAIN_ONLY_ALLOWED = {
    "anthropologie terrain",
    "archeologie terrain",
    "carnet terrain",
}


def _has_diacritic(value: str) -> bool:
    return any(unicodedata.combining(char) for char in unicodedata.normalize("NFKD", value))


def _literal_phrase_match(text: str, phrase: str) -> bool:
    if not text or not phrase:
        return False
    pattern = r"(?<![\w-])" + re.escape(phrase.casefold()) + r"(?![\w-])"
    return re.search(pattern, text.casefold()) is not None


def _is_place_entry(entry: dict) -> bool:
    thesaurus_name = str(entry.get("thesaurus_name") or "").lower()
    thesaurus_id = str(entry.get("thesaurus_id") or "").lower()
    return "lieux" in thesaurus_name or thesaurus_id == "th17"


def _is_noisy_candidate(
    entry: dict,
    *,
    entry_tokens: set[str],
    overlap_tokens: set[str],
    phrase_match: bool,
) -> bool:
    if not entry_tokens:
        return True

    if len(entry_tokens) == 1:
        token = next(iter(entry_tokens))
        if token in _CANDIDATE_STOPWORDS:
            return True
        if _is_place_entry(entry) and token in _AMBIGUOUS_PLACE_SINGLE_TOKENS:
            return True

    if phrase_match:
        return False

    if not overlap_tokens:
        return True

    if _is_place_entry(entry) and len(entry_tokens) > 1 and len(overlap_tokens) < 2:
        return True

    if overlap_tokens <= _WEAK_OVERLAP_TOKENS:
        return True

    if _is_place_entry(entry) and overlap_tokens <= _WEAK_PLACE_OVERLAP_TOKENS:
        return True

    if overlap_tokens == {"terrain"} and (entry.get("aggressive") or "") not in _TERRAIN_ONLY_ALLOWED:
        return True

    if len(entry_tokens) >= 3 and len(overlap_tokens) == 1:
        return True

    if len(entry_tokens) >= 4 and len(overlap_tokens) <= 2:
        return True

    return False


def _detect_review_slug(articles: list[dict]) -> str:
    for article in articles:
        review_slug = article.get("review_slug")
        if review_slug:
            return str(review_slug)
    return "unknown"


def _build_cache_key(articles: list[dict]) -> tuple[str, tuple[tuple[str, int], ...]]:
    review_slug = _detect_review_slug(articles)
    counter = Counter()
    for article in articles:
        for keyword in article.get("source_keywords", []) or []:
            if isinstance(keyword, str) and keyword.strip():
                counter[keyword.strip()] += 1
    return review_slug, tuple(sorted(counter.items()))


def build_controlled_vocabulary(articles: list[dict]) -> dict:
    review_slug = _detect_review_slug(articles)
    cache_key = _build_cache_key(articles)
    cached = _VOCABULARY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    by_original: dict[str, dict] = {}
    strict_index: dict[str, list[dict]] = defaultdict(list)
    aggressive_index: dict[str, list[dict]] = defaultdict(list)

    for article in articles:
        language = (article.get("lang") or "").lower() or None
        for keyword in article.get("source_keywords", []) or []:
            if not isinstance(keyword, str):
                continue
            original = keyword.strip()
            if not original:
                continue

            strict = normalize_keyword(original, aggressive=False, language=language)
            aggressive = normalize_keyword(original, aggressive=True, language=language)
            if not strict and not aggressive:
                continue

            entry = by_original.get(original)
            if entry is None:
                entry = {
                    "original": original,
                    "strict": strict,
                    "aggressive": aggressive,
                    "frequency": 0,
                    "languages": Counter(),
                    "dominant_language": None,
                }
                by_original[original] = entry
                if strict:
                    strict_index[strict].append(entry)
                if aggressive:
                    aggressive_index[aggressive].append(entry)

            entry["frequency"] += 1
            if language:
                entry["languages"][language] += 1

    entries = []
    for entry in by_original.values():
        if entry["languages"]:
            entry["dominant_language"] = entry["languages"].most_common(1)[0][0]
        entry["languages"] = dict(entry["languages"])
        entries.append(entry)

    vocabulary = {
        "review_slug": review_slug,
        "size": len(entries),
        "entries": sorted(entries, key=lambda item: (-item["frequency"], item["original"])),
        "strict_index": strict_index,
        "aggressive_index": aggressive_index,
    }
    _VOCABULARY_CACHE[cache_key] = vocabulary
    return vocabulary


def build_controlled_vocabulary_from_concepts(
    concepts: list[dict],
    *,
    vocabulary_id: str = "external",
    language: str = "fr",
) -> dict:
    entries = []
    strict_index: dict[str, list[dict]] = defaultdict(list)
    aggressive_index: dict[str, list[dict]] = defaultdict(list)

    for concept in concepts:
        original = str(concept.get("pref_label") or concept.get("original") or "").strip()
        if not original:
            continue
        strict = normalize_keyword(original, aggressive=False, language=language)
        aggressive = normalize_keyword(original, aggressive=True, language=language)
        if not strict and not aggressive:
            continue

        entry = {
            "original": original,
            "strict": strict,
            "aggressive": aggressive,
            "frequency": int(concept.get("frequency") or 1),
            "languages": {language: 1},
            "dominant_language": language,
            "source": concept.get("source") or vocabulary_id,
            "thesaurus_id": concept.get("thesaurus_id"),
            "thesaurus_name": concept.get("thesaurus_name"),
            "concept_id": concept.get("concept_id"),
            "ark_id": concept.get("ark_id"),
            "ark_uri": concept.get("ark_uri"),
            "uri": concept.get("uri"),
        }
        entries.append(entry)
        if strict:
            strict_index[strict].append(entry)
        if aggressive:
            aggressive_index[aggressive].append(entry)

    return {
        "review_slug": vocabulary_id,
        "vocabulary_id": vocabulary_id,
        "source": vocabulary_id,
        "language": language,
        "size": len(entries),
        "entries": sorted(entries, key=lambda item: (item["original"].casefold(), item.get("concept_id") or "")),
        "strict_index": strict_index,
        "aggressive_index": aggressive_index,
    }


def load_controlled_vocabulary(path: str | Path) -> dict:
    vocabulary_path = Path(path)
    with vocabulary_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    concepts = payload.get("concepts") if isinstance(payload, dict) else payload
    if not isinstance(concepts, list):
        raise ValueError(f"Invalid controlled vocabulary file: {vocabulary_path}")
    meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
    vocabulary_id = str(meta.get("source") or vocabulary_path.stem)
    language = str(meta.get("language") or "fr")
    vocabulary = build_controlled_vocabulary_from_concepts(
        concepts,
        vocabulary_id=vocabulary_id,
        language=language,
    )
    vocabulary["path"] = str(vocabulary_path)
    vocabulary["meta"] = meta
    return vocabulary


def build_vocabulary_subset(vocabulary: dict, entries: list[dict]) -> dict:
    strict_index: dict[str, list[dict]] = defaultdict(list)
    aggressive_index: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        if entry.get("strict"):
            strict_index[entry["strict"]].append(entry)
        if entry.get("aggressive"):
            aggressive_index[entry["aggressive"]].append(entry)
    return {
        **{key: value for key, value in vocabulary.items() if key not in {"entries", "strict_index", "aggressive_index", "size"}},
        "size": len(entries),
        "entries": entries,
        "strict_index": strict_index,
        "aggressive_index": aggressive_index,
    }


def rank_vocabulary_candidates(
    text: str,
    *,
    vocabulary: dict,
    language: str | None = None,
    limit: int = 120,
) -> list[dict]:
    if limit <= 0:
        return []

    normalized_text = f" {normalize_text(text)} "
    text_tokens = set(normalize_keyword(text, aggressive=True, language=language).split())
    ranked = []
    for entry in vocabulary.get("entries", []):
        original = entry.get("original") or ""
        strict = entry.get("strict") or ""
        aggressive = entry.get("aggressive") or ""
        entry_tokens = set(aggressive.split())
        if not entry_tokens:
            continue
        if len(entry_tokens) == 1 and _has_diacritic(original) and not _literal_phrase_match(text, original):
            continue
        phrase_match = bool(strict and f" {strict} " in normalized_text)
        overlap_tokens = entry_tokens & text_tokens
        if _is_noisy_candidate(
            entry,
            entry_tokens=entry_tokens,
            overlap_tokens=overlap_tokens,
            phrase_match=phrase_match,
        ):
            continue
        overlap_count = len(overlap_tokens)
        coverage = overlap_count / len(entry_tokens)
        score = (5.0 if phrase_match else 0.0) + coverage * 3.0 + overlap_count * 0.35
        score += min(len(entry_tokens), 4) * 0.05
        ranked.append((score, phrase_match, coverage, entry))

    ranked.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2],
            len(item[3].get("original", "")),
            item[3].get("original", ""),
        ),
        reverse=True,
    )
    selected = []
    seen = set()
    for _, _, _, entry in ranked:
        normalized = entry.get("aggressive") or entry.get("strict")
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        selected.append(entry)
        if len(selected) >= limit:
            break
    return selected


def _entry_preference_key(entry: dict, similarity: int = 100) -> tuple[int, int, int, str]:
    return (
        similarity,
        entry.get("frequency", 0),
        -len(entry.get("original", "")),
        entry.get("original", ""),
    )


def _best_entry(entries: list[dict], *, language: str | None = None, similarity: int = 100) -> dict | None:
    if not entries:
        return None

    ranked = []
    for entry in entries:
        language_bonus = 1 if language and entry.get("dominant_language") == language else 0
        ranked.append(
            (
                (language_bonus,) + _entry_preference_key(entry, similarity=similarity),
                entry,
            )
        )
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1]


def _fuzzy_candidates(vocabulary: dict, predicted_aggressive: str) -> list[tuple[dict, int]]:
    try:
        from rapidfuzz.fuzz import ratio
    except ModuleNotFoundError:
        return []

    candidates = []
    for aggressive_form, entries in vocabulary["aggressive_index"].items():
        similarity = int(ratio(predicted_aggressive, aggressive_form))
        for entry in entries:
            candidates.append((entry, similarity))
    return candidates


def _apply_match(detail: dict, entry: dict, *, match_type: str, similarity: int) -> dict:
    detail["match_type"] = match_type
    detail["matched_keyword"] = entry["original"]
    detail["similarity"] = similarity
    for key in ("source", "thesaurus_id", "thesaurus_name", "concept_id", "ark_id", "ark_uri", "uri"):
        if entry.get(key):
            detail[f"matched_{key}"] = entry[key]
    return detail


def align_keyword_to_vocabulary(
    keyword: str,
    *,
    vocabulary: dict,
    language: str | None = None,
    fuzzy_threshold: int = 90,
) -> dict:
    strict = normalize_keyword(keyword, aggressive=False, language=language)
    aggressive = normalize_keyword(keyword, aggressive=True, language=language)
    detail = {
        "input_keyword": keyword,
        "normalized_strict": strict,
        "normalized_aggressive": aggressive,
        "match_type": "none",
        "matched_keyword": None,
        "similarity": None,
    }

    if strict:
        entries = vocabulary["strict_index"].get(strict, [])
        best = _best_entry(entries, language=language, similarity=100)
        if best:
            return _apply_match(detail, best, match_type="strict", similarity=100)

    if aggressive:
        entries = vocabulary["aggressive_index"].get(aggressive, [])
        best = _best_entry(entries, language=language, similarity=100)
        if best:
            return _apply_match(detail, best, match_type="aggressive", similarity=100)

    if aggressive and fuzzy_threshold is not None:
        fuzzy_matches = []
        for entry, similarity in _fuzzy_candidates(vocabulary, aggressive):
            if similarity < fuzzy_threshold:
                continue
            fuzzy_matches.append((entry, similarity))
        if fuzzy_matches:
            fuzzy_matches.sort(
                key=lambda item: (
                    item[1],
                    item[0].get("frequency", 0),
                    -len(item[0].get("original", "")),
                    item[0].get("original", ""),
                ),
                reverse=True,
            )
            best, similarity = fuzzy_matches[0]
            return _apply_match(detail, best, match_type="fuzzy", similarity=similarity)

    return detail


def match_to_controlled_vocabulary(
    predicted_keywords: list[str],
    vocabulary: dict,
    language: str | None = None,
    fuzzy_threshold: int = 90,
) -> list[str]:
    matched = []
    seen = set()
    for keyword in predicted_keywords:
        detail = align_keyword_to_vocabulary(
            keyword,
            vocabulary=vocabulary,
            language=language,
            fuzzy_threshold=fuzzy_threshold,
        )
        final_keyword = detail["matched_keyword"] or keyword
        normalized = normalize_keyword(final_keyword, aggressive=True, language=language)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        matched.append(final_keyword)
    return matched
