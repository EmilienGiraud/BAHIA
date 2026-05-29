from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable

from openedition_scraper.llm.vocabulary import align_keyword_to_vocabulary, build_controlled_vocabulary
from openedition_scraper.nlp.preprocess import normalize_keyword, normalize_text, select_abstract


ZONE_WEIGHTS = {
    "title": 1.0,
    "subtitle": 0.9,
    "abstract": 0.9,
    "introduction": 0.75,
    "conclusion": 0.75,
    "fulltext": 0.45,
}

STRUCTURAL_SCORE_COLUMNS = {
    zone_name: f"structural_score_{zone_name}"
    for zone_name in ZONE_WEIGHTS
}

GENERIC_KEYWORDS = {
    "anthropologie",
    "culture",
    "histoire",
    "memoire",
    "patrimoine",
    "philosophie",
    "recherche",
    "science",
    "sciences humaines",
    "societe",
    "sociologie",
    "vie quotidienne",
}

EXTERNAL_VOCAB_FIELDS = {
    "external_vocab_matches": "",
    "external_source": "",
    "external_concept_id": "",
    "external_alignment_status": "not_evaluated",
}


@dataclass
class SemanticScorer:
    backend: str = "auto"
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"

    def __post_init__(self):
        self.active_backend = "none"
        self.model = None
        self.vectorizer_class = None

        if self.backend == "none":
            return

        if self.backend in {"auto", "sentence-transformers"}:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(self.model_name)
                self.active_backend = "sentence-transformers"
                return
            except ModuleNotFoundError:
                if self.backend == "sentence-transformers":
                    raise

        if self.backend in {"auto", "tfidf"}:
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer

                self.vectorizer_class = TfidfVectorizer
                self.active_backend = "tfidf"
                return
            except ModuleNotFoundError:
                if self.backend == "tfidf":
                    raise

        if self.backend in {"auto", "token_overlap"}:
            self.active_backend = "token_overlap"
            return

        self.active_backend = "none"

    def score(self, keyword: str, zones: dict[str, str]) -> tuple[float, str]:
        if self.active_backend == "none":
            return 0.0, ""
        zone_texts = {name: text for name, text in zones.items() if text and name != "fulltext"}
        if zones.get("fulltext"):
            zone_texts["fulltext"] = zones["fulltext"][:12000]
        if not keyword.strip() or not zone_texts:
            return 0.0, ""

        if self.active_backend == "sentence-transformers":
            return self._score_with_embeddings(keyword, zone_texts)
        if self.active_backend == "tfidf":
            return self._score_with_tfidf(keyword, zone_texts)
        return self._score_with_token_overlap(keyword, zone_texts)

    def _score_with_embeddings(self, keyword: str, zones: dict[str, str]) -> tuple[float, str]:
        texts = [keyword, *zones.values()]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        keyword_embedding = embeddings[0]
        best_score = 0.0
        best_zone = ""
        for zone_name, embedding in zip(zones, embeddings[1:]):
            score = float(keyword_embedding @ embedding)
            score = max(0.0, min(1.0, score))
            if score > best_score:
                best_score = score
                best_zone = zone_name
        return best_score, best_zone

    def _score_with_tfidf(self, keyword: str, zones: dict[str, str]) -> tuple[float, str]:
        texts = [keyword, *zones.values()]
        vectorizer = self.vectorizer_class(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        matrix = vectorizer.fit_transform(texts)
        keyword_vector = matrix[0]
        best_score = 0.0
        best_zone = ""
        for index, zone_name in enumerate(zones, start=1):
            score = float(keyword_vector.multiply(matrix[index]).sum())
            score = max(0.0, min(1.0, score))
            if score > best_score:
                best_score = score
                best_zone = zone_name
        return best_score, best_zone

    def _score_with_token_overlap(self, keyword: str, zones: dict[str, str]) -> tuple[float, str]:
        keyword_tokens = set(normalize_keyword(keyword, aggressive=True).split())
        if not keyword_tokens:
            return 0.0, ""

        best_score = 0.0
        best_zone = ""
        for zone_name, zone_text in zones.items():
            zone_tokens = set(normalize_keyword(zone_text, aggressive=True).split())
            if not zone_tokens:
                continue
            score = len(keyword_tokens & zone_tokens) / len(keyword_tokens)
            if score > best_score:
                best_score = score
                best_zone = zone_name
        return best_score, best_zone


def load_json(path: Path) -> object:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: Path, payload: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def dump_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def significant_paragraphs(article: dict) -> list[str]:
    paragraphs = article.get("fulltext_paragraphs")
    if isinstance(paragraphs, list):
        values = [item.strip() for item in paragraphs if isinstance(item, str) and item.strip()]
    else:
        fulltext = article.get("fulltext") or ""
        values = [item.strip() for item in str(fulltext).split("\n\n") if item.strip()]

    return [paragraph for paragraph in values if len(paragraph) >= 80]


def extract_zones(article: dict) -> dict[str, str]:
    paragraphs = significant_paragraphs(article)
    introduction = paragraphs[0] if paragraphs else ""
    conclusion = paragraphs[-1] if paragraphs else ""
    return {
        "title": article.get("title") or "",
        "subtitle": article.get("subtitle") or "",
        "abstract": select_abstract(article),
        "introduction": introduction,
        "conclusion": conclusion,
        "fulltext": article.get("fulltext") or "\n\n".join(paragraphs),
    }


def _keyword_tokens(keyword: str, *, language: str | None = None) -> set[str]:
    normalized = normalize_keyword(keyword, aggressive=True, language=language)
    return {token for token in normalized.split() if token}


def build_zone_index(zones: dict[str, str], *, language: str | None = None) -> dict[str, dict]:
    return {
        zone_name: {
            "normalized": normalize_text(zone_text),
            "tokens": set(normalize_keyword(zone_text, aggressive=True, language=language).split()),
        }
        for zone_name, zone_text in zones.items()
    }


def compute_lexical_scores(
    keyword: str,
    zones: dict[str, str],
    *,
    language: str | None = None,
    zone_index: dict[str, dict] | None = None,
) -> dict:
    strict_keyword = normalize_keyword(keyword, aggressive=False, language=language)
    keyword_tokens = _keyword_tokens(keyword, language=language)
    zone_scores = {}
    zone_presence = {}
    zone_index = zone_index or build_zone_index(zones, language=language)

    for zone_name, zone_text in zones.items():
        indexed_zone = zone_index.get(zone_name) or {"normalized": normalize_text(zone_text), "tokens": set()}
        normalized_zone = indexed_zone["normalized"]
        zone_tokens = indexed_zone["tokens"]

        exact = bool(strict_keyword and f" {strict_keyword} " in f" {normalized_zone} ")
        token_overlap = 0.0
        if keyword_tokens:
            token_overlap = len(keyword_tokens & zone_tokens) / len(keyword_tokens)

        lexical_score = 1.0 if exact else token_overlap * 0.6
        zone_scores[zone_name] = max(0.0, min(1.0, lexical_score))
        zone_presence[zone_name] = exact or token_overlap >= 0.8

    best_zone = ""
    lexical_score = 0.0
    structural_score = 0.0
    for zone_name, score in zone_scores.items():
        if score > lexical_score:
            lexical_score = score
            best_zone = zone_name
        weighted = score * ZONE_WEIGHTS.get(zone_name, 0.5)
        if weighted > structural_score:
            structural_score = weighted

    return {
        "lexical_score": round(lexical_score, 4),
        "structural_score": round(structural_score, 4),
        "structural_scores": {
            zone_name: round(zone_scores.get(zone_name, 0.0) * ZONE_WEIGHTS.get(zone_name, 0.5), 4)
            for zone_name in ZONE_WEIGHTS
        },
        "best_lexical_zone": best_zone,
        "zone_scores": zone_scores,
        "zone_presence": zone_presence,
    }


def classify_keyword(
    *,
    source_category: str,
    lexical_score: float,
    structural_score: float,
    tfidf_similarity_score: float | None = None,
    embedding_similarity_score: float = 0.0,
    semantic_score: float | None = None,
    text_distance: float,
    controlled_match_type: str,
    global_frequency: int,
    is_generic: bool,
) -> str:
    if tfidf_similarity_score is None:
        tfidf_similarity_score = semantic_score or 0.0
    similarity_score = max(tfidf_similarity_score, embedding_similarity_score)

    if structural_score >= 0.75 or lexical_score >= 0.95:
        return "extractif"
    if similarity_score >= 0.62:
        return "reformulatif"
    if source_category == "general" and (similarity_score >= 0.35 or is_generic):
        return "theorique"
    if controlled_match_type != "none" and (global_frequency >= 10 or source_category == "general"):
        return "strategique"
    if text_distance >= 0.7:
        return "a_verifier"
    return "reformulatif"


def _similarity(left: str, right: str) -> int:
    try:
        from rapidfuzz.fuzz import ratio

        return int(ratio(left, right))
    except ModuleNotFoundError:
        from difflib import SequenceMatcher

        return int(SequenceMatcher(None, left, right).ratio() * 100)


def _article_from_result(result: dict, articles_by_id: dict[str, dict]) -> dict | None:
    article_id = result.get("article_id")
    if article_id is None:
        return None
    return articles_by_id.get(str(article_id))


def _iter_keyword_inputs(article: dict, result: dict) -> Iterable[dict]:
    for keyword in article.get("source_keywords", []) or result.get("reference_keywords", []) or []:
        if isinstance(keyword, str) and keyword.strip():
            yield {
                "keyword": keyword.strip(),
                "source": "human",
                "source_category": "human",
                "llm_category": "",
            }

    llm_response = result.get("llm_response") or {}
    for category, key in (("general", "general_keywords"), ("specialized", "specialized_keywords")):
        for keyword in llm_response.get(key) or []:
            if isinstance(keyword, str) and keyword.strip():
                yield {
                    "keyword": keyword.strip(),
                    "source": "gemma",
                    "source_category": category,
                    "llm_category": category,
                }


def _build_global_counts(articles: list[dict], llm_payload: dict) -> dict:
    human_counts = Counter()
    suggested_counts = Counter()

    for article in articles:
        language = (article.get("lang") or "").lower() or None
        for keyword in article.get("source_keywords", []) or []:
            normalized = normalize_keyword(keyword, aggressive=True, language=language)
            if normalized:
                human_counts[normalized] += 1

    for result in llm_payload.get("results", []):
        language = (result.get("lang") or "").lower() or None
        llm_response = result.get("llm_response") or {}
        for key in ("general_keywords", "specialized_keywords"):
            for keyword in llm_response.get(key) or []:
                normalized = normalize_keyword(keyword, aggressive=True, language=language)
                if normalized:
                    suggested_counts[normalized] += 1

    return {
        "human_counts": human_counts,
        "suggested_counts": suggested_counts,
    }


def build_diagnostic(
    articles: list[dict],
    llm_payload: dict,
    *,
    review_slug: str = "terrain",
    semantic_backend: str = "auto",
    semantic_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
    embedding_backend: str = "none",
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
    variant_threshold: int = 88,
    distant_threshold: float = 0.7,
) -> dict:
    articles_by_id = {
        str(article.get("article_id") or article.get("id")): article
        for article in articles
        if article.get("article_id") is not None or article.get("id") is not None
    }
    vocabulary = build_controlled_vocabulary(articles)
    global_counts = _build_global_counts(articles, llm_payload)
    tfidf_backend = "tfidf" if semantic_backend in {"auto", "sentence-transformers", "tfidf"} else semantic_backend
    tfidf_scorer = SemanticScorer(backend=tfidf_backend, model_name=semantic_model)
    embedding_scorer = SemanticScorer(backend=embedding_backend, model_name=embedding_model)

    rows = []
    issues = []
    tfidf_cache: dict[tuple[str, str], tuple[float, str]] = {}
    embedding_cache: dict[tuple[str, str], tuple[float, str]] = {}

    for result in llm_payload.get("results", []):
        article = _article_from_result(result, articles_by_id)
        if article is None:
            continue

        article_id = article.get("article_id") or article.get("id")
        language = (article.get("lang") or result.get("lang") or "").lower() or None
        zones = extract_zones(article)
        zone_index = build_zone_index(zones, language=language)
        human_normalized = {
            normalize_keyword(keyword, aggressive=True, language=language)
            for keyword in article.get("source_keywords", []) or result.get("reference_keywords", []) or []
            if isinstance(keyword, str)
        }
        suggested_aligned = set()
        article_rows = []

        for entry in _iter_keyword_inputs(article, result):
            keyword = entry["keyword"]
            normalized = normalize_keyword(keyword, aggressive=True, language=language)
            if not normalized:
                continue

            if entry["source"] == "gemma":
                alignment = align_keyword_to_vocabulary(
                    keyword,
                    vocabulary=vocabulary,
                    language=language,
                    fuzzy_threshold=90,
                )
                controlled_keyword = alignment["matched_keyword"] or keyword
                controlled_normalized = normalize_keyword(controlled_keyword, aggressive=True, language=language)
                if controlled_normalized:
                    suggested_aligned.add(controlled_normalized)
            else:
                alignment = {
                    "match_type": "human_reference",
                    "matched_keyword": keyword,
                    "similarity": 100,
                }
                controlled_keyword = keyword
                controlled_normalized = normalized

            lexical = compute_lexical_scores(keyword, zones, language=language, zone_index=zone_index)
            similarity_key = (str(article_id), normalized)
            if similarity_key not in tfidf_cache:
                tfidf_cache[similarity_key] = tfidf_scorer.score(keyword, zones)
            tfidf_similarity_score, best_tfidf_zone = tfidf_cache[similarity_key]
            tfidf_similarity_score = round(tfidf_similarity_score, 4)

            if similarity_key not in embedding_cache:
                embedding_cache[similarity_key] = embedding_scorer.score(keyword, zones)
            embedding_similarity_score, best_embedding_zone = embedding_cache[similarity_key]
            embedding_similarity_score = round(embedding_similarity_score, 4)

            text_distance = round(
                1.0
                - max(
                    lexical["structural_score"],
                    tfidf_similarity_score,
                    embedding_similarity_score,
                ),
                4,
            )
            if entry["source"] == "human":
                global_frequency = global_counts["human_counts"].get(normalized, 0)
            else:
                global_frequency = global_counts["suggested_counts"].get(normalized, 0)
            is_generic = normalized in GENERIC_KEYWORDS or global_frequency >= max(20, math.ceil(len(articles) * 0.08))

            keyword_type = classify_keyword(
                source_category=entry["source_category"],
                lexical_score=lexical["lexical_score"],
                structural_score=lexical["structural_score"],
                tfidf_similarity_score=tfidf_similarity_score,
                embedding_similarity_score=embedding_similarity_score,
                text_distance=text_distance,
                controlled_match_type=alignment["match_type"],
                global_frequency=global_frequency,
                is_generic=is_generic,
            )

            row = {
                "article_id": article_id,
                "review_slug": article.get("review_slug") or result.get("review_slug") or review_slug,
                "lang": language or "",
                "year": (article.get("journal") or {}).get("year") or "",
                "title": article.get("title") or result.get("title") or "",
                "keyword": keyword,
                "normalized_keyword": normalized,
                "source": entry["source"],
                "source_category": entry["source_category"],
                "controlled_keyword": controlled_keyword,
                "controlled_normalized_keyword": controlled_normalized,
                "controlled_match_type": alignment["match_type"],
                "controlled_similarity": alignment["similarity"] or "",
                "matched_human_keyword": controlled_normalized in human_normalized,
                "global_frequency": global_frequency,
                "is_generic_candidate": is_generic,
                "lexical_score": lexical["lexical_score"],
                "structural_score": lexical["structural_score"],
                **{
                    STRUCTURAL_SCORE_COLUMNS[zone_name]: score
                    for zone_name, score in lexical["structural_scores"].items()
                },
                "tfidf_similarity_score": tfidf_similarity_score,
                "embedding_similarity_score": embedding_similarity_score,
                "semantic_score": tfidf_similarity_score,
                "tfidf_backend": tfidf_scorer.active_backend,
                "embedding_backend": embedding_scorer.active_backend,
                "semantic_backend": tfidf_scorer.active_backend,
                "best_lexical_zone": lexical["best_lexical_zone"],
                "best_tfidf_zone": best_tfidf_zone,
                "best_embedding_zone": best_embedding_zone,
                "best_semantic_zone": best_tfidf_zone,
                "text_distance": text_distance,
                "keyword_type": keyword_type,
                "present_in_title": lexical["zone_presence"]["title"],
                "present_in_subtitle": lexical["zone_presence"]["subtitle"],
                "present_in_abstract": lexical["zone_presence"]["abstract"],
                "present_in_introduction": lexical["zone_presence"]["introduction"],
                "present_in_conclusion": lexical["zone_presence"]["conclusion"],
                "present_in_fulltext": lexical["zone_presence"]["fulltext"],
                **EXTERNAL_VOCAB_FIELDS,
            }
            rows.append(row)
            article_rows.append(row)

        for row in article_rows:
            if row["source"] == "human" and row["normalized_keyword"] not in suggested_aligned:
                issues.append(
                    {
                        "issue_type": "human_keyword_not_retrieved",
                        "article_id": article_id,
                        "keyword": row["keyword"],
                        "related_keyword": "",
                        "detail": "Mot-clé humain absent des suggestions Gemma alignées.",
                        "severity": "medium",
                    }
                )
            if row["source"] == "gemma" and row["text_distance"] >= distant_threshold:
                issues.append(
                    {
                        "issue_type": "distant_suggested_keyword",
                        "article_id": article_id,
                        "keyword": row["keyword"],
                        "related_keyword": "",
                        "detail": f"Distance au texte élevée ({row['text_distance']:.2f}).",
                        "severity": "medium",
                    }
                )

        issues.extend(
            detect_article_duplicate_issues(
                article_rows,
                variant_threshold=variant_threshold,
            )
        )

    issues.extend(_build_global_issues(rows))

    return {
        "meta": {
            "review_slug": review_slug,
            "source_result_prompt_version": (llm_payload.get("meta") or {}).get("prompt_version"),
            "semantic_backend_requested": semantic_backend,
            "semantic_backend_used": tfidf_scorer.active_backend,
            "tfidf_backend_requested": semantic_backend,
            "tfidf_backend_used": tfidf_scorer.active_backend,
            "embedding_backend_requested": embedding_backend,
            "embedding_backend_used": embedding_scorer.active_backend,
            "semantic_model": "",
            "embedding_model": embedding_model if embedding_scorer.active_backend == "sentence-transformers" else "",
            "variant_threshold": variant_threshold,
            "distant_threshold": distant_threshold,
        },
        "summary": summarize_diagnostic(rows, issues),
        "rows": rows,
        "issues": issues,
    }


def detect_article_duplicate_issues(rows: list[dict], *, variant_threshold: int = 88) -> list[dict]:
    issues = []
    by_normalized = defaultdict(list)
    for row in rows:
        by_normalized[row["normalized_keyword"]].append(row)

    for normalized, group in by_normalized.items():
        if len(group) <= 1:
            continue
        source_categories = sorted({item["source_category"] for item in group})
        issue_type = "duplicate_exact"
        if "general" in source_categories and "specialized" in source_categories:
            issue_type = "duplicate_general_specialized"
        issues.append(
            {
                "issue_type": issue_type,
                "article_id": group[0]["article_id"],
                "keyword": group[0]["keyword"],
                "related_keyword": ", ".join(item["keyword"] for item in group[1:]),
                "detail": f"Doublon normalisé: {normalized}",
                "severity": "high" if issue_type == "duplicate_general_specialized" else "medium",
            }
        )

    checked = set()
    comparable = [row for row in rows if row["source"] == "gemma"]
    for index, left in enumerate(comparable):
        for right in comparable[index + 1 :]:
            pair_key = tuple(sorted((left["normalized_keyword"], right["normalized_keyword"])))
            if pair_key in checked or pair_key[0] == pair_key[1]:
                continue
            checked.add(pair_key)
            similarity = _similarity(left["normalized_keyword"], right["normalized_keyword"])
            if similarity >= variant_threshold:
                issues.append(
                    {
                        "issue_type": "variant_lexical",
                        "article_id": left["article_id"],
                        "keyword": left["keyword"],
                        "related_keyword": right["keyword"],
                        "detail": f"Similarité lexicale: {similarity}",
                        "severity": "medium",
                    }
                )
    return issues


def _build_global_issues(rows: list[dict]) -> list[dict]:
    issues = []
    suggested_rows = [row for row in rows if row["source"] == "gemma"]
    by_normalized = defaultdict(list)
    for row in suggested_rows:
        by_normalized[row["normalized_keyword"]].append(row)

    human_normalized = {row["normalized_keyword"] for row in rows if row["source"] == "human"}
    for normalized, group in by_normalized.items():
        if len(group) < 20:
            continue
        if normalized in human_normalized:
            continue
        issues.append(
            {
                "issue_type": "frequent_suggested_not_human",
                "article_id": "",
                "keyword": group[0]["keyword"],
                "related_keyword": "",
                "detail": f"Suggestion fréquente absente du vocabulaire humain: {len(group)} articles.",
                "severity": "low",
            }
        )
    return issues


def summarize_diagnostic(rows: list[dict], issues: list[dict]) -> dict:
    source_counts = Counter(row["source_category"] for row in rows)
    type_counts = Counter(row["keyword_type"] for row in rows)
    issue_counts = Counter(issue["issue_type"] for issue in issues)
    suggested_rows = [row for row in rows if row["source"] == "gemma"]

    return {
        "row_count": len(rows),
        "article_count": len({row["article_id"] for row in rows}),
        "source_counts": dict(sorted(source_counts.items())),
        "keyword_type_counts": dict(sorted(type_counts.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
        "suggested_keyword_count": len(suggested_rows),
        "distant_suggested_keyword_count": sum(1 for row in suggested_rows if row["text_distance"] >= 0.7),
        "mean_lexical_score": mean(row["lexical_score"] for row in rows) if rows else 0.0,
        "mean_structural_score": mean(row["structural_score"] for row in rows) if rows else 0.0,
        **{
            f"mean_{column}": mean(row[column] for row in rows) if rows else 0.0
            for column in STRUCTURAL_SCORE_COLUMNS.values()
        },
        "mean_tfidf_similarity_score": mean(row["tfidf_similarity_score"] for row in rows) if rows else 0.0,
        "mean_embedding_similarity_score": mean(row["embedding_similarity_score"] for row in rows) if rows else 0.0,
        "mean_semantic_score": mean(row["tfidf_similarity_score"] for row in rows) if rows else 0.0,
        "mean_text_distance": mean(row["text_distance"] for row in rows) if rows else 0.0,
    }


def write_diagnostic_outputs(payload: dict, output_dir: Path, *, review_slug: str = "terrain") -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / f"{review_slug}_bahia_diagnostic_v5.json",
        "summary": output_dir / f"{review_slug}_bahia_diagnostic_summary.json",
        "keywords_csv": output_dir / f"{review_slug}_bahia_diagnostic_keywords.csv",
        "issues_csv": output_dir / f"{review_slug}_bahia_diagnostic_issues.csv",
    }
    dump_json(paths["json"], payload)
    dump_json(paths["summary"], {"meta": payload["meta"], "summary": payload["summary"]})
    dump_csv(paths["keywords_csv"], payload["rows"])
    dump_csv(paths["issues_csv"], payload["issues"])
    return paths
