from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from openedition_scraper.db.mongo import MongoBackend


APP_TITLE = "OpenEdition Keyword Explorer"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
V5_GENERAL_SPECIALIZED_RESULT_PATH = (
    "files/terrain/resultats/selected/llm/terrain_gemma4_v5_general_specialized_8p20k_full_dataset.json"
)
BAHIA_DIAGNOSTIC_SUMMARY_PATH = "files/terrain/resultats/bahia/diagnostic/terrain_bahia_diagnostic_summary.json"
BAHIA_DIAGNOSTIC_KEYWORDS_PATH = "files/terrain/resultats/bahia/diagnostic/terrain_bahia_diagnostic_keywords.csv"
BAHIA_DIAGNOSTIC_ISSUES_PATH = "files/terrain/resultats/bahia/diagnostic/terrain_bahia_diagnostic_issues.csv"
BAHIA_GEMMA_CLUSTER_DIR = "files/terrain/resultats/bahia/clustering/gemma"
BAHIA_HUMAN_CLUSTER_DIR = "files/terrain/resultats/bahia/clustering/human"
BAHIA_COOCCURRENCE_DIR = "files/terrain/resultats/bahia/graphs/cooccurrence"
BAHIA_KMEANS_DISTANCE_DIR = "files/terrain/resultats/bahia/graphs/kmeans_distance"

BAHIA_SCORE_GUIDE = [
    {
        "score": "lexical_score",
        "definition": "Direct presence of the keyword in the article text.",
        "reading": "High = the keyword is explicitly present.",
    },
    {
        "score": "structural_score",
        "definition": "Legacy aggregate score: best structural signal across zones.",
        "reading": "Useful as a summary; zone-level scores are more precise.",
    },
    {
        "score": "structural_score_title, abstract, introduction...",
        "definition": "Detailed structural score for each informative zone.",
        "reading": "Shows where the keyword is actually supported.",
    },
    {
        "score": "tfidf_similarity_score",
        "definition": "TF-IDF proximity between the keyword and article zones.",
        "reading": "High = close to the article's lexical forms.",
    },
    {
        "score": "embedding_similarity_score",
        "definition": "Multilingual embedding proximity, enabled with sentence-transformers/KeyBERT.",
        "reading": "High = conceptually close, even without exact wording.",
    },
    {
        "score": "text_distance",
        "definition": "Distance between the keyword and the article text.",
        "reading": "High = keyword should be reviewed first.",
    },
]

BAHIA_TYPE_GUIDE = {
    "extractif": "term strongly present in the text or in a high-value zone",
    "reformulatif": "term close to the text without necessarily being copied verbatim",
    "theorique": "broad category used to position the article conceptually",
    "strategique": "indexing-oriented term, often close to the controlled vocabulary",
    "a_verifier": "term distant from the text or insufficiently supported",
}

BAHIA_TYPE_LABELS = {
    "extractif": "extractive",
    "reformulatif": "rephrased",
    "theorique": "theoretical",
    "strategique": "strategic",
    "a_verifier": "to review",
}

BAHIA_SOURCE_LABELS = {
    "human": "human keywords",
    "general": "Gemma general keywords",
    "specialized": "Gemma specialized keywords",
}

BAHIA_ISSUE_GUIDE = {
    "distant_suggested_keyword": "Gemma suggestion distant from the article text",
    "human_keyword_not_retrieved": "human keyword not recovered by Gemma",
    "duplicate_exact": "same normalized keyword repeated",
    "duplicate_general_specialized": "same keyword appears as both general and specialized",
    "variant_lexical": "near-duplicate lexical forms to merge or review",
    "frequent_suggested_not_human": "frequent Gemma suggestion absent from the human vocabulary",
}

CLUSTER_INTERPRETATION_TRANSLATIONS = {
    "fortement ancrés titre/résumé": "strongly anchored in title/abstract",
    "à vérifier: éloignés du texte": "review first: distant from text",
    "profil mixte à examiner": "mixed profile to inspect",
    "ancrés surtout dans le texte intégral": "mostly anchored in full text",
    "catégories générales fréquentes": "frequent general categories",
    "humain fortement ancré dans le titre": "human keywords strongly anchored in title",
    "humain éloigné du texte à relire": "human keywords distant from text to review",
    "humain profil mixte à examiner": "human mixed profile to inspect",
    "humain générique ou très fréquent": "human generic or very frequent keywords",
    "humain fortement ancré dans le résumé": "human keywords strongly anchored in abstract",
}

METHOD_RESULT_RUNS = [
    {
        "step": 1,
        "method": "Simple",
        "input": "title + subtitle + abstract",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/nlp/simple/terrain_simple_tsa_full_dataset.json",
        "status": "rerun",
    },
    {
        "step": 2,
        "method": "TF-IDF",
        "input": "title + subtitle + abstract",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/nlp/tfidf/terrain_tfidf_tsa_full_dataset.json",
        "status": "rerun",
    },
    {
        "step": 3,
        "method": "TF-IDF V2",
        "input": "title + subtitle + abstract + 8 paragraphs",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/nlp/tfidf/terrain_tfidf_tsa_fulltext_8p_full_dataset.json",
        "status": "rerun",
    },
    {
        "step": 4,
        "method": "KeyBERT",
        "input": "title + subtitle + abstract",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/nlp/keybert/terrain_keybert_tsa_full_dataset.json",
        "status": "rerun",
    },
    {
        "step": 5,
        "method": "KeyBERT fulltext",
        "input": "full text only",
        "scope": "full dataset",
        "path": "files/terrain/resultats/archive/nlp/keybert/terrain_keybert_fulltext_all_legacy.json",
        "status": "legacy",
    },
    {
        "step": 6,
        "method": "Gemma 4 without vocabulary",
        "input": "wide 60k context",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_full_database_60k_no_vocab_full_dataset.json",
        "status": "rerun",
    },
    {
        "step": 7,
        "method": "Gemma 4 V4 vocabulary",
        "input": "wide 60k context + controlled vocabulary",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_v4_vocab_60k_full_dataset.json",
        "status": "rerun",
    },
    {
        "step": 8,
        "method": "Gemma 4 8p/20k",
        "input": "8 paragraphs + 20k characters",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_best_8p20k_full_dataset.json",
        "status": "rerun",
    },
    {
        "step": 9,
        "method": "Gemma 4 title + abstract",
        "input": "title + abstract only",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_title_abstract_full_dataset.json",
        "status": "comparison test",
    },
    {
        "step": 10,
        "method": "Gemma 4 V5 general/specialized",
        "input": "8 paragraphs + 20k, 5 general + 5 specialized",
        "scope": "full dataset",
        "path": V5_GENERAL_SPECIALIZED_RESULT_PATH,
        "status": "new test",
    },
]

CONTEXT_COMPARISON_RUNS = [
    {
        "label": "Title + abstract (full dataset)",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_title_abstract_full_dataset.json",
    },
    {
        "label": "8 paragraphs + 20k (full dataset)",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_best_8p20k_full_dataset.json",
    },
    {
        "label": "5 general + 5 specialized (full dataset)",
        "path": V5_GENERAL_SPECIALIZED_RESULT_PATH,
    },
    {
        "label": "Title + abstract",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_title_abstract_100.json",
    },
    {
        "label": "Title + subtitle + abstract",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_tsa_100.json",
    },
    {
        "label": "8 paragraphs + 20k",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_8p20k_100.json",
    },
    {
        "label": "Full text only",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_fulltext_100.json",
    },
]

PACTOLS_CANDIDATE_TEST_RUNS = [
    {
        "label": "PACTOLS strict - 30 candidates",
        "candidate_count": 30,
        "path": "files/terrain/resultats/archive/tests/pactols_candidates_100/llm/"
        "terrain_gemma4_pactols_strict_candidates30_8p20k_100_full_output.json",
    },
    {
        "label": "PACTOLS strict - 60 candidates",
        "candidate_count": 60,
        "path": "files/terrain/resultats/archive/tests/pactols_candidates_100/llm/"
        "terrain_gemma4_pactols_strict_candidates60_8p20k_100_full_output.json",
    },
]

GEMMA_EXAMPLE_RUNS = [
    {
        "label": "Gemma 4 no vocabulary - 60k full text",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_full_database_60k_no_vocab_full_dataset.json",
    },
    {
        "label": "Gemma 4 V4 controlled vocabulary - 60k full text",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_v4_vocab_60k_full_dataset.json",
    },
    {
        "label": "Gemma 4 best context - 8 paragraphs / 20k",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_best_8p20k_full_dataset.json",
    },
    {
        "label": "Gemma 4 title + abstract",
        "scope": "full dataset",
        "path": "files/terrain/resultats/selected/llm/terrain_gemma4_title_abstract_full_dataset.json",
    },
    {
        "label": "Gemma 4 V5 general/specialized",
        "scope": "full dataset",
        "path": V5_GENERAL_SPECIALIZED_RESULT_PATH,
    },
    {
        "label": "Gemma 4 context test - title + abstract",
        "scope": "100 articles",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_title_abstract_100.json",
    },
    {
        "label": "Gemma 4 context test - title + subtitle + abstract",
        "scope": "100 articles",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_tsa_100.json",
    },
    {
        "label": "Gemma 4 context test - 8 paragraphs / 20k",
        "scope": "100 articles",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_8p20k_100.json",
    },
    {
        "label": "Gemma 4 context test - full text only",
        "scope": "100 articles",
        "path": "files/terrain/resultats/selected/llm/context_tests/terrain_gemma4_context_fulltext_100.json",
    },
    {
        "label": "Gemma 4 PACTOLS strict - 30 candidates",
        "scope": "100 articles",
        "path": "files/terrain/resultats/archive/tests/pactols_candidates_100/llm/"
        "terrain_gemma4_pactols_strict_candidates30_8p20k_100_full_output.json",
    },
    {
        "label": "Gemma 4 PACTOLS strict - 60 candidates",
        "scope": "100 articles",
        "path": "files/terrain/resultats/archive/tests/pactols_candidates_100/llm/"
        "terrain_gemma4_pactols_strict_candidates60_8p20k_100_full_output.json",
    },
]


def main():
    from streamlit.web.cli import main as streamlit_main

    app_path = Path(__file__).resolve()
    sys.argv = ["streamlit", "run", str(app_path), *sys.argv[1:]]
    raise SystemExit(streamlit_main())


def build_article_match(review_slugs: Iterable[str], year_range: tuple[int, int] | None):
    match = {}
    review_slugs = list(review_slugs)
    if review_slugs:
        match["review_slug"] = {"$in": review_slugs}
    if year_range is not None:
        match["journal.year"] = {"$gte": int(year_range[0]), "$lte": int(year_range[1])}
    return match


@st.cache_resource(show_spinner=False)
def get_backend():
    backend = MongoBackend()
    backend.ping()
    return backend


def get_db():
    return get_backend().db


def format_multilingual_value(value):
    if isinstance(value, dict):
        for key in ("fr", "en", "es"):
            if value.get(key):
                return value[key]
        for item in value.values():
            if item:
                return item
        return ""
    return value or ""


def format_score(value):
    if value is None or pd.isna(value):
        return ""
    return f"{value:.4f}"


def format_int(value):
    if value is None or pd.isna(value):
        return ""
    return f"{int(value):,}".replace(",", " ")


def extract_result_summary(payload):
    summary = payload.get("summary", {})
    strict = summary.get("strict") or summary
    relaxed = summary.get("relaxed") or {}
    return {
        "articles": strict.get("article_count") or summary.get("article_count"),
        "articles_with_reference_keywords": strict.get("articles_with_reference_keywords")
        or summary.get("articles_with_reference_keywords"),
        "articles_with_matches": strict.get("articles_with_matches") or summary.get("articles_with_matches"),
        "total_matched_keywords": strict.get("total_matched_keywords") or summary.get("total_matched_keywords"),
        "mean_precision": strict.get("mean_precision") or summary.get("mean_precision"),
        "mean_recall": strict.get("mean_recall") or summary.get("mean_recall"),
        "mean_f1": strict.get("mean_f1") or summary.get("mean_f1"),
        "relaxed_mean_f1": relaxed.get("mean_f1") or summary.get("relaxed_mean_f1"),
    }


def load_result_payload(relative_path):
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_csv_payload(relative_path):
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def read_text_asset(relative_path: str) -> str:
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def render_svg_asset(relative_path: str, *, height: int = 620):
    svg = read_text_asset(relative_path)
    if not svg:
        st.info(f"Missing graphic: `{relative_path}`")
        return
    components.html(svg, height=height, scrolling=True)


def render_html_asset(relative_path: str, *, height: int = 780):
    html = read_text_asset(relative_path)
    if not html:
        st.info(f"Missing dashboard: `{relative_path}`")
        return
    components.html(html, height=height, scrolling=True)


@st.cache_data(show_spinner=False)
def load_method_result_rows():
    rows = []
    for item in METHOD_RESULT_RUNS:
        payload = load_result_payload(item["path"])
        if payload is None:
            rows.append(
                {
                    "order": item["step"],
                    "method": item["method"],
                    "input": item["input"],
                    "scope": item["scope"],
                    "status": "missing",
                    "articles": None,
                    "articles with matches": None,
                    "matched keywords": None,
                    "F1 strict": None,
                    "F1 relaxed": None,
                }
            )
            continue

        result = extract_result_summary(payload)
        rows.append(
            {
                "order": item["step"],
                "method": item["method"],
                "input": item["input"],
                "scope": item["scope"],
                "status": item["status"],
                "articles": result["articles"],
                "articles with matches": result["articles_with_matches"],
                "matched keywords": result["total_matched_keywords"],
                "F1 strict": result["mean_f1"],
                "F1 relaxed": result["relaxed_mean_f1"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_context_comparison_rows():
    rows = []
    for item in CONTEXT_COMPARISON_RUNS:
        payload = load_result_payload(item["path"])
        if payload is None:
            continue
        result = extract_result_summary(payload)
        rows.append(
            {
                "configuration": item["label"],
                "articles": result["articles"],
                "articles with matches": result["articles_with_matches"],
                "matched keywords": result["total_matched_keywords"],
                "F1 strict": result["mean_f1"],
                "F1 relaxed": result["relaxed_mean_f1"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_pactols_candidate_test_rows():
    rows = []
    for item in PACTOLS_CANDIDATE_TEST_RUNS:
        payload = load_result_payload(item["path"])
        if payload is None:
            continue
        summary = payload.get("summary", {})
        strict = summary.get("strict") or {}
        relaxed = summary.get("relaxed") or {}
        pipeline = summary.get("pipeline") or {}
        rows.append(
            {
                "configuration": item["label"],
                "candidate count": item["candidate_count"],
                "articles": strict.get("article_count"),
                "articles with references": strict.get("articles_with_reference_keywords"),
                "strict articles with matches": strict.get("articles_with_matches"),
                "relaxed articles with matches": relaxed.get("articles_with_matches"),
                "predicted keywords": strict.get("total_predicted_keywords"),
                "strict matched keywords": strict.get("total_matched_keywords"),
                "relaxed matched keywords": relaxed.get("total_matched_keywords"),
                "strict precision": strict.get("mean_precision"),
                "strict recall": strict.get("mean_recall"),
                "strict F1": strict.get("mean_f1"),
                "relaxed F1": relaxed.get("mean_f1"),
                "raw alignment rate": pipeline.get("controlled_alignment_rate"),
                "final PACTOLS share": pipeline.get("final_aligned_share"),
                "noise reduction": pipeline.get("noise_reduction_rate"),
                "raw keywords": pipeline.get("raw_keyword_total"),
                "file": item["path"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_pactols_candidate_test_payload(relative_path: str):
    return load_result_payload(relative_path) or {}


def build_pactols_candidate_article_options(payload: dict) -> list[tuple[str, int]]:
    options = []
    for index, result in enumerate(payload.get("results", [])):
        article_id = result.get("article_id") or ""
        title = result.get("title") or "Untitled article"
        options.append((f"{article_id} - {title}", index))
    return options


def extract_gemma_keywords(result: dict) -> dict:
    llm_response = result.get("llm_response") or {}
    general = llm_response.get("general_keywords") or []
    specialized = llm_response.get("specialized_keywords") or []
    final = (
        result.get("final_keywords")
        or result.get("predicted_keywords")
        or llm_response.get("keywords")
        or general + specialized
    )
    return {
        "general": [str(item) for item in general if item],
        "specialized": [str(item) for item in specialized if item],
        "final": [str(item) for item in final if item],
    }


def extract_gemma_matches(result: dict) -> dict:
    strict = result.get("comparison_strict") or result.get("comparison") or {}
    relaxed = result.get("comparison_relaxed") or {}
    strict_matches = strict.get("matched") or []
    relaxed_matches = relaxed.get("matched") or []
    return {
        "strict": [str(item) for item in strict_matches if item],
        "relaxed": [str(item) for item in relaxed_matches if item],
        "strict_count": int(strict.get("matched_count") or len(strict_matches)),
        "relaxed_count": int(relaxed.get("matched_count") or len(relaxed_matches)),
        "strict_f1": strict.get("f1"),
        "relaxed_f1": relaxed.get("f1"),
    }


@st.cache_data(show_spinner=False)
def load_terrain_article_links():
    path = PROJECT_ROOT / "files/terrain/dataset/articles.json"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        articles = json.load(handle)
    return {
        str(article.get("article_id") or article.get("id")): article.get("url") or ""
        for article in articles
    }


@st.cache_data(show_spinner=False)
def load_gemma_example_summary_rows():
    rows = []
    for item in GEMMA_EXAMPLE_RUNS:
        payload = load_result_payload(item["path"])
        if payload is None:
            continue
        summary = extract_result_summary(payload)
        meta = payload.get("meta") or {}
        rows.append(
            {
                "run": item["label"],
                "scope": item["scope"],
                "articles": summary["articles"],
                "articles with matches": summary["articles_with_matches"],
                "matched keywords": summary["total_matched_keywords"],
                "F1 strict": summary["mean_f1"],
                "F1 relaxed": summary["relaxed_mean_f1"],
                "input mode": meta.get("input_mode"),
                "controlled vocabulary": meta.get("controlled_vocabulary"),
                "candidate count": meta.get("controlled_vocabulary_candidate_count"),
                "file": item["path"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_gemma_example_rows(relative_path: str):
    payload = load_result_payload(relative_path)
    if payload is None:
        return pd.DataFrame()

    article_links = load_terrain_article_links()
    rows = []
    for index, result in enumerate(payload.get("results", [])):
        reference_keywords = result.get("reference_keywords") or []
        keywords = extract_gemma_keywords(result)
        matches = extract_gemma_matches(result)
        article_id = result.get("article_id")
        article_link = article_links.get(str(article_id), "")
        rows.append(
            {
                "index": index,
                "article_id": article_id,
                "title": result.get("title") or "",
                "article link": article_link,
                "reference keywords": ", ".join(reference_keywords),
                "Gemma final keywords": ", ".join(keywords["final"]),
                "Gemma general keywords": ", ".join(keywords["general"]),
                "Gemma specialized keywords": ", ".join(keywords["specialized"]),
                "strict matches": ", ".join(matches["strict"]),
                "relaxed matches": ", ".join(matches["relaxed"]),
                "strict match count": matches["strict_count"],
                "relaxed match count": matches["relaxed_count"],
                "strict F1": matches["strict_f1"],
                "relaxed F1": matches["relaxed_f1"],
                "reference count": len(reference_keywords),
                "final keyword count": len(keywords["final"]),
                "has prompt": bool(result.get("prompt")),
                "has PACTOLS candidates": bool(result.get("controlled_vocabulary_candidates")),
            }
        )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(
            ["strict match count", "relaxed match count", "reference count"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
    return frame


@st.cache_data(show_spinner=False)
def load_gemma_result_detail(relative_path: str, result_index: int):
    payload = load_result_payload(relative_path)
    if payload is None:
        return {}
    results = payload.get("results", [])
    if result_index < 0 or result_index >= len(results):
        return {}
    return results[result_index]


@st.cache_data(show_spinner=False)
def load_v5_general_specialized_rows():
    payload = load_result_payload(V5_GENERAL_SPECIALIZED_RESULT_PATH)
    if payload is None:
        return pd.DataFrame()

    rows = []
    for result in payload.get("results", []):
        llm_response = result.get("llm_response") or {}
        general_keywords = llm_response.get("general_keywords") or []
        specialized_keywords = llm_response.get("specialized_keywords") or []
        final_keywords = llm_response.get("keywords") or []
        selection_explanation = format_selection_explanation(llm_response)
        reference_keywords = result.get("reference_keywords") or []
        matched_keywords = (result.get("comparison") or {}).get("matched") or []

        rows.append(
            {
                "article_id": result.get("article_id"),
                "review": result.get("review_slug"),
                "language": result.get("lang"),
                "title": result.get("title"),
                "general keywords": ", ".join(general_keywords),
                "specialized keywords": ", ".join(specialized_keywords),
                "selected keywords": ", ".join(final_keywords),
                "selection explanation": selection_explanation,
                "reference keywords": ", ".join(reference_keywords),
                "matches": ", ".join(matched_keywords),
                "match count": len(matched_keywords),
                "general count": len(general_keywords),
                "specialized count": len(specialized_keywords),
            }
        )

    return pd.DataFrame(rows)


def format_selection_explanation(llm_response: dict) -> str:
    explanation = llm_response.get("selection_explanation")
    if isinstance(explanation, str):
        return explanation.strip()
    if not isinstance(explanation, dict):
        return ""

    parts = []
    labels = {
        "general_keywords": "General",
        "specialized_keywords": "Specialized",
        "selection_method": "Method",
    }
    for key, label in labels.items():
        value = explanation.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(f"{label}: {value.strip()}")
    return " | ".join(parts)


@st.cache_data(show_spinner=False)
def load_v5_general_specialized_top_keywords():
    payload = load_result_payload(V5_GENERAL_SPECIALIZED_RESULT_PATH)
    if payload is None:
        return pd.DataFrame(), pd.DataFrame()

    general_counts = {}
    specialized_counts = {}
    for result in payload.get("results", []):
        llm_response = result.get("llm_response") or {}
        for keyword in llm_response.get("general_keywords") or []:
            keyword = keyword.strip()
            if keyword:
                general_counts[keyword] = general_counts.get(keyword, 0) + 1
        for keyword in llm_response.get("specialized_keywords") or []:
            keyword = keyword.strip()
            if keyword:
                specialized_counts[keyword] = specialized_counts.get(keyword, 0) + 1

    general_frame = pd.DataFrame(
        [{"general keyword": keyword, "articles": count} for keyword, count in general_counts.items()]
    )
    specialized_frame = pd.DataFrame(
        [{"specialized keyword": keyword, "articles": count} for keyword, count in specialized_counts.items()]
    )

    if not general_frame.empty:
        general_frame = general_frame.sort_values(["articles", "general keyword"], ascending=[False, True])
    if not specialized_frame.empty:
        specialized_frame = specialized_frame.sort_values(["articles", "specialized keyword"], ascending=[False, True])

    return general_frame.reset_index(drop=True), specialized_frame.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_bahia_diagnostic_summary():
    payload = load_result_payload(BAHIA_DIAGNOSTIC_SUMMARY_PATH)
    return payload or {}


@st.cache_data(show_spinner=False)
def load_bahia_diagnostic_keywords():
    frame = load_csv_payload(BAHIA_DIAGNOSTIC_KEYWORDS_PATH)
    numeric_columns = [
        "lexical_score",
        "structural_score",
        "structural_score_title",
        "structural_score_subtitle",
        "structural_score_abstract",
        "structural_score_introduction",
        "structural_score_conclusion",
        "structural_score_fulltext",
        "tfidf_similarity_score",
        "embedding_similarity_score",
        "semantic_score",
        "text_distance",
        "global_frequency",
    ]
    for column in numeric_columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


@st.cache_data(show_spinner=False)
def load_bahia_diagnostic_issues():
    return load_csv_payload(BAHIA_DIAGNOSTIC_ISSUES_PATH)


@st.cache_data(show_spinner=False)
def load_bahia_cluster_frame(relative_path: str):
    frame = load_csv_payload(relative_path)
    numeric_columns = [
        "k",
        "cluster",
        "rows",
        "generic_rate",
        "matched_human_rate",
        "lexical_score",
        "structural_score_title",
        "structural_score_subtitle",
        "structural_score_abstract",
        "structural_score_introduction",
        "structural_score_conclusion",
        "structural_score_fulltext",
        "tfidf_similarity_score",
        "embedding_similarity_score",
        "text_distance",
        "global_frequency",
        "log_global_frequency",
        "pca_x",
        "pca_y",
        "silhouette",
        "inertia",
    ]
    for column in numeric_columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


@st.cache_data(show_spinner=False)
def load_bahia_cooccurrence_frame(relative_path: str):
    frame = load_csv_payload(relative_path)
    numeric_columns = [
        "article_count",
        "cluster",
        "degree",
        "filtered_edge_count",
        "kmeans_distance",
        "kmeans_distance_to_centroid",
        "kmeans_graph_degree",
        "kmeans_graph_weighted_degree",
        "node_count",
        "row_count",
        "source_article_count",
        "target_article_count",
        "visual_edge_count",
        "visual_node_count",
        "Weight",
        "weighted_degree",
        "weight",
    ]
    for column in numeric_columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def build_bahia_scores_by_source(keywords: pd.DataFrame) -> pd.DataFrame:
    if keywords.empty or "source_category" not in keywords.columns:
        return pd.DataFrame()

    frame = keywords.copy()
    if "tfidf_similarity_score" not in frame and "semantic_score" in frame:
        frame["tfidf_similarity_score"] = frame["semantic_score"]
    if "embedding_similarity_score" not in frame:
        frame["embedding_similarity_score"] = 0.0

    score_columns = [
        "lexical_score",
        "structural_score_title",
        "structural_score_subtitle",
        "structural_score_abstract",
        "structural_score_introduction",
        "structural_score_conclusion",
        "structural_score_fulltext",
        "tfidf_similarity_score",
        "embedding_similarity_score",
        "text_distance",
    ]
    available_score_columns = [column for column in score_columns if column in frame]
    if not available_score_columns:
        return pd.DataFrame()

    scores = (
        frame.groupby("source_category")[available_score_columns]
        .mean()
        .round(3)
        .reset_index()
        .rename(
            columns={
                "source_category": "source",
                "lexical_score": "lexical score",
                "structural_score_title": "title structure",
                "structural_score_subtitle": "subtitle structure",
                "structural_score_abstract": "abstract structure",
                "structural_score_introduction": "structure introduction",
                "structural_score_conclusion": "structure conclusion",
                "structural_score_fulltext": "fulltext structure",
                "tfidf_similarity_score": "TF-IDF similarity",
                "embedding_similarity_score": "embedding similarity",
                "text_distance": "text distance",
            }
        )
    )
    scores["source"] = scores["source"].map(lambda value: BAHIA_SOURCE_LABELS.get(value, value))
    return scores


def render_bahia_score_comments(meta: dict):
    st.markdown("**How To Read The Metrics**")
    st.caption(
        "Scores range from `0` to `1`. For lexical, structural, TF-IDF and embedding metrics, higher means better support. "
        "For `text_distance`, higher means higher review priority."
    )
    st.dataframe(pd.DataFrame(BAHIA_SCORE_GUIDE), width="stretch", hide_index=True)

    with st.expander("Formulas And Thresholds"):
        st.markdown(
            f"""
            - `lexical_score`: exact keyword presence, or partial token overlap.
            - `structural_score_*`: `zone lexical score × zone weight`.
            - Zone weights: title `1.00`, subtitle/abstract `0.90`, introduction/conclusion `0.75`, full text `0.45`.
            - `tfidf_similarity_score`: TF-IDF proximity between the keyword and article zones.
            - `embedding_similarity_score`: embedding proximity when the option is enabled.
            - `text_distance`: `1 - max(aggregate structural score, TF-IDF similarity, embedding similarity)`.
            - Alert threshold: `text_distance >= {meta.get("distant_threshold", 0.7)}`.
            """
        )


def render_bahia_scores_interpretation(scores: pd.DataFrame):
    if scores.empty:
        return

    st.markdown("**Mean Metrics By Source**")
    st.caption(
        "This table compares how human, general Gemma and specialized Gemma keywords are supported by the article text."
    )
    st.dataframe(scores, width="stretch", hide_index=True)

    closest = scores.sort_values("text distance", ascending=True).iloc[0]
    lexical = scores.sort_values("lexical score", ascending=False).iloc[0]
    st.info(
        f"Quick reading: `{closest['source']}` is closest to the text "
        f"(mean distance `{closest['text distance']:.3f}`). "
        f"`{lexical['source']}` has the best lexical score (`{lexical['lexical score']:.3f}`)."
    )


def render_bahia_type_comments(type_counts: dict):
    if not type_counts:
        return

    rows = [
        {
            "type": BAHIA_TYPE_LABELS.get(key, key),
            "keywords": value,
            "comment": BAHIA_TYPE_GUIDE.get(key, ""),
        }
        for key, value in type_counts.items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_bahia_issue_comments(issue_counts: dict):
    if not issue_counts:
        return

    rows = [
        {
            "issue": key,
            "occurrences": value,
            "comment": BAHIA_ISSUE_GUIDE.get(key, ""),
        }
        for key, value in issue_counts.items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def build_bahia_cluster_model_summary(label: str, summary: dict, model_selection: pd.DataFrame) -> dict:
    selected_k = summary.get("selected_k")
    best_silhouette = None
    best_k = selected_k
    if not model_selection.empty and "silhouette" in model_selection:
        ranked = model_selection.dropna(subset=["silhouette"]).sort_values("silhouette", ascending=False)
        if not ranked.empty:
            best_row = ranked.iloc[0]
            best_k = int(best_row["k"]) if pd.notna(best_row.get("k")) else best_k
            best_silhouette = best_row["silhouette"]

    pca_variance = summary.get("pca_explained_variance_ratio") or []
    pca_2d = sum(pca_variance[:2]) if pca_variance else None
    return {
        "source": label,
        "keyword rows": summary.get("input_rows"),
        "selected k": selected_k or best_k,
        "best k by silhouette": best_k,
        "best silhouette": best_silhouette,
        "2D PCA variance": pca_2d,
    }


def prepare_cluster_profile_display(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame

    display = frame.copy()
    if "interpretation" in display:
        display["interpretation"] = display["interpretation"].map(
            lambda value: CLUSTER_INTERPRETATION_TRANSLATIONS.get(str(value), value)
        )
    return display.rename(
        columns={
            "rows": "keyword rows",
            "generic_rate": "generic rate",
            "matched_human_rate": "matched human rate",
            "lexical_score": "lexical score",
            "structural_score_title": "title structure",
            "structural_score_subtitle": "subtitle structure",
            "structural_score_abstract": "abstract structure",
            "structural_score_introduction": "introduction structure",
            "structural_score_conclusion": "conclusion structure",
            "structural_score_fulltext": "fulltext structure",
            "tfidf_similarity_score": "TF-IDF similarity",
            "embedding_similarity_score": "embedding similarity",
            "text_distance": "text distance",
            "log_global_frequency": "log frequency",
            "matched_human_keyword": "matched human keyword rate",
            "is_generic_candidate": "generic candidate rate",
            "a_verifier": "to review rate",
            "extractif": "extractive rate",
            "reformulatif": "rephrased rate",
            "strategique": "strategic rate",
            "theorique": "theoretical rate",
        }
    )


def render_cluster_model_metrics(summary: dict, model_selection: pd.DataFrame):
    model_summary = build_bahia_cluster_model_summary("", summary, model_selection)
    cols = st.columns(4)
    cols[0].metric("Keyword rows", format_int(model_summary["keyword rows"]))
    cols[1].metric("Selected k", format_int(model_summary["selected k"]))
    cols[2].metric("Best silhouette", format_score(model_summary["best silhouette"]))
    cols[3].metric("2D PCA variance", format_score(model_summary["2D PCA variance"]))


def render_cluster_tab(
    *,
    title: str,
    summary: dict,
    model_selection: pd.DataFrame,
    profiles: pd.DataFrame,
    examples: pd.DataFrame,
    scatter_svg: str,
    sizes_svg: str,
    heatmap_svg: str,
    dashboard_html: str,
):
    if not summary and model_selection.empty and profiles.empty:
        st.info("No clustering output is available yet.")
        return

    st.subheader(title)
    st.caption(
        "Clusters are built from diagnostic metrics, not directly from raw text. "
        "Each point is a keyword occurrence described by lexical, structural, TF-IDF, frequency and distance features."
    )
    render_cluster_model_metrics(summary, model_selection)

    st.markdown("**Model Selection**")
    st.caption("Silhouette is better when it is higher. Inertia is useful for compactness, but always decreases when k grows.")
    if model_selection.empty:
        st.info("Model selection table is missing.")
    else:
        st.dataframe(model_selection, width="stretch", hide_index=True)
        if "k" in model_selection:
            chart_frame = model_selection.set_index("k")
            col_silhouette, col_inertia = st.columns([1, 1])
            with col_silhouette:
                if "silhouette" in chart_frame:
                    st.line_chart(chart_frame[["silhouette"]])
            with col_inertia:
                if "inertia" in chart_frame:
                    st.line_chart(chart_frame[["inertia"]])

    map_tab, size_tab, heatmap_tab, table_tab = st.tabs(
        ["2D Map", "Cluster Sizes", "Metric Heatmap", "Tables"]
    )
    with map_tab:
        st.markdown("**2D PCA Map**")
        st.caption(
            "The map compresses all metrics into two visual axes. Points close together have similar metric profiles; "
            "colors indicate the KMeans cluster."
        )
        render_svg_asset(scatter_svg, height=760)
    with size_tab:
        st.markdown("**Cluster Sizes**")
        st.caption("Large clusters describe dominant indexing profiles. Small clusters often reveal specific or atypical behavior.")
        render_svg_asset(sizes_svg, height=560)
    with heatmap_tab:
        st.markdown("**Cluster Metric Profile**")
        st.caption(
            "The heatmap shows the average metric values by cluster. It is the quickest view for naming each cluster."
        )
        render_svg_asset(heatmap_svg, height=680)
    with table_tab:
        st.markdown("**Cluster Profiles**")
        if profiles.empty:
            st.info("Cluster profile table is missing.")
        else:
            st.dataframe(prepare_cluster_profile_display(profiles), width="stretch", hide_index=True)

        st.markdown("**Representative Keywords**")
        if examples.empty:
            st.info("Cluster examples table is missing.")
        else:
            st.dataframe(examples, width="stretch", hide_index=True)

        with st.expander("Open generated HTML dashboard"):
            render_html_asset(dashboard_html, height=850)


def render_cooccurrence_network(
    *,
    title: str,
    source_key: str,
    summary: dict,
):
    source_summary = (summary.get("summaries") or {}).get(source_key, {})
    if not source_summary:
        st.info("No co-occurrence network is available yet.")
        return

    nodes = load_bahia_cooccurrence_frame(f"{BAHIA_COOCCURRENCE_DIR}/{source_key}_cooccurrence_nodes.csv")
    edges = load_bahia_cooccurrence_frame(f"{BAHIA_COOCCURRENCE_DIR}/{source_key}_cooccurrence_edges.csv")

    st.markdown(f"**{title}**")
    cols = st.columns(5)
    cols[0].metric("Articles", format_int(source_summary.get("article_count")))
    cols[1].metric("Nodes", format_int(source_summary.get("node_count")))
    cols[2].metric("Edges", format_int(source_summary.get("edge_count")))
    cols[3].metric("Filtered edges", format_int(source_summary.get("filtered_edge_count")))
    cols[4].metric("Visual nodes", format_int(source_summary.get("visual_node_count")))

    st.caption(
        "Two keywords are connected when they appear in the same article. "
        "Node size represents article frequency; edge width represents co-occurrence frequency."
    )
    render_svg_asset(f"{BAHIA_COOCCURRENCE_DIR}/{source_key}_cooccurrence_graph.svg", height=760)

    col_nodes, col_edges = st.columns([1, 1])
    with col_nodes:
        st.markdown("**Top Nodes**")
        if nodes.empty:
            st.info("Node table is missing.")
        else:
            node_columns = [
                "keyword",
                "article_count",
                "weighted_degree",
                "degree",
                "source_categories",
                "keyword_types",
            ]
            st.dataframe(nodes[[column for column in node_columns if column in nodes]].head(25), width="stretch", hide_index=True)
    with col_edges:
        st.markdown("**Top Co-occurrences**")
        if edges.empty:
            st.info("Edge table is missing.")
        else:
            edge_columns = ["source_keyword", "target_keyword", "weight", "source_article_count", "target_article_count"]
            st.dataframe(edges[[column for column in edge_columns if column in edges]].head(25), width="stretch", hide_index=True)

    with st.expander("Open generated HTML graph"):
        render_html_asset(f"{BAHIA_COOCCURRENCE_DIR}/{source_key}_cooccurrence_graph.html", height=850)


def render_bahia_cooccurrence_networks():
    summary = load_result_payload(f"{BAHIA_COOCCURRENCE_DIR}/cooccurrence_summary.json") or {}
    if not summary:
        st.info(
            "No co-occurrence graph has been generated yet. Run "
            "`uv run python -m openedition_scraper.bahia.cooccurrence --review terrain`, then refresh this page."
        )
        return

    st.subheader("Keyword Co-occurrence Networks")
    st.caption(
        "These graphs show how keywords combine inside the same articles. "
        "They complement clustering: clustering groups metric profiles, while co-occurrence reveals thematic associations."
    )

    rows = []
    for key, payload in (summary.get("summaries") or {}).items():
        rows.append(
            {
                "source": "Human keywords" if key == "human" else "Gemma keywords",
                "articles": payload.get("article_count"),
                "nodes": payload.get("node_count"),
                "all edges": payload.get("edge_count"),
                "filtered edges": payload.get("filtered_edge_count"),
                "visual nodes": payload.get("visual_node_count"),
                "visual edges": payload.get("visual_edge_count"),
                "min edge": payload.get("min_edge_weight"),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    tab_human, tab_gemma = st.tabs(["Human Co-occurrence", "Gemma Co-occurrence"])
    with tab_human:
        render_cooccurrence_network(title="Human Keyword Co-occurrence", source_key="human", summary=summary)
    with tab_gemma:
        render_cooccurrence_network(title="Gemma Keyword Co-occurrence", source_key="gemma", summary=summary)


def render_kmeans_distance_graph(
    *,
    title: str,
    source_key: str,
    summary: dict,
):
    source_summary = (summary.get("summaries") or {}).get(source_key, {})
    if not source_summary:
        st.info("No KMeans-distance graph is available yet.")
        return

    nodes = load_bahia_cooccurrence_frame(f"{BAHIA_KMEANS_DISTANCE_DIR}/{source_key}_kmeans_distance_nodes.csv")
    edges = load_bahia_cooccurrence_frame(f"{BAHIA_KMEANS_DISTANCE_DIR}/{source_key}_kmeans_distance_edges.csv")

    st.markdown(f"**{title}**")
    cols = st.columns(5)
    cols[0].metric("Nodes", format_int(source_summary.get("node_count")))
    cols[1].metric("Edges", format_int(source_summary.get("edge_count")))
    cols[2].metric("Clusters", format_int(source_summary.get("cluster_count")))
    cols[3].metric("Neighbors", format_int(source_summary.get("neighbors")))
    cols[4].metric("Mean centroid distance", format_score(source_summary.get("mean_centroid_distance")))

    st.caption(
        "Edges link nearest keywords inside the same KMeans cluster. "
        "The edge weight is `1 / (1 + KMeans distance)`, so stronger edges mean more similar metric profiles."
    )
    render_svg_asset(f"{BAHIA_KMEANS_DISTANCE_DIR}/{source_key}_kmeans_distance_graph.svg", height=760)

    col_nodes, col_edges = st.columns([1, 1])
    with col_nodes:
        st.markdown("**Most Central Keywords**")
        if nodes.empty:
            st.info("Node table is missing.")
        else:
            node_columns = [
                "label",
                "cluster",
                "article_count",
                "kmeans_distance_to_centroid",
                "kmeans_graph_degree",
                "keyword_types",
            ]
            node_display = nodes.sort_values(["kmeans_distance_to_centroid", "article_count"], ascending=[True, False])
            st.dataframe(
                node_display[[column for column in node_columns if column in node_display]].head(25),
                width="stretch",
                hide_index=True,
            )
    with col_edges:
        st.markdown("**Closest Metric Links**")
        if edges.empty:
            st.info("Edge table is missing.")
        else:
            edge_columns = ["source_label", "target_label", "cluster", "kmeans_distance", "Weight"]
            edge_display = edges.sort_values(["kmeans_distance", "Weight"], ascending=[True, False])
            st.dataframe(
                edge_display[[column for column in edge_columns if column in edge_display]].head(25),
                width="stretch",
                hide_index=True,
            )

    with st.expander("Open generated HTML graph"):
        render_html_asset(f"{BAHIA_KMEANS_DISTANCE_DIR}/{source_key}_kmeans_distance_graph.html", height=850)


def render_bahia_kmeans_distance_graphs():
    summary = load_result_payload(f"{BAHIA_KMEANS_DISTANCE_DIR}/kmeans_distance_graph_summary.json") or {}
    if not summary:
        st.info(
            "No KMeans-distance graph has been generated yet. Run "
            "`uv run python -m openedition_scraper.bahia.kmeans_distance_graph --review terrain`, then refresh this page."
        )
        return

    st.subheader("KMeans-Distance Graphs")
    st.caption(
        "These graphs use the same metric space as the clustering. "
        "They do not show thematic co-occurrence; they show profile proximity inside KMeans clusters."
    )

    rows = []
    for key, payload in (summary.get("summaries") or {}).items():
        rows.append(
            {
                "source": "Human keywords" if key == "human" else "Gemma keywords",
                "nodes": payload.get("node_count"),
                "edges": payload.get("edge_count"),
                "clusters": payload.get("cluster_count"),
                "neighbors": payload.get("neighbors"),
                "mean centroid distance": payload.get("mean_centroid_distance"),
                "visual nodes": payload.get("visual_node_count"),
                "visual edges": payload.get("visual_edge_count"),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    tab_human, tab_gemma = st.tabs(["Human KMeans Distance", "Gemma KMeans Distance"])
    with tab_human:
        render_kmeans_distance_graph(title="Human KMeans-Distance Graph", source_key="human", summary=summary)
    with tab_gemma:
        render_kmeans_distance_graph(title="Gemma KMeans-Distance Graph", source_key="gemma", summary=summary)


@st.cache_data(show_spinner=False, ttl=300)
def load_reviews():
    docs = list(get_db().reviews.find({}, {"_id": 0, "slug": 1, "name": 1}).sort("slug", 1))
    return docs


@st.cache_data(show_spinner=False, ttl=300)
def load_year_bounds():
    pipeline = [
        {"$match": {"journal.year": {"$ne": None}}},
        {"$group": {"_id": None, "year_min": {"$min": "$journal.year"}, "year_max": {"$max": "$journal.year"}}},
    ]
    result = list(get_db().dataset_articles.aggregate(pipeline))
    if not result:
        return None
    return result[0]["year_min"], result[0]["year_max"]


@st.cache_data(show_spinner=False, ttl=300)
def load_overview_metrics(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    match = build_article_match(review_slugs, year_range)
    db = get_db()

    article_count = db.dataset_articles.count_documents(match)
    articles_with_keywords = db.dataset_articles.count_documents({**match, "source_keywords.0": {"$exists": True}})

    keyword_pipeline = [{"$match": match}, {"$project": {"keyword_count": {"$size": "$source_keywords"}}}]
    keyword_occurrences = sum(item["keyword_count"] for item in db.dataset_articles.aggregate(keyword_pipeline))

    distinct_pipeline = [
        {"$match": match},
        {"$unwind": "$source_keywords"},
        {"$group": {"_id": "$source_keywords"}},
        {"$count": "count"},
    ]
    distinct_result = list(db.dataset_articles.aggregate(distinct_pipeline))
    distinct_keywords = distinct_result[0]["count"] if distinct_result else 0

    return {
        "article_count": article_count,
        "articles_with_keywords": articles_with_keywords,
        "keyword_occurrences": keyword_occurrences,
        "distinct_keywords": distinct_keywords,
    }


@st.cache_data(show_spinner=False, ttl=300)
def search_keywords(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None, query: str, limit: int = 50):
    pipeline = [{"$match": build_article_match(review_slugs, year_range)}, {"$unwind": "$source_keywords"}]
    if query.strip():
        pipeline.append({"$match": {"source_keywords": {"$regex": query.strip(), "$options": "i"}}})
    pipeline.extend(
        [
            {"$group": {"_id": "$source_keywords", "article_count": {"$sum": 1}}},
            {"$sort": {"article_count": -1, "_id": 1}},
            {"$limit": limit},
            {"$project": {"_id": 0, "keyword": "$_id", "article_count": 1}},
        ]
    )
    return pd.DataFrame(list(get_db().dataset_articles.aggregate(pipeline)))


@st.cache_data(show_spinner=False, ttl=300)
def load_top_keywords(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None, limit: int):
    pipeline = [
        {"$match": build_article_match(review_slugs, year_range)},
        {"$unwind": "$source_keywords"},
        {"$group": {"_id": "$source_keywords", "article_count": {"$sum": 1}}},
        {"$sort": {"article_count": -1, "_id": 1}},
        {"$limit": limit},
        {"$project": {"_id": 0, "keyword": "$_id", "article_count": 1}},
    ]
    return pd.DataFrame(list(get_db().dataset_articles.aggregate(pipeline)))


@st.cache_data(show_spinner=False, ttl=300)
def load_top_keywords_by_review(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None, limit: int):
    pipeline = [
        {"$match": build_article_match(review_slugs, year_range)},
        {"$unwind": "$source_keywords"},
        {
            "$group": {
                "_id": {"review_name": "$review_name", "keyword": "$source_keywords"},
                "article_count": {"$sum": 1},
            }
        },
        {"$sort": {"_id.review_name": 1, "article_count": -1, "_id.keyword": 1}},
    ]
    rows = list(get_db().dataset_articles.aggregate(pipeline))
    if not rows:
        return pd.DataFrame()

    frame = pd.DataFrame(
        {
            "review_name": row["_id"]["review_name"],
            "keyword": row["_id"]["keyword"],
            "article_count": row["article_count"],
        }
        for row in rows
    )
    return frame.groupby("review_name", group_keys=False).head(limit).reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=300)
def load_keyword_details(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None, keyword: str):
    if not keyword:
        return None

    db = get_db()
    match = build_article_match(review_slugs, year_range)
    match["source_keywords"] = keyword

    total_articles = db.dataset_articles.count_documents(match)

    review_breakdown_pipeline = [
        {"$match": match},
        {"$group": {"_id": "$review_name", "article_count": {"$sum": 1}}},
        {"$sort": {"article_count": -1, "_id": 1}},
        {"$project": {"_id": 0, "review_name": "$_id", "article_count": 1}},
    ]
    review_breakdown = pd.DataFrame(list(db.dataset_articles.aggregate(review_breakdown_pipeline)))

    yearly_pipeline = [
        {"$match": match},
        {"$group": {"_id": "$journal.year", "article_count": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
        {"$project": {"_id": 0, "year": "$_id", "article_count": 1}},
    ]
    yearly = pd.DataFrame(list(db.dataset_articles.aggregate(yearly_pipeline)))

    article_docs = list(
        db.dataset_articles.find(
            match,
            {
                "_id": 0,
                "review_name": 1,
                "title": 1,
                "url": 1,
                "journal.year": 1,
                "journal.number": 1,
                "journal.title": 1,
                "authors.fullname": 1,
            },
        ).sort([("journal.year", -1), ("title", 1)])
    )

    article_rows = []
    for doc in article_docs:
        authors = ", ".join(author.get("fullname") for author in doc.get("authors", []) if author.get("fullname"))
        article_rows.append(
            {
                "review_name": doc.get("review_name"),
                "year": (doc.get("journal") or {}).get("year"),
                "issue": (doc.get("journal") or {}).get("number"),
                "journal_title": format_multilingual_value((doc.get("journal") or {}).get("title")),
                "title": doc.get("title"),
                "authors": authors,
                "url": doc.get("url"),
            }
        )

    return {
        "total_articles": total_articles,
        "review_breakdown": review_breakdown,
        "yearly": yearly,
        "articles": pd.DataFrame(article_rows),
    }


@st.cache_data(show_spinner=False, ttl=300)
def load_query_details(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None, query: str):
    query = query.strip()
    if not query:
        return None

    db = get_db()
    match = build_article_match(review_slugs, year_range)
    article_match = {**match, "source_keywords": {"$regex": query, "$options": "i"}}

    total_articles = db.dataset_articles.count_documents(article_match)

    review_breakdown_pipeline = [
        {"$match": article_match},
        {"$group": {"_id": "$review_name", "article_count": {"$sum": 1}}},
        {"$sort": {"article_count": -1, "_id": 1}},
        {"$project": {"_id": 0, "review_name": "$_id", "article_count": 1}},
    ]
    review_breakdown = pd.DataFrame(list(db.dataset_articles.aggregate(review_breakdown_pipeline)))

    yearly_pipeline = [
        {"$match": article_match},
        {"$group": {"_id": "$journal.year", "article_count": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
        {"$project": {"_id": 0, "year": "$_id", "article_count": 1}},
    ]
    yearly = pd.DataFrame(list(db.dataset_articles.aggregate(yearly_pipeline)))

    matched_keywords_pipeline = [
        {"$match": match},
        {"$unwind": "$source_keywords"},
        {"$match": {"source_keywords": {"$regex": query, "$options": "i"}}},
        {"$group": {"_id": "$source_keywords", "article_count": {"$sum": 1}}},
        {"$sort": {"article_count": -1, "_id": 1}},
        {"$project": {"_id": 0, "keyword": "$_id", "article_count": 1}},
    ]
    matched_keywords = pd.DataFrame(list(db.dataset_articles.aggregate(matched_keywords_pipeline)))

    article_docs = list(
        db.dataset_articles.find(
            article_match,
            {
                "_id": 0,
                "review_name": 1,
                "title": 1,
                "url": 1,
                "source_keywords": 1,
                "journal.year": 1,
                "journal.number": 1,
                "journal.title": 1,
                "authors.fullname": 1,
            },
        ).sort([("journal.year", -1), ("title", 1)])
    )

    article_rows = []
    for doc in article_docs:
        authors = ", ".join(author.get("fullname") for author in doc.get("authors", []) if author.get("fullname"))
        matching_terms = [
            keyword for keyword in doc.get("source_keywords", []) if query.lower() in keyword.lower()
        ]
        article_rows.append(
            {
                "review_name": doc.get("review_name"),
                "year": (doc.get("journal") or {}).get("year"),
                "issue": (doc.get("journal") or {}).get("number"),
                "journal_title": format_multilingual_value((doc.get("journal") or {}).get("title")),
                "title": doc.get("title"),
                "matching_keywords": ", ".join(matching_terms),
                "authors": authors,
                "url": doc.get("url"),
            }
        )

    return {
        "total_articles": total_articles,
        "review_breakdown": review_breakdown,
        "yearly": yearly,
        "matched_keywords": matched_keywords,
        "articles": pd.DataFrame(article_rows),
    }


def render_metrics(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    metrics = load_overview_metrics(review_slugs, year_range)
    keyword_coverage = 0.0
    if metrics["article_count"]:
        keyword_coverage = 100 * metrics["articles_with_keywords"] / metrics["article_count"]

    cols = st.columns(4)
    cols[0].metric("Articles", f"{metrics['article_count']:,}".replace(",", " "))
    cols[1].metric("Articles with keywords", f"{metrics['articles_with_keywords']:,}".replace(",", " "))
    cols[2].metric("Keyword occurrences", f"{metrics['keyword_occurrences']:,}".replace(",", " "))
    cols[3].metric("Keyword coverage", f"{keyword_coverage:.1f}%")

    st.caption(f"Distinct keywords: {metrics['distinct_keywords']:,}".replace(",", " "))


def render_keyword_search(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    st.subheader("Keyword Search")
    keyword_query = st.text_input(
        "Type a keyword or part of a keyword",
        placeholder="e.g. ritual, memory, Mexico...",
    )

    matches = search_keywords(review_slugs, year_range, keyword_query, limit=100)
    if matches.empty:
        st.info("No keyword matches the current filter.")
        return

    if keyword_query.strip():
        st.markdown("**Aggregate View For The Query**")
        query_details = load_query_details(review_slugs, year_range, keyword_query)
        if query_details is not None:
            st.metric("Articles linked to the query", f"{query_details['total_articles']:,}".replace(",", " "))

            col_left, col_right = st.columns([1, 1])
            with col_left:
                st.markdown("**Breakdown By Review**")
                if query_details["review_breakdown"].empty:
                    st.info("No breakdown is available.")
                else:
                    st.bar_chart(query_details["review_breakdown"].set_index("review_name"))
                    st.dataframe(query_details["review_breakdown"], width="stretch", hide_index=True)

            with col_right:
                st.markdown("**Matched Keyword Variants**")
                st.dataframe(query_details["matched_keywords"], width="stretch", hide_index=True)

            st.markdown("**Articles Linked To The Query**")
            st.dataframe(query_details["articles"], width="stretch", hide_index=True)

    st.markdown("**Exact Keyword Selection**")
    st.dataframe(matches, width="stretch", hide_index=True)
    selected_keyword = st.selectbox("Choose an exact keyword", matches["keyword"].tolist())
    if not selected_keyword:
        return

    details = load_keyword_details(review_slugs, year_range, selected_keyword)
    if details is None:
        return

    st.metric("Linked articles", f"{details['total_articles']:,}".replace(",", " "))

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("**Breakdown By Review**")
        if details["review_breakdown"].empty:
            st.info("No breakdown is available.")
        else:
            st.bar_chart(details["review_breakdown"].set_index("review_name"))
            st.dataframe(details["review_breakdown"], width="stretch", hide_index=True)

    with col_right:
        st.markdown("**Yearly Trend**")
        if details["yearly"].empty:
            st.info("No yearly series is available.")
        else:
            yearly_chart = details["yearly"].set_index("year")
            st.line_chart(yearly_chart)
            st.dataframe(details["yearly"], width="stretch", hide_index=True)

    st.markdown("**Linked Articles**")
    articles = details["articles"]
    if articles.empty:
        st.info("No matching article.")
    else:
        st.dataframe(articles, width="stretch", hide_index=True)


def render_top_keywords(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    st.subheader("Most Used Keywords")
    limit = st.slider("Number of keywords to display", min_value=10, max_value=100, value=25, step=5)
    top_keywords = load_top_keywords(review_slugs, year_range, limit)

    if top_keywords.empty:
        st.info("No keyword is available for the current filters.")
        return

    st.bar_chart(top_keywords.set_index("keyword"))
    st.dataframe(top_keywords, width="stretch", hide_index=True)


def render_review_focus(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    st.subheader("Top Keywords By Review")
    limit = st.slider("Top per review", min_value=5, max_value=25, value=10, step=5)
    frame = load_top_keywords_by_review(review_slugs, year_range, limit)
    if frame.empty:
        st.info("No data is available for the current filters.")
        return

    st.dataframe(frame, width="stretch", hide_index=True)
    pivot = frame.pivot(index="keyword", columns="review_name", values="article_count").fillna(0).astype(int)
    st.markdown("**Keyword / Review Matrix**")
    st.dataframe(pivot, width="stretch")


def render_v5_general_specialized_results():
    rows = load_v5_general_specialized_rows()
    if rows.empty:
        st.info("The Gemma 4 V5 general/specialized result file is not available.")
        return

    st.markdown("**Gemma 4 V5 Keywords: General And Specialized**")
    st.write(
        "This run is the strongest one for coverage: it retrieves the largest number of keywords and reaches the "
        "largest number of articles. The table below shows the two lists requested from Gemma 4 so that documentary "
        "quality can be checked article by article."
    )

    cols = st.columns(4)
    cols[0].metric("Articles", format_int(len(rows)))
    cols[1].metric("Articles with matches", format_int((rows["match count"] > 0).sum()))
    cols[2].metric("Mean general keywords", f"{rows['general count'].mean():.1f}")
    cols[3].metric("Mean specialized keywords", f"{rows['specialized count'].mean():.1f}")

    general_top, specialized_top = load_v5_general_specialized_top_keywords()
    top_limit = st.slider("Top V5 keywords to display", min_value=10, max_value=50, value=20, step=5)

    col_general, col_specialized = st.columns([1, 1])
    with col_general:
        st.markdown("**Top General Keywords**")
        if general_top.empty:
            st.info("No general keyword is available.")
        else:
            st.bar_chart(general_top.head(top_limit).set_index("general keyword"))
            st.dataframe(general_top.head(top_limit), width="stretch", hide_index=True)

    with col_specialized:
        st.markdown("**Top Specialized Keywords**")
        if specialized_top.empty:
            st.info("No specialized keyword is available.")
        else:
            st.bar_chart(specialized_top.head(top_limit).set_index("specialized keyword"))
            st.dataframe(specialized_top.head(top_limit), width="stretch", hide_index=True)

    st.markdown("**Article Details**")
    query = st.text_input(
        "Filter articles or V5 keywords",
        placeholder="e.g. heritage, migration, editorial...",
    )
    only_matches = st.checkbox("Show only articles with at least one match", value=False)
    row_limit = st.slider("Number of articles to display", min_value=25, max_value=300, value=100, step=25)

    display_rows = rows.copy()
    if query.strip():
        lowered_query = query.strip().lower()
        searchable_columns = [
            "title",
            "general keywords",
            "specialized keywords",
            "selected keywords",
            "selection explanation",
            "reference keywords",
            "matches",
        ]
        mask = pd.Series(False, index=display_rows.index)
        for column in searchable_columns:
            mask = mask | display_rows[column].fillna("").str.lower().str.contains(lowered_query, regex=False)
        display_rows = display_rows[mask]

    if only_matches:
        display_rows = display_rows[display_rows["match count"] > 0]

    columns = [
        "article_id",
        "review",
        "language",
        "title",
        "general keywords",
        "specialized keywords",
        "selected keywords",
        "selection explanation",
        "reference keywords",
        "matches",
        "match count",
    ]
    st.dataframe(display_rows[columns].head(row_limit), width="stretch", hide_index=True)


def render_pactols_candidate_test_results():
    rows = load_pactols_candidate_test_rows()
    if rows.empty:
        st.info("No PACTOLS candidate ablation result is available yet.")
        return

    st.markdown("**PACTOLS Candidate Ablation: 30 Versus 60**")
    st.caption(
        "These runs use the same 100 Terrain articles, the same Gemma 4 model, the same 8-paragraph/20k context, "
        "and strict PACTOLS filtering. Only the number of candidate terms sent to Gemma changes."
    )

    numeric_columns = [
        "candidate count",
        "articles",
        "articles with references",
        "strict articles with matches",
        "relaxed articles with matches",
        "predicted keywords",
        "strict matched keywords",
        "relaxed matched keywords",
        "strict precision",
        "strict recall",
        "strict F1",
        "relaxed F1",
        "raw alignment rate",
        "final PACTOLS share",
        "noise reduction",
        "raw keywords",
    ]
    for column in numeric_columns:
        if column in rows:
            rows[column] = pd.to_numeric(rows[column], errors="coerce")

    best = rows.sort_values("strict F1", ascending=False).iloc[0]
    weakest = rows.sort_values("strict F1", ascending=True).iloc[0]
    f1_delta = best["strict F1"] - weakest["strict F1"]
    match_delta = best["strict matched keywords"] - weakest["strict matched keywords"]
    article_delta = best["strict articles with matches"] - weakest["strict articles with matches"]

    cols = st.columns(4)
    cols[0].metric("Best strict F1", format_score(best["strict F1"]), best["configuration"])
    cols[1].metric("Strict matched keywords", format_int(best["strict matched keywords"]), f"+{format_int(match_delta)}")
    cols[2].metric("Matched articles", format_int(best["strict articles with matches"]), f"+{format_int(article_delta)}")
    cols[3].metric("Final PACTOLS share", format_score(best["final PACTOLS share"]))

    display = rows.copy()
    for column in [
        "articles",
        "articles with references",
        "strict articles with matches",
        "relaxed articles with matches",
        "predicted keywords",
        "strict matched keywords",
        "relaxed matched keywords",
        "raw keywords",
    ]:
        display[column] = display[column].map(format_int)
    for column in [
        "strict precision",
        "strict recall",
        "strict F1",
        "relaxed F1",
        "raw alignment rate",
        "final PACTOLS share",
        "noise reduction",
    ]:
        display[column] = display[column].map(format_score)

    st.dataframe(display, width="stretch", hide_index=True)

    st.markdown("**Interpretation**")
    st.write(
        f"The `{best['configuration']}` run is the strongest in this ablation. It improves strict F1 by "
        f"`{f1_delta:.4f}`, retrieves `{format_int(match_delta)}` more human keywords, and reaches "
        f"`{format_int(article_delta)}` more matched articles than `{weakest['configuration']}`. "
        "This means that 30 candidates is too restrictive on Terrain: Gemma needs a wider PACTOLS candidate list "
        "to recover more documentary vocabulary."
    )
    st.write(
        "Both runs keep a final PACTOLS share of `1.0000`, so the strict thesaurus constraint works. "
        "The raw alignment rate is slightly lower with more candidates because Gemma has more possible terms to choose from, "
        "but the final filtered output remains fully controlled. The important point is that 60 candidates gives better recall "
        "without increasing the number of final keywords."
    )
    st.write(
        "For the next test, 60 should be treated as the current practical baseline. A larger value such as 120 or 200 can still "
        "be tested, but the question becomes whether extra candidates add useful recall or mostly documentary noise."
    )

    st.markdown("**Result Files**")
    for _, row in rows.sort_values("candidate count").iterrows():
        relative_path = row["file"]
        absolute_path = PROJECT_ROOT / relative_path
        col_path, col_download = st.columns([4, 1])
        with col_path:
            st.code(str(relative_path), language="text")
        with col_download:
            if absolute_path.exists():
                st.download_button(
                    "Download JSON",
                    data=absolute_path.read_bytes(),
                    file_name=absolute_path.name,
                    mime="application/json",
                    key=f"download-{absolute_path.name}",
                )

    st.markdown("**Inspect One AI Response**")
    selected_file_label = st.selectbox(
        "Result file",
        options=rows["configuration"].tolist(),
        key="pactols-candidate-result-file",
    )
    selected_row = rows[rows["configuration"] == selected_file_label].iloc[0]
    payload = load_pactols_candidate_test_payload(selected_row["file"])
    article_options = build_pactols_candidate_article_options(payload)
    if not article_options:
        st.info("No article details are available in the selected result file.")
        return

    article_label = st.selectbox(
        "Article",
        options=[label for label, _ in article_options],
        key="pactols-candidate-article",
    )
    article_index = dict(article_options)[article_label]
    result = payload.get("results", [])[article_index]
    llm_response = result.get("llm_response") or {}

    detail_cols = st.columns(3)
    detail_cols[0].metric("Reference keywords", format_int(len(result.get("reference_keywords") or [])))
    detail_cols[1].metric("Final keywords", format_int(len(result.get("final_keywords") or [])))
    detail_cols[2].metric("Candidate list", format_int(len(result.get("controlled_vocabulary_candidates") or [])))

    st.markdown("**Article And Keywords**")
    st.write(result.get("title") or "")
    st.dataframe(
        pd.DataFrame(
            [
                {"field": "reference keywords", "value": ", ".join(result.get("reference_keywords") or [])},
                {"field": "general keywords", "value": ", ".join(llm_response.get("general_keywords") or [])},
                {"field": "specialized keywords", "value": ", ".join(llm_response.get("specialized_keywords") or [])},
                {"field": "final keywords", "value": ", ".join(result.get("final_keywords") or [])},
                {"field": "strict matches", "value": ", ".join((result.get("comparison_strict") or {}).get("matched") or [])},
                {"field": "relaxed matches", "value": ", ".join((result.get("comparison_relaxed") or {}).get("matched") or [])},
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    concepts = result.get("controlled_concepts") or []
    if concepts:
        st.markdown("**Controlled Concepts Kept In The Final Output**")
        st.dataframe(pd.DataFrame(concepts), width="stretch", hide_index=True)

    with st.expander("PACTOLS candidates sent to Gemma"):
        candidates = result.get("controlled_vocabulary_candidates") or []
        st.dataframe(pd.DataFrame({"candidate": candidates}), width="stretch", hide_index=True)

    with st.expander("Raw AI response"):
        st.code(result.get("raw_llm_response") or "", language="json")

    with st.expander("Prompt sent to Gemma"):
        st.code(result.get("prompt") or "", language="text")


def render_gemma_examples_page():
    render_page_intro("Article-level examples for every Gemma run available on the Terrain corpus.")

    summary = load_gemma_example_summary_rows()
    if summary.empty:
        st.info("No Gemma result files are available.")
        return

    st.subheader("Gemma Test Examples")
    st.caption(
        "This page focuses on concrete examples. Pick a Gemma run to inspect the articles where the generated keywords "
        "match the human indexing best, then open one article to see the detailed output."
    )

    summary_display = summary.copy()
    for column in ["articles", "articles with matches", "matched keywords", "candidate count"]:
        if column in summary_display:
            summary_display[column] = summary_display[column].map(format_int)
    for column in ["F1 strict", "F1 relaxed"]:
        if column in summary_display:
            summary_display[column] = summary_display[column].map(format_score)
    st.markdown("**Available Gemma Runs**")
    st.dataframe(
        summary_display.drop(columns=["file"]),
        width="stretch",
        hide_index=True,
    )

    selected_run = st.selectbox(
        "Choose a Gemma test",
        options=summary["run"].tolist(),
        key="gemma-example-run",
    )
    selected = summary[summary["run"] == selected_run].iloc[0]
    examples = load_gemma_example_rows(selected["file"])
    if examples.empty:
        st.info("No article-level examples are available for this run.")
        return

    cols = st.columns(4)
    cols[0].metric("Articles", format_int(selected["articles"]))
    cols[1].metric("Articles with matches", format_int(selected["articles with matches"]))
    cols[2].metric("Matched keywords", format_int(selected["matched keywords"]))
    cols[3].metric("Strict F1", format_score(selected["F1 strict"]))

    st.markdown("**Best Matching Articles**")
    st.caption(
        "The table is sorted by strict matches first, then relaxed matches. It is meant for qualitative inspection, "
        "not as a replacement for the aggregate metrics."
    )

    only_matches = st.checkbox("Show only articles with at least one strict match", value=True)
    example_limit = st.slider("Examples to display", min_value=5, max_value=50, value=12, step=1)
    display_examples = examples.copy()
    if only_matches:
        display_examples = display_examples[display_examples["strict match count"] > 0]

    display_columns = [
        "article_id",
        "title",
        "article link",
        "reference keywords",
        "Gemma final keywords",
        "strict matches",
        "relaxed matches",
        "strict match count",
    ]
    st.dataframe(
        display_examples[display_columns].head(example_limit),
        width="stretch",
        hide_index=True,
        column_config={
            "article link": st.column_config.LinkColumn("article link"),
        },
    )

    st.markdown("**Inspect One Example**")
    selectable = display_examples if not display_examples.empty else examples
    article_options = [
        f"{row.article_id} - {row.title}"
        for row in selectable.itertuples(index=False)
    ]
    article_label = st.selectbox(
        "Article",
        options=article_options,
        key="gemma-example-article",
    )
    selected_index = article_options.index(article_label)
    selected_example = selectable.iloc[selected_index]
    detail = load_gemma_result_detail(selected["file"], int(selected_example["index"]))
    keywords = extract_gemma_keywords(detail)
    matches = extract_gemma_matches(detail)

    st.write(detail.get("title") or "")
    article_url = selected_example.get("article link")
    if isinstance(article_url, str) and article_url:
        st.link_button("Open article", article_url)

    keyword_rows = [
        {"field": "human keywords", "value": ", ".join(detail.get("reference_keywords") or [])},
        {"field": "Gemma final keywords", "value": ", ".join(keywords["final"])},
        {"field": "Gemma general keywords", "value": ", ".join(keywords["general"])},
        {"field": "Gemma specialized keywords", "value": ", ".join(keywords["specialized"])},
        {"field": "strict matches", "value": ", ".join(matches["strict"])},
        {"field": "relaxed matches", "value": ", ".join(matches["relaxed"])},
    ]
    st.dataframe(pd.DataFrame(keyword_rows), width="stretch", hide_index=True)

    controlled_concepts = detail.get("controlled_concepts") or []
    if controlled_concepts:
        with st.expander("Controlled thesaurus concepts"):
            st.dataframe(pd.DataFrame(controlled_concepts), width="stretch", hide_index=True)

    candidates = detail.get("controlled_vocabulary_candidates") or []
    if candidates:
        with st.expander("PACTOLS candidates sent to Gemma"):
            st.dataframe(pd.DataFrame({"candidate": candidates}), width="stretch", hide_index=True)

    if detail.get("raw_llm_response"):
        with st.expander("Raw Gemma response"):
            st.code(detail.get("raw_llm_response") or "", language="json")

    if detail.get("prompt"):
        with st.expander("Prompt sent to Gemma"):
            st.code(detail.get("prompt") or "", language="text")


def render_bahia_diagnostic_page():
    render_page_intro("Technical page for diagnosing the indexing quality of the Terrain corpus.")
    render_bahia_diagnostic()


def render_pactols_tests_page():
    render_page_intro("Gemma 4 tests constrained by the PACTOLS thesaurus on the Terrain corpus.")
    render_pactols_candidate_test_results()


def render_bahia_diagnostic():
    summary_payload = load_bahia_diagnostic_summary()
    keywords = load_bahia_diagnostic_keywords()
    issues = load_bahia_diagnostic_issues()

    if not summary_payload or keywords.empty:
        st.info(
            "The BAHIA diagnostic has not been generated yet. Run the command below, then refresh the page."
        )
        st.code(
            "UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.bahia.main "
            "--review terrain --semantic-backend tfidf",
            language="bash",
        )
        return

    summary = summary_payload.get("summary", {})
    meta = summary_payload.get("meta", {})
    source_counts = summary.get("source_counts", {})
    type_counts = summary.get("keyword_type_counts", {})
    issue_counts = summary.get("issue_counts", {})

    st.subheader("Diagnostic BAHIA")
    st.caption(
        "Analysis of human, general Gemma and specialized Gemma keywords to detect duplicates, variants, "
        "text-distant suggestions and indexing inconsistencies."
    )

    cols = st.columns(4)
    cols[0].metric("Articles", format_int(summary.get("article_count")))
    cols[1].metric("Keyword rows", format_int(summary.get("row_count")))
    cols[2].metric("Suggested keywords", format_int(summary.get("suggested_keyword_count")))
    cols[3].metric("Distant suggestions", format_int(summary.get("distant_suggested_keyword_count")))

    st.caption(
        f"TF-IDF backend: `{meta.get('tfidf_backend_used', meta.get('semantic_backend_used', 'unknown'))}`. "
        f"Embedding backend: `{meta.get('embedding_backend_used', 'none')}`. "
        f"Distance threshold: `{meta.get('distant_threshold', '')}`."
    )

    render_bahia_score_comments(meta)
    render_bahia_scores_interpretation(build_bahia_scores_by_source(keywords))

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("**Distribution By Source**")
        st.caption("Compares the volume of human keywords with Gemma general and specialized keywords.")
        if source_counts:
            source_frame = pd.DataFrame(
                [
                    {"source": BAHIA_SOURCE_LABELS.get(key, key), "keywords": value}
                    for key, value in source_counts.items()
                ]
            )
            st.bar_chart(source_frame.set_index("source"))
            st.dataframe(source_frame, width="stretch", hide_index=True)
    with col_right:
        st.markdown("**Keyword Typology**")
        st.caption("Shows the estimated documentary role of each keyword: extractive, rephrased, theoretical, strategic or to review.")
        if type_counts:
            type_frame = pd.DataFrame(
                [{"type": BAHIA_TYPE_LABELS.get(key, key), "keywords": value} for key, value in type_counts.items()]
            )
            st.bar_chart(type_frame.set_index("type"))
            render_bahia_type_comments(type_counts)

    st.markdown("**Detected Issues**")
    st.caption(
        "These alerts are not automatic errors. They identify cases that should be reviewed first."
    )
    if issues.empty:
        st.success("No issue detected in the diagnostic files.")
    else:
        issue_type_options = sorted(issues["issue_type"].dropna().unique().tolist())
        selected_issue_types = st.multiselect(
            "Issue types",
            issue_type_options,
            default=issue_type_options,
        )
        filtered_issues = issues[issues["issue_type"].isin(selected_issue_types)]
        if issue_counts:
            issue_frame = pd.DataFrame(
                [{"issue": key, "occurrences": value} for key, value in issue_counts.items()]
            )
            st.bar_chart(issue_frame.set_index("issue"))
            render_bahia_issue_comments(issue_counts)
        st.dataframe(filtered_issues.head(200), width="stretch", hide_index=True)

    st.markdown("**Editorial Review Table**")
    st.caption(
        "Use this table to decide what should be kept, corrected, merged or rejected. "
        "Rows most distant from the text appear first."
    )
    source_options = sorted(keywords["source_category"].dropna().unique().tolist())
    type_options = sorted(keywords["keyword_type"].dropna().unique().tolist())

    col_filter_left, col_filter_right, col_filter_last = st.columns([1, 1, 1])
    with col_filter_left:
        selected_sources = st.multiselect(
            "Keyword sources",
            source_options,
            default=source_options,
            format_func=lambda value: BAHIA_SOURCE_LABELS.get(value, value),
        )
    with col_filter_right:
        selected_types = st.multiselect(
            "Keyword roles",
            type_options,
            default=type_options,
            format_func=lambda value: BAHIA_TYPE_LABELS.get(value, value),
        )
    with col_filter_last:
        min_distance = st.slider("Minimum text distance", 0.0, 1.0, 0.0, 0.05)
        st.caption("Increase this threshold to isolate the most doubtful keywords.")

    query = st.text_input(
        "Filter by title, keyword or controlled form",
        placeholder="ex. migration, patrimoine, animal...",
    )
    row_limit = st.slider("Rows to display", min_value=50, max_value=500, value=150, step=50)

    display = keywords[
        keywords["source_category"].isin(selected_sources)
        & keywords["keyword_type"].isin(selected_types)
        & (keywords["text_distance"].fillna(0) >= min_distance)
    ].copy()
    if query.strip():
        lowered_query = query.strip().lower()
        searchable_columns = ["title", "keyword", "controlled_keyword", "normalized_keyword"]
        mask = pd.Series(False, index=display.index)
        for column in searchable_columns:
            if column in display:
                mask = mask | display[column].fillna("").astype(str).str.lower().str.contains(lowered_query, regex=False)
        display = display[mask]

    similarity_sort_column = "tfidf_similarity_score" if "tfidf_similarity_score" in display else "semantic_score"
    display = display.sort_values(["text_distance", similarity_sort_column], ascending=[False, True])
    display["source"] = display["source_category"].map(lambda value: BAHIA_SOURCE_LABELS.get(value, value))
    display["keyword_role"] = display["keyword_type"].map(lambda value: BAHIA_TYPE_LABELS.get(value, value))
    st.caption(
        "High `text_distance` = high review priority. "
        "`best_lexical_zone`, `best_tfidf_zone` and `best_embedding_zone` show where the keyword is best supported."
    )
    columns = [
        "article_id",
        "lang",
        "title",
        "keyword",
        "source",
        "controlled_keyword",
        "keyword_role",
        "lexical_score",
        "structural_score",
        "structural_score_title",
        "structural_score_subtitle",
        "structural_score_abstract",
        "structural_score_introduction",
        "structural_score_conclusion",
        "structural_score_fulltext",
        "tfidf_similarity_score",
        "embedding_similarity_score",
        "text_distance",
        "best_lexical_zone",
        "best_tfidf_zone",
        "best_embedding_zone",
    ]
    available_columns = [column for column in columns if column in display]
    st.dataframe(display[available_columns].head(row_limit), width="stretch", hide_index=True)


def render_bahia_clustering_page():
    render_page_intro("Metric-based cluster analysis for Gemma and human keywords.")
    render_bahia_clustering()


def render_bahia_clustering():
    gemma_summary = load_result_payload(f"{BAHIA_GEMMA_CLUSTER_DIR}/clustering_summary.json") or {}
    gemma_model = load_bahia_cluster_frame(f"{BAHIA_GEMMA_CLUSTER_DIR}/model_selection.csv")
    gemma_profiles = load_bahia_cluster_frame(f"{BAHIA_GEMMA_CLUSTER_DIR}/cluster_profiles_k8.csv")
    gemma_examples = load_bahia_cluster_frame(f"{BAHIA_GEMMA_CLUSTER_DIR}/cluster_examples_k8.csv")

    human_summary = load_result_payload(f"{BAHIA_HUMAN_CLUSTER_DIR}/human_clustering_summary.json") or {}
    human_model = load_bahia_cluster_frame(f"{BAHIA_HUMAN_CLUSTER_DIR}/human_model_selection.csv")
    human_k = int(human_summary.get("selected_k", 5) or 5)
    human_profiles = load_bahia_cluster_frame(f"{BAHIA_HUMAN_CLUSTER_DIR}/human_cluster_profiles_k{human_k}.csv")
    human_examples = load_bahia_cluster_frame(f"{BAHIA_HUMAN_CLUSTER_DIR}/human_cluster_examples_k{human_k}.csv")

    if (
        not gemma_summary
        and gemma_model.empty
        and gemma_profiles.empty
        and not human_summary
        and human_model.empty
        and human_profiles.empty
    ):
        st.info("No clustering outputs are available yet. Generate the BAHIA clustering files, then refresh this page.")
        return

    st.subheader("BAHIA Clustering")
    st.caption(
        "This page compares two clusterings: Gemma suggestions and human keywords. "
        "The goal is to understand indexing behaviors, not to decide automatically which keywords are correct."
    )

    comparison_rows = [
        build_bahia_cluster_model_summary("Gemma suggestions", gemma_summary, gemma_model),
        build_bahia_cluster_model_summary("Human keywords", human_summary, human_model),
    ]
    comparison = pd.DataFrame(comparison_rows)
    comparison_display = comparison.copy()
    for column in ["keyword rows", "selected k", "best k by silhouette"]:
        if column in comparison_display:
            comparison_display[column] = comparison_display[column].map(format_int)
    for column in ["best silhouette", "2D PCA variance"]:
        if column in comparison_display:
            comparison_display[column] = comparison_display[column].map(format_score)

    st.markdown("**Quick Comparison**")
    st.dataframe(comparison_display, width="stretch", hide_index=True)
    st.info(
        "Reading guide: Gemma uses more keyword rows and separates into more profiles. "
        "Human keywords form fewer, more editorially stable profiles. Both sides contain distant clusters, "
        "so distance should be treated as a review signal rather than an automatic error."
    )

    tab_gemma, tab_human, tab_cooccurrence, tab_kmeans_distance, tab_comparison = st.tabs(
        ["Gemma Clusters", "Human Clusters", "Co-occurrence", "KMeans Distance", "How To Interpret"]
    )
    with tab_gemma:
        render_cluster_tab(
            title="Gemma Keyword Clusters",
            summary=gemma_summary,
            model_selection=gemma_model,
            profiles=gemma_profiles,
            examples=gemma_examples,
            scatter_svg=f"{BAHIA_GEMMA_CLUSTER_DIR}/cluster_pca_scatter_k8.svg",
            sizes_svg=f"{BAHIA_GEMMA_CLUSTER_DIR}/cluster_sizes_k8.svg",
            heatmap_svg=f"{BAHIA_GEMMA_CLUSTER_DIR}/cluster_profile_heatmap_k8.svg",
            dashboard_html=f"{BAHIA_GEMMA_CLUSTER_DIR}/cluster_dashboard_k8.html",
        )
    with tab_human:
        render_cluster_tab(
            title="Human Keyword Clusters",
            summary=human_summary,
            model_selection=human_model,
            profiles=human_profiles,
            examples=human_examples,
            scatter_svg=f"{BAHIA_HUMAN_CLUSTER_DIR}/human_cluster_pca_scatter_k{human_k}.svg",
            sizes_svg=f"{BAHIA_HUMAN_CLUSTER_DIR}/human_cluster_sizes_k{human_k}.svg",
            heatmap_svg=f"{BAHIA_HUMAN_CLUSTER_DIR}/human_cluster_profile_heatmap_k{human_k}.svg",
            dashboard_html=f"{BAHIA_HUMAN_CLUSTER_DIR}/human_cluster_dashboard_k{human_k}.html",
        )
    with tab_cooccurrence:
        render_bahia_cooccurrence_networks()
    with tab_kmeans_distance:
        render_bahia_kmeans_distance_graphs()
    with tab_comparison:
        st.markdown("**What The Clusters Show**")
        st.write(
            "The clustering groups keyword occurrences that behave similarly according to the metrics. "
            "A cluster is therefore a profile of indexing behavior: close to the title, close to the abstract, "
            "generic and frequent, distant from the text, or mixed."
        )
        st.markdown(
            """
            - Gemma clusters make the difference between general categories, specialized suggestions and distant suggestions easier to see.
            - Human clusters are less fragmented: they show stable editorial habits, especially keywords anchored in the title or abstract.
            - A distant human cluster is important: it means some editorial keywords are conceptual or contextual, not necessarily copied from the article.
            - A distant Gemma cluster is a review priority: it can contain useful conceptual terms, but also unsupported suggestions.
            - The best next use is qualitative sampling: read 10 to 20 examples per cluster and name what the cluster means editorially.
            """
        )
        st.markdown("**How To Use The Graphs**")
        st.write(
            "Use the 2D map to see separation, the size chart to see dominant profiles, and the heatmap to understand "
            "why a cluster exists. The tables give concrete keywords for interpretation and validation."
        )


def render_page_intro(caption: str):
    st.title(APP_TITLE)
    st.caption(caption)


def load_mongodb_filters() -> tuple[tuple[str, ...], tuple[int, int] | None] | None:
    try:
        reviews = load_reviews()
    except Exception as exc:
        st.warning(
            "MongoDB is not reachable. Result pages remain available in the navigation."
        )
        st.caption(str(exc))
        return None

    if not reviews:
        st.warning("No review is available in the database. Import Mongo data first.")
        return None

    review_options = {item["name"]: item["slug"] for item in reviews}
    review_names = list(review_options)
    year_bounds = load_year_bounds()

    with st.sidebar:
        st.header("Filters")
        selected_review_names = st.multiselect("Reviews", options=review_names, default=review_names)
        selected_review_slugs = tuple(review_options[name] for name in selected_review_names)

        year_range = None
        if year_bounds is not None:
            year_range = st.slider("Period", min_value=year_bounds[0], max_value=year_bounds[1], value=year_bounds)

    if not selected_review_slugs:
        st.info("Choose at least one review in the sidebar.")
        return None

    return selected_review_slugs, year_range


def render_results_page():
    render_page_intro("Comparison page for NLP and LLM methods based on result files.")
    render_method_results()


def render_mongodb_overview_page():
    render_page_intro("Summary page for articles and keywords imported into MongoDB.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)


def render_keyword_search_page():
    render_page_intro("Keyword search and analysis page for the MongoDB database.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)
    render_keyword_search(selected_review_slugs, year_range)


def render_top_keywords_page():
    render_page_intro("Most frequent keywords in the MongoDB database.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)
    render_top_keywords(selected_review_slugs, year_range)


def render_review_comparison_page():
    render_page_intro("Comparison page for dominant keywords by review.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)
    render_review_focus(selected_review_slugs, year_range)


def render_method_results():
    st.subheader("Extraction Method Evolution")
    st.caption(
        "Comparison of results on `terrain`, from classical NLP methods to Gemma 4."
    )

    frame = load_method_result_rows()
    completed = frame.dropna(subset=["F1 strict"]).copy()
    if completed.empty:
        st.info("No result file is available.")
        return

    numeric_columns = ["articles", "articles with matches", "matched keywords", "F1 strict", "F1 relaxed"]
    for column in numeric_columns:
        completed[column] = pd.to_numeric(completed[column], errors="coerce")

    best_f1 = completed.loc[completed["F1 strict"].idxmax()]
    best_matches = completed.loc[completed["articles with matches"].idxmax()]
    best_keywords = completed.loc[completed["matched keywords"].idxmax()]

    cols = st.columns(3)
    cols[0].metric("Best strict F1", format_score(best_f1["F1 strict"]), best_f1["method"])
    cols[1].metric("Best coverage", format_int(best_matches["articles with matches"]), best_matches["method"])
    cols[2].metric("Matched keywords", format_int(best_keywords["matched keywords"]), best_keywords["method"])

    display_frame = frame.copy()
    display_frame["articles"] = display_frame["articles"].map(format_int)
    display_frame["articles with matches"] = display_frame["articles with matches"].map(format_int)
    display_frame["matched keywords"] = display_frame["matched keywords"].map(format_int)
    display_frame["F1 strict"] = display_frame["F1 strict"].map(format_score)
    display_frame["F1 relaxed"] = display_frame["F1 relaxed"].map(format_score)

    st.markdown("**Comparison Table**")
    st.dataframe(
        display_frame.sort_values("order").drop(columns=["order"]),
        width="stretch",
        hide_index=True,
    )

    chart_frame = completed.sort_values("order").set_index("method")
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("**F1 By Method**")
        st.bar_chart(chart_frame[["F1 strict", "F1 relaxed"]])
    with col_right:
        st.markdown("**Match Coverage**")
        st.bar_chart(chart_frame[["articles with matches", "matched keywords"]])

    st.markdown("**Reading The Results**")
    st.write(
        "Classical methods provide a useful baseline, but they remain clearly behind Gemma 4. TF-IDF improves with "
        "some full-text context, while KeyBERT remains weak on this corpus. The best full-dataset results come from "
        "Gemma 4 variants using controlled vocabulary or a tighter context. The V5 general/specialized prompt "
        "retrieves more keywords and covers more articles, but its F1 decreases because it predicts almost twice as "
        "many keywords."
    )

    st.info(
        "The complete KeyBERT full-text rerun and the local Gemma 3 run on 891 articles were stopped because they were "
        "too long for practical reproduction. The table keeps the historical KeyBERT full-text result, which already "
        "shows the cost and weakness of that configuration."
    )

    context_frame = load_context_comparison_rows()
    if context_frame.empty:
        return

    st.markdown("**Title And Abstract Versus Full Text**")
    context_display = context_frame.copy()
    context_display["articles"] = context_display["articles"].map(format_int)
    context_display["articles with matches"] = context_display["articles with matches"].map(format_int)
    context_display["matched keywords"] = context_display["matched keywords"].map(format_int)
    context_display["F1 strict"] = context_display["F1 strict"].map(format_score)
    context_display["F1 relaxed"] = context_display["F1 relaxed"].map(format_score)
    st.dataframe(context_display, width="stretch", hide_index=True)

    context_chart = context_frame.set_index("configuration")
    st.bar_chart(context_chart[["F1 strict", "F1 relaxed"]])
    st.write(
        "Across the full dataset, `title + abstract` remains close to the best 8-paragraph + 20k context, but slightly "
        "below it. Full text sometimes adds useful keywords, but it also adds documentary noise. The V5 prompt confirms "
        "this tension: it strongly increases recall and match count, at the cost of lower precision."
    )

    render_pactols_candidate_test_results()
    render_v5_general_specialized_results()


def render_app():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    page = st.navigation(
        {
            "Results": [
                st.Page(render_results_page, title="Method Results", url_path="results", default=True),
                st.Page(render_gemma_examples_page, title="Gemma Examples", url_path="gemma-examples"),
                st.Page(render_pactols_tests_page, title="Gemma PACTOLS Tests", url_path="gemma-pactols-tests"),
                st.Page(render_bahia_diagnostic_page, title="BAHIA Metrics", url_path="diagnostic-bahia"),
                st.Page(render_bahia_clustering_page, title="BAHIA Clustering", url_path="bahia-clustering"),
            ],
            "MongoDB": [
                st.Page(render_mongodb_overview_page, title="Overview", url_path="mongodb"),
                st.Page(render_keyword_search_page, title="Keyword Search", url_path="keyword-search"),
                st.Page(render_top_keywords_page, title="Top Keywords", url_path="top-keywords"),
                st.Page(render_review_comparison_page, title="Review Comparison", url_path="review-comparison"),
            ],
        },
        position="sidebar",
        expanded=True,
    )
    page.run()


if __name__ == "__main__":
    render_app()
