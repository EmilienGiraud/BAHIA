from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

from openedition_scraper.db.mongo import MongoBackend


APP_TITLE = "Explorateur de mots-clés OpenEdition"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
V5_GENERAL_SPECIALIZED_RESULT_PATH = (
    "files/terrain/resultats/llm/terrain_llm_gemma4_v5_general_specialized_best_8p_20k_full_dataset.json"
)

METHOD_RESULT_RUNS = [
    {
        "step": 1,
        "method": "Simple",
        "input": "titre + sous-titre + résumé",
        "scope": "full dataset",
        "path": "files/terrain/resultats/simple/terrain_nlp_simple_full_dataset_rerun.json",
        "status": "relancé",
    },
    {
        "step": 2,
        "method": "TF-IDF",
        "input": "titre + sous-titre + résumé",
        "scope": "full dataset",
        "path": "files/terrain/resultats/tfidf/terrain_nlp_tfidf_tsa_full_dataset_rerun.json",
        "status": "relancé",
    },
    {
        "step": 3,
        "method": "TF-IDF V2",
        "input": "titre + sous-titre + résumé + 8 paragraphes",
        "scope": "full dataset",
        "path": "files/terrain/resultats/tfidf/terrain_nlp_tfidf_v2_fulltext_8p_full_dataset_rerun.json",
        "status": "relancé",
    },
    {
        "step": 4,
        "method": "KeyBERT",
        "input": "titre + sous-titre + résumé",
        "scope": "full dataset",
        "path": "files/terrain/resultats/keybert/terrain_nlp_keybert_tsa_full_dataset_rerun.json",
        "status": "relancé",
    },
    {
        "step": 5,
        "method": "KeyBERT fulltext",
        "input": "texte intégral seul",
        "scope": "full dataset",
        "path": "files/terrain/resultats/keybert/terrain_nlp_keybert_fulltext_all.json",
        "status": "historique",
    },
    {
        "step": 6,
        "method": "Gemma 4 sans vocabulaire",
        "input": "contexte large 60k",
        "scope": "full dataset",
        "path": "files/terrain/resultats/llm/terrain_llm_gemma4_full_database_60k_no_vocab_full_dataset.json",
        "status": "relancé",
    },
    {
        "step": 7,
        "method": "Gemma 4 V4 vocabulaire",
        "input": "contexte large 60k + vocabulaire contrôlé",
        "scope": "full dataset",
        "path": "files/terrain/resultats/llm/terrain_llm_gemma4_v4_vocab_60k_full_dataset.json",
        "status": "relancé",
    },
    {
        "step": 8,
        "method": "Gemma 4 8p/20k",
        "input": "8 paragraphes + 20k caractères",
        "scope": "full dataset",
        "path": "files/terrain/resultats/llm/terrain_llm_gemma4_best_8p_20k_full_dataset.json",
        "status": "relancé",
    },
    {
        "step": 9,
        "method": "Gemma 4 titre + résumé",
        "input": "titre + résumé seulement",
        "scope": "full dataset",
        "path": "files/terrain/resultats/llm/terrain_llm_gemma4_title_abstract_full_dataset_before_dual_prompt.json",
        "status": "test comparatif",
    },
    {
        "step": 10,
        "method": "Gemma 4 V5 général/spécialisé",
        "input": "8 paragraphes + 20k, 5 généraux + 5 spécialisés",
        "scope": "full dataset",
        "path": V5_GENERAL_SPECIALIZED_RESULT_PATH,
        "status": "nouveau test",
    },
]

CONTEXT_COMPARISON_RUNS = [
    {
        "label": "Titre + résumé (full dataset)",
        "path": "files/terrain/resultats/llm/terrain_llm_gemma4_title_abstract_full_dataset_before_dual_prompt.json",
    },
    {
        "label": "8 paragraphes + 20k (full dataset)",
        "path": "files/terrain/resultats/llm/terrain_llm_gemma4_best_8p_20k_full_dataset.json",
    },
    {
        "label": "5 généraux + 5 spécialisés (full dataset)",
        "path": V5_GENERAL_SPECIALIZED_RESULT_PATH,
    },
    {
        "label": "Titre + résumé",
        "path": "files/terrain/resultats/llm/terrain_gemma4_test_14_title_abstract.json",
    },
    {
        "label": "Titre + sous-titre + résumé",
        "path": "files/terrain/resultats/llm/terrain_gemma4_test_15_tsa.json",
    },
    {
        "label": "8 paragraphes + 20k",
        "path": "files/terrain/resultats/llm/terrain_gemma4_test_12_8p.json",
    },
    {
        "label": "Texte intégral seul",
        "path": "files/terrain/resultats/llm/terrain_llm_litellm_gemma4_fulltext_100.json",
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


@st.cache_data(show_spinner=False)
def load_method_result_rows():
    rows = []
    for item in METHOD_RESULT_RUNS:
        payload = load_result_payload(item["path"])
        if payload is None:
            rows.append(
                {
                    "ordre": item["step"],
                    "méthode": item["method"],
                    "entrée": item["input"],
                    "périmètre": item["scope"],
                    "statut": "manquant",
                    "articles": None,
                    "articles avec match": None,
                    "mots-clés retrouvés": None,
                    "F1 strict": None,
                    "F1 relâché": None,
                }
            )
            continue

        result = extract_result_summary(payload)
        rows.append(
            {
                "ordre": item["step"],
                "méthode": item["method"],
                "entrée": item["input"],
                "périmètre": item["scope"],
                "statut": item["status"],
                "articles": result["articles"],
                "articles avec match": result["articles_with_matches"],
                "mots-clés retrouvés": result["total_matched_keywords"],
                "F1 strict": result["mean_f1"],
                "F1 relâché": result["relaxed_mean_f1"],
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
                "articles avec match": result["articles_with_matches"],
                "mots-clés retrouvés": result["total_matched_keywords"],
                "F1 strict": result["mean_f1"],
                "F1 relâché": result["relaxed_mean_f1"],
            }
        )
    return pd.DataFrame(rows)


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
        reference_keywords = result.get("reference_keywords") or []
        matched_keywords = (result.get("comparison") or {}).get("matched") or []

        rows.append(
            {
                "article_id": result.get("article_id"),
                "revue": result.get("review_slug"),
                "langue": result.get("lang"),
                "titre": result.get("title"),
                "mots-clés généraux": ", ".join(general_keywords),
                "mots-clés spécialisés": ", ".join(specialized_keywords),
                "mots-clés retenus": ", ".join(final_keywords),
                "mots-clés de référence": ", ".join(reference_keywords),
                "matchs": ", ".join(matched_keywords),
                "nombre de matchs": len(matched_keywords),
                "nombre général": len(general_keywords),
                "nombre spécialisé": len(specialized_keywords),
            }
        )

    return pd.DataFrame(rows)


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
        [{"mot-clé général": keyword, "articles": count} for keyword, count in general_counts.items()]
    )
    specialized_frame = pd.DataFrame(
        [{"mot-clé spécialisé": keyword, "articles": count} for keyword, count in specialized_counts.items()]
    )

    if not general_frame.empty:
        general_frame = general_frame.sort_values(["articles", "mot-clé général"], ascending=[False, True])
    if not specialized_frame.empty:
        specialized_frame = specialized_frame.sort_values(["articles", "mot-clé spécialisé"], ascending=[False, True])

    return general_frame.reset_index(drop=True), specialized_frame.reset_index(drop=True)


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
    cols[1].metric("Articles avec mot-clé", f"{metrics['articles_with_keywords']:,}".replace(",", " "))
    cols[2].metric("Occurrences de mots-clés", f"{metrics['keyword_occurrences']:,}".replace(",", " "))
    cols[3].metric("Couverture mots-clés", f"{keyword_coverage:.1f}%")

    st.caption(f"Mots-clés distincts: {metrics['distinct_keywords']:,}".replace(",", " "))


def render_keyword_search(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    st.subheader("Recherche d'un mot-clé")
    keyword_query = st.text_input(
        "Tape un mot-clé ou une partie de mot-clé",
        placeholder="ex. rituel, mémoire, Mexique...",
    )

    matches = search_keywords(review_slugs, year_range, keyword_query, limit=100)
    if matches.empty:
        st.info("Aucun mot-clé ne correspond au filtre courant.")
        return

    if keyword_query.strip():
        st.markdown("**Vue agrégée sur la saisie**")
        query_details = load_query_details(review_slugs, year_range, keyword_query)
        if query_details is not None:
            st.metric("Articles associés à la saisie", f"{query_details['total_articles']:,}".replace(",", " "))

            col_left, col_right = st.columns([1, 1])
            with col_left:
                st.markdown("**Répartition par revue**")
                if query_details["review_breakdown"].empty:
                    st.info("Aucune répartition disponible.")
                else:
                    st.bar_chart(query_details["review_breakdown"].set_index("review_name"))
                    st.dataframe(query_details["review_breakdown"], width="stretch", hide_index=True)

            with col_right:
                st.markdown("**Variantes de mots-clés trouvées**")
                st.dataframe(query_details["matched_keywords"], width="stretch", hide_index=True)

            st.markdown("**Articles associés à la saisie**")
            st.dataframe(query_details["articles"], width="stretch", hide_index=True)

    st.markdown("**Choix d'un mot-clé exact**")
    st.dataframe(matches, width="stretch", hide_index=True)
    selected_keyword = st.selectbox("Choisir un mot-clé exact", matches["keyword"].tolist())
    if not selected_keyword:
        return

    details = load_keyword_details(review_slugs, year_range, selected_keyword)
    if details is None:
        return

    st.metric("Nombre d'articles associes", f"{details['total_articles']:,}".replace(",", " "))

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("**Repartition par revue**")
        if details["review_breakdown"].empty:
            st.info("Aucune repartition disponible.")
        else:
            st.bar_chart(details["review_breakdown"].set_index("review_name"))
            st.dataframe(details["review_breakdown"], width="stretch", hide_index=True)

    with col_right:
        st.markdown("**Evolution annuelle**")
        if details["yearly"].empty:
            st.info("Aucune serie annuelle disponible.")
        else:
            yearly_chart = details["yearly"].set_index("year")
            st.line_chart(yearly_chart)
            st.dataframe(details["yearly"], width="stretch", hide_index=True)

    st.markdown("**Articles associes**")
    articles = details["articles"]
    if articles.empty:
        st.info("Aucun article correspondant.")
    else:
        st.dataframe(articles, width="stretch", hide_index=True)


def render_top_keywords(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    st.subheader("Mots-clés les plus utilises")
    limit = st.slider("Nombre de mots-clés a afficher", min_value=10, max_value=100, value=25, step=5)
    top_keywords = load_top_keywords(review_slugs, year_range, limit)

    if top_keywords.empty:
        st.info("Aucun mot-clé disponible pour les filtres courants.")
        return

    st.bar_chart(top_keywords.set_index("keyword"))
    st.dataframe(top_keywords, width="stretch", hide_index=True)


def render_review_focus(review_slugs: tuple[str, ...], year_range: tuple[int, int] | None):
    st.subheader("Top mots-clés par revue")
    limit = st.slider("Top par revue", min_value=5, max_value=25, value=10, step=5)
    frame = load_top_keywords_by_review(review_slugs, year_range, limit)
    if frame.empty:
        st.info("Aucune donnee disponible pour les filtres courants.")
        return

    st.dataframe(frame, width="stretch", hide_index=True)
    pivot = frame.pivot(index="keyword", columns="review_name", values="article_count").fillna(0).astype(int)
    st.markdown("**Matrice mot-clé / revue**")
    st.dataframe(pivot, width="stretch")


def render_v5_general_specialized_results():
    rows = load_v5_general_specialized_rows()
    if rows.empty:
        st.info("Le fichier de résultats Gemma 4 V5 général/spécialisé n'est pas disponible.")
        return

    st.markdown("**Mots-clés Gemma 4 V5: généraux et spécialisés**")
    st.write(
        "Ce run est le meilleur pour la couverture: il retrouve le plus de mots-clés et touche le plus grand nombre "
        "d'articles. Le tableau ci-dessous montre les deux listes demandées à Gemma 4 pour vérifier la qualité "
        "documentaire article par article."
    )

    cols = st.columns(4)
    cols[0].metric("Articles", format_int(len(rows)))
    cols[1].metric("Articles avec match", format_int((rows["nombre de matchs"] > 0).sum()))
    cols[2].metric("Moyenne mots-clés généraux", f"{rows['nombre général'].mean():.1f}")
    cols[3].metric("Moyenne mots-clés spécialisés", f"{rows['nombre spécialisé'].mean():.1f}")

    general_top, specialized_top = load_v5_general_specialized_top_keywords()
    top_limit = st.slider("Top mots-clés V5 à afficher", min_value=10, max_value=50, value=20, step=5)

    col_general, col_specialized = st.columns([1, 1])
    with col_general:
        st.markdown("**Top mots-clés généraux**")
        if general_top.empty:
            st.info("Aucun mot-clé général disponible.")
        else:
            st.bar_chart(general_top.head(top_limit).set_index("mot-clé général"))
            st.dataframe(general_top.head(top_limit), width="stretch", hide_index=True)

    with col_specialized:
        st.markdown("**Top mots-clés spécialisés**")
        if specialized_top.empty:
            st.info("Aucun mot-clé spécialisé disponible.")
        else:
            st.bar_chart(specialized_top.head(top_limit).set_index("mot-clé spécialisé"))
            st.dataframe(specialized_top.head(top_limit), width="stretch", hide_index=True)

    st.markdown("**Détail par article**")
    query = st.text_input(
        "Filtrer les articles ou les mots-clés V5",
        placeholder="ex. patrimoine, migration, Éditorial...",
    )
    only_matches = st.checkbox("Afficher seulement les articles avec au moins un match", value=False)
    row_limit = st.slider("Nombre d'articles à afficher", min_value=25, max_value=300, value=100, step=25)

    display_rows = rows.copy()
    if query.strip():
        lowered_query = query.strip().lower()
        searchable_columns = [
            "titre",
            "mots-clés généraux",
            "mots-clés spécialisés",
            "mots-clés retenus",
            "mots-clés de référence",
            "matchs",
        ]
        mask = pd.Series(False, index=display_rows.index)
        for column in searchable_columns:
            mask = mask | display_rows[column].fillna("").str.lower().str.contains(lowered_query, regex=False)
        display_rows = display_rows[mask]

    if only_matches:
        display_rows = display_rows[display_rows["nombre de matchs"] > 0]

    columns = [
        "article_id",
        "revue",
        "langue",
        "titre",
        "mots-clés généraux",
        "mots-clés spécialisés",
        "mots-clés retenus",
        "mots-clés de référence",
        "matchs",
        "nombre de matchs",
    ]
    st.dataframe(display_rows[columns].head(row_limit), width="stretch", hide_index=True)


def render_page_intro(caption: str):
    st.title(APP_TITLE)
    st.caption(caption)


def load_mongodb_filters() -> tuple[tuple[str, ...], tuple[int, int] | None] | None:
    try:
        reviews = load_reviews()
    except Exception as exc:
        st.warning(
            "MongoDB n'est pas joignable. Les pages de résultats restent disponibles dans la navigation."
        )
        st.caption(str(exc))
        return None

    if not reviews:
        st.warning("Aucune revue n'est disponible en base. Importe d'abord les donnees Mongo.")
        return None

    review_options = {item["name"]: item["slug"] for item in reviews}
    review_names = list(review_options)
    year_bounds = load_year_bounds()

    with st.sidebar:
        st.header("Filtres")
        selected_review_names = st.multiselect("Revues", options=review_names, default=review_names)
        selected_review_slugs = tuple(review_options[name] for name in selected_review_names)

        year_range = None
        if year_bounds is not None:
            year_range = st.slider("Periode", min_value=year_bounds[0], max_value=year_bounds[1], value=year_bounds)

    if not selected_review_slugs:
        st.info("Choisis au moins une revue dans la barre laterale.")
        return None

    return selected_review_slugs, year_range


def render_results_page():
    render_page_intro("Page de comparaison des méthodes NLP et LLM sur les fichiers de résultats.")
    render_method_results()


def render_mongodb_overview_page():
    render_page_intro("Page de synthèse des articles et mots-clés importés dans MongoDB.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)


def render_keyword_search_page():
    render_page_intro("Page de recherche et d'analyse d'un mot-clé dans la base MongoDB.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)
    render_keyword_search(selected_review_slugs, year_range)


def render_top_keywords_page():
    render_page_intro("Page des mots-clés les plus fréquents dans la base MongoDB.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)
    render_top_keywords(selected_review_slugs, year_range)


def render_review_comparison_page():
    render_page_intro("Page de comparaison des mots-clés dominants par revue.")
    filters = load_mongodb_filters()
    if filters is None:
        return
    selected_review_slugs, year_range = filters
    render_metrics(selected_review_slugs, year_range)
    render_review_focus(selected_review_slugs, year_range)


def render_method_results():
    st.subheader("Évolution des méthodes d'extraction")
    st.caption(
        "Comparaison des résultats obtenus sur `terrain` pour suivre le passage des méthodes NLP classiques vers Gemma 4."
    )

    frame = load_method_result_rows()
    completed = frame.dropna(subset=["F1 strict"]).copy()
    if completed.empty:
        st.info("Aucun fichier de résultat n'est disponible.")
        return

    numeric_columns = ["articles", "articles avec match", "mots-clés retrouvés", "F1 strict", "F1 relâché"]
    for column in numeric_columns:
        completed[column] = pd.to_numeric(completed[column], errors="coerce")

    best_f1 = completed.loc[completed["F1 strict"].idxmax()]
    best_matches = completed.loc[completed["articles avec match"].idxmax()]
    best_keywords = completed.loc[completed["mots-clés retrouvés"].idxmax()]

    cols = st.columns(3)
    cols[0].metric("Meilleur F1 strict", format_score(best_f1["F1 strict"]), best_f1["méthode"])
    cols[1].metric("Meilleure couverture", format_int(best_matches["articles avec match"]), best_matches["méthode"])
    cols[2].metric("Mots-clés retrouvés", format_int(best_keywords["mots-clés retrouvés"]), best_keywords["méthode"])

    display_frame = frame.copy()
    display_frame["articles"] = display_frame["articles"].map(format_int)
    display_frame["articles avec match"] = display_frame["articles avec match"].map(format_int)
    display_frame["mots-clés retrouvés"] = display_frame["mots-clés retrouvés"].map(format_int)
    display_frame["F1 strict"] = display_frame["F1 strict"].map(format_score)
    display_frame["F1 relâché"] = display_frame["F1 relâché"].map(format_score)

    st.markdown("**Tableau comparatif**")
    st.dataframe(
        display_frame.sort_values("ordre").drop(columns=["ordre"]),
        width="stretch",
        hide_index=True,
    )

    chart_frame = completed.sort_values("ordre").set_index("méthode")
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("**F1 par méthode**")
        st.bar_chart(chart_frame[["F1 strict", "F1 relâché"]])
    with col_right:
        st.markdown("**Couverture des matchs**")
        st.bar_chart(chart_frame[["articles avec match", "mots-clés retrouvés"]])

    st.markdown("**Lecture des résultats**")
    st.write(
        "Les méthodes classiques donnent une base de comparaison utile, mais elles restent nettement derrière "
        "Gemma 4. Le TF-IDF progresse avec un peu de texte intégral, tandis que KeyBERT reste faible sur ce corpus. "
        "Les meilleurs résultats full dataset viennent des variantes Gemma 4 avec vocabulaire contrôlé ou contexte "
        "resserré. Le prompt V5 général/spécialisé retrouve plus de mots-clés et couvre plus d'articles, mais son F1 "
        "baisse parce qu'il prédit presque deux fois plus de mots-clés."
    )

    st.info(
        "Le rerun KeyBERT fulltext complet et le run Gemma 3 local sur 891 articles ont été arrêtés car ils étaient "
        "trop longs pour une reproduction pratique. Le tableau conserve le KeyBERT fulltext historique, qui montre "
        "déjà le coût et la faiblesse de cette configuration."
    )

    context_frame = load_context_comparison_rows()
    if context_frame.empty:
        return

    st.markdown("**Titre et résumé contre texte intégral**")
    context_display = context_frame.copy()
    context_display["articles"] = context_display["articles"].map(format_int)
    context_display["articles avec match"] = context_display["articles avec match"].map(format_int)
    context_display["mots-clés retrouvés"] = context_display["mots-clés retrouvés"].map(format_int)
    context_display["F1 strict"] = context_display["F1 strict"].map(format_score)
    context_display["F1 relâché"] = context_display["F1 relâché"].map(format_score)
    st.dataframe(context_display, width="stretch", hide_index=True)

    context_chart = context_frame.set_index("configuration")
    st.bar_chart(context_chart[["F1 strict", "F1 relâché"]])
    st.write(
        "Sur tout le dataset, `titre + résumé` reste proche du meilleur contexte 8 paragraphes + 20k, mais légèrement "
        "en dessous. Le texte intégral apporte parfois des mots-clés supplémentaires, mais il ajoute aussi du bruit "
        "documentaire. Le prompt V5 confirme cette tension: il augmente fortement le rappel et le nombre de matchs, "
        "au prix d'une précision plus faible."
    )

    render_v5_general_specialized_results()


def render_app():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    page = st.navigation(
        {
            "Résultats": [
                st.Page(render_results_page, title="Résultats méthodes", url_path="resultats", default=True),
            ],
            "MongoDB": [
                st.Page(render_mongodb_overview_page, title="Vue d'ensemble", url_path="mongodb"),
                st.Page(render_keyword_search_page, title="Recherche mot-clé", url_path="recherche-mot-cle"),
                st.Page(render_top_keywords_page, title="Top mots-clés", url_path="top-mots-cles"),
                st.Page(render_review_comparison_page, title="Comparaison par revue", url_path="comparaison-revue"),
            ],
        },
        position="sidebar",
        expanded=True,
    )
    page.run()


if __name__ == "__main__":
    render_app()
