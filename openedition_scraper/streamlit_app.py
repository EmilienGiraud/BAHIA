from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

from openedition_scraper.db.mongo import MongoBackend


APP_TITLE = "Explorateur de mots-clés OpenEdition"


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


def render_app():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption("Interface Streamlit branchee sur MongoDB pour explorer les mots-clés des revues scrapees.")

    try:
        reviews = load_reviews()
    except Exception as exc:
        st.error(f"Impossible de joindre MongoDB: {exc}")
        st.stop()

    if not reviews:
        st.warning("Aucune revue n'est disponible en base. Importe d'abord les donnees Mongo.")
        st.stop()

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
        st.stop()

    render_metrics(selected_review_slugs, year_range)

    tab_search, tab_top, tab_review = st.tabs(
        ["Recherche mot-clé", "Top mots-clés", "Comparaison par revue"]
    )
    with tab_search:
        render_keyword_search(selected_review_slugs, year_range)
    with tab_top:
        render_top_keywords(selected_review_slugs, year_range)
    with tab_review:
        render_review_focus(selected_review_slugs, year_range)


if __name__ == "__main__":
    render_app()
