from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from openedition_scraper.bahia.clustering import run_clustering
from openedition_scraper.bahia.diagnostic import build_diagnostic, load_json, write_diagnostic_outputs
from openedition_scraper.llm.client import DEFAULT_LITELLM_URL
from openedition_scraper.llm.pipeline import process_articles
from openedition_scraper.nlp.preprocess import normalize_keyword
from openedition_scraper.reviews import get_review_config


RESULTS_DIR = Path("files/cal/resultats")
PACTOLS_VOCABULARY_PATH = Path("files/thesaurus/pactols/pactols_concepts_fr.json")
RUN_DIR = RESULTS_DIR
PREPARED_ARTICLES_PATH = RUN_DIR / "selected/dataset/cal_articles_all_french_keywords.json"
FILTER_REPORT_PATH = RUN_DIR / "selected/dataset/cal_french_keyword_filter_report.json"
LLM_OUTPUT_PATH = RUN_DIR / "selected/llm/cal_gemma4_v7_pactols_strict_fr_general_specialized_8p20k_full_dataset.json"
DIAGNOSTIC_DIR = RUN_DIR / "bahia/diagnostic"
INTERPRETATION_DIR = RUN_DIR / "bahia/interpretation"
GEMMA_CLUSTER_DIR = RUN_DIR / "bahia/clustering/gemma"
HUMAN_CLUSTER_DIR = RUN_DIR / "bahia/clustering/human"
COOCCURRENCE_DIR = RUN_DIR / "bahia/graphs/cooccurrence"
KMEANS_GRAPH_DIR = RUN_DIR / "bahia/graphs/kmeans_distance"

OBVIOUS_NON_FRENCH_TOKENS = {
    "del",
    "los",
    "las",
    "y",
    "por",
    "para",
    "sobre",
    "entre",
    "con",
    "sem",
    "dos",
    "das",
    "uma",
    "uno",
    "una",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the full CAL French-keyword study: LLM, BAHIA diagnostic, interpretation, clusters and graphs."
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional article limit for a test run.")
    parser.add_argument("--force", action="store_true", help="Recompute files even if they already exist.")
    parser.add_argument("--prepare-only", action="store_true", help="Only create the prepared CAL French-keyword dataset.")
    parser.add_argument("--skip-llm", action="store_true", help="Reuse an existing LLM output.")
    parser.add_argument("--dry-run-llm", action="store_true", help="Create LLM prompts without calling the model.")
    parser.add_argument("--skip-clustering", action="store_true", help="Stop after BAHIA diagnostic and interpretation files.")
    parser.add_argument("--skip-graphs", action="store_true", help="Create clusters but skip co-occurrence and KMeans graph exports.")
    parser.add_argument("--provider", choices=["litellm", "ollama"], default="litellm")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--api-base-url", default=os.getenv("LITELLM_API_BASE_URL", DEFAULT_LITELLM_URL))
    parser.add_argument("--api-key-env", default="LITELLM_API_KEY")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--max-fulltext-paragraphs", type=int, default=8)
    parser.add_argument("--max-input-chars", type=int, default=20000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-predict", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--fuzzy-threshold", type=int, default=85)
    parser.add_argument("--controlled-vocab-fuzzy-threshold", type=int, default=90)
    parser.add_argument("--pactols-vocabulary", type=Path, default=PACTOLS_VOCABULARY_PATH)
    parser.add_argument("--pactols-candidate-count", type=int, default=120)
    parser.add_argument("--semantic-backend", choices=["auto", "tfidf", "token_overlap"], default="tfidf")
    parser.add_argument(
        "--embedding-backend",
        choices=["none", "auto", "sentence-transformers", "tfidf", "token_overlap"],
        default="none",
        help="Use sentence-transformers for a KeyBERT-like embedding score. Requires uv sync --extra nlp.",
    )
    parser.add_argument("--embedding-model", default="paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--gemma-k-min", type=int, default=3)
    parser.add_argument("--gemma-k-max", type=int, default=8)
    parser.add_argument("--human-k-min", type=int, default=3)
    parser.add_argument("--human-k-max", type=int, default=8)
    return parser.parse_args()


def configure_paths(args):
    global RUN_DIR
    global PREPARED_ARTICLES_PATH
    global FILTER_REPORT_PATH
    global LLM_OUTPUT_PATH
    global DIAGNOSTIC_DIR
    global INTERPRETATION_DIR
    global GEMMA_CLUSTER_DIR
    global HUMAN_CLUSTER_DIR
    global COOCCURRENCE_DIR
    global KMEANS_GRAPH_DIR

    if args.limit is None and not args.dry_run_llm:
        RUN_DIR = RESULTS_DIR
    else:
        limit_label = f"limit_{args.limit}" if args.limit is not None else "full"
        dry_label = "_dry" if args.dry_run_llm else ""
        RUN_DIR = RESULTS_DIR / "archive" / "tests" / f"{limit_label}{dry_label}"

    PREPARED_ARTICLES_PATH = RUN_DIR / "selected/dataset/cal_articles_all_french_keywords.json"
    FILTER_REPORT_PATH = RUN_DIR / "selected/dataset/cal_french_keyword_filter_report.json"
    LLM_OUTPUT_PATH = RUN_DIR / "selected/llm/cal_gemma4_v7_pactols_strict_fr_general_specialized_8p20k_full_dataset.json"
    DIAGNOSTIC_DIR = RUN_DIR / "bahia/diagnostic"
    INTERPRETATION_DIR = RUN_DIR / "bahia/interpretation"
    GEMMA_CLUSTER_DIR = RUN_DIR / "bahia/clustering/gemma"
    HUMAN_CLUSTER_DIR = RUN_DIR / "bahia/clustering/human"
    COOCCURRENCE_DIR = RUN_DIR / "bahia/graphs/cooccurrence"
    KMEANS_GRAPH_DIR = RUN_DIR / "bahia/graphs/kmeans_distance"


def load_env_file():
    env_path = Path(".env")
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def looks_french_keyword(keyword: str) -> bool:
    normalized = normalize_keyword(keyword, aggressive=False, language="fr")
    if not normalized:
        return False
    tokens = normalized.split()
    token_set = set(tokens)

    if token_set & OBVIOUS_NON_FRENCH_TOKENS:
        return False
    if any(token.endswith(("cion", "ciones", "cao", "coes", "ção", "ções")) for token in tokens):
        return False
    if any(char in keyword for char in "ñãõ¿¡"):
        return False
    return True


def prepare_cal_articles(limit: int | None = None) -> dict:
    review = get_review_config("cal")
    articles = load_json(review.dataset_dir / "articles.json")
    if limit is not None:
        articles = articles[:limit]

    prepared = []
    removed_counter = Counter()
    kept_counter = Counter()
    language_counter = Counter()
    for article in articles:
        cloned = dict(article)
        original_lang = cloned.get("lang")
        language_counter[str(original_lang or "")] += 1
        cloned["original_lang"] = original_lang
        cloned["lang"] = "fr"
        cloned["keyword_language_policy"] = "forced_french_output_and_french_reference_keywords"

        kept = []
        removed = []
        for keyword in cloned.get("source_keywords", []) or []:
            if looks_french_keyword(keyword):
                kept.append(keyword)
                kept_counter[keyword] += 1
            else:
                removed.append(keyword)
                removed_counter[keyword] += 1
        cloned["source_keywords_original"] = cloned.get("source_keywords", []) or []
        cloned["source_keywords_removed_non_french"] = removed
        cloned["source_keywords"] = kept
        prepared.append(cloned)

    PREPARED_ARTICLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREPARED_ARTICLES_PATH.write_text(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "input": str(review.dataset_dir / "articles.json"),
        "output": str(PREPARED_ARTICLES_PATH),
        "article_count": len(prepared),
        "original_language_counts": dict(sorted(language_counter.items())),
        "articles_with_french_reference_keywords": sum(1 for article in prepared if article.get("source_keywords")),
        "kept_keyword_occurrences": sum(kept_counter.values()),
        "removed_keyword_occurrences": sum(removed_counter.values()),
        "top_removed_keywords": [{"keyword": key, "count": value} for key, value in removed_counter.most_common(50)],
        "policy": "All CAL articles are kept. LLM output is forced to French by setting lang='fr'. Human reference keywords are filtered with a conservative non-French heuristic.",
    }
    FILTER_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FILTER_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"articles": prepared, "report": report}


def run_llm_step(args, articles: list[dict]) -> dict:
    if not args.pactols_vocabulary.exists():
        raise FileNotFoundError(
            f"Le vocabulaire PACTOLS n'existe pas: {args.pactols_vocabulary}. "
            "Lance d'abord `uv run openedition-pactols-import`."
        )
    if args.skip_llm and LLM_OUTPUT_PATH.exists():
        return load_json(LLM_OUTPUT_PATH)
    if args.skip_llm:
        raise FileNotFoundError(f"--skip-llm demandé mais le fichier n'existe pas: {LLM_OUTPUT_PATH}")
    if LLM_OUTPUT_PATH.exists() and not args.force:
        existing = load_json(LLM_OUTPUT_PATH)
        if not existing.get("meta", {}).get("dry_run") or args.dry_run_llm:
            return existing
    if args.provider == "litellm" and not args.dry_run_llm and not os.environ.get(args.api_key_env):
        raise ValueError(f"Le provider litellm nécessite la variable {args.api_key_env}.")

    max_fulltext_paragraphs = args.max_fulltext_paragraphs
    if max_fulltext_paragraphs <= 0:
        max_fulltext_paragraphs = None

    payload = process_articles(
        articles,
        input_mode="title_subtitle_abstract_fulltext",
        max_fulltext_paragraphs=max_fulltext_paragraphs,
        top_n=args.top_n,
        max_input_chars=args.max_input_chars,
        provider=args.provider,
        model=args.model,
        api_base_url=args.api_base_url,
        api_key=os.environ.get(args.api_key_env),
        temperature=args.temperature,
        num_predict=args.num_predict,
        timeout=args.timeout,
        fuzzy_threshold=args.fuzzy_threshold,
        controlled_vocabulary=True,
        controlled_vocab_fuzzy_threshold=args.controlled_vocab_fuzzy_threshold,
        controlled_vocabulary_path=args.pactols_vocabulary,
        strict_controlled_vocabulary=True,
        controlled_vocabulary_candidate_count=args.pactols_candidate_count,
        dry_run=args.dry_run_llm,
        compact=False,
    )
    payload["meta"]["input_path"] = str(PREPARED_ARTICLES_PATH)
    payload["meta"]["review_slug"] = "cal"
    payload["meta"]["keyword_language_policy"] = "french"
    LLM_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LLM_OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def run_diagnostic_step(args, articles: list[dict], llm_payload: dict) -> dict:
    payload = build_diagnostic(
        articles,
        llm_payload,
        review_slug="cal",
        semantic_backend=args.semantic_backend,
        embedding_backend=args.embedding_backend,
        embedding_model=args.embedding_model,
        variant_threshold=88,
        distant_threshold=0.7,
    )
    write_diagnostic_outputs(payload, DIAGNOSTIC_DIR, review_slug="cal")
    return payload


def write_interpretation_outputs(diagnostic_payload: dict):
    INTERPRETATION_DIR.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(diagnostic_payload["rows"])
    issues = pd.DataFrame(diagnostic_payload["issues"])
    if rows.empty:
        return

    score_columns = [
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
    ]
    rows.groupby("source_category")[score_columns].mean().round(4).reset_index().to_csv(
        INTERPRETATION_DIR / "scores_by_source.csv",
        index=False,
    )
    pd.crosstab(rows["source_category"], rows["keyword_type"]).to_csv(INTERPRETATION_DIR / "source_x_type.csv")
    pd.crosstab(rows["source_category"], rows["keyword_type"], normalize="index").round(4).to_csv(
        INTERPRETATION_DIR / "source_x_type_percent.csv"
    )
    rows[rows["source_category"] == "specialized"].sort_values(
        ["text_distance", "tfidf_similarity_score"],
        ascending=[True, False],
    ).head(100).to_csv(INTERPRETATION_DIR / "top_close_specialized_keywords.csv", index=False)
    rows[rows["source"].eq("gemma")].sort_values("text_distance", ascending=False).head(100).to_csv(
        INTERPRETATION_DIR / "top_distant_suggested_keywords.csv",
        index=False,
    )
    if not issues.empty:
        issues["issue_type"].value_counts().rename_axis("issue_type").reset_index(name="count").to_csv(
            INTERPRETATION_DIR / "issue_counts.csv",
            index=False,
        )
        issues[issues["issue_type"].eq("human_keyword_not_retrieved")].head(200).to_csv(
            INTERPRETATION_DIR / "human_keywords_not_retrieved_examples.csv",
            index=False,
        )
        issues[issues["issue_type"].isin(["duplicate_exact", "duplicate_general_specialized", "variant_lexical"])].head(200).to_csv(
            INTERPRETATION_DIR / "duplicate_and_variant_examples.csv",
            index=False,
        )
        issues[issues["issue_type"].eq("frequent_suggested_not_human")].to_csv(
            INTERPRETATION_DIR / "frequent_suggested_not_human.csv",
            index=False,
        )
        issues.groupby("article_id").size().sort_values(ascending=False).head(100).rename("issue_count").reset_index().to_csv(
            INTERPRETATION_DIR / "articles_with_most_issues.csv",
            index=False,
        )


def run_graph_command(args: list[str]):
    command = [sys.executable, "-m", *args]
    subprocess.run(command, check=True)


def run_graph_steps(gemma_k: int, human_k: int):
    keyword_csv = DIAGNOSTIC_DIR / "cal_bahia_diagnostic_keywords.csv"
    run_graph_command(
        [
            "openedition_scraper.bahia.cooccurrence",
            "--review",
            "cal",
            "--input",
            str(keyword_csv),
            "--output-dir",
            str(COOCCURRENCE_DIR),
        ]
    )
    run_graph_command(
        [
            "openedition_scraper.bahia.kmeans_distance_graph",
            "--review",
            "cal",
            "--gemma-clusters",
            str(GEMMA_CLUSTER_DIR / f"keyword_clusters_k{gemma_k}.csv"),
            "--gemma-summary",
            str(GEMMA_CLUSTER_DIR / "clustering_summary.json"),
            "--human-clusters",
            str(HUMAN_CLUSTER_DIR / f"human_keyword_clusters_k{human_k}.csv"),
            "--human-summary",
            str(HUMAN_CLUSTER_DIR / "human_clustering_summary.json"),
            "--output-dir",
            str(KMEANS_GRAPH_DIR),
        ]
    )


def write_run_summary(summary: dict):
    path = RUN_DIR / "cal_full_study_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    load_env_file()
    args = parse_args()
    configure_paths(args)
    prepared = prepare_cal_articles(limit=args.limit)
    articles = prepared["articles"]
    if args.prepare_only:
        summary = {
            "prepared_articles": str(PREPARED_ARTICLES_PATH),
            "filter_report": str(FILTER_REPORT_PATH),
            "article_count": len(articles),
            "filter_summary": prepared["report"],
        }
        write_run_summary(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    llm_payload = run_llm_step(args, articles)
    diagnostic_payload = run_diagnostic_step(args, articles, llm_payload)
    write_interpretation_outputs(diagnostic_payload)
    if args.skip_clustering:
        summary = {
            "prepared_articles": str(PREPARED_ARTICLES_PATH),
            "filter_report": str(FILTER_REPORT_PATH),
            "llm_output": str(LLM_OUTPUT_PATH),
            "diagnostic_dir": str(DIAGNOSTIC_DIR),
            "interpretation_dir": str(INTERPRETATION_DIR),
            "article_count": len(articles),
            "llm_summary": llm_payload.get("summary"),
            "diagnostic_summary": diagnostic_payload.get("summary"),
        }
        write_run_summary(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    gemma_cluster = run_clustering(
        DIAGNOSTIC_DIR / "cal_bahia_diagnostic_keywords.csv",
        GEMMA_CLUSTER_DIR,
        source="gemma",
        k_min=args.gemma_k_min,
        k_max=args.gemma_k_max,
    )
    human_cluster = run_clustering(
        DIAGNOSTIC_DIR / "cal_bahia_diagnostic_keywords.csv",
        HUMAN_CLUSTER_DIR,
        source="human",
        k_min=args.human_k_min,
        k_max=args.human_k_max,
    )
    gemma_k = int(gemma_cluster["summary"]["selected_k"])
    human_k = int(human_cluster["summary"]["selected_k"])
    if not args.skip_graphs:
        run_graph_steps(gemma_k=gemma_k, human_k=human_k)

    summary = {
        "prepared_articles": str(PREPARED_ARTICLES_PATH),
        "filter_report": str(FILTER_REPORT_PATH),
        "llm_output": str(LLM_OUTPUT_PATH),
        "diagnostic_dir": str(DIAGNOSTIC_DIR),
        "interpretation_dir": str(INTERPRETATION_DIR),
        "gemma_cluster_dir": str(GEMMA_CLUSTER_DIR),
        "human_cluster_dir": str(HUMAN_CLUSTER_DIR),
        "cooccurrence_dir": str(COOCCURRENCE_DIR),
        "kmeans_graph_dir": str(KMEANS_GRAPH_DIR),
        "article_count": len(articles),
        "llm_summary": llm_payload.get("summary"),
        "diagnostic_summary": diagnostic_payload.get("summary"),
        "gemma_selected_k": gemma_k,
        "human_selected_k": human_k,
    }
    write_run_summary(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
