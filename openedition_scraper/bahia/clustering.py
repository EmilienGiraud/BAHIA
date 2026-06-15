from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd


DEFAULT_FEATURES = [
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
    "log_global_frequency",
    "matched_human_keyword",
    "is_generic_candidate",
]

PALETTE = [
    "#2f5d8c",
    "#d66a2c",
    "#2a9d8f",
    "#8f5fbf",
    "#b33f62",
    "#5f8f3f",
    "#c49102",
    "#3f7cac",
    "#8a6a43",
    "#4f6f52",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Cluster BAHIA keyword diagnostic rows with KMeans.")
    parser.add_argument("--input", required=True, help="Path to *_bahia_diagnostic_keywords.csv.")
    parser.add_argument("--output-dir", required=True, help="Directory where clustering files will be written.")
    parser.add_argument("--source", choices=["gemma", "human"], default="gemma")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--selected-k", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=12)
    return parser.parse_args()


def clean_value(value: object) -> str:
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if source == "human":
        selected = frame[frame["source_category"] == "human"].copy()
    else:
        selected = frame[frame["source_category"].isin(["general", "specialized"])].copy()
    selected = selected[clean_series(selected.get("normalized_keyword")) != ""]
    return selected.reset_index(drop=True)


def clean_series(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype=str)
    return series.fillna("").astype(str).str.strip()


def prepare_features(frame: pd.DataFrame, features: list[str] | None = None) -> list[str]:
    features = list(features or DEFAULT_FEATURES)
    if "log_global_frequency" not in frame:
        frame["log_global_frequency"] = pd.to_numeric(frame.get("global_frequency", 0), errors="coerce").fillna(0).map(
            lambda value: math.log1p(max(0.0, float(value)))
        )
    for feature in features:
        if feature not in frame:
            frame[feature] = 0.0
        if frame[feature].dtype == bool:
            frame[feature] = frame[feature].astype(int)
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce").fillna(0.0)
    return features


def choose_k(frame: pd.DataFrame, features: list[str], k_min: int, k_max: int, selected_k: int | None):
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("Le clustering nécessite scikit-learn. Lance: uv sync --extra nlp") from exc

    if len(frame) < 3:
        raise ValueError("Not enough rows to cluster.")

    k_min = max(2, min(k_min, len(frame) - 1))
    k_max = max(k_min, min(k_max, len(frame) - 1))
    scaler = StandardScaler()
    matrix = scaler.fit_transform(frame[features])

    selection_rows = []
    models = {}
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(matrix)
        silhouette = silhouette_score(matrix, labels) if len(set(labels)) > 1 else 0.0
        selection_rows.append({"k": k, "inertia": round(float(model.inertia_), 4), "silhouette": round(float(silhouette), 4)})
        models[k] = (model, labels)

    if selected_k is None:
        best_row = max(selection_rows, key=lambda row: (row["silhouette"], -row["k"]))
        selected_k = int(best_row["k"])
    if selected_k not in models:
        raise ValueError(f"selected_k={selected_k} is outside the tested range.")
    return matrix, scaler, selection_rows, selected_k, models[selected_k]


def add_pca_coordinates(frame: pd.DataFrame, matrix, labels) -> tuple[pd.DataFrame, list[float]]:
    from sklearn.decomposition import PCA

    if matrix.shape[1] < 2 or matrix.shape[0] < 2:
        frame["pca_x"] = 0.0
        frame["pca_y"] = 0.0
        return frame, [0.0, 0.0]

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(matrix)
    frame = frame.copy()
    frame["cluster"] = labels
    frame["pca_x"] = coords[:, 0]
    frame["pca_y"] = coords[:, 1]
    return frame, [round(float(value), 4) for value in pca.explained_variance_ratio_]


def profile_rows(frame: pd.DataFrame, features: list[str]) -> list[dict]:
    rows = []
    for cluster, group in frame.groupby("cluster"):
        type_counts = Counter(clean_value(value) for value in group.get("keyword_type", []) if clean_value(value))
        source_counts = Counter(clean_value(value) for value in group.get("source_category", []) if clean_value(value))
        top_keywords = (
            group["keyword"].fillna("").astype(str).str.strip().value_counts().head(8).index.tolist()
            if "keyword" in group
            else []
        )
        row = {
            "cluster": int(cluster),
            "row_count": int(len(group)),
            "article_count": int(group["article_id"].nunique()) if "article_id" in group else int(len(group)),
            "main_keyword_type": type_counts.most_common(1)[0][0] if type_counts else "",
            "source_categories": "; ".join(sorted(source_counts)),
            "top_keywords": "; ".join(top_keywords),
        }
        for feature in features:
            row[f"mean_{feature}"] = round(float(group[feature].mean()), 4)
        rows.append(row)
    return sorted(rows, key=lambda row: row["cluster"])


def example_rows(frame: pd.DataFrame, max_examples: int) -> list[dict]:
    rows = []
    sort_columns = [column for column in ["cluster", "text_distance", "tfidf_similarity_score"] if column in frame]
    sorted_frame = frame.sort_values(sort_columns, ascending=[True, False, False][: len(sort_columns)])
    for cluster, group in sorted_frame.groupby("cluster"):
        for item in group.head(max_examples).to_dict("records"):
            rows.append(
                {
                    "cluster": int(cluster),
                    "article_id": item.get("article_id", ""),
                    "title": item.get("title", ""),
                    "keyword": item.get("keyword", ""),
                    "source_category": item.get("source_category", ""),
                    "keyword_type": item.get("keyword_type", ""),
                    "text_distance": item.get("text_distance", ""),
                    "lexical_score": item.get("lexical_score", ""),
                    "tfidf_similarity_score": item.get("tfidf_similarity_score", ""),
                }
            )
    return rows


def render_scatter_svg(frame: pd.DataFrame, title: str) -> str:
    width, height = 1100, 760
    margin = 70
    xs = frame["pca_x"].tolist()
    ys = frame["pca_y"].tolist()
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    def scale(value, low, high, size):
        if high == low:
            return margin + size / 2
        return margin + ((value - low) / (high - low)) * size

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>text{font-family:Arial,sans-serif}.title{font-size:24px;font-weight:700}.small{font-size:12px;fill:#444}.dot{opacity:.72}</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="38" y="42" class="title">{html.escape(title)}</text>',
    ]
    sample = frame if len(frame) <= 1800 else frame.sample(1800, random_state=42)
    for row in sample.to_dict("records"):
        x = scale(float(row["pca_x"]), min_x, max_x, width - margin * 2)
        y = height - scale(float(row["pca_y"]), min_y, max_y, height - margin * 2)
        cluster = int(row["cluster"])
        color = PALETTE[cluster % len(PALETTE)]
        label = html.escape(str(row.get("keyword", "")))
        parts.append(f'<circle class="dot" cx="{x:.2f}" cy="{y:.2f}" r="4.2" fill="{color}"><title>{label} | cluster {cluster}</title></circle>')
    parts.append(f'<text x="38" y="{height - 28}" class="small">PCA projection of standardized keyword metrics. Color = KMeans cluster.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_sizes_svg(profiles: list[dict], title: str) -> str:
    width, height = 900, 520
    max_count = max((row["row_count"] for row in profiles), default=1)
    bar_h = 28
    gap = 14
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>text{font-family:Arial,sans-serif}.title{font-size:22px;font-weight:700}.label{font-size:13px}</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="36" y="42" class="title">{html.escape(title)}</text>',
    ]
    for index, row in enumerate(profiles):
        y = 78 + index * (bar_h + gap)
        bar_w = 690 * row["row_count"] / max_count
        color = PALETTE[int(row["cluster"]) % len(PALETTE)]
        parts.append(f'<text x="36" y="{y + 19}" class="label">cluster {row["cluster"]}</text>')
        parts.append(f'<rect x="130" y="{y}" width="{bar_w:.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{140 + bar_w:.1f}" y="{y + 19}" class="label">{row["row_count"]} rows</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_heatmap_svg(profiles: list[dict], features: list[str], title: str) -> str:
    cell_w, cell_h = 92, 34
    width = 230 + len(features) * cell_w
    height = 110 + len(profiles) * cell_h
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>text{font-family:Arial,sans-serif}.title{font-size:22px;font-weight:700}.label{font-size:11px}</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="28" y="38" class="title">{html.escape(title)}</text>',
    ]
    for col, feature in enumerate(features):
        x = 190 + col * cell_w
        parts.append(f'<text x="{x}" y="84" class="label" transform="rotate(-35 {x} 84)">{html.escape(feature.replace("_", " "))}</text>')
    for row_index, row in enumerate(profiles):
        y = 96 + row_index * cell_h
        parts.append(f'<text x="28" y="{y + 22}" class="label">cluster {row["cluster"]}</text>')
        for col, feature in enumerate(features):
            value = float(row.get(f"mean_{feature}", 0.0))
            value = max(0.0, min(1.0, value if feature != "log_global_frequency" else value / 4))
            intensity = int(245 - value * 155)
            color = f"rgb({intensity},{intensity + 6},{255 - int(value * 55)})"
            x = 190 + col * cell_w
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w - 2}" height="{cell_h - 2}" fill="{color}"><title>{feature}: {row.get(f"mean_{feature}", 0)}</title></rect>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_dashboard(title: str, scatter_svg: str, sizes_svg: str, heatmap_svg: str, summary: dict) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #1f2933; }}
    .metric {{ display: inline-block; margin: 0 18px 18px 0; padding: 10px 14px; border: 1px solid #d7dde5; border-radius: 6px; }}
    .metric strong {{ display: block; font-size: 24px; }}
    .panel {{ margin: 26px 0; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="metric"><span>Rows</span><strong>{summary.get("row_count", 0)}</strong></div>
  <div class="metric"><span>Selected k</span><strong>{summary.get("selected_k", "")}</strong></div>
  <div class="metric"><span>Silhouette</span><strong>{summary.get("selected_silhouette", "")}</strong></div>
  <div class="panel">{scatter_svg}</div>
  <div class="panel">{sizes_svg}</div>
  <div class="panel">{heatmap_svg}</div>
</body>
</html>
"""


def run_clustering(
    input_path: Path,
    output_dir: Path,
    *,
    source: str,
    k_min: int = 3,
    k_max: int = 8,
    selected_k: int | None = None,
    max_examples: int = 12,
) -> dict:
    frame = pd.read_csv(input_path)
    frame = source_frame(frame, source)
    features = prepare_features(frame)
    matrix, _, model_rows, selected_k, model_and_labels = choose_k(frame, features, k_min, k_max, selected_k)
    _, labels = model_and_labels
    clustered, pca_ratio = add_pca_coordinates(frame, matrix, labels)
    profiles = profile_rows(clustered, features)
    examples = example_rows(clustered, max_examples)

    selected_model = next(row for row in model_rows if row["k"] == selected_k)
    prefix = "human_" if source == "human" else ""
    title_source = "Human keywords" if source == "human" else "Gemma keywords"
    summary = {
        "source": source,
        "row_count": int(len(clustered)),
        "selected_k": int(selected_k),
        "selected_silhouette": selected_model["silhouette"],
        "features": features,
        "pca_explained_variance_ratio": pca_ratio,
        "files": {
            "model_selection": str(output_dir / f"{prefix}model_selection.csv"),
            "best_profiles": str(output_dir / f"{prefix}cluster_profiles_k{selected_k}.csv"),
            "best_examples": str(output_dir / f"{prefix}cluster_examples_k{selected_k}.csv"),
            "best_clusters": str(output_dir / f"{prefix}keyword_clusters_k{selected_k}.csv"),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / f"{prefix}model_selection.csv", model_rows)
    write_csv(output_dir / f"{prefix}cluster_profiles_k{selected_k}.csv", profiles)
    write_csv(output_dir / f"{prefix}cluster_examples_k{selected_k}.csv", examples)
    clustered.to_csv(output_dir / f"{prefix}keyword_clusters_k{selected_k}.csv", index=False)

    scatter_svg = render_scatter_svg(clustered, f"{title_source} clusters k={selected_k}")
    sizes_svg = render_sizes_svg(profiles, f"{title_source} cluster sizes")
    heatmap_svg = render_heatmap_svg(profiles, features, f"{title_source} cluster profiles")
    (output_dir / f"{prefix}cluster_pca_scatter_k{selected_k}.svg").write_text(scatter_svg, encoding="utf-8")
    (output_dir / f"{prefix}cluster_sizes_k{selected_k}.svg").write_text(sizes_svg, encoding="utf-8")
    (output_dir / f"{prefix}cluster_profile_heatmap_k{selected_k}.svg").write_text(heatmap_svg, encoding="utf-8")
    (output_dir / f"{prefix}cluster_dashboard_k{selected_k}.html").write_text(
        render_dashboard(f"{title_source} clusters", scatter_svg, sizes_svg, heatmap_svg, summary),
        encoding="utf-8",
    )

    summary_path = output_dir / ("human_clustering_summary.json" if source == "human" else "clustering_summary.json")
    write_json(summary_path, summary)
    return {"summary": summary, "summary_path": str(summary_path)}


def main():
    args = parse_args()
    result = run_clustering(
        Path(args.input),
        Path(args.output_dir),
        source=args.source,
        k_min=args.k_min,
        k_max=args.k_max,
        selected_k=args.selected_k,
        max_examples=args.max_examples,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

