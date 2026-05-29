from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from openedition_scraper.reviews import get_review_config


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
    parser = argparse.ArgumentParser(description="Build KMeans-distance keyword graphs from BAHIA clustering outputs.")
    parser.add_argument("--review", default="terrain", help="Review slug defined in reviews.py.")
    parser.add_argument("--gemma-clusters", help="Path to Gemma keyword cluster CSV.")
    parser.add_argument("--gemma-summary", help="Path to Gemma clustering summary JSON.")
    parser.add_argument("--human-clusters", help="Path to human keyword cluster CSV.")
    parser.add_argument("--human-summary", help="Path to human clustering summary JSON.")
    parser.add_argument("--output-dir", help="Directory where KMeans-distance graph files will be written.")
    parser.add_argument("--neighbors", type=int, default=5, help="Nearest neighbors linked per keyword inside each cluster.")
    parser.add_argument("--max-visual-nodes", type=int, default=140, help="Maximum nodes shown in SVG/HTML.")
    parser.add_argument("--max-visual-edges", type=int, default=420, help="Maximum edges shown in SVG/HTML.")
    return parser.parse_args()


def default_paths(review_slug: str) -> dict[str, Path]:
    review = get_review_config(review_slug)
    base = review.data_dir / "resultats" / "bahia"
    return {
        "gemma_clusters": base / "clustering" / "gemma" / "keyword_clusters_k8.csv",
        "gemma_summary": base / "clustering" / "gemma" / "clustering_summary.json",
        "human_clusters": base / "clustering" / "human" / "human_keyword_clusters_k5.csv",
        "human_summary": base / "clustering" / "human" / "human_clustering_summary.json",
        "output_dir": base / "graphs" / "kmeans_distance",
    }


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def clean_value(value: object) -> str:
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def most_common_label(values: list[str]) -> str:
    counter = Counter(value for value in values if value)
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], len(item[0]), item[0].lower()))[0][0]


def stable_id(source_key: str, normalized_keyword: str) -> str:
    digest = hashlib.sha1(f"{source_key}|{normalized_keyword}".encode("utf-8")).hexdigest()[:16]
    return f"kw_{digest}"


def prepare_features(frame: pd.DataFrame, summary: dict) -> list[str]:
    frame["log_global_frequency"] = frame.get("log_global_frequency", 0.0)
    if "global_frequency" in frame:
        frame["log_global_frequency"] = pd.to_numeric(frame["global_frequency"], errors="coerce").fillna(0).map(
            lambda value: math.log1p(max(0.0, value))
        )

    requested = summary.get("features") or DEFAULT_FEATURES
    features = []
    for feature in requested:
        if feature == "log_global_frequency" and feature not in frame:
            frame[feature] = 0.0
        if feature not in frame:
            frame[feature] = 0.0
        if feature not in features:
            features.append(feature)

    for column in features:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    return features


def compute_row_centroid_distances(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict[int, list[float]], StandardScaler]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame[features])
    scaled_frame = pd.DataFrame(scaled, columns=features, index=frame.index)

    centroids = {}
    for cluster, indexes in frame.groupby("cluster").groups.items():
        cluster_id = int(cluster)
        centroids[cluster_id] = scaled_frame.loc[indexes].mean(axis=0).tolist()

    distances = []
    for index, row in frame.iterrows():
        cluster_id = int(row["cluster"])
        vector = scaled_frame.loc[index].to_numpy()
        centroid = centroids[cluster_id]
        distance = math.dist(vector, centroid)
        distances.append(distance)

    frame = frame.copy()
    frame["kmeans_distance_to_centroid"] = distances
    return frame, centroids, scaler


def build_nodes(frame: pd.DataFrame, features: list[str], centroids: dict[int, list[float]], scaler: StandardScaler, source_key: str) -> list[dict]:
    nodes = []
    for normalized, group in frame.groupby("normalized_keyword", sort=False):
        normalized = clean_value(normalized)
        if not normalized:
            continue
        cluster_counts = Counter(int(value) for value in group["cluster"].dropna().tolist())
        cluster = cluster_counts.most_common(1)[0][0]
        cluster_share = cluster_counts[cluster] / len(group)

        feature_values = group[features].mean().to_dict()
        scaled_feature_values = scaler.transform(pd.DataFrame([feature_values], columns=features))[0]
        centroid = centroids.get(cluster, [0.0 for _ in features])
        node_distance = math.dist(scaled_feature_values, centroid)

        keyword = most_common_label(group["keyword"].map(clean_value).tolist()) or normalized
        node = {
            "id": stable_id(source_key, normalized),
            "label": keyword,
            "normalized_keyword": normalized,
            "cluster": cluster,
            "cluster_share": round(cluster_share, 4),
            "article_count": int(group["article_id"].nunique()) if "article_id" in group else len(group),
            "row_count": int(len(group)),
            "kmeans_distance_to_centroid": round(node_distance, 4),
            "mean_row_kmeans_distance": round(float(group["kmeans_distance_to_centroid"].mean()), 4),
            "min_row_kmeans_distance": round(float(group["kmeans_distance_to_centroid"].min()), 4),
            "pca_x": round(float(pd.to_numeric(group.get("pca_x", 0.0), errors="coerce").mean()), 6),
            "pca_y": round(float(pd.to_numeric(group.get("pca_y", 0.0), errors="coerce").mean()), 6),
            "keyword_types": "; ".join(sorted(clean_value(value) for value in group.get("keyword_type", []) if clean_value(value))),
            "source_categories": "; ".join(sorted(clean_value(value) for value in group.get("source_category", []) if clean_value(value))),
        }
        for feature, value in feature_values.items():
            node[feature] = round(float(value), 6)
        nodes.append(node)

    return sorted(
        nodes,
        key=lambda node: (
            node["cluster"],
            -node["article_count"],
            node["kmeans_distance_to_centroid"],
            node["label"].lower(),
        ),
    )


def build_knn_edges(nodes: list[dict], features: list[str], *, neighbors: int) -> list[dict]:
    node_by_id = {node["id"]: node for node in nodes}
    edges_by_pair = {}
    for cluster, cluster_nodes in group_nodes_by_cluster(nodes).items():
        if len(cluster_nodes) < 2:
            continue
        feature_frame = pd.DataFrame([{feature: node.get(feature, 0.0) for feature in features} for node in cluster_nodes])
        scaled = StandardScaler().fit_transform(feature_frame)
        neighbor_count = min(neighbors + 1, len(cluster_nodes))
        model = NearestNeighbors(n_neighbors=neighbor_count, metric="euclidean")
        model.fit(scaled)
        distances, indexes = model.kneighbors(scaled)
        for source_index, row in enumerate(indexes):
            source = cluster_nodes[source_index]
            for distance, target_index in zip(distances[source_index][1:], row[1:]):
                target = cluster_nodes[int(target_index)]
                if source["id"] == target["id"]:
                    continue
                left, right = sorted([source["id"], target["id"]])
                similarity = 1.0 / (1.0 + float(distance))
                pair = (left, right)
                current = edges_by_pair.get(pair)
                if current is None or distance < current["kmeans_distance"]:
                    edges_by_pair[pair] = {
                        "Source": left,
                        "Target": right,
                        "Type": "Undirected",
                        "Weight": round(similarity, 6),
                        "kmeans_distance": round(float(distance), 6),
                        "cluster": int(cluster),
                        "source_label": node_by_id[left]["label"],
                        "target_label": node_by_id[right]["label"],
                    }

    edges = sorted(edges_by_pair.values(), key=lambda edge: (-edge["Weight"], edge["cluster"], edge["source_label"]))

    degree = Counter()
    weighted_degree = Counter()
    for edge in edges:
        degree[edge["Source"]] += 1
        degree[edge["Target"]] += 1
        weighted_degree[edge["Source"]] += edge["Weight"]
        weighted_degree[edge["Target"]] += edge["Weight"]

    for node in nodes:
        node["kmeans_graph_degree"] = degree[node["id"]]
        node["kmeans_graph_weighted_degree"] = round(weighted_degree[node["id"]], 6)

    return edges


def group_nodes_by_cluster(nodes: list[dict]) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    for node in nodes:
        groups[int(node["cluster"])].append(node)
    return groups


def select_visual_nodes(nodes: list[dict], *, max_visual_nodes: int) -> set[str]:
    if len(nodes) <= max_visual_nodes:
        return {node["id"] for node in nodes}

    selected = set()
    grouped = group_nodes_by_cluster(nodes)
    per_cluster = max(8, max_visual_nodes // max(1, len(grouped)))
    for cluster_nodes in grouped.values():
        ranked = sorted(
            cluster_nodes,
            key=lambda node: (
                -node["article_count"],
                node["kmeans_distance_to_centroid"],
                -node.get("kmeans_graph_weighted_degree", 0),
            ),
        )
        selected.update(node["id"] for node in ranked[:per_cluster])

    if len(selected) < max_visual_nodes:
        ranked_global = sorted(
            nodes,
            key=lambda node: (
                -node["article_count"],
                node["kmeans_distance_to_centroid"],
                -node.get("kmeans_graph_weighted_degree", 0),
            ),
        )
        for node in ranked_global:
            selected.add(node["id"])
            if len(selected) >= max_visual_nodes:
                break

    return set(list(selected)[:max_visual_nodes])


def scale_positions(nodes: list[dict], width: int, height: int, margin: int) -> dict[str, tuple[float, float]]:
    xs = [node["pca_x"] for node in nodes]
    ys = [node["pca_y"] for node in nodes]
    min_x, max_x = min(xs, default=-1), max(xs, default=1)
    min_y, max_y = min(ys, default=-1), max(ys, default=1)
    x_span = max(max_x - min_x, 0.001)
    y_span = max(max_y - min_y, 0.001)
    return {
        node["id"]: (
            margin + (node["pca_x"] - min_x) / x_span * (width - 2 * margin),
            height - margin - (node["pca_y"] - min_y) / y_span * (height - 2 * margin),
        )
        for node in nodes
    }


def render_svg(
    *,
    source_label: str,
    nodes: list[dict],
    edges: list[dict],
    visual_node_ids: set[str],
    max_visual_edges: int,
) -> str:
    width = 1420
    height = 940
    margin = 90
    visual_nodes = [node for node in nodes if node["id"] in visual_node_ids]
    positions = scale_positions(visual_nodes, width, height, margin)
    visual_edges = [
        edge for edge in edges if edge["Source"] in positions and edge["Target"] in positions
    ][:max_visual_edges]
    max_articles = max((node["article_count"] for node in visual_nodes), default=1)
    max_weight = max((edge["Weight"] for edge in visual_edges), default=1)
    label_ids = {
        node["id"]
        for node in sorted(
            visual_nodes,
            key=lambda item: (-item["article_count"], item["kmeans_distance_to_centroid"]),
        )[:42]
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        "<style>",
        ".title{font:700 28px sans-serif;fill:#1f2937}.subtitle{font:15px sans-serif;fill:#4b5563}",
        ".edge{stroke:#6b7280;stroke-linecap:round}.node{stroke:#fff;stroke-width:1.6}.label{font:12px sans-serif;fill:#111827;paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}",
        ".small{font:12px sans-serif;fill:#6b7280}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#fbfbf8"/>',
        f'<text x="48" y="50" class="title">{html.escape(source_label)} KMeans-Distance Graph</text>',
        '<text x="48" y="76" class="subtitle">Edges link nearest keywords inside the same KMeans cluster. Shorter KMeans distance = stronger edge.</text>',
    ]

    for edge in sorted(visual_edges, key=lambda item: item["Weight"]):
        x1, y1 = positions[edge["Source"]]
        x2, y2 = positions[edge["Target"]]
        width_value = 0.6 + 5.5 * (edge["Weight"] / max_weight) ** 1.2
        opacity = 0.12 + 0.55 * (edge["Weight"] / max_weight)
        parts.append(
            f'<line class="edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke-width="{width_value:.2f}" opacity="{opacity:.2f}">'
            f'<title>{html.escape(edge["source_label"])} - {html.escape(edge["target_label"])}: distance {edge["kmeans_distance"]}</title>'
            "</line>"
        )

    for node in sorted(visual_nodes, key=lambda item: item["article_count"]):
        x, y = positions[node["id"]]
        radius = 5.0 + 20.0 * math.sqrt(node["article_count"] / max_articles)
        cluster = int(node["cluster"])
        color = PALETTE[cluster % len(PALETTE)]
        parts.append(
            f'<circle class="node" cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{color}" opacity="0.88">'
            f'<title>{html.escape(node["label"])} | cluster {cluster} | centroid distance {node["kmeans_distance_to_centroid"]}</title>'
            "</circle>"
        )
        if node["id"] in label_ids:
            anchor = "start" if x < width * 0.72 else "end"
            dx = radius + 4 if anchor == "start" else -radius - 4
            parts.append(
                f'<text class="label" x="{x + dx:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}">{html.escape(node["label"])}</text>'
            )

    parts.append(f'<text x="48" y="{height - 34}" class="small">Node position = mean PCA coordinates from the clustering output. Color = KMeans cluster.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def rows_to_html_table(rows: list[dict], columns: list[str]) -> str:
    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(row.get(column, '')))}</td>" for column in columns)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def render_html_page(*, source_label: str, svg: str, summary: dict, nodes: list[dict], edges: list[dict]) -> str:
    top_nodes = sorted(nodes, key=lambda node: (node["kmeans_distance_to_centroid"], -node["article_count"]))[:14]
    top_edges = edges[:14]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(source_label)} KMeans-Distance Graph</title>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #1f2937; background: #f6f4ee; }}
    main {{ max-width: 1500px; margin: 0 auto; padding: 24px; }}
    .panel {{ background: white; border: 1px solid #ddd8cb; border-radius: 8px; padding: 18px; margin-bottom: 18px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(6, minmax(120px, 1fr)); gap: 12px; }}
    .metric {{ background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 6px; padding: 10px; }}
    .metric strong {{ display: block; font-size: 22px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; text-align: left; padding: 7px 8px; }}
    th {{ background: #f3f4f6; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  </style>
</head>
<body>
<main>
  <section class="panel">
    <h1>{html.escape(source_label)} KMeans-Distance Graph</h1>
    <p>Edges link nearest keywords inside each KMeans cluster. The edge weight is <code>1 / (1 + distance)</code>, so stronger edges mean smaller metric distance.</p>
    <div class="metrics">
      <div class="metric"><span>Nodes</span><strong>{summary["node_count"]}</strong></div>
      <div class="metric"><span>Edges</span><strong>{summary["edge_count"]}</strong></div>
      <div class="metric"><span>Clusters</span><strong>{summary["cluster_count"]}</strong></div>
      <div class="metric"><span>Neighbors</span><strong>{summary["neighbors"]}</strong></div>
      <div class="metric"><span>Visual nodes</span><strong>{summary["visual_node_count"]}</strong></div>
      <div class="metric"><span>Visual edges</span><strong>{summary["visual_edge_count"]}</strong></div>
    </div>
  </section>
  <section class="panel">{svg}</section>
  <section class="grid">
    <div class="panel"><h2>Most central keywords</h2>{rows_to_html_table(top_nodes, ["label", "cluster", "article_count", "kmeans_distance_to_centroid"])}</div>
    <div class="panel"><h2>Closest KMeans links</h2>{rows_to_html_table(top_edges, ["source_label", "target_label", "cluster", "kmeans_distance", "Weight"])}</div>
  </section>
</main>
</body>
</html>
"""


def xml_attr(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_gexf(*, source_label: str, nodes: list[dict], edges: list[dict]) -> str:
    node_attrs = [
        ("cluster", "integer"),
        ("article_count", "integer"),
        ("row_count", "integer"),
        ("cluster_share", "float"),
        ("kmeans_distance_to_centroid", "float"),
        ("mean_row_kmeans_distance", "float"),
        ("pca_x", "float"),
        ("pca_y", "float"),
        ("normalized_keyword", "string"),
        ("keyword_types", "string"),
        ("source_categories", "string"),
    ]
    edge_attrs = [("kmeans_distance", "float"), ("cluster", "integer"), ("source_label", "string"), ("target_label", "string")]
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gexf xmlns="http://www.gexf.net/1.3" version="1.3">',
        "  <meta>",
        "    <creator>openedition-keyword-scraper</creator>",
        f"    <description>{xml_attr(source_label)} KMeans-distance graph</description>",
        "  </meta>",
        '  <graph mode="static" defaultedgetype="undirected">',
        '    <attributes class="node">',
    ]
    for index, (name, attr_type) in enumerate(node_attrs):
        parts.append(f'      <attribute id="n{index}" title="{xml_attr(name)}" type="{attr_type}" />')
    parts.append("    </attributes>")
    parts.append('    <attributes class="edge">')
    for index, (name, attr_type) in enumerate(edge_attrs):
        parts.append(f'      <attribute id="e{index}" title="{xml_attr(name)}" type="{attr_type}" />')
    parts.append("    </attributes>")
    parts.append("    <nodes>")
    for node in nodes:
        size = 5 + math.sqrt(max(1, int(node["article_count"]))) * 2.2
        color = PALETTE[int(node["cluster"]) % len(PALETTE)]
        r, g, b = tuple(int(color[index : index + 2], 16) for index in (1, 3, 5))
        parts.append(f'      <node id="{xml_attr(node["id"])}" label="{xml_attr(node["label"])}">')
        parts.append("        <attvalues>")
        for index, (name, _) in enumerate(node_attrs):
            parts.append(f'          <attvalue for="n{index}" value="{xml_attr(node.get(name, ""))}" />')
        parts.append("        </attvalues>")
        parts.append(f'        <viz:size xmlns:viz="http://www.gexf.net/1.3/viz" value="{size:.2f}" />')
        parts.append(f'        <viz:color xmlns:viz="http://www.gexf.net/1.3/viz" r="{r}" g="{g}" b="{b}" />')
        parts.append("      </node>")
    parts.append("    </nodes>")
    parts.append("    <edges>")
    for index, edge in enumerate(edges):
        parts.append(
            f'      <edge id="{index}" source="{xml_attr(edge["Source"])}" target="{xml_attr(edge["Target"])}" weight="{xml_attr(edge["Weight"])}">'
        )
        parts.append("        <attvalues>")
        for attr_index, (name, _) in enumerate(edge_attrs):
            parts.append(f'          <attvalue for="e{attr_index}" value="{xml_attr(edge.get(name, ""))}" />')
        parts.append("        </attvalues>")
        parts.append("      </edge>")
    parts.append("    </edges>")
    parts.append("  </graph>")
    parts.append("</gexf>")
    return "\n".join(parts)


def build_graph(source_key: str, source_label: str, cluster_path: Path, summary_path: Path, *, neighbors: int, max_visual_nodes: int, max_visual_edges: int) -> dict:
    frame = pd.read_csv(cluster_path)
    frame["normalized_keyword"] = frame["normalized_keyword"].map(clean_value)
    frame["keyword"] = frame["keyword"].map(clean_value)
    frame = frame[frame["normalized_keyword"] != ""].copy()
    frame["cluster"] = pd.to_numeric(frame["cluster"], errors="coerce").fillna(-1).astype(int)
    summary = load_json(summary_path)
    features = prepare_features(frame, summary)
    frame, centroids, scaler = compute_row_centroid_distances(frame, features)
    nodes = build_nodes(frame, features, centroids, scaler, source_key)
    edges = build_knn_edges(nodes, features, neighbors=neighbors)
    visual_node_ids = select_visual_nodes(nodes, max_visual_nodes=max_visual_nodes)
    visual_edge_count = sum(1 for edge in edges if edge["Source"] in visual_node_ids and edge["Target"] in visual_node_ids)
    svg = render_svg(
        source_label=source_label,
        nodes=nodes,
        edges=edges,
        visual_node_ids=visual_node_ids,
        max_visual_edges=max_visual_edges,
    )
    graph_summary = {
        "source": source_label,
        "input": str(cluster_path),
        "features": features,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "cluster_count": len({node["cluster"] for node in nodes}),
        "neighbors": neighbors,
        "visual_node_count": len(visual_node_ids),
        "visual_edge_count": min(visual_edge_count, max_visual_edges),
        "mean_centroid_distance": round(sum(node["kmeans_distance_to_centroid"] for node in nodes) / max(1, len(nodes)), 4),
        "top_central_keywords": sorted(
            nodes,
            key=lambda node: (node["kmeans_distance_to_centroid"], -node["article_count"], node["label"].lower()),
        )[:20],
        "top_links": edges[:20],
    }
    html_page = render_html_page(source_label=source_label, svg=svg, summary=graph_summary, nodes=nodes, edges=edges)
    return {
        "source_key": source_key,
        "nodes": nodes,
        "edges": edges,
        "svg": svg,
        "html": html_page,
        "summary": graph_summary,
    }


def write_graph_outputs(output_dir: Path, graph: dict) -> dict[str, Path]:
    source_key = graph["source_key"]
    paths = {
        "nodes": output_dir / f"{source_key}_kmeans_distance_nodes.csv",
        "edges": output_dir / f"{source_key}_kmeans_distance_edges.csv",
        "summary": output_dir / f"{source_key}_kmeans_distance_summary.json",
        "gexf": output_dir / f"{source_key}_kmeans_distance_graph.gexf",
        "svg": output_dir / f"{source_key}_kmeans_distance_graph.svg",
        "html": output_dir / f"{source_key}_kmeans_distance_graph.html",
    }
    write_csv(paths["nodes"], graph["nodes"])
    write_csv(paths["edges"], graph["edges"])
    write_json(paths["summary"], graph["summary"])
    paths["gexf"].write_text(
        render_gexf(source_label=graph["summary"]["source"], nodes=graph["nodes"], edges=graph["edges"]),
        encoding="utf-8",
    )
    paths["svg"].write_text(graph["svg"], encoding="utf-8")
    paths["html"].write_text(graph["html"], encoding="utf-8")
    return paths


def main():
    args = parse_args()
    defaults = default_paths(args.review)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else defaults["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        (
            "gemma",
            "Gemma keywords",
            Path(args.gemma_clusters).resolve() if args.gemma_clusters else defaults["gemma_clusters"],
            Path(args.gemma_summary).resolve() if args.gemma_summary else defaults["gemma_summary"],
        ),
        (
            "human",
            "Human keywords",
            Path(args.human_clusters).resolve() if args.human_clusters else defaults["human_clusters"],
            Path(args.human_summary).resolve() if args.human_summary else defaults["human_summary"],
        ),
    ]

    written = {}
    summaries = {}
    for source_key, source_label, cluster_path, summary_path in configs:
        graph = build_graph(
            source_key,
            source_label,
            cluster_path,
            summary_path,
            neighbors=args.neighbors,
            max_visual_nodes=args.max_visual_nodes,
            max_visual_edges=args.max_visual_edges,
        )
        written[source_key] = {key: str(path) for key, path in write_graph_outputs(output_dir, graph).items()}
        summaries[source_key] = graph["summary"]

    index = {
        "output_dir": str(output_dir),
        "files": written,
        "summaries": summaries,
    }
    write_json(output_dir / "kmeans_distance_graph_summary.json", index)
    print(json.dumps(index, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
