from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from openedition_scraper.reviews import get_review_config


def parse_args():
    parser = argparse.ArgumentParser(description="Build BAHIA keyword co-occurrence networks.")
    parser.add_argument("--review", default="terrain", help="Review slug defined in reviews.py.")
    parser.add_argument("--input", help="Path to the BAHIA diagnostic keyword CSV.")
    parser.add_argument("--output-dir", help="Directory where co-occurrence files will be written.")
    parser.add_argument("--max-nodes", type=int, default=80, help="Maximum nodes shown in each SVG/HTML graph.")
    parser.add_argument("--human-min-edge", type=int, default=2, help="Minimum co-occurrence count for human edges.")
    parser.add_argument("--gemma-min-edge", type=int, default=8, help="Minimum co-occurrence count for Gemma edges.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic layout seed.")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def default_input_path(review_slug: str) -> Path:
    review = get_review_config(review_slug)
    return review.data_dir / "resultats" / "bahia" / "diagnostic" / f"{review_slug}_bahia_diagnostic_keywords.csv"


def default_output_dir(review_slug: str) -> Path:
    review = get_review_config(review_slug)
    return review.data_dir / "resultats" / "bahia" / "graphs" / "cooccurrence"


def _clean_keyword(value: object) -> str:
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _pick_display_label(counter: Counter) -> str:
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], len(item[0]), item[0].lower()))[0][0]


def _source_groups() -> dict[str, dict]:
    return {
        "human": {
            "label": "Human keywords",
            "categories": {"human"},
            "min_edge_weight": None,
            "node_color": "#2f5d8c",
            "edge_color": "#6f849b",
        },
        "gemma": {
            "label": "Gemma keywords",
            "categories": {"general", "specialized"},
            "min_edge_weight": None,
            "node_color": "#2a9d8f",
            "edge_color": "#7a8f8b",
        },
    }


def build_network(
    frame: pd.DataFrame,
    *,
    source_key: str,
    source_label: str,
    categories: set[str],
    min_edge_weight: int,
    max_nodes: int,
    seed: int,
) -> dict:
    selected = frame[frame["source_category"].isin(categories)].copy()
    selected["normalized_keyword"] = selected["normalized_keyword"].map(_clean_keyword)
    selected["keyword"] = selected["keyword"].map(_clean_keyword)
    selected = selected[selected["normalized_keyword"] != ""]

    label_counts: dict[str, Counter] = defaultdict(Counter)
    row_counts = Counter()
    article_counts = Counter()
    category_counts: dict[str, Counter] = defaultdict(Counter)
    type_counts: dict[str, Counter] = defaultdict(Counter)

    article_keywords: dict[str, set[str]] = {}
    for article_id, article_rows in selected.groupby("article_id", sort=False):
        keywords = set()
        for row in article_rows.to_dict("records"):
            normalized = row["normalized_keyword"]
            keyword = row["keyword"] or normalized
            keywords.add(normalized)
            label_counts[normalized][keyword] += 1
            row_counts[normalized] += 1
            category_counts[normalized][_clean_keyword(row.get("source_category"))] += 1
            type_counts[normalized][_clean_keyword(row.get("keyword_type"))] += 1
        if keywords:
            article_keywords[str(article_id)] = keywords
            article_counts.update(keywords)

    edge_counts = Counter()
    for keywords in article_keywords.values():
        for left, right in combinations(sorted(keywords), 2):
            edge_counts[(left, right)] += 1

    weighted_degree = Counter()
    degree = Counter()
    for (left, right), weight in edge_counts.items():
        weighted_degree[left] += weight
        weighted_degree[right] += weight
        degree[left] += 1
        degree[right] += 1

    node_keys = sorted(
        article_counts,
        key=lambda key: (
            weighted_degree[key],
            article_counts[key],
            row_counts[key],
            _pick_display_label(label_counts[key]).lower(),
        ),
        reverse=True,
    )
    visual_nodes = set(node_keys[:max_nodes])

    all_edge_rows = []
    edge_rows = []
    visual_edges = []
    for (left, right), weight in sorted(edge_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1])):
        edge = {
            "source_normalized": left,
            "target_normalized": right,
            "source_keyword": _pick_display_label(label_counts[left]),
            "target_keyword": _pick_display_label(label_counts[right]),
            "weight": weight,
            "source_article_count": article_counts[left],
            "target_article_count": article_counts[right],
        }
        all_edge_rows.append(edge)
        if weight < min_edge_weight:
            continue
        edge_rows.append(edge)
        if left in visual_nodes and right in visual_nodes:
            visual_edges.append(edge)

    visual_node_keys = {
        key
        for edge in visual_edges
        for key in (edge["source_normalized"], edge["target_normalized"])
    }
    if not visual_node_keys:
        visual_node_keys = visual_nodes
    else:
        visual_node_keys.update(node_keys[: min(15, len(node_keys))])

    node_rows = []
    for normalized in node_keys:
        node_rows.append(
            {
                "normalized_keyword": normalized,
                "keyword": _pick_display_label(label_counts[normalized]),
                "article_count": article_counts[normalized],
                "row_count": row_counts[normalized],
                "degree": degree[normalized],
                "weighted_degree": weighted_degree[normalized],
                "source_categories": "; ".join(sorted(key for key in category_counts[normalized] if key)),
                "keyword_types": "; ".join(sorted(key for key in type_counts[normalized] if key)),
                "visualized": normalized in visual_node_keys,
            }
        )

    visual_node_rows = [row for row in node_rows if row["normalized_keyword"] in visual_node_keys]
    visual_edge_rows = [
        edge
        for edge in visual_edges
        if edge["source_normalized"] in visual_node_keys and edge["target_normalized"] in visual_node_keys
    ]

    positions = layout_graph(visual_node_rows, visual_edge_rows, seed=seed)
    svg = render_network_svg(
        source_label=source_label,
        nodes=visual_node_rows,
        edges=visual_edge_rows,
        positions=positions,
        node_color=_source_groups()[source_key]["node_color"],
        edge_color=_source_groups()[source_key]["edge_color"],
    )
    html_page = render_network_html(
        source_label=source_label,
        svg=svg,
        summary={
            "articles": len(article_keywords),
            "nodes": len(node_rows),
            "edges": len(edge_counts),
            "filtered_edges": len(edge_rows),
            "visual_nodes": len(visual_node_rows),
            "visual_edges": len(visual_edge_rows),
            "min_edge_weight": min_edge_weight,
        },
        top_nodes=node_rows[:12],
        top_edges=edge_rows[:12],
    )

    return {
        "source_key": source_key,
        "source_label": source_label,
        "node_rows": node_rows,
        "all_edge_rows": all_edge_rows,
        "edge_rows": edge_rows,
        "visual_node_rows": visual_node_rows,
        "visual_edge_rows": visual_edge_rows,
        "svg": svg,
        "html": html_page,
        "summary": {
            "source": source_label,
            "article_count": len(article_keywords),
            "node_count": len(node_rows),
            "edge_count": len(edge_counts),
            "filtered_edge_count": len(edge_rows),
            "gephi_edge_count": len(all_edge_rows),
            "visual_node_count": len(visual_node_rows),
            "visual_edge_count": len(visual_edge_rows),
            "min_edge_weight": min_edge_weight,
            "max_nodes": max_nodes,
            "top_nodes": node_rows[:20],
            "top_edges": edge_rows[:20],
        },
    }


def layout_graph(nodes: list[dict], edges: list[dict], *, seed: int) -> dict[str, tuple[float, float]]:
    width = 1400
    height = 930
    margin = 90
    rng = random.Random(seed)
    node_keys = [node["normalized_keyword"] for node in nodes]
    if not node_keys:
        return {}

    radius = min(width, height) * 0.34
    center_x = width / 2
    center_y = height / 2
    positions = {}
    for index, key in enumerate(node_keys):
        angle = 2 * math.pi * index / len(node_keys)
        jitter = rng.uniform(-0.08, 0.08)
        positions[key] = (
            center_x + math.cos(angle + jitter) * radius * rng.uniform(0.55, 1.0),
            center_y + math.sin(angle + jitter) * radius * rng.uniform(0.55, 1.0),
        )

    max_edge_weight = max((edge["weight"] for edge in edges), default=1)
    adjacency = [
        (edge["source_normalized"], edge["target_normalized"], 0.6 + 2.4 * edge["weight"] / max_edge_weight)
        for edge in edges
        if edge["source_normalized"] in positions and edge["target_normalized"] in positions
    ]
    area = (width - 2 * margin) * (height - 2 * margin)
    ideal_distance = math.sqrt(area / max(1, len(node_keys)))
    temperature = width / 11

    for iteration in range(260):
        displacement = {key: [0.0, 0.0] for key in node_keys}

        for i, left in enumerate(node_keys):
            left_x, left_y = positions[left]
            for right in node_keys[i + 1 :]:
                right_x, right_y = positions[right]
                dx = left_x - right_x
                dy = left_y - right_y
                distance = math.hypot(dx, dy) or 0.01
                force = (ideal_distance * ideal_distance) / distance
                fx = dx / distance * force
                fy = dy / distance * force
                displacement[left][0] += fx
                displacement[left][1] += fy
                displacement[right][0] -= fx
                displacement[right][1] -= fy

        for left, right, edge_strength in adjacency:
            left_x, left_y = positions[left]
            right_x, right_y = positions[right]
            dx = left_x - right_x
            dy = left_y - right_y
            distance = math.hypot(dx, dy) or 0.01
            force = (distance * distance / ideal_distance) * edge_strength
            fx = dx / distance * force
            fy = dy / distance * force
            displacement[left][0] -= fx
            displacement[left][1] -= fy
            displacement[right][0] += fx
            displacement[right][1] += fy

        gravity = 0.035
        for key in node_keys:
            x, y = positions[key]
            displacement[key][0] += (center_x - x) * gravity
            displacement[key][1] += (center_y - y) * gravity
            dx, dy = displacement[key]
            distance = math.hypot(dx, dy) or 0.01
            limited = min(distance, temperature)
            x += dx / distance * limited
            y += dy / distance * limited
            positions[key] = (
                min(width - margin, max(margin, x)),
                min(height - margin, max(margin, y)),
            )

        temperature *= 0.985
        if iteration > 120:
            temperature *= 0.992

    return positions


def render_network_svg(
    *,
    source_label: str,
    nodes: list[dict],
    edges: list[dict],
    positions: dict[str, tuple[float, float]],
    node_color: str,
    edge_color: str,
) -> str:
    width = 1400
    height = 930
    max_articles = max((node["article_count"] for node in nodes), default=1)
    max_edge_weight = max((edge["weight"] for edge in edges), default=1)
    top_label_keys = {
        node["normalized_keyword"]
        for node in sorted(nodes, key=lambda item: (-item["weighted_degree"], -item["article_count"]))[:38]
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        "<style>",
        ".title{font:700 28px sans-serif;fill:#1f2937}.subtitle{font:15px sans-serif;fill:#4b5563}",
        ".edge{stroke-linecap:round}.node{stroke:#ffffff;stroke-width:1.6}.label{font:12px sans-serif;fill:#111827;paint-order:stroke;stroke:#fff;stroke-width:4px;stroke-linejoin:round}",
        ".small{font:12px sans-serif;fill:#6b7280}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#fbfbf8"/>',
        f'<text x="48" y="50" class="title">{html.escape(source_label)} Co-occurrence Network</text>',
        f'<text x="48" y="76" class="subtitle">Two keywords are connected when they appear in the same article. Node size = article frequency; edge width = co-occurrence count.</text>',
    ]

    for edge in edges:
        left = edge["source_normalized"]
        right = edge["target_normalized"]
        if left not in positions or right not in positions:
            continue
        x1, y1 = positions[left]
        x2, y2 = positions[right]
        stroke_width = 0.6 + 5.8 * (edge["weight"] / max_edge_weight) ** 0.75
        opacity = 0.20 + 0.46 * (edge["weight"] / max_edge_weight) ** 0.5
        parts.append(
            f'<line class="edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{edge_color}" stroke-width="{stroke_width:.2f}" opacity="{opacity:.2f}">'
            f'<title>{html.escape(edge["source_keyword"])} + {html.escape(edge["target_keyword"])}: {edge["weight"]} articles</title>'
            "</line>"
        )

    for node in sorted(nodes, key=lambda item: item["article_count"]):
        key = node["normalized_keyword"]
        if key not in positions:
            continue
        x, y = positions[key]
        radius = 5.5 + 21.0 * math.sqrt(node["article_count"] / max_articles)
        parts.append(
            f'<circle class="node" cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{node_color}" opacity="0.88">'
            f'<title>{html.escape(node["keyword"])}: {node["article_count"]} articles, weighted degree {node["weighted_degree"]}</title>'
            "</circle>"
        )
        if key in top_label_keys:
            label = node["keyword"]
            anchor = "start" if x < width * 0.72 else "end"
            dx = radius + 4 if anchor == "start" else -radius - 4
            parts.append(
                f'<text class="label" x="{x + dx:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}">{html.escape(label)}</text>'
            )

    parts.append(f'<text x="48" y="{height - 34}" class="small">Generated from BAHIA diagnostic keyword rows.</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _rows_to_html_table(rows: list[dict], columns: list[str]) -> str:
    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(row.get(column, '')))}</td>" for column in columns)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def render_network_html(*, source_label: str, svg: str, summary: dict, top_nodes: list[dict], top_edges: list[dict]) -> str:
    node_table = _rows_to_html_table(top_nodes, ["keyword", "article_count", "weighted_degree", "degree"])
    edge_table = _rows_to_html_table(top_edges, ["source_keyword", "target_keyword", "weight"])
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(source_label)} Co-occurrence Network</title>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #1f2937; background: #f6f4ee; }}
    main {{ max-width: 1480px; margin: 0 auto; padding: 24px; }}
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
    <h1>{html.escape(source_label)} Co-occurrence Network</h1>
    <p>Two keywords are linked when they occur in the same article. The visual network is filtered for readability; the CSV files keep the reusable data.</p>
    <div class="metrics">
      <div class="metric"><span>Articles</span><strong>{summary["articles"]}</strong></div>
      <div class="metric"><span>Nodes</span><strong>{summary["nodes"]}</strong></div>
      <div class="metric"><span>All edges</span><strong>{summary["edges"]}</strong></div>
      <div class="metric"><span>Filtered edges</span><strong>{summary["filtered_edges"]}</strong></div>
      <div class="metric"><span>Visual nodes</span><strong>{summary["visual_nodes"]}</strong></div>
      <div class="metric"><span>Min edge</span><strong>{summary["min_edge_weight"]}</strong></div>
    </div>
  </section>
  <section class="panel">{svg}</section>
  <section class="grid">
    <div class="panel"><h2>Top nodes</h2>{node_table}</div>
    <div class="panel"><h2>Top edges</h2>{edge_table}</div>
  </section>
</main>
</body>
</html>
"""


def _gephi_id(normalized_keyword: str) -> str:
    digest = hashlib.sha1(normalized_keyword.encode("utf-8")).hexdigest()[:16]
    return f"kw_{digest}"


def build_gephi_node_rows(nodes: list[dict]) -> list[dict]:
    return [
        {
            "Id": _gephi_id(node["normalized_keyword"]),
            "Label": node["keyword"],
            "normalized_keyword": node["normalized_keyword"],
            "article_count": node["article_count"],
            "row_count": node["row_count"],
            "degree": node["degree"],
            "weighted_degree": node["weighted_degree"],
            "source_categories": node["source_categories"],
            "keyword_types": node["keyword_types"],
        }
        for node in nodes
    ]


def build_gephi_edge_rows(edges: list[dict]) -> list[dict]:
    return [
        {
            "Source": _gephi_id(edge["source_normalized"]),
            "Target": _gephi_id(edge["target_normalized"]),
            "Type": "Undirected",
            "Weight": edge["weight"],
            "source_label": edge["source_keyword"],
            "target_label": edge["target_keyword"],
            "source_normalized": edge["source_normalized"],
            "target_normalized": edge["target_normalized"],
            "source_article_count": edge["source_article_count"],
            "target_article_count": edge["target_article_count"],
        }
        for edge in edges
    ]


def _xml_attr(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_gexf(*, source_label: str, nodes: list[dict], edges: list[dict]) -> str:
    node_attributes = [
        ("article_count", "integer"),
        ("row_count", "integer"),
        ("degree", "integer"),
        ("weighted_degree", "integer"),
        ("normalized_keyword", "string"),
        ("source_categories", "string"),
        ("keyword_types", "string"),
    ]
    edge_attributes = [
        ("source_label", "string"),
        ("target_label", "string"),
        ("source_normalized", "string"),
        ("target_normalized", "string"),
        ("source_article_count", "integer"),
        ("target_article_count", "integer"),
    ]

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gexf xmlns="http://www.gexf.net/1.3" version="1.3">',
        "  <meta>",
        f"    <creator>openedition-keyword-scraper</creator>",
        f"    <description>{_xml_attr(source_label)} co-occurrence network</description>",
        "  </meta>",
        '  <graph mode="static" defaultedgetype="undirected">',
        '    <attributes class="node">',
    ]
    for index, (name, attr_type) in enumerate(node_attributes):
        parts.append(f'      <attribute id="n{index}" title="{_xml_attr(name)}" type="{attr_type}" />')
    parts.append("    </attributes>")
    parts.append('    <attributes class="edge">')
    for index, (name, attr_type) in enumerate(edge_attributes):
        parts.append(f'      <attribute id="e{index}" title="{_xml_attr(name)}" type="{attr_type}" />')
    parts.append("    </attributes>")
    parts.append("    <nodes>")
    for node in nodes:
        node_id = _gephi_id(node["normalized_keyword"])
        size = 5 + math.sqrt(max(1, int(node["article_count"]))) * 2.2
        parts.append(f'      <node id="{node_id}" label="{_xml_attr(node["keyword"])}">')
        parts.append("        <attvalues>")
        values = [
            node["article_count"],
            node["row_count"],
            node["degree"],
            node["weighted_degree"],
            node["normalized_keyword"],
            node["source_categories"],
            node["keyword_types"],
        ]
        for index, value in enumerate(values):
            parts.append(f'          <attvalue for="n{index}" value="{_xml_attr(value)}" />')
        parts.append("        </attvalues>")
        parts.append(f'        <viz:size xmlns:viz="http://www.gexf.net/1.3/viz" value="{size:.2f}" />')
        parts.append("      </node>")
    parts.append("    </nodes>")
    parts.append("    <edges>")
    for index, edge in enumerate(edges):
        source_id = _gephi_id(edge["source_normalized"])
        target_id = _gephi_id(edge["target_normalized"])
        parts.append(
            f'      <edge id="{index}" source="{source_id}" target="{target_id}" weight="{_xml_attr(edge["weight"])}">'
        )
        parts.append("        <attvalues>")
        values = [
            edge["source_keyword"],
            edge["target_keyword"],
            edge["source_normalized"],
            edge["target_normalized"],
            edge["source_article_count"],
            edge["target_article_count"],
        ]
        for attr_index, value in enumerate(values):
            parts.append(f'          <attvalue for="e{attr_index}" value="{_xml_attr(value)}" />')
        parts.append("        </attvalues>")
        parts.append("      </edge>")
    parts.append("    </edges>")
    parts.append("  </graph>")
    parts.append("</gexf>")
    return "\n".join(parts)


def write_network_outputs(output_dir: Path, network: dict) -> dict[str, Path]:
    source_key = network["source_key"]
    gephi_nodes = build_gephi_node_rows(network["node_rows"])
    gephi_edges = build_gephi_edge_rows(network["all_edge_rows"])
    gephi_filtered_edges = build_gephi_edge_rows(network["edge_rows"])
    paths = {
        "nodes": output_dir / f"{source_key}_cooccurrence_nodes.csv",
        "edges": output_dir / f"{source_key}_cooccurrence_edges.csv",
        "gephi_nodes": output_dir / f"{source_key}_gephi_nodes.csv",
        "gephi_edges": output_dir / f"{source_key}_gephi_edges.csv",
        "gephi_filtered_edges": output_dir / f"{source_key}_gephi_filtered_edges.csv",
        "gexf": output_dir / f"{source_key}_cooccurrence_graph.gexf",
        "summary": output_dir / f"{source_key}_cooccurrence_summary.json",
        "svg": output_dir / f"{source_key}_cooccurrence_graph.svg",
        "html": output_dir / f"{source_key}_cooccurrence_graph.html",
    }
    write_csv(paths["nodes"], network["node_rows"])
    write_csv(paths["edges"], network["edge_rows"])
    write_csv(paths["gephi_nodes"], gephi_nodes)
    write_csv(paths["gephi_edges"], gephi_edges)
    write_csv(paths["gephi_filtered_edges"], gephi_filtered_edges)
    write_json(paths["summary"], network["summary"])
    paths["gexf"].write_text(
        render_gexf(source_label=network["source_label"], nodes=network["node_rows"], edges=network["all_edge_rows"]),
        encoding="utf-8",
    )
    paths["svg"].write_text(network["svg"], encoding="utf-8")
    paths["html"].write_text(network["html"], encoding="utf-8")
    return paths


def main():
    args = parse_args()
    input_path = Path(args.input).resolve() if args.input else default_input_path(args.review)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else default_output_dir(args.review)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(input_path)
    groups = _source_groups()
    groups["human"]["min_edge_weight"] = args.human_min_edge
    groups["gemma"]["min_edge_weight"] = args.gemma_min_edge

    written = {}
    summaries = {}
    for source_key, config in groups.items():
        network = build_network(
            frame,
            source_key=source_key,
            source_label=config["label"],
            categories=config["categories"],
            min_edge_weight=int(config["min_edge_weight"]),
            max_nodes=args.max_nodes,
            seed=args.seed + (0 if source_key == "human" else 1000),
        )
        written[source_key] = {key: str(path) for key, path in write_network_outputs(output_dir, network).items()}
        summaries[source_key] = network["summary"]

    index = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "files": written,
        "summaries": summaries,
    }
    write_json(output_dir / "cooccurrence_summary.json", index)
    print(json.dumps(index, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
