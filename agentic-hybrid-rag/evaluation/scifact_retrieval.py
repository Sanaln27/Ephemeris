"""Compare BM25 and Chroma dense retrieval on the BEIR SciFact test split."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
QRELS_PATH = DATA_DIR / "querl" / "test.tsv"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
CHROMA_DIR = PROJECT_ROOT / "Chroma_db_scifact"
COLLECTION_NAME = "scifact_test_benchmark"
K = 10
BATCH_SIZE = 64


def read_jsonl(path: Path) -> dict[str, dict]:
    """Read a JSONL file and return its rows keyed by the BEIR document/query ID."""
    rows = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            rows[str(row["_id"])] = row
    return rows


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    """Read BEIR's TSV relevance labels, skipping its header row."""
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8") as file:
        next(file, None)
        for line in file:
            query_id, corpus_id, score = line.rstrip("\n").split("\t")
            qrels.setdefault(query_id, {})[corpus_id] = int(score)
    return qrels


def tokenize(text: str) -> list[str]:
    """Lowercase text and keep alphanumeric terms for the BM25 baseline."""
    return re.findall(r"\b\w+\b", text.lower())


def reciprocal_rank(ranked_ids: list[str], relevant: set[str]) -> float:
    """Return reciprocal rank of the first relevant result, or zero if absent."""
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def score_query(ranked_ids: list[str], labels: dict[str, int], k: int) -> dict[str, float]:
    """Calculate nDCG@k, Recall@k, and MRR@k for one query."""
    relevant = {doc_id for doc_id, score in labels.items() if score > 0}
    top_ids = ranked_ids[:k]

    dcg = sum(
        (2 ** labels.get(doc_id, 0) - 1) / math.log2(rank + 1)
        for rank, doc_id in enumerate(top_ids, start=1)
    )
    ideal_gains = sorted((2 ** score - 1 for score in labels.values()), reverse=True)[:k]
    ideal_dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))

    return {
        f"NDCG@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
        f"Recall@{k}": len(set(top_ids) & relevant) / len(relevant) if relevant else 0.0,
        f"MRR@{k}": reciprocal_rank(top_ids, relevant),
    }


def mean_scores(per_query: dict[str, dict[str, float]]) -> dict[str, float]:
    """Average each metric over the evaluated queries."""
    if not per_query:
        raise ValueError("No test queries with relevance labels were found.")
    metric_names = next(iter(per_query.values()))
    return {
        metric: sum(values[metric] for values in per_query.values()) / len(per_query)
        for metric in metric_names
    }


def run_bm25(corpus: dict[str, dict], queries: dict[str, dict], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    """Run an in-memory BM25 index over the full SciFact corpus."""
    corpus_ids = list(corpus)
    corpus_texts = [
        f"{corpus[doc_id].get('title', '')}\n{corpus[doc_id].get('text', '')}"
        for doc_id in corpus_ids
    ]
    bm25 = BM25Okapi([tokenize(text) for text in corpus_texts])

    per_query = {}
    for query_id, labels in qrels.items():
        query = queries[query_id]["text"]
        scores = bm25.get_scores(tokenize(query))
        ranked_indices = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:K]
        ranked_ids = [corpus_ids[index] for index in ranked_indices]
        per_query[query_id] = score_query(ranked_ids, labels, K)

    return mean_scores(per_query)


def make_svg(metrics: dict[str, dict[str, float]], path: Path) -> None:
    """Write a clean pentagon comparison with a separate metric scorecard."""
    width, height = 1120, 720
    cx, cy, radius = 390, 390, 220
    metric_names = list(next(iter(metrics.values())))
    systems = list(metrics)
    palette = ["#64748B", "#0F766E"]
    colors = {system: palette[index % len(palette)] for index, system in enumerate(systems)}
    font = "Inter, Segoe UI, Arial, sans-serif"

    def point(angle: float, distance: float) -> tuple[float, float]:
        return cx + distance * math.cos(angle), cy + distance * math.sin(angle)

    def polygon(points: list[tuple[float, float]]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)

    angles = [-math.pi / 2 + index * 2 * math.pi / 5 for index in range(5)]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#F4F7FA"/>',
        '<rect x="24" y="20" width="1072" height="680" rx="24" fill="#FFFFFF" stroke="#E2E8F0"/>',
        f'<text x="64" y="70" font-family="{font}" font-size="28" font-weight="700" fill="#0F172A">Retrieval quality comparison</text>',
        f'<text x="64" y="99" font-family="{font}" font-size="14" fill="#64748B">SciFact test split · ranking metrics at the top 10 results</text>',
    ]

    # A regular pentagon is the chart frame; each measured metric gets a spoke.
    outer = [point(angle, radius) for angle in angles]
    parts.append(f'<polygon points="{polygon(outer)}" fill="#FBFCFE" stroke="#CBD5E1" stroke-width="2.5"/>')
    for level in range(1, 6):
        ring = [point(angle, radius * level / 5) for angle in angles]
        parts.append(f'<polygon points="{polygon(ring)}" fill="none" stroke="#E5EAF0" stroke-width="1"/>')
        lx, ly = point(-math.pi / 2, radius * level / 5)
        parts.append(f'<text x="{lx+10:.1f}" y="{ly+4:.1f}" font-family="{font}" font-size="11" fill="#94A3B8">{level*20}</text>')
    for angle in angles:
        x, y = point(angle, radius)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#DCE3EB" stroke-width="1.2"/>')

    # Use the three upper/side vertices for metrics; close each series along
    # the bottom two frame vertices so both filled polygons remain pentagonal.
    metric_angles = angles[:len(metric_names)]
    for system in systems:
        vertices = []
        for index, angle in enumerate(metric_angles):
            value = max(0.0, min(1.0, metrics[system][metric_names[index]]))
            vertices.append(point(angle, radius * value))
        vertices.extend(point(angle, radius * 0.12) for angle in angles[len(metric_names):])
        parts.append(f'<polygon points="{polygon(vertices)}" fill="{colors[system]}" fill-opacity="0.12" stroke="{colors[system]}" stroke-width="3" stroke-linejoin="round"/>')
        for index, angle in enumerate(metric_angles):
            x, y = point(angle, radius * metrics[system][metric_names[index]])
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#FFFFFF" stroke="{colors[system]}" stroke-width="3"/>')

    # Keep the radar plot clean; put all exact values in a dedicated scorecard.
    panel_x, panel_y, panel_w = 740, 175, 310
    parts.append(f'<rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="390" rx="18" fill="#FFFFFF" stroke="#E2E8F0"/>')
    parts.append(f'<text x="{panel_x+24}" y="{panel_y+36}" font-family="{font}" font-size="17" font-weight="700" fill="#0F172A">Metric scores</text>')
    parts.append(f'<text x="{panel_x+24}" y="{panel_y+60}" font-family="{font}" font-size="12" fill="#94A3B8">Higher is better · scale 0 to 1</text>')
    for index, metric in enumerate(metric_names):
        row_y = panel_y + 98 + index * 88
        parts.append(f'<line x1="{panel_x+20}" y1="{row_y+16}" x2="{panel_x+panel_w-20}" y2="{row_y+16}" stroke="#EEF2F6"/>')
        parts.append(f'<text x="{panel_x+24}" y="{row_y}" font-family="{font}" font-size="14" font-weight="700" fill="#334155">{metric}</text>')
        for system_index, system in enumerate(systems):
            x = panel_x + 24 + system_index * 142
            parts.append(f'<circle cx="{x+5}" cy="{row_y+39}" r="4" fill="{colors[system]}"/>')
            parts.append(f'<text x="{x+16}" y="{row_y+44}" font-family="{font}" font-size="12" fill="#64748B">{system}</text>')
            parts.append(f'<text x="{x+16}" y="{row_y+65}" font-family="{font}" font-size="18" font-weight="700" fill="{colors[system]}">{metrics[system][metric]:.3f}</text>')

    best_system = max(systems, key=lambda system: sum(metrics[system].values()) / len(metrics[system]))
    best_mean = sum(metrics[best_system].values()) / len(metrics[best_system])
    parts.append('<rect x="740" y="585" width="310" height="54" rx="14" fill="#F0FDFA" stroke="#CCFBF1"/>')
    parts.append(f'<text x="762" y="608" font-family="{font}" font-size="11" font-weight="700" letter-spacing="0.7" fill="#0F766E">BEST AVERAGE ACROSS METRICS</text>')
    parts.append(f'<text x="762" y="628" font-family="{font}" font-size="14" font-weight="700" fill="#115E59">{best_system} · {best_mean:.3f}</text>')
    for index, system in enumerate(systems):
        x = 750 + index * 145
        parts.append(f'<line x1="{x}" y1="128" x2="{x+28}" y2="128" stroke="{colors[system]}" stroke-width="3"/>')
        parts.append(f'<circle cx="{x+14}" cy="128" r="4" fill="#FFFFFF" stroke="{colors[system]}" stroke-width="2"/>')
        parts.append(f'<text x="{x+37}" y="133" font-family="{font}" font-size="13" font-weight="600" fill="#475569">{system}</text>')

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def run_dense(corpus: dict[str, dict], queries: dict[str, dict], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    """Index SciFact in a separate Chroma collection and evaluate test queries."""
    load_dotenv(PROJECT_ROOT / ".env")
    sys.path.insert(0, str(PROJECT_ROOT))
    from model.config import embeddings

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(vectorstore.get(include=["metadatas"])["ids"])
    missing_ids = [doc_id for doc_id in corpus if doc_id not in existing_ids]
    print(f"SciFact dense index: {len(existing_ids)} existing, {len(missing_ids)} to embed.")

    for start in range(0, len(missing_ids), BATCH_SIZE):
        batch_ids = missing_ids[start:start + BATCH_SIZE]
        batch_texts = [
            f"{corpus[doc_id].get('title', '')}\n{corpus[doc_id].get('text', '')}"
            for doc_id in batch_ids
        ]
        batch_metadatas = [{"corpus_id": doc_id} for doc_id in batch_ids]
        vectorstore.add_texts(batch_texts, metadatas=batch_metadatas, ids=batch_ids)
        print(f"Embedded and indexed {min(start + len(batch_ids), len(missing_ids))}/{len(missing_ids)} SciFact documents.")

    query_ids = list(qrels)
    query_texts = [queries[query_id]["text"] for query_id in query_ids]
    query_vectors = []
    for start in range(0, len(query_texts), BATCH_SIZE):
        query_vectors.extend(embeddings.embed_documents(query_texts[start:start + BATCH_SIZE]))

    per_query = {}
    for query_id, query_vector in zip(query_ids, query_vectors):
        results = vectorstore.similarity_search_by_vector(query_vector, k=K)
        ranked_ids = [doc.metadata["corpus_id"] for doc in results]
        per_query[query_id] = score_query(ranked_ids, qrels[query_id], K)

    return mean_scores(per_query)


def main() -> None:
    corpus = read_jsonl(DATA_DIR / "corpus.jsonl")
    queries = read_jsonl(DATA_DIR / "queries.jsonl")
    qrels = read_qrels(QRELS_PATH)

    missing_queries = set(qrels) - set(queries)
    missing_documents = {doc_id for labels in qrels.values() for doc_id in labels} - set(corpus)
    if missing_queries or missing_documents:
        raise ValueError(f"Dataset files do not align: {len(missing_queries)} missing queries, {len(missing_documents)} missing corpus documents.")

    print(f"SciFact test split: {len(corpus)} corpus docs, {len(qrels)} labeled queries.")
    results = {"BM25": run_bm25(corpus, queries, qrels)}
    results["Dense"] = run_dense(corpus, queries, qrels)

    EVALUATION_DIR.mkdir(exist_ok=True)
    metrics_path = EVALUATION_DIR / "scifact_test_metrics.json"
    chart_path = EVALUATION_DIR / "scifact_test_metrics.svg"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_svg(results, chart_path)

    print("\nMean test metrics:")
    for system, system_metrics in results.items():
        print(f"{system}: " + ", ".join(f"{metric}={value:.4f}" for metric, value in system_metrics.items()))
    print(f"\nSaved metrics to {metrics_path}")
    print(f"Saved chart to {chart_path}")


if __name__ == "__main__":
    main()
