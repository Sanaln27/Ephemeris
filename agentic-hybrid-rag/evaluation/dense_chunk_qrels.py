"""Evaluate dense SciFact chunk retrieval against the test qrels."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
QRELS_PATH = DATA_DIR / "querl" / "test.tsv"
QUERY_PATH = DATA_DIR / "queries.jsonl"
CHROMA_PATH = PROJECT_ROOT / "Chroma_db_scifact"
COLLECTION_NAME = "ragmeter_scifact_chunks"
RESULTS_PATH = DATA_DIR / "dense_chunk_results.jsonl"
METRICS_PATH = PROJECT_ROOT / "evaluation" / "dense_chunk_metrics.json"
EMBED_BATCH_SIZE = 64


def load_queries(path: Path) -> dict[str, str]:
    """Load BEIR query IDs and texts from JSONL."""
    queries: dict[str, str] = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                queries[str(row["_id"])] = row["text"]
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """Load BEIR TSV relevance judgments, keyed by query and corpus document."""
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as file:
        next(file, None)  # Header: query-id, corpus-id, score.
        for line in file:
            if not line.strip():
                continue
            query_id, corpus_id, score = line.rstrip("\n").split("\t")
            qrels.setdefault(query_id, {})[corpus_id] = int(score)
    return qrels


def score_query(
    results: list[dict[str, Any]], labels: dict[str, int], k: int
) -> dict[str, float]:
    """Score top-K chunks using their parent document's qrel label."""
    top_results = results[:k]
    chunk_labels = [int(result["qrel_score"]) for result in top_results]
    relevant_docs = {doc_id for doc_id, score in labels.items() if score > 0}
    found_docs = {
        result["parent_doc_id"]
        for result in top_results
        if result["qrel_score"] > 0
    }

    dcg = sum(
        (2**score - 1) / math.log2(rank + 1)
        for rank, score in enumerate(chunk_labels, start=1)
    )
    ideal = sorted((2**score - 1 for score in labels.values()), reverse=True)[:k]
    ideal_dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    reciprocal_rank = next(
        (1.0 / rank for rank, score in enumerate(chunk_labels, start=1) if score > 0),
        0.0,
    )

    return {
        f"Precision@{k}": sum(score > 0 for score in chunk_labels) / k,
        f"Recall@{k}": len(found_docs & relevant_docs) / len(relevant_docs)
        if relevant_docs
        else 0.0,
        f"MRR@{k}": reciprocal_rank,
        f"nDCG@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
    }


def embed_queries(queries: list[str], embeddings: OpenAIEmbeddings) -> list[list[float]]:
    """Embed query texts in batches using the project's configured model."""
    vectors: list[list[float]] = []
    for start in range(0, len(queries), EMBED_BATCH_SIZE):
        vectors.extend(
            embeddings.embed_documents(queries[start : start + EMBED_BATCH_SIZE])
        )
    return vectors


def run_dense_qrels(top_k: int = 10) -> dict[str, Any]:
    """Retrieve top-K chunks for test queries and attach their qrel labels."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing from the environment/.env")

    all_queries = load_queries(QUERY_PATH)
    qrels = load_qrels(QRELS_PATH)
    missing = sorted(set(qrels) - set(all_queries))
    if missing:
        raise ValueError(f"{len(missing)} qrel query IDs are missing from queries.jsonl")

    query_ids = list(qrels)
    query_texts = [all_queries[query_id] for query_id in query_ids]
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        base_url="https://api.aicredits.in/v1",
        api_key=api_key,
        timeout=60,
    )
    query_vectors = embed_queries(query_texts, embeddings)

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=embeddings,
    )
    collection_count = vectorstore._collection.count()
    if collection_count == 0:
        raise RuntimeError(f"Chroma collection {COLLECTION_NAME!r} is empty")

    per_query: dict[str, dict[str, float]] = {}
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as output:
        for query_id, query_text, query_vector in zip(query_ids, query_texts, query_vectors):
            hits = vectorstore._collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, collection_count),
                include=["documents", "metadatas", "distances"],
            )

            results = []
            for chunk_id, text, metadata, distance in zip(
                hits["ids"][0],
                hits["documents"][0],
                hits["metadatas"][0],
                hits["distances"][0],
            ):
                parent_doc_id = str(metadata.get("parent_doc_id", ""))
                results.append(
                    {
                        "chunk_id": chunk_id,
                        "parent_doc_id": parent_doc_id,
                        "chunk_index": metadata.get("chunk_index"),
                        "title": metadata.get("title", ""),
                        "text": text,
                        "distance": float(distance),
                        "qrel_score": qrels[query_id].get(parent_doc_id, 0),
                    }
                )

            per_query[query_id] = score_query(results, qrels[query_id], top_k)
            output.write(
                json.dumps(
                    {
                        "query_id": query_id,
                        "query": query_text,
                        "top_k": top_k,
                        "results": results,
                        "metrics": per_query[query_id],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    metric_names = next(iter(per_query.values()))
    mean_metrics = {
        name: sum(scores[name] for scores in per_query.values()) / len(per_query)
        for name in metric_names
    }
    summary = {
        "dataset": "SciFact test",
        "retrieval": "dense chunk retrieval",
        "embedding_model": "text-embedding-3-small",
        "chroma_path": str(CHROMA_PATH),
        "collection": COLLECTION_NAME,
        "collection_chunks": collection_count,
        "query_count": len(query_ids),
        "top_k_chunks": top_k,
        "qrel_comparison": "each retrieved chunk is labeled using its parent_doc_id",
        "mean_metrics": mean_metrics,
        "results_path": str(RESULTS_PATH),
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=10, help="Number of chunks to retrieve per query")
    args = parser.parse_args()
    summary = run_dense_qrels(top_k=args.top_k)
    print(json.dumps(summary, indent=2))
    print(f"Saved per-query results to {RESULTS_PATH}")
    print(f"Saved aggregate metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
