import json
from pathlib import Path
from .store_db import get_vector

vectorstore = get_vector()
TOP_K = 3

BASE_DIR = Path(__file__).resolve().parents[1]

def main():
    queries = [
        json.loads(line)
        for line in (BASE_DIR / "data" / "queries.jsonl").open(encoding="utf-8")
        if line.strip()
    ]

    output_path = BASE_DIR / "data" / "vector_results.jsonl"

    with output_path.open("w", encoding="utf-8") as f:
        for item in queries:
            query_id = item["query_id"]
            query = item["query"]

            results = vectorstore.similarity_search_with_score(
                query,
                k=TOP_K
            )

            record = {
                "query_id": query_id,
                "query": query,
                "results": [
                    {
                        "chunk_id": doc.metadata.get("chunk_id", ""),
                        "parent_doc_id": doc.metadata.get("parent_doc_id", doc.metadata.get("source", "")),
                        "text": doc.page_content,
                        "score": float(score)
                    }
                    for doc, score in results
                ]
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"Processed query {query_id}")

    print(f"Saved results to {output_path}")

if __name__ == "__main__":
    main()