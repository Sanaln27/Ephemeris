import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

CHUNKS_PATH = Path("data/chunks.jsonl")
QUERIES_PATH = Path("data/queries.jsonl")
TOP_K = 3


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# Load existing chunks and queries
with CHUNKS_PATH.open(encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file if line.strip()]

with QUERIES_PATH.open(encoding="utf-8") as file:
    queries = [json.loads(line) for line in file if line.strip()]


# Build BM25 index from existing chunks
tokenized_chunks = [tokenize(chunk["text"]) for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks)


# Retrieve top-K chunks for each query
results = []

for query in queries:
    scores = bm25.get_scores(tokenize(query["text"]))
    top_indices = scores.argsort()[-TOP_K:][::-1]

    results.append({
        "query_id": query["_id"],
        "query": query["text"],
        "results": [
            {
                "chunk_id": chunks[i]["chunk_id"],
                "parent_doc_id": chunks[i]["parent_doc_id"],
                "text": chunks[i]["text"],
                "score": float(scores[i])
            }
            for i in top_indices
        ]
    })


# Save results
output_path = Path("data/bm25_results.jsonl")

with output_path.open("w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")


print(f"Chunks loaded: {len(chunks)}")
print(f"Queries processed: {len(queries)}")
print(f"Top K: {TOP_K}")
print(f"Results saved to: {output_path}")
print("Total queries:", len(queries))
print("First 10 query IDs:", [q["_id"] for q in queries[:10]])
print("Last query ID:", queries[-1]["_id"])