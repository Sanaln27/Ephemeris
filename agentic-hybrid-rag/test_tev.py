import json
import ollama
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "data" / "bm25_results.jsonl"

MODEL = "tev1:0.8b"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


results = load_jsonl(RESULTS_PATH)

# Test the first query
sample = results[1]

query = sample["query"]
documents = sample["results"]

for i, document in enumerate(documents, 1):
    response = ollama.systemone(
        model=MODEL,
        state={
            "query": query,
            "document": document["text"]
        },
        questions={
            "relevance": {
                "type": "noul",
                "instructions": "Does this document contain useful evidence for answering the query?",
                "criteria": {
                    "true": "The document contains relevant evidence that helps answer the query.",
                    "false": "The document does not contain useful evidence for answering the query."
                }
            }
        }
    )

    score = response.answers["relevance"].noul

    print(f"\nDocument {i}")
    print("BM25 score:", document["score"])
    print("Relevance probability:", score)
    print("Text:", document["text"][:200])