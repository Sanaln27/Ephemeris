
import json
import csv
from pathlib import Path
from collections import defaultdict
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent

TEV_PATH = BASE_DIR.parent / "data" / "tev_results.jsonl"
QRELS_PATH = BASE_DIR.parent/ "data" / "querl" / "test.tsv"

THRESHOLD = 0.5


def load_tev(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path):
    qrels = defaultdict(dict)

    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:
            query_id = str(row["query-id"])
            doc_id = str(row["corpus-id"])
            relevance = int(row["score"])

            qrels[query_id][doc_id] = int(relevance > 0)

    return qrels


def main():
    tev_results = load_tev(TEV_PATH)
    qrels = load_qrels(QRELS_PATH)

    # Group chunks by query and parent document.
    document_scores = {}

    for item in tev_results:
        query_id = str(item["query_id"])
        doc_id = str(item["parent_doc_id"])
        score = float(item["tev_score"])

        key = (query_id, doc_id)

        # Keep the highest TEV score for each parent document.
        document_scores[key] = max(
            document_scores.get(key, 0),
            score
        )

    predictions = []
    labels = []

    matched = 0

    for (query_id, doc_id), tev_score in document_scores.items():
        # Ignore documents not explicitly listed in qrels.
        if doc_id not in qrels.get(query_id, {}):
            continue

        ground_truth = qrels[query_id][doc_id]

        predictions.append(tev_score)
        labels.append(ground_truth)
        matched += 1

    if not labels:
        print("No matching documents found. Check qrels paths and column names.")
        return

    binary_predictions = [
        int(score >= THRESHOLD) for score in predictions
    ]

    print("\n===== TEV vs SciFact Qrels =====")
    print("Matched documents:", matched)
    print("Relevant:", sum(labels))
    print("Non-relevant:", len(labels) - sum(labels))
    print("Threshold:", THRESHOLD)

    print("\n===== Metrics =====")
    print("Precision:", precision_score(labels, binary_predictions, zero_division=0))
    print("Recall:", recall_score(labels, binary_predictions, zero_division=0))
    print("F1:", f1_score(labels, binary_predictions, zero_division=0))
    print("Brier Score:", brier_score_loss(labels, predictions))

    if len(set(labels)) == 2:
        print("ROC-AUC:", roc_auc_score(labels, predictions))
    else:
        print("ROC-AUC: Cannot calculate; only one label class found.")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(labels, binary_predictions)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Irrelevant", "Relevant"],
        yticklabels=["Irrelevant", "Relevant"],
        linewidths=1,
        linecolor="white"
    )

    plt.xlabel("TEV Prediction")
    plt.ylabel("Qrels Ground Truth")
    plt.title("TEV vs SciFact Qrels — Confusion Matrix")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
