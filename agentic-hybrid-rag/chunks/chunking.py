import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


CORPUS_PATH = Path("../data/corpus.jsonl")
OUTPUT_PATH = Path("../data/chunks.jsonl")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_corpus(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def chunk_corpus(documents: list[dict],chunk_size: int = CHUNK_SIZE,chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []

    for document in documents:
        doc_id = str(document["_id"])
        title = document.get("title", "").strip()
        text = document.get("text", "").strip()
        full_text = f"{title}\n{text}".strip()

        for chunk_index, chunk_text in enumerate(splitter.split_text(full_text)):
            chunks.append({
                "chunk_id": f"{doc_id}::chunk_{chunk_index}",
                "parent_doc_id": doc_id,
                "chunk_index": chunk_index,
                "title": title,
                "text": chunk_text,
            })

    return chunks


def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    corpus = load_corpus(CORPUS_PATH)
    chunks = chunk_corpus(corpus)
    save_jsonl(chunks, OUTPUT_PATH)

    print(f"Documents loaded: {len(corpus)}")
    print(f"Chunks created:   {len(chunks)}")
    print(f"Saved to:         {OUTPUT_PATH}")