from langchain import embedding
from model.config import embeddings
from langchain_chroma import Chroma
import json
import ollama
from pathlib import Path

def get_vector():
    return Chroma(
        
        persist_directory="Chroma_db",
        embedding_function=embeddings
    )
def laod_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.load(line) for line in f if line.strip()]

    