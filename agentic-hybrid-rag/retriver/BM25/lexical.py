from langchain_community.retrievers import BM25Retriever
from chunks.chunking import chunks
import re

print(len(chunks))

retriver=BM25Retriever.from_documents(chunks, k=3)

