# Run once to load some documents into the local Qdrant store.
import sys
from qdrant_client import QdrantClient

docs = [
    "Replace these sample strings with chunks of your own documents.",
    "Agentic RAG lets an agent choose between a vector DB and web search.",
]
if len(sys.argv) > 1:  # optionally: python ingest.py notes.txt
    text = open(sys.argv[1], encoding="utf-8").read()
    docs = [p.strip() for p in text.split("\n\n") if p.strip()]

client = QdrantClient(path="./qdrant_db")
client.add(collection_name="docs", documents=docs)
print(f"Indexed {len(docs)} chunks.")
