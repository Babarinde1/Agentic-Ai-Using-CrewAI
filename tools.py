# NOTE: The PDF imports these two tools from a local `tools` module but does not
# show their code (it links to the author's repo). This is a minimal
# implementation I wrote so the project runs end to end.
import os
import requests
from typing import Type
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class QueryInput(BaseModel):
    query: str = Field(..., description="The search query")


class FirecrawlWebSearchTool(BaseTool):
    name: str = "Web Search"
    description: str = "Search the web for up-to-date information using Firecrawl."
    args_schema: Type[BaseModel] = QueryInput

    def _run(self, query: str) -> str:
        key = os.getenv("FIRECRAWL_API_KEY")
        if not key:
            return "FIRECRAWL_API_KEY is not set."
        r = requests.post(
            "https://api.firecrawl.dev/v1/search",
            headers={"Authorization": f"Bearer {key}"},
            json={"query": query, "limit": 3},
            timeout=60,
        )
        r.raise_for_status()
        items = r.json().get("data", [])
        return "\n\n".join(
            f"{i.get('title','')}\n{i.get('url','')}\n{i.get('description','')}"
            for i in items
        ) or "No results."


class VectorDBSearchTool(BaseTool):
    name: str = "Vector DB Search"
    description: str = "Search the private knowledge base (Qdrant) for relevant passages."
    args_schema: Type[BaseModel] = QueryInput

    def _run(self, query: str) -> str:
        from qdrant_client import QdrantClient
        client = QdrantClient(path="./qdrant_db")  # local on-disk store
        try:
            hits = client.query(collection_name="docs", query_text=query, limit=3)
        except Exception as e:
            return f"Vector DB empty or unavailable (did you run ingest.py?): {e}"
        return "\n\n".join(h.document for h in hits) or "No matches."
