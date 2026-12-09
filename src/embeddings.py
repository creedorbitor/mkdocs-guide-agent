"""Embeddings served by a local Ollama instance.

nomic-embed-text is trained with task prefixes.  The official model card asks
for ``search_document:`` on indexed passages and ``search_query:`` on queries;
adding them costs nothing and measurably improves asymmetric retrieval.

The class implements LangChain's ``Embeddings`` interface, so it can be used by
LangChain helpers, but the indexer calls it directly.
"""

from __future__ import annotations

from typing import Iterable

import requests
from langchain_core.embeddings import Embeddings

from .config import EMBED_MODEL, OLLAMA_URL


class NomicOllamaEmbeddings(Embeddings):
    def __init__(
        self,
        model: str = EMBED_MODEL,
        base_url: str = OLLAMA_URL,
        batch_size: int = 32,
        timeout: int = 180,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [prefix + t for t in texts[start : start + self.batch_size]]
            response = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            if "embeddings" not in data:
                raise RuntimeError(f"Ollama embedding error: {data}")
            vectors.extend(data["embeddings"])
        return vectors

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        return self._embed(list(texts), "search_document: ")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "search_query: ")[0]
