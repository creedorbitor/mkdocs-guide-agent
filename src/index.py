"""Chroma index build + search for the MkDocs user guide.

Chroma is used with **cosine distance** (``hnsw:space=cosine``), which is the
right metric for text embeddings: only direction encodes meaning, and
nomic-embed-text vectors are L2-normalised anyway.  Chroma stores cosine
*distance*; the scores reported below are ``1 - distance`` (i.e. cosine
similarity, higher is better).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import chromadb

from .chunking import Chunk, load_chunks
from .config import CHROMA_DIR, DOC_COLLECTION, TOP_K
from .embeddings import NomicOllamaEmbeddings


def build_index(
    chunks: list[Chunk],
    embeddings: NomicOllamaEmbeddings,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = DOC_COLLECTION,
    batch_size: int = 64,
    reset: bool = True,
) -> chromadb.api.ClientAPI:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embeddings.embed_documents([c.text for c in batch])
        collection.add(
            ids=[c.id for c in batch],
            embeddings=vectors,
            documents=[c.text for c in batch],
            metadatas=[c.chroma_metadata() for c in batch],
        )
    return client


def get_collection(chroma_dir: Path = CHROMA_DIR, name: str = DOC_COLLECTION):
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client, client.get_collection(name)


_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "if", "in", "is", "it", "my", "of", "on", "or", "the",
    "to", "what", "when", "where", "which", "with", "you", "your", "me", "we",
}
# Words that carry no discriminative power when matching a heading.
_GENERIC = {
    "line", "file", "files", "setting", "settings", "option", "options", "config",
    "configuration", "mkdocs", "yml", "yaml", "docs", "documentation", "use",
    "using", "add", "added", "change", "changes", "current", "make", "set",
}


def _terms(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in _STOP}


def _section_scores(query: str, breadcrumbs: list[str]) -> list[float]:
    """How many of the query's meaningful terms appear in the heading path.

    This is deliberately separate from body-text lexical matching.  A tiny
    configuration section such as ``### copyright`` contains the word once, but
    its *heading* is exactly the query term.  Rewarding that is what lifts
    exact option names above semantically similar long prose.
    """
    key_terms = _terms(query) - _GENERIC
    if not key_terms:
        return [0.0] * len(breadcrumbs)
    return [
        sum(1 for term in key_terms if term in breadcrumb.lower()) / len(key_terms)
        for breadcrumb in breadcrumbs
    ]


def _lexical_scores(query: str, docs: list[str]) -> list[float]:
    """IDF-weighted query-term coverage, used to rerank the vector candidates.

    Pure embeddings are weak on exact configuration keys: "the copyright line in
    mkdocs.yml" is semantically close to the *writing* docs, while the tiny
    ``### copyright`` option section may rank 6th.  Lexical matching fixes that
    without giving up semantic recall.
    """
    q_terms = _terms(query)
    if not q_terms:
        return [0.0] * len(docs)
    doc_terms = [_terms(d) for d in docs]
    n = len(docs)
    idf = {
        term: math.log(1 + n / (1 + sum(term in terms for terms in doc_terms)))
        for term in q_terms
    }
    total = sum(idf.values()) or 1.0
    return [
        sum(idf[t] for t in q_terms if t in terms) / total
        for terms in doc_terms
    ]


def search(
    query: str,
    k: int = TOP_K,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = DOC_COLLECTION,
    embeddings: NomicOllamaEmbeddings | None = None,
    hybrid: bool = True,
    pool_size: int | None = None,
) -> list[dict]:
    """Return top-k hits with cosine similarity and source metadata.

    Chroma retrieves candidates by cosine distance.  With the small MkDocs
    corpus the whole collection is reranked (98 chunks); for a larger corpus
    pass ``pool_size`` to rerank only the vector top-N.  The hybrid score is
    ``0.70 * cosine + 0.15 * IDF lexical coverage + 0.15 * heading match``.
    """
    embeddings = embeddings or NomicOllamaEmbeddings()
    _, collection = get_collection(chroma_dir, collection_name)
    count = collection.count()
    n_results = min(pool_size, count) if (hybrid and pool_size) else (count if hybrid else k)
    result = collection.query(
        query_embeddings=[embeddings.embed_query(query)],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    breadcrumbs = [m.get("breadcrumb", "") for m in metas]
    lexical = _lexical_scores(query, docs) if hybrid else [0.0] * len(docs)
    section = _section_scores(query, breadcrumbs) if hybrid else [0.0] * len(docs)
    hits: list[dict] = []
    for doc, meta, distance, lex, sec in zip(docs, metas, result["distances"][0], lexical, section):
        cosine = 1.0 - float(distance)
        score = 0.70 * cosine + 0.15 * lex + 0.15 * sec if hybrid else cosine
        hits.append(
            {
                "query": query,
                "score": round(score, 4),
                "vector_score": round(cosine, 4),
                "lexical_score": round(lex, 4),
                "section_score": round(sec, 4),
                "distance": round(float(distance), 4),
                "document": doc,
                "source": meta.get("source", "?"),
                "breadcrumb": meta.get("breadcrumb", meta.get("section", "?")),
                "metadata": meta,
            }
        )
    hits.sort(key=lambda h: h["score"], reverse=True)
    for rank, hit in enumerate(hits[:k], 1):
        hit["rank"] = rank
    return hits[:k]


def format_hits(hits: list[dict], max_chars: int = 1400) -> str:
    blocks = []
    for hit in hits:
        text = hit["document"]
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + " …"
        blocks.append(
            f"[{hit['rank']}] {hit['source']} | {hit['breadcrumb']} "
            f"(score {hit['score']:.3f}, cosine {hit.get('vector_score', hit['score']):.3f}, "
            f"section {hit.get('section_score', 0):.2f})\n{text}"
        )
    return "\n\n".join(blocks)


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(
                json.dumps(
                    {"id": chunk.id, "text": chunk.text, "metadata": chunk.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_chunks_from_file(path: Path) -> list[Chunk]:
    chunks = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            chunks.append(Chunk(id=row["id"], text=row["text"], metadata=row["metadata"]))
    return chunks


__all__ = [
    "build_index",
    "get_collection",
    "search",
    "format_hits",
    "save_chunks",
    "load_chunks_from_file",
    "load_chunks",
]
