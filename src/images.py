"""Bonus 1: multimodal (CLIP) index over the screenshots in docs/img.

CLIP maps images and text into the same vector space, so a text question such
as "what does the colour mode toggle look like?" can retrieve a PNG.  The
images are embedded with ``clip-ViT-B-32`` (512-d) and stored in a second
Chroma collection, again with cosine distance.  The agent gets a third tool,
``search_mkdocs_images``, which embeds the query text with the same CLIP text
encoder.

Only raster screenshots are indexed; SVG diagrams and Python files in docs/img
are skipped.
"""

from __future__ import annotations

from pathlib import Path

import chromadb

from .config import CHROMA_DIR, CLIP_MODEL, IMAGE_COLLECTION, IMAGE_DIR

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

# Short human captions improve the text->image bridge and are shown to the
# agent in the tool result.  Keys are file stems.
CAPTIONS = {
    "color_mode_toggle_menu": "Header menu with the colour/color mode toggle (sun and moon icons)",
    "initial-layout": "Initial MkDocs site layout: header, navigation sidebar and content area",
    "mkdocs_theme_dark_mode": "The built-in MkDocs theme rendered in dark mode",
    "mkdocs_theme_light_mode": "The built-in MkDocs theme rendered in light mode",
    "multipage": "Multi-page documentation site with a navigation sidebar listing pages",
    "readthedocs": "The Read the Docs theme with its left sidebar and right-hand page outline",
    "screenshot": "A rendered MkDocs documentation page screenshot",
    "search": "The search box and search results in the MkDocs default theme",
    "site-name": "Site name in the header of the default MkDocs theme",
    "win-py-install": "Windows Python installer with the 'Add Python to PATH' checkbox highlighted",
}

_MODEL = None


def get_clip_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(CLIP_MODEL)
    return _MODEL


def image_files(image_dir: Path = IMAGE_DIR) -> list[Path]:
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def build_image_index(
    image_dir: Path = IMAGE_DIR,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = IMAGE_COLLECTION,
    reset: bool = True,
):
    from PIL import Image

    model = get_clip_model()
    files = image_files(image_dir)
    if not files:
        raise FileNotFoundError(f"No images found in {image_dir}")

    images = [Image.open(p).convert("RGB") for p in files]
    vectors = model.encode(images, normalize_embeddings=True, batch_size=8, show_progress_bar=False)
    vectors = [v.tolist() for v in vectors]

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
    collection.add(
        ids=[p.stem for p in files],
        embeddings=vectors,
        documents=[p.name for p in files],
        metadatas=[
            {
                "source": f"docs/img/{p.name}",
                "filename": p.name,
                "caption": CAPTIONS.get(p.stem, p.stem.replace("_", " ")),
            }
            for p in files
        ],
    )
    return collection, files


def search_images(
    query: str,
    k: int = 3,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = IMAGE_COLLECTION,
) -> list[dict]:
    model = get_clip_model()
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(collection_name)
    result = collection.query(
        query_embeddings=[model.encode([query], normalize_embeddings=True)[0].tolist()],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for rank, (filename, meta, distance) in enumerate(
        zip(result["documents"][0], result["metadatas"][0], result["distances"][0]), 1
    ):
        hits.append(
            {
                "rank": rank,
                "filename": filename,
                "source": meta["source"],
                "caption": meta["caption"],
                "score": round(1.0 - float(distance), 4),
            }
        )
    return hits


__all__ = ["build_image_index", "search_images", "image_files", "CAPTIONS", "get_clip_model"]
