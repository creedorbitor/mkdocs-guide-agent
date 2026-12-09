#!/usr/bin/env python3
"""Build the MkDocs documentation index from scratch.

Usage:
    python scripts/build_index.py [--skip-images]

Requires:
  * a running Ollama with `nomic-embed-text` pulled
  * git + network for the shallow MkDocs clone (unless MKDOCS_REPO exists)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import get_time  # noqa: F401  (import check)
from src.chunking import chunk_stats, load_chunks
from src.config import ARTIFACTS_DIR, CHROMA_DIR, IMAGE_DIR, MKDOCS_REPO, USER_GUIDE_DIR
from src.embeddings import NomicOllamaEmbeddings
from src.index import build_index, save_chunks
from src.images import build_image_index, image_files


def ensure_repo(repo: Path) -> None:
    if (repo / "docs" / "user-guide").exists():
        return
    repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/mkdocs/mkdocs.git", str(repo)],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args()

    ensure_repo(MKDOCS_REPO)
    chunks = load_chunks(USER_GUIDE_DIR)
    stats = chunk_stats(chunks)
    print(json.dumps(stats, indent=2))

    embeddings = NomicOllamaEmbeddings()
    build_index(chunks, embeddings, chroma_dir=CHROMA_DIR)
    save_chunks(chunks, ARTIFACTS_DIR / "chunks.jsonl")
    (ARTIFACTS_DIR / "chunk_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks into {CHROMA_DIR}")

    if not args.skip_images and IMAGE_DIR.exists() and image_files(IMAGE_DIR):
        _, files = build_image_index(chroma_dir=CHROMA_DIR)
        print(f"Indexed {len(files)} images into Chroma collection 'mkdocs_images'")


if __name__ == "__main__":
    main()
