"""Central configuration for the MkDocs Guide Agent.

Every path can be overridden with an environment variable so the same code
runs on Kaggle, on a laptop, or in the Streamlit app.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "/kaggle/working")).expanduser()

# Shallow clone of https://github.com/mkdocs/mkdocs
MKDOCS_REPO = Path(os.environ.get("MKDOCS_REPO", PROJECT_ROOT / "mkdocs")).expanduser()
USER_GUIDE_DIR = MKDOCS_REPO / "docs" / "user-guide"
IMAGE_DIR = MKDOCS_REPO / "docs" / "img"

ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")).expanduser()
CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", PROJECT_ROOT / "chroma")).expanduser()

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3:4b-instruct")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CLIP_MODEL = os.environ.get("CLIP_MODEL", "clip-ViT-B-32")

DOC_COLLECTION = "mkdocs_docs"
IMAGE_COLLECTION = "mkdocs_images"

TOP_K = int(os.environ.get("TOP_K", "4"))

# Chunking knobs
MAX_CHUNK_CHARS = int(os.environ.get("MAX_CHUNK_CHARS", "1600"))
MIN_CHUNK_CHARS = int(os.environ.get("MIN_CHUNK_CHARS", "60"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("CHUNK_OVERLAP_CHARS", "160"))

# Git commit of mkdocs/mkdocs used for the published artifacts.
MKDOCS_COMMIT = os.environ.get("MKDOCS_COMMIT", "2862536793b3c67d9d83c33e0dd6d50a791928f8")

for _p in (ARTIFACTS_DIR, CHROMA_DIR):
    _p.mkdir(parents=True, exist_ok=True)
