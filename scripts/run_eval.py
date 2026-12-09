#!/usr/bin/env python3
"""Run the sample questions, capture retrieval context + agent traces.

Usage:
    python scripts/run_eval.py

Both the retrieved context and the full traces are written to artifacts/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import build_agent, run_question
from src.chunking import chunk_stats, load_chunks
from src.config import ARTIFACTS_DIR, CHAT_MODEL, EMBED_MODEL, TOP_K, USER_GUIDE_DIR
from src.index import search
from src.reporting import SAMPLES, write_json, write_reports


def main() -> None:
    chunks = load_chunks(USER_GUIDE_DIR)
    stats = chunk_stats(chunks)

    hits_by_id: dict[str, list[dict]] = {}
    for sample in SAMPLES:
        # Retrieve for every question so the report also shows what a naive,
        # always-retrieve RAG pipeline would have returned (including for
        # "hi" and "what time is it").
        hits_by_id[sample["id"]] = search(sample["question"], k=TOP_K)

    graph = build_agent()
    traces = []
    for i, sample in enumerate(SAMPLES, 1):
        print(f"[{i}/{len(SAMPLES)}] {sample['question']}")
        trace = run_question(graph, sample["question"], thread_id=f"eval-{sample['id']}")
        called = set(trace["tool_sequence"])
        trace["expected_tools"] = sample["expected_tools"]
        trace["expected_tools_called"] = set(sample["expected_tools"]).issubset(called)
        trace["used_only_expected_tools"] = called.issubset(set(sample["expected_tools"]))
        traces.append(trace)
        print(
            f"    tools={trace['tool_sequence']} expected={sample['expected_tools']} "
            f"ok={trace['expected_tools_called']} latency={trace['latency_s']}s"
        )

    write_reports(ARTIFACTS_DIR, SAMPLES, hits_by_id, traces)
    summary = {
        "chat_model": CHAT_MODEL,
        "embedding_model": EMBED_MODEL,
        "vector_db": "Chroma (cosine)",
        "top_k": TOP_K,
        "chunk_stats": stats,
        "questions": [
            {
                "id": s["id"],
                "needs": s["needs"],
                "question": s["question"],
                "expected_tools": s["expected_tools"],
                "tools_called": t["tool_sequence"],
                "expected_tools_called": t["expected_tools_called"],
                "latency_s": t["latency_s"],
            }
            for s, t in zip(SAMPLES, traces)
        ],
    }
    write_json(ARTIFACTS_DIR / "run_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
