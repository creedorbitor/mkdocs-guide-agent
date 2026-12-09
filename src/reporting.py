"""Sample questions and Markdown/JSON report writers."""

from __future__ import annotations

import json
from pathlib import Path

SAMPLES = [
    {
        "id": "docs_nav",
        "needs": "Docs only",
        "question": "How do I add a page to the navigation?",
        "expected_tools": ["search_mkdocs_docs"],
    },
    {
        "id": "time_today",
        "needs": "Time only",
        "question": "What's today's date?",
        "expected_tools": ["get_time"],
    },
    {
        "id": "both_copyright",
        "needs": "Both tools",
        "question": "Give me the copyright line for my mkdocs.yml with the current year.",
        "expected_tools": ["get_time", "search_mkdocs_docs"],
    },
    {
        "id": "no_tool",
        "needs": "No tool",
        "question": "Hi, what can you help me with?",
        "expected_tools": [],
    },
    {
        "id": "docs_deploy",
        "needs": "Docs only (extra)",
        "question": "How do I deploy my site to GitHub Pages?",
        "expected_tools": ["search_mkdocs_docs"],
    },
    {
        "id": "docs_theme",
        "needs": "Docs only (extra)",
        "question": "Which theme setting enables the colour mode toggle?",
        "expected_tools": ["search_mkdocs_docs"],
    },
    {
        "id": "image_toggle",
        "needs": "Image / bonus",
        "question": "Show me what the color mode toggle menu looks like.",
        "expected_tools": ["search_mkdocs_images"],
    },
]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _clip(text: str, limit: int = 1000) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "\n… (truncated)"


def retrieval_markdown(samples: list[dict], hits_by_id: dict[str, list[dict]]) -> str:
    lines = [
        "# Retrieval samples",
        "",
        "Top-4 chunks returned by Chroma for each sample question. Chroma retrieves",
        "candidates by cosine similarity (`1 - distance`); the final hybrid score is",
        "`0.70 * cosine + 0.15 * IDF lexical coverage + 0.15 * heading match`.",
        "Higher is better.",
        "",
    ]
    for i, sample in enumerate(samples, 1):
        hits = hits_by_id.get(sample["id"], [])
        lines.append(f"## {i}. {sample['question']}")
        lines.append("")
        lines.append(f"**Needs:** {sample['needs']}")
        lines.append("")
        if not hits:
            lines.append("_No document hits (this question uses the image tool)._\n")
            continue
        query = next((hit.get("query") for hit in hits if hit.get("query")), sample["question"])
        lines.append(f"**Query sent to the vector DB:** `{query}`")
        lines.append("")
        lines.append("| Rank | Hybrid | Cosine | Lexical | Heading | Source | Section |")
        lines.append("|---:|---:|---:|---:|---:|---|---|")
        for hit in hits:
            lines.append(
                f"| {hit['rank']} | {hit['score']:.3f} | {hit.get('vector_score', hit['score']):.3f} | "
                f"{hit.get('lexical_score', 0):.3f} | {hit.get('section_score', 0):.2f} | "
                f"`{hit['source']}` | {hit['breadcrumb']} |"
            )
        lines.append("")
        for hit in hits:
            lines.append(
                f"<details><summary>Rank {hit['rank']} — {hit['breadcrumb']} "
                f"(hybrid {hit['score']:.3f}, cosine {hit.get('vector_score', hit['score']):.3f})</summary>\n\n"
                f"```text\n{_clip(hit['document'])}\n```\n</details>"
            )
            lines.append("")
    return "\n".join(lines)


def traces_markdown(samples: list[dict], traces: list[dict]) -> str:
    model = traces[0].get("chat_model", "the Ollama chat model") if traces else "the Ollama chat model"
    lines = [
        "# Agent traces",
        "",
        f"Each question ran on a fresh LangGraph thread with `{model}`.",
        "",
    ]
    for i, (sample, trace) in enumerate(zip(samples, traces), 1):
        lines.append(f"## {i}. {sample['question']}")
        lines.append("")
        lines.append(f"**Needs:** {sample['needs']}  ")
        lines.append(f"**Expected tools:** {', '.join(f'`{t}`' for t in sample['expected_tools']) or 'none'}  ")
        lines.append(
            f"**Tools actually called:** {', '.join(f'`{t}`' for t in trace['tool_sequence']) or 'none'}  "
        )
        lines.append(f"**Latency:** {trace['latency_s']} s")
        lines.append("")
        if trace["tool_calls"]:
            lines.append("### Tool calls")
            lines.append("")
            for j, call in enumerate(trace["tool_calls"], 1):
                args = json.dumps(call["args"], ensure_ascii=False)
                lines.append(f"{j}. `{call['name']}({args})`")
                lines.append("")
                lines.append("   Result:")
                lines.append("")
                lines.append(f"   ```text\n{_indent(_clip(call.get('result') or '', 1200), '   ')}\n   ```")
                lines.append("")
        else:
            lines.append("_No tool calls._")
            lines.append("")
        lines.append("### Final answer")
        lines.append("")
        lines.append(trace["final_answer"] or "_(empty)_")
        lines.append("")
    return "\n".join(lines)


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def write_reports(artifacts: Path, samples: list[dict], hits_by_id: dict, traces: list[dict]) -> None:
    write_json(artifacts / "retrieval_samples.json", hits_by_id)
    (artifacts / "retrieval_samples.md").write_text(
        retrieval_markdown(samples, hits_by_id), encoding="utf-8"
    )
    write_json(artifacts / "traces.json", traces)
    (artifacts / "traces.md").write_text(traces_markdown(samples, traces), encoding="utf-8")
