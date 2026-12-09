"""Render the LangGraph graph to Mermaid + PNG."""

from __future__ import annotations

from pathlib import Path


def render_graph(graph, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mermaid = graph.get_graph().draw_mermaid()
    mmd_path = out_dir / "graph.mmd"
    mmd_path.write_text(mermaid, encoding="utf-8")

    png_path = out_dir / "graph.png"
    # First choice: LangGraph's own exporter (uses mermaid.ink when online).
    try:
        png_path.write_bytes(graph.get_graph().draw_mermaid_png())
        return {"mermaid": str(mmd_path), "png": str(png_path), "renderer": "langgraph/mermaid.ink"}
    except Exception:
        pass

    # Deterministic offline fallback that mirrors the actual graph.
    try:
        import graphviz

        dot = graphviz.Digraph("mkdocs_guide_agent", format="png")
        dot.attr(rankdir="LR", fontname="Helvetica", bgcolor="white")
        dot.attr("node", fontname="Helvetica", fontsize="11")
        dot.attr("edge", fontname="Helvetica", fontsize="10")
        dot.node("__start__", "START", shape="oval", style="filled", fillcolor="#d9ead3")
        dot.node(
            "agent",
            "agent\nOllama chat model\n(MkDocs prompt + 3 tools)",
            shape="box",
            style="rounded,filled",
            fillcolor="#cfe2f3",
        )
        dot.node(
            "tools",
            "tools\nToolNode\nsearch_mkdocs_docs\nget_time\nsearch_mkdocs_images",
            shape="box",
            style="rounded,filled",
            fillcolor="#fff2cc",
        )
        dot.node(
            "correct",
            "correct\ngrounding validator\n(reject invented keys)",
            shape="box",
            style="rounded,filled",
            fillcolor="#ead1dc",
        )
        dot.node("__end__", "END", shape="oval", style="filled", fillcolor="#f4cccc")
        dot.edge("__start__", "agent")
        dot.edge("agent", "tools", label="tool_calls present")
        dot.edge("agent", "correct", label="ungrounded key")
        dot.edge("agent", "__end__", label="grounded / no tools")
        dot.edge("tools", "agent", label="ToolMessage observation")
        dot.edge("correct", "agent", label="rewrite with context")
        dot.render(str(out_dir / "graph"), cleanup=True)
        return {"mermaid": str(mmd_path), "png": str(png_path), "renderer": "graphviz fallback"}
    except Exception as exc:
        return {"mermaid": str(mmd_path), "png": None, "renderer": f"failed: {exc}"}
