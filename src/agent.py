"""The LangGraph agent: a ReAct loop with MkDocs RAG and a clock.

Graph shape (see ``artifacts/graph.png``):

    START -> agent -> (tool calls?) -> tools -> agent -> ... -> END
                  +-> (ungrounded key?) -> correct -> agent

``agent`` calls the configured Ollama chat model with the tools bound.
``tools`` executes every requested tool call and appends ``ToolMessage``
observations.  A custom router sends tool calls to ``tools`` and ungrounded
answers to ``correct``.  ``handle_tool_errors=True`` turns tool failures into
observations instead of crashing the run.
"""

from __future__ import annotations

import re
import time
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .config import CHAT_MODEL, OLLAMA_URL, TOP_K
from .images import search_images
from .index import format_hits, search

SYSTEM_PROMPT = """You are the MkDocs Guide Agent, an expert assistant for MkDocs, the static site generator for project documentation.

You have these tools:
- search_mkdocs_docs(query): semantic search over the official MkDocs user guides. It returns matching sections with their source file, heading breadcrumb, and cosine similarity.
- get_time(timezone): the real current date and time. Use an IANA timezone such as "Europe/London", "Asia/Tokyo", or "local".
- search_mkdocs_images(query): CLIP search over the screenshots in the MkDocs documentation.

STRICT TOOL POLICY
1. Greetings, thanks, or "what can you do?" -> answer directly. Do NOT call a tool.
2. ANY factual question about MkDocs (installation, writing pages, navigation, configuration keys, themes, plugins, deployment) -> call search_mkdocs_docs before answering. Never answer MkDocs facts from memory.
3. ANY question that depends on today's date, the current year, the current time, or the day of the week -> call get_time. Never guess or invent the date.
4. If a question needs both kinds of information, call BOTH tools. Example: "Give me the copyright line for my mkdocs.yml with the current year" requires get_time AND search_mkdocs_docs for the copyright option.
5. Questions about what a screen or screenshot looks like -> search_mkdocs_images. You may combine it with search_mkdocs_docs.
6. You may call tools more than once, one after another. After the tool results arrive, answer the user.

GROUNDING RULES (critical)
- Only state MkDocs facts that appear in the tool results. If the retrieved context does not answer, say so.
- Configuration keys must be copied exactly from the retrieved heading. For example, the section "### copyright" documents the key `copyright`; it is NOT `site_copyright`.
- Do not invent, rename, or add configuration options that are not in the retrieved context. Prefer a minimal snippet over dumping every key you know.
- Use the year/date returned by get_time. Never reuse an old year from an example or from memory.
- If a retrieved chunk shows a default value, report that default.

ANSWER STYLE
- Be concise and practical. Use Markdown.
- Cite the source file(s) returned by the search tool, e.g. "Source: docs/user-guide/configuration.md".
- For configuration questions, show a short YAML snippet that uses only keys from the context.
"""


@tool
def search_mkdocs_docs(query: str) -> str:
    """Search the official MkDocs user guide (docs/user-guide/*.md) with semantic RAG.

    Use this for ANY question about using MkDocs: installing it, writing pages,
    navigation, mkdocs.yml configuration options (site_name, copyright, nav, theme,
    plugins, markdown_extensions), themes, and deployment. Returns the best matching
    sections with source file, heading breadcrumb and cosine similarity.
    """
    query = (query or "").strip()
    if not query:
        return "Error: the search query was empty. Provide a short, specific query."
    try:
        hits = search(query, k=TOP_K)
    except Exception as exc:  # tool errors are observations, not crashes
        return f"Error searching the MkDocs docs: {exc}"
    if not hits:
        return "No matching MkDocs documentation sections were found."
    return format_hits(hits)


@tool
def get_time(timezone: str = "local") -> str:
    """Get the real current date and time in a timezone.

    Use this for every question about today's date, the current year, the current
    time, or the day of the week. Never guess the date. `timezone` is an IANA name
    such as 'Europe/London' or 'Asia/Tokyo'; use 'local' when the user gives no place.
    """
    tz_name = (timezone or "local").strip()
    try:
        now = datetime.now().astimezone() if tz_name.lower() == "local" else datetime.now(ZoneInfo(tz_name))
    except (ZoneInfoNotFoundError, ValueError) as exc:
        return f"Error: unknown timezone {tz_name!r} ({exc}). Use an IANA name such as 'Europe/London'."
    return f"{now.strftime('%A %d %B %Y, %H:%M:%S %Z')} ({now.isoformat()})"


@tool
def search_mkdocs_images(query: str) -> str:
    """Search MkDocs documentation screenshots with CLIP (text-to-image).

    Use this when the user asks what a UI element, menu, theme, or screenshot looks
    like. Returns matching image files with captions and cosine similarity.
    """
    query = (query or "").strip()
    if not query:
        return "Error: the image search query was empty."
    try:
        hits = search_images(query, k=3)
    except Exception as exc:
        return f"Error searching the MkDocs images: {exc}"
    if not hits:
        return "No matching screenshots were found."
    return "\n".join(
        f"[{h['rank']}] {h['source']} | {h['caption']} (cosine similarity {h['score']:.3f})"
        for h in hits
    )


TOOLS = [search_mkdocs_docs, get_time, search_mkdocs_images]


def make_llm(model: str = CHAT_MODEL, temperature: float = 0.0, num_ctx: int = 8192) -> ChatOllama:
    return ChatOllama(
        model=model,
        base_url=OLLAMA_URL,
        temperature=temperature,
        reasoning=False,
        num_ctx=num_ctx,
        num_predict=512,
    )


_YAML_KEY = re.compile(r"^\s{0,6}([a-z][a-z0-9_]{2,})\s*:", re.M)
_BACKTICK = re.compile(r"`([a-z][a-z0-9_]{2,})`")
_NOT_KEYS = {"yaml", "bash", "shell", "text", "python", "json", "toml", "markdown", "source", "http", "https", "www"}


def _grounding_errors(answer: str, tool_context: str) -> list[str]:
    """Return identifiers in the answer that never occur in the retrieved text.

    This is a deliberately small guard against a common failure mode: the model
    knows MkDocs from pretraining and "corrects" the retrieved key ``copyright``
    into a made-up ``site_copyright``.  Only answers that actually used a docs
    tool are checked.
    """
    if not tool_context.strip():
        return []
    context = tool_context.lower()
    candidates = set(_YAML_KEY.findall(answer)) | set(_BACKTICK.findall(answer))
    unknown = []
    for key in candidates:
        if key in _NOT_KEYS or len(key) < 3:
            continue
        if key not in context and key.replace("_", " ") not in context:
            unknown.append(key)
    return sorted(unknown)


class AgentState(MessagesState):
    corrections: int


def build_agent(tools: list | None = None, llm: ChatOllama | None = None, checkpointer=None):
    tools = tools or TOOLS
    llm = llm or make_llm()
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState):
        reply = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [reply]}

    def context(state: AgentState) -> str:
        return "\n".join(
            _as_text(m.content) for m in state["messages"] if getattr(m, "type", "") == "tool"
        )

    def correct_node(state: AgentState):
        answer = _as_text(state["messages"][-1].content)
        unknown = _grounding_errors(answer, context(state))
        message = HumanMessage(
            "Your previous answer is not grounded in the tool results. These configuration "
            f"keys do not appear anywhere in the retrieved MkDocs context: {', '.join(unknown)}.\n"
            "Rewrite the answer now using ONLY keys that appear verbatim in the tool results. "
            "If a section heading is `### copyright`, the YAML key is exactly `copyright` - do not "
            "rename it or add other options. Use the date/year returned by get_time. Keep it short."
        )
        return {"messages": [message], "corrections": state.get("corrections", 0) + 1}

    def route_after_agent(state: AgentState):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        if state.get("corrections", 0) >= 1:
            return END
        if _grounding_errors(_as_text(last.content), context(state)):
            return "correct"
        return END

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    builder.add_node("correct", correct_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", "correct", END])
    builder.add_edge("tools", "agent")
    builder.add_edge("correct", "agent")
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def _as_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def run_question(graph, question: str, thread_id: str | None = None, recursion_limit: int = 8) -> dict:
    """Run one question on a fresh thread and return a serialisable trace."""
    thread_id = thread_id or f"q-{uuid.uuid4().hex[:8]}"
    started = time.perf_counter()
    result = graph.invoke(
        {"messages": [HumanMessage(question)]},
        {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit},
    )
    latency = round(time.perf_counter() - started, 2)
    messages = result["messages"]

    calls: list[dict] = []
    by_id: dict[str, dict] = {}
    serialised: list[dict] = []
    for message in messages:
        role = getattr(message, "type", "unknown")
        row = {"role": role, "content": _as_text(getattr(message, "content", ""))}
        if role == "ai":
            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                row["tool_calls"] = [
                    {"id": tc.get("id"), "name": tc.get("name"), "args": tc.get("args", {})}
                    for tc in tool_calls
                ]
                for tc in tool_calls:
                    record = {
                        "id": tc.get("id"),
                        "name": tc.get("name"),
                        "args": tc.get("args", {}),
                        "result": None,
                    }
                    calls.append(record)
                    by_id[tc.get("id")] = record
        elif role == "tool":
            tool_call_id = getattr(message, "tool_call_id", None)
            row["tool_call_id"] = tool_call_id
            row["name"] = getattr(message, "name", None)
            if tool_call_id in by_id:
                by_id[tool_call_id]["result"] = row["content"]
        serialised.append(row)

    final_answer = ""
    for message in reversed(messages):
        if getattr(message, "type", "") == "ai" and not (getattr(message, "tool_calls", None) or []):
            final_answer = _as_text(message.content).strip()
            if final_answer:
                break

    return {
        "question": question,
        "thread_id": thread_id,
        "chat_model": CHAT_MODEL,
        "tool_sequence": [c["name"] for c in calls],
        "tool_calls": calls,
        "final_answer": final_answer,
        "latency_s": latency,
        "n_messages": len(messages),
        "messages": serialised,
    }


__all__ = [
    "SYSTEM_PROMPT",
    "TOOLS",
    "build_agent",
    "run_question",
    "search_mkdocs_docs",
    "get_time",
    "search_mkdocs_images",
]
