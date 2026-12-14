# MkDocs Guide Agent

An **agentic RAG** assistant for [MkDocs](https://github.com/mkdocs/mkdocs), the static site generator for project documentation. It is a LangGraph ReAct agent with three tools:

| Tool | Purpose |
|---|---|
| `search_mkdocs_docs(query)` | RAG over the official MkDocs user guide (`docs/user-guide/*.md`) |
| `get_time(timezone)` | real current date and time |
| `search_mkdocs_images(query)` | **bonus 1:** CLIP text-to-image search over `docs/img/` |

Full design report: [REPORT.md](REPORT.md).

Defense guide for the chunking method, `agent.py`, and the bonuses: [DEFENSE.md](DEFENSE.md).

**Everything was built and executed on Kaggle** (Tesla T4, Python 3.13). The fully executed notebook, with every output, is committed at [`notebooks/mkdocs_guide_agent.ipynb`](notebooks/mkdocs_guide_agent.ipynb).

- Kaggle run: <https://www.kaggle.com/code/neediq/mkdocs-guide-agent>
- Corpus snapshot: `mkdocs/mkdocs` at commit [`2862536`](https://github.com/mkdocs/mkdocs/commit/2862536793b3c67d9d83c33e0dd6d50a791928f8)

![Agent graph](docs/graph.png)

---

## Results at a glance

| Needs | Question | Tools called | Policy check |
|---|---|---|---|
| Docs only | How do I add a page to the navigation? | `search_mkdocs_docs` | ✅ |
| Time only | What's today's date? | `get_time` | ✅ |
| Both tools | Give me the copyright line for my mkdocs.yml with the current year. | `get_time` → `search_mkdocs_docs` | ✅ |
| No tool | Hi, what can you help me with? | none | ✅ |
| Docs extra | How do I deploy my site to GitHub Pages? | `search_mkdocs_docs` | ✅ |
| Docs extra | Which theme setting enables the colour mode toggle? | `search_mkdocs_docs` | ✅ |
| Image bonus | Show me what the color mode toggle menu looks like. | `search_mkdocs_images` | ✅ |

**7/7** questions used exactly the expected tools, on the final GPU run. Full outputs:

- [`artifacts/traces.md`](artifacts/traces.md) — tool names, arguments, results, final answers
- [`artifacts/retrieval_samples.md`](artifacts/retrieval_samples.md) — the context the vector DB returned
- [`artifacts/question_results.csv`](artifacts/question_results.csv) — machine-readable policy results
- [`artifacts/run_manifest.json`](artifacts/run_manifest.json) — models, commit, chunk stats, pass rate

The final copyright answer, after retrieval **and** the grounding check:

```yaml
copyright: "Your organization name © 2026"
```

Source: `docs/user-guide/configuration.md`.

---

## 1. Chunking method

**Method: heading-aware section chunks with a breadcrumb.**

- Every Markdown heading of level **H2–H4** starts a chunk. The chunk runs until the next heading of *any* level, so an H2 introduction is not duplicated inside its H3 children.
- Each chunk is prefixed with its heading path, so a tiny configuration section is self-contained:

  ```text
  Configuration > Project information > copyright

  Set the copyright information to be included in the documentation by the theme.

  default: null
  ```

- The page H1 becomes the page title. Text before the first H2 becomes an `Introduction` chunk.
- Sections longer than **1,600 characters** are split at paragraph/line boundaries with a **160-character overlap**.
- The page title is kept in every chunk so a section still makes sense in isolation.

**Why this method:** the MkDocs user guide is already organised the way people ask questions — one heading per task or configuration option (`### copyright`, `### nav`, `## Writing your docs`). A section contains a complete answer plus its YAML example. Fixed-size windows would cut configuration keys away from their explanation; heading chunks preserve that pairing, and the breadcrumb restores the context that a bare heading like `copyright` lacks.

**Result:** **98 chunks** from **7 pages** (two of the nine user-guide files are link-only stubs), average **896 chars**, median **983**, max **1,639**; **69 chunks contain code/YAML**.

Files: [`src/chunking.py`](src/chunking.py), [`artifacts/chunk_stats.json`](artifacts/chunk_stats.json), [`artifacts/chunks.jsonl`](artifacts/chunks.jsonl).

---

## 2. Chunk cleaning

Cleaning happens **before embedding** in [`src/cleaning.py`](src/cleaning.py).

| Removed / normalised | Why |
|---|---|
| YAML front matter, HTML comments | Page metadata, never answers. |
| HTML tags and entities (`<br>`, `<h2>`, `&copy;`) | The model should see rendered words, not markup. |
| Markdown links `[text](url)` → `text` | Keeps the anchor text; drops the URL tokens. |
| Images `![alt](path)` → `[image: alt]` | Alt text can help retrieval; paths are noise. |
| Bare URLs and `<https://…>` autolinks | Long high-entropy tokens crowd out the sentence. |
| Admonition markers (`!!! note`, `??? tip "Title"`) | Presentation syntax; converted to `Note: Title` and the body is kept. |
| Heading hashes and anchors (`## Copyright {: #copyright }`) | The heading text is valuable; the markup is not. |
| Emphasis markers, inline-code backticks, blockquote `>` | Visual syntax only. Underscores in identifiers (`site_name`) are preserved. |
| Excess blank lines and spaces | Smaller, cleaner embeddings. |

**Deliberately kept:** fenced code and YAML. Configuration snippets are often the exact answer. URLs *inside code fences* are kept too, because they can be real values such as `site_url`.

**Actual example from the run** ([`artifacts/cleaning_example.md`](artifacts/cleaning_example.md)):

```markdown
## Deploying {: #deploy }

!!! note "Before you deploy"
    Run **`mkdocs build`** first, then see the [deploy guide](https://example.com/deploy).
    ![screenshot](../img/search.png)
    <br>**Tip:** the `gh-deploy` command pushes to GitHub Pages.

```yaml
site_name: My Project
copyright: Copyright &copy; 2026
```
```

becomes:

```text
Deploying

Note: Before you deploy
Run mkdocs build first, then see the deploy guide.
image: screenshot
Tip: the gh-deploy command pushes to GitHub Pages.

site_name: My Project
copyright: Copyright © 2026
```

---

## 3. Embedding model

**`nomic-embed-text`** served by Ollama, **768 dimensions**, 8k context.

The model card's asymmetric prefixes are added explicitly:

- `search_document: ` for indexed chunks
- `search_query: ` for questions

This costs nothing and improves asymmetric retrieval. The model is small (~274 MB), runs locally on the Kaggle CPU/GPU alongside the chat model, and is the same embedding model used in the lab. Cosine similarity is the right comparison: only the direction of these vectors encodes meaning.

Files: [`src/embeddings.py`](src/embeddings.py).

---

## 4. Vector DB and distance metric

**ChromaDB** (`PersistentClient`, persistent on disk) with **cosine distance**:

```python
collection = client.get_or_create_collection(
    name="mkdocs_docs",
    metadata={"hnsw:space": "cosine"},
)
```

Chroma returns cosine *distance*; the report shows `1 - distance` as the cosine similarity.

### Hybrid reranking on top of cosine

Pure cosine retrieval put the tiny `### copyright` section outside the top 24: the query *"copyright line in mkdocs.yml"* is semantically closer to long prose about Markdown meta-data. To fix this without losing semantic recall, the whole collection (98 chunks — small enough) is reranked:

```text
hybrid = 0.70 * cosine
       + 0.15 * IDF-weighted lexical coverage
       + 0.15 * heading match
```

The heading term rewards a query term that appears in the section's breadcrumb. For the copyright query this moved the correct chunk from outside the top 24 to **rank 1**:

| Chunk | Cosine | Lexical | Heading | Hybrid |
|---|---:|---:|---:|---:|
| `Configuration > Project information > copyright` | 0.735 | 1.000 | 1.00 | **0.815** |
| `Writing with Markdown > Meta-Data` | 0.736 | 0.133 | 0.00 | 0.537 |

For larger corpora, `search(..., pool_size=N)` reranks only the vector top-N. Metadata stored with every chunk: `source`, `page_title`, `breadcrumb`, `section`, `heading_level`, `has_code`, `n_chars`, `n_words`.

Files: [`src/index.py`](src/index.py).

---

## 5. Sample questions and retrieved context

Full table and text for every question: [`artifacts/retrieval_samples.md`](artifacts/retrieval_samples.md) (JSON: [`retrieval_samples.json`](artifacts/retrieval_samples.json)).

When the agent called the docs tool, the report replays **the exact query the agent sent**. For time-only / no-tool questions, it shows what a naive always-retrieve RAG would have returned — mostly irrelevant chunks. That contrast is the point of agentic RAG.

| Question | Query sent | Top hit | Hybrid | Cosine |
|---|---|---|---:|---:|
| How do I add a page to the navigation? | `navigation` | `Writing your docs > File layout > Configure Pages and Navigation` | 0.817 | 0.739 |
| What's today's date? | *(naive retrieval)* `What's today's date?` | `Writing with Markdown > YAML Style Meta-Data` | 0.435 | 0.528 |
| Give me the copyright line … current year | `copyright` | `Configuration > Project information > copyright` | 0.815 | 0.735 |
| Hi, what can you help me with? | *(naive retrieval)* full greeting | `Choosing your Theme > mkdocs` | 0.465 | 0.576 |
| How do I deploy my site to GitHub Pages? | `deploy GitHub Pages` | `Deploying your docs > GitHub Pages > Project Pages` | 0.873 | 0.819 |
| Which theme setting enables the colour mode toggle? | `colour mode toggle` | `Choosing your Theme > mkdocs` | 0.578 | 0.695 |

**Context returned for the navigation question** (rank 1):

```text
Writing your docs > File layout > Configure Pages and Navigation (part 1/2)

The nav configuration setting in your mkdocs.yml file defines which pages are
included in the global site navigation menu as well as the structure of that
menu. If not provided, the navigation will be automatically created by
discovering all the Markdown files in the documentation directory. …

A minimal navigation configuration could look like this:

nav:
  - index.md
  - about.md
```

**Context returned for the copyright question** (rank 1):

```text
Configuration > Project information > copyright

Set the copyright information to be included in the documentation by the theme.

default: null
```

---

## 6. The agent

A LangGraph ReAct graph compiled with an in-memory checkpointer:

![Agent graph](docs/graph.png)

Mermaid source: [`artifacts/graph.mmd`](artifacts/graph.mmd)

### Nodes and edges

| Node | What it does |
|---|---|
| `agent` | Calls qwen2.5:7b-instruct with the MkDocs system prompt and all prior messages, tools bound. |
| `tools` | `ToolNode` runs every requested tool call and appends `ToolMessage` observations. Errors become observations (`handle_tool_errors=True`). |
| `correct` | Grounding validator: if the final answer uses a configuration key that does not occur in the retrieved text, it sends a correction back to `agent`. |

Edges: `START → agent`; `agent → tools` when the last AI message has tool calls; `tools → agent`; `agent → END` when the answer is grounded or no docs tool was used; `agent → correct → agent` for an invented key.

### Chat model

**`qwen2.5:7b-instruct`** via Ollama (`temperature=0`, `reasoning=False`, `num_ctx=8192`, `num_predict=512`). The lab's `qwen3:4b-instruct` is the fallback.

I switched after a measured failure: on the first run, qwen3:4b answered *"How do I add a page to the navigation?"* from memory without calling the retrieval tool (and cited a source it never read). qwen2.5:7b followed the tool policy on all seven questions. The embedding model and vector DB were unchanged.

### Grounding validator (why it exists)

Even with the correct `### copyright` chunk at rank 1, qwen2.5 once wrote `site_copyright` — a key that does not exist — because it knows MkDocs from pretraining. The validator extracts YAML keys and backticked identifiers from the answer, checks them against all tool results, and if any are absent sends:

> Your previous answer is not grounded in the tool results. These configuration keys do not appear anywhere in the retrieved MkDocs context: `site_copyright`. Rewrite the answer using ONLY keys that appear verbatim in the tool results…

The retry produced the correct `copyright:` line. The copyright trace is 7 messages long because it includes that correction round. This is a small, transparent guard against a real failure mode, not a hard-coded answer.

### Tool contracts

```python
@tool
def search_mkdocs_docs(query: str) -> str:
    """Search the official MkDocs user guide (docs/user-guide/*.md) with semantic RAG. …"""

@tool
def get_time(timezone: str = "local") -> str:
    """Get the real current date and time in a timezone. …"""

@tool
def search_mkdocs_images(query: str) -> str:
    """Search MkDocs documentation screenshots with CLIP (text-to-image). …"""
```

The system prompt states the decision policy explicitly: greetings → no tool; MkDocs facts → `search_mkdocs_docs`; any current date/year → `get_time`; both → both; screenshots → image search; after tools, answer with citations.

Files: [`src/agent.py`](src/agent.py), [`src/graph_utils.py`](src/graph_utils.py).

---

## 7. Agent traces

Full traces, including every tool argument, result and final answer: [`artifacts/traces.md`](artifacts/traces.md) / [`traces.json`](artifacts/traces.json).

| # | Question | Tools called (arguments) | Final answer (short) |
|---|---|---|---|
| 1 | How do I add a page to the navigation? | `search_mkdocs_docs({"query": "navigation"})` | `nav:` YAML with `index.md`, `about.md`, nested sections; cites `writing-your-docs.md` |
| 2 | What's today's date? | `get_time({"timezone": "local"})` | "Wednesday, December 09, 2026, at 21:32 UTC" |
| 3 | Give me the copyright line … current year | `get_time({"timezone": "local"})` → `search_mkdocs_docs({"query": "copyright"})` | `copyright: "Your organization name © 2026"`; cites `configuration.md` |
| 4 | Hi, what can you help me with? | none | Capability greeting; no tool call |
| 5 | How do I deploy my site to GitHub Pages? | `search_mkdocs_docs({"query": "deploy GitHub Pages"})` | `mkdocs gh-deploy`, project/user pages, CNAME; cites `deploying-your-docs.md` |
| 6 | Which theme setting enables the colour mode toggle? | `search_mkdocs_docs({"query": "colour mode toggle"})` | `user_color_mode_toggle`; cites `choosing-your-theme.md` |
| 7 | Show me what the color mode toggle menu looks like. | `search_mkdocs_images({"query": "color mode toggle menu"})` | Embeds `docs/img/color_mode_toggle_menu.png` |

**Observation from the traces:** the agent rewrites questions into short retrieval queries (`navigation`, `copyright`, `deploy GitHub Pages`) rather than passing the whole sentence. That is better for this corpus and is why the report replays the tool's actual query.

---

## Bonus 1 — CLIP image index

`clip-ViT-B-32` maps text and images into the same 512-d space. Ten raster screenshots from `docs/img/` are embedded and stored in a second Chroma collection (`mkdocs_images`, cosine distance). The agent's third tool embeds the query text with the same CLIP model and returns the top images; the Streamlit app renders them.

Example results ([`artifacts/image_probes.json`](artifacts/image_probes.json)):

| Query | Top image | Cosine |
|---|---|---:|
| `color mode toggle menu` | `docs/img/color_mode_toggle_menu.png` | 0.302 |
| `search box and results` | `docs/img/search.png` | 0.264 |
| `Windows Python installer PATH` | `docs/img/win-py-install.png` | 0.325 |

![Color mode toggle](docs/img/color_mode_toggle_menu.png)

Files: [`src/images.py`](src/images.py).

---

## Bonus 2 — Streamlit application

The app was actually started on Kaggle (`streamlit run app.py --server.headless true`) and screenshotted with Playwright against the live Chroma index and Ollama. The screenshot below is the running app, not a mockup:

![Streamlit app](docs/app_screenshot.png)

Run it yourself after building the index:

```bash
streamlit run app.py
# open http://localhost:8501
# or pre-ask a question: http://localhost:8501/?q=How%20do%20I%20add%20a%20page%20to%20the%20navigation%3F
```

The sidebar has one-click sample questions, tool calls are shown in an expander, and CLIP image results render inline.

---

## Reproduce

### On Kaggle (recommended, no local installs)

1. Open the notebook: <https://www.kaggle.com/code/neediq/mkdocs-guide-agent>
2. Enable **GPU** and **Internet**, then **Run All**.

The notebook installs Ollama, pulls `qwen2.5:7b-instruct` + `nomic-embed-text`, clones MkDocs, builds the index, runs all seven traces, starts Streamlit, takes the screenshot, and packages the artifacts. The executed copy is in this repo at [`notebooks/mkdocs_guide_agent.ipynb`](notebooks/mkdocs_guide_agent.ipynb).

### Locally

```bash
git clone https://github.com/creedorbitor/mkdocs-guide-agent.git
cd mkdocs-guide-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ollama (separate terminal)
ollama serve
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text

export CHAT_MODEL=qwen2.5:7b-instruct
python scripts/build_index.py     # clones mkdocs/mkdocs, builds Chroma + CLIP index
python scripts/run_eval.py        # runs the seven questions, writes artifacts/
streamlit run app.py
```

`PROJECT_ROOT`, `MKDOCS_REPO`, `CHROMA_DIR`, `CHAT_MODEL`, `EMBED_MODEL` and `TOP_K` can be overridden with environment variables (see [`src/config.py`](src/config.py)).

---

## Repository layout

```text
.
├── app.py                      # Streamlit demo
├── src/
│   ├── config.py               # paths, models, knobs
│   ├── cleaning.py             # Markdown → embedding text
│   ├── chunking.py             # heading-aware chunks + breadcrumbs
│   ├── embeddings.py           # nomic-embed-text with task prefixes
│   ├── index.py                # Chroma build/search + hybrid rerank
│   ├── images.py               # CLIP image index + search
│   ├── agent.py                # LangGraph agent, tools, validator
│   ├── graph_utils.py          # Mermaid/Graphviz rendering
│   └── reporting.py            # sample questions + Markdown reports
├── scripts/
│   ├── build_index.py
│   └── run_eval.py
├── notebooks/
│   └── mkdocs_guide_agent.ipynb   # fully executed on Kaggle
├── artifacts/
│   ├── graph.png / graph.mmd
│   ├── traces.md / traces.json
│   ├── retrieval_samples.md / retrieval_samples.json
│   ├── cleaning_example.md
│   ├── chunk_stats.json / chunks.jsonl
│   ├── image_probes.json
│   ├── question_results.csv
│   └── run_manifest.json
├── docs/                       # README figures
├── REPORT.md                   # full design report
├── DEFENSE.md                  # chunking, agent.py, and bonus walkthrough
├── requirements.txt
└── README.md
```

---

## Limitations and honest notes

- The corpus is the **user guide only** (98 chunks). It does not cover the MkDocs developer guide or plugin ecosystem.
- The index is a snapshot of commit `2862536`; rerun `scripts/build_index.py` for newer docs.
- The chat model is a 7B model. It is good at tool selection and short answers, but needs the grounding validator to avoid plausible-sounding invented config keys.
- The hybrid reranker is intentionally simple. It reranks all 98 chunks; for a much larger corpus, use a proper BM25 index and a candidate union.
- `qwen3:4b-instruct` is kept as a fallback but was less reliable at deciding *when* to retrieve.
- The Kaggle notebook is private; the executed copy is committed here so the outputs are reproducible without Kaggle access.

## License

MIT — see [`LICENSE`](LICENSE). MkDocs documentation content and screenshots belong to the MkDocs project and are used here for retrieval/demo purposes.
