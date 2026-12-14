# Defense guide: chunking, `agent.py`, and the bonuses

This guide prepares you for a review of the project. It covers the three areas you were told to expect:

1. The chunking method, including why it was chosen over alternatives.
2. The parts of `src/agent.py` and what each part does.
3. The bonus tasks, including how to demonstrate and test them.

The full design report is in `REPORT.md`. This file is the short, spoken version with likely questions and concrete demo steps.

## The 60-second explanation

The system is a LangGraph agent over the MkDocs user guide. I split the guide at Markdown headings, cleaned each section, embedded it with `nomic-embed-text`, and stored it in Chroma with cosine distance. Retrieval is exposed as a tool, so the agent decides when to search. A second tool reads the real clock. A third tool searches screenshots with CLIP. The agent uses `qwen2.5:7b-instruct`, and a small grounding validator catches invented configuration keys. On the final Kaggle run, all seven sample questions used the expected tools.

---

# Part A: the chunking method

## What I did

The chunker is in `src/chunking.py`. It uses the heading structure of the MkDocs user guide.

- The first H1 becomes the page title.
- Every heading of level H2, H3, or H4 starts a new chunk.
- A chunk runs from its heading to the line before the next heading of any level.
- Each chunk gets a breadcrumb such as `Configuration > Project information > copyright`.
- The body is cleaned with `clean_markdown`.
- A body longer than 1,600 characters is split at paragraph, line, sentence, or word boundaries with 160 characters of overlap.
- The final text is the breadcrumb plus the cleaned body.
- The metadata records the source file, page title, breadcrumb, section, heading level, part number, character count, word count, code flag, chunk index, and chunk id.

The corpus produced 98 chunks from 7 pages. The average chunk is 896.3 characters, the median is 983, the minimum is 143, and the maximum is 1,639. Sixty-nine chunks contain code or YAML.

## Why this method

The MkDocs user guide is a reference. Each configuration option has its own heading, and each task has its own section. A question such as "How do I add a page to the navigation?" maps to the section named "Configure Pages and Navigation". A question such as "How do I set the copyright?" maps to the `### copyright` option.

A heading section contains a complete answer: the explanation, the default, and often a YAML example. Keeping those together helps the embedding and gives the model the exact key it needs.

The breadcrumb is part of the method, not an afterthought. The raw `copyright` section is 143 characters. Without the heading path, the chunk says "Set the copyright information to be included in the documentation by the theme. default: null." With the breadcrumb, it says this is the `Configuration > Project information > copyright` option. The breadcrumb also makes the heading-match reranker possible.

## Why not the alternatives

| Alternative | Why I did not use it as the primary method |
|---|---|
| Fixed 512-token windows | The window can start in the middle of one option and end in the middle of another. A config key can be separated from its default and YAML example. The boundaries carry no meaning. |
| Recursive character splitting | Better than a blind fixed window because it respects paragraph and line separators, but it still ignores headings. It can split a `### copyright` section from its heading or merge two options. |
| Sentence windows | Too small for a configuration option plus a YAML example. It produces many chunks and loses the section context. |
| One chunk per page | Too broad. A page such as `configuration.md` has 51 distinct options. A page embedding mixes all of them, and the model gets a large, unfocused context. |
| Semantic chunking | It groups sentences by embedding similarity. It costs extra model calls, the boundaries are unstable, and the corpus already has explicit headings. It is a solution for unstructured text, and this corpus is structured. |
| Parent-document retrieval | It retrieves a small child chunk and returns its parent. That is a good pattern for long documents, but it adds a second layer. The breadcrumb gives a lightweight version of the same idea. |
| AST or full Markdown parser | A parser would handle unusual nested Markdown better. The corpus is regular, and the regex approach is easy to audit. A parser is a reasonable future improvement. |
| Late chunking or contextual retrieval | These methods embed a chunk with surrounding context from a model. They add cost and complexity. The heading breadcrumb provides context at almost no cost. |

The short answer for an examiner: "I chose heading-aware sections because the document is already organized as a reference. The section is the smallest unit that contains a complete answer plus its example. Fixed windows would cut through that structure."

## Code walkthrough

### `_headings(lines)` at `src/chunking.py:65`

This scans the file for ATX headings. It tracks fenced code blocks with `_FENCE`, so a line starting with `#` inside a YAML or bash block is not treated as a heading. It strips heading anchors such as `{: #copyright }`. It returns a list of `_Heading` records with the line number, level, and title.

What to say: "The fence tracking is the important part. Without it, a comment in a YAML block could become a fake heading and split the section at the wrong place."

### `_split_long(text, max_chars, overlap)` at `src/chunking.py:88`

This splits a long cleaned body. It starts at least half the maximum length into the window and searches backward for a paragraph break, then a line break, then a sentence end, then a space. If it finds no boundary, it cuts at the hard limit. The next piece starts `overlap` characters before the previous end.

What to say: "The splitter prefers semantic boundaries and only falls back to a hard cut. The overlap keeps a sentence or code line from being lost at the boundary."

### `_section_path(stack, heading, page_title)` at `src/chunking.py:115`

This builds the breadcrumb from the page title and the heading stack. It drops consecutive duplicates when an H2 and H3 have the same title.

What to say: "The breadcrumb is how a small option section stays intelligible on its own."

### `_make_chunk(...)` at `src/chunking.py:129`

This does the per-section work:

1. Clean the body.
2. Detect code with a fence or an indented block.
3. Split the cleaned body if it is too long.
4. Drop pieces below the minimum size, unless every piece is small, in which case keep the cleaned body.
5. Add the breadcrumb and a `(part 1/2)` suffix.
6. Compute the SHA1 id from the source, breadcrumb, part number, and the first 80 characters.
7. Build the metadata dictionary.
8. Return one or more `Chunk` objects.

What to say: "The id is deterministic, so rebuilding the same corpus produces the same ids. That makes the index reproducible."

### `chunk_file(path, source)` at `src/chunking.py:166`

This reads one file, finds the headings, chooses the page title, emits the introduction chunk, then walks the headings with a stack. For each heading it computes the end line, builds the breadcrumb, takes the body slice, and calls `_make_chunk`.

What to say: "The stack gives the parent path. The body slice ends at the next heading of any level, so the H2 introduction is not repeated inside its H3 children."

### `load_chunks(docs_dir)` at `src/chunking.py:204`

This sorts the `*.md` files and calls `chunk_file` for each one. The source path is stored as `docs/user-guide/<name>.md`.

### `chunk_stats(chunks)` at `src/chunking.py:213`

This computes the counts used in the report: number of chunks, pages, average, minimum, maximum, median, and code chunks.

## Likely chunking questions

**Why 1,600 characters?**

It is about 300 to 400 English tokens. That is large enough for a configuration option, its default, and a short YAML example, and small enough to stay specific. The average chunk is 896 characters, so most sections never reach the limit. The maximum in the final corpus is 1,639 because the breadcrumb is added after the body check.

**Why 160 characters of overlap?**

It is about 10 percent of the maximum. It preserves a sentence or code line at a split boundary without duplicating a large part of the section. Most sections are never split, so the overlap only affects the long ones.

**Why not use tokens?**

The corpus is English prose with short code examples, so characters are a stable approximation. A production system would use the embedding model's tokenizer and a token budget. The current code is simpler and the observed maximum is small.

**Why H2 to H4 and not H1?**

The first H1 is the page title. It is used in the breadcrumb, not as a section body. H2 to H4 are the task and option headings.

**What if a page has no headings?**

The intro logic takes the text after the H1, or the whole file if there is no H1, and makes one chunk with the fallback title `Page > Introduction`. The `cli.md` and `README.md` stubs produce no chunks because their bodies are empty after cleaning.

**What about a heading inside a code block?**

`_headings` tracks the fence state and skips lines inside fenced blocks. That is why a YAML comment does not become a heading.

**What about a long table?**

The splitter may cut it at a line boundary. The chunk still contains part of the table, but the header may be separated from later rows. This is a known limitation. A table-aware splitter would repeat the header in each piece.

**Why is the maximum 1,639 when the limit is 1,600?**

The limit applies to the cleaned body before the breadcrumb and part suffix are added. The final text can be slightly longer. The overshoot is small and bounded.

**Why keep tiny sections?**

A configuration option such as `copyright` is short but important. Dropping it would make the agent unable to answer a direct question about that option. The breadcrumb gives it enough context, and the heading-match reranker lifts it.

**Why not merge tiny sibling sections?**

Merging would mix two options into one vector. For a reference corpus, separate option vectors are more precise. The hybrid reranker handles the short-section weakness.

**How do you know the chunking is good?**

The evidence is the retrieval results. The copyright chunk ranks first for the copyright query, and the navigation chunk ranks first for the navigation query. A stronger evaluation would use a labeled query-to-chunk set and measure recall at 4. That is listed as future work.

**What would you change?**

Use a tokenizer, protect tables and code fences, merge only when two tiny sections are truly the same topic, and evaluate on a labeled set. The current method is a good fit for a 98-chunk reference corpus.

---

# Part B: `src/agent.py`

## File map

| Lines | Part | Purpose |
|---:|---|---|
| 1 to 31 | Module docstring and imports | Describes the graph and imports LangChain, LangGraph, Ollama, tools, and project modules. |
| 34 to 60 | `SYSTEM_PROMPT` | Tool policy, grounding rules, answer style. |
| 63 to 81 | `search_mkdocs_docs` | RAG tool over the docs collection. |
| 84 to 97 | `get_time` | Clock tool with IANA timezones. |
| 100 to 119 | `search_mkdocs_images` | CLIP image search tool. |
| 122 | `TOOLS` | The list passed to `bind_tools` and `ToolNode`. |
| 125 to 133 | `make_llm` | Creates the `ChatOllama` client. |
| 136 to 159 | Grounding regexes and `_grounding_errors` | Finds configuration keys that are absent from the tool results. |
| 162 to 163 | `AgentState` | `MessagesState` plus a `corrections` counter. |
| 166 to 210 | `build_agent` | Defines the nodes, router, edges, and compiled graph. |
| 213 to 224 | `_as_text` | Normalizes string or list message content. |
| 227 to 285 | `run_question` | Runs one question, pairs tool calls with results, returns a trace. |
| 288 to 295 | `__all__` | Public names. |

## The imports

`langchain_core.messages` provides `HumanMessage`, `AIMessage`, and `SystemMessage`. `langchain_core.tools.tool` turns a Python function into a tool definition. `ChatOllama` is the model client. `InMemorySaver` is the checkpointer. `StateGraph`, `START`, `END`, and `MessagesState` are LangGraph. `ToolNode` executes tool calls.

What to say: "The imports show the three layers: the model client, the tool layer, and the graph."

## `SYSTEM_PROMPT`

The prompt has three sections.

The tool policy says when to call each tool. Greetings get no tool. MkDocs facts get `search_mkdocs_docs`. Current date or time gets `get_time`. A question that needs both gets both. Screenshots get `search_mkdocs_images`.

The grounding rules say to use only facts from the tool results, copy configuration keys exactly, not invent options, use the year from `get_time`, and report defaults.

The answer style asks for short Markdown, source citations, and a short YAML snippet for configuration questions.

What to say: "The prompt is the policy layer. The tools are the capability layer. The graph is the control layer."

## The three tools

### `search_mkdocs_docs(query: str)`

This is at line 64. It strips the query, rejects an empty query, calls `search(query, k=4)`, catches exceptions, and formats the hits. The docstring is the description the model sees. It lists the topics the tool covers and says it returns source, breadcrumb, and scores.

What to say: "The tool description is part of the API. The model uses it to decide whether the tool is relevant."

### `get_time(timezone: str = "local")`

This is at line 85. It uses `datetime.now().astimezone()` for local time and `datetime.now(ZoneInfo(tz_name))` for a named zone. It returns a human-readable string and an ISO timestamp. An invalid zone returns an error string with an example.

What to say: "The ISO timestamp makes the result parseable. The human string gives the model the weekday and month."

### `search_mkdocs_images(query: str)`

This is at line 101. It calls `search_images(query, k=3)` and formats the top three results with source, caption, and cosine score.

What to say: "The image tool is separate because it uses a different embedding space and a different collection."

## `TOOLS`

`TOOLS = [search_mkdocs_docs, get_time, search_mkdocs_images]` at line 122. The list is passed to `bind_tools` and `ToolNode`. If you add a tool, add it here and mention it in the prompt.

## `make_llm`

This is at line 125. It creates `ChatOllama` with the model, base URL, temperature, `reasoning=False`, `num_ctx=8192`, and `num_predict=512`.

What to say: "Temperature 0 makes the tool choice and wording as stable as the runtime allows. The context window holds the system prompt, history, and four chunks. The prediction cap prevents a runaway answer."

## The grounding validator

`_YAML_KEY` and `_BACKTICK` at lines 136 and 137 extract candidate configuration keys from the answer. `_NOT_KEYS` filters language names and generic words. `_grounding_errors` at line 141 lowercases the tool context and checks whether each candidate appears as written or with underscores replaced by spaces.

What to say: "The validator checks identifiers, not prose. It exists because the model wrote `site_copyright` after the retrieval returned `copyright`."

## `AgentState`

```python
class AgentState(MessagesState):
    corrections: int
```

`MessagesState` provides the `messages` list with the add-messages reducer. `corrections` counts how many times the validator has sent an answer back. The counter stops the graph after one correction.

What to say: "The counter is a safety valve. Without it, a model that keeps making the same mistake could loop."

## `build_agent`

This is the core of the file, lines 166 to 210.

`llm_with_tools = llm.bind_tools(tools)` attaches the tool schemas to the model.

`agent_node` prepends the system prompt and calls the model with the full message list. It returns the AI message.

`context` joins all `ToolMessage` content. It is used by the validator, not by the model prompt.

`correct_node` builds the correction message and increments the counter.

`route_after_agent` is the router:

- If the last AI message has tool calls, go to `tools`.
- If the correction count is at least one, go to `END`.
- If the answer has an ungrounded key, go to `correct`.
- Otherwise go to `END`.

The graph:

```python
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
builder.add_node("correct", correct_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent, ["tools", "correct", END])
builder.add_edge("tools", "agent")
builder.add_edge("correct", "agent")
return builder.compile(checkpointer=checkpointer or InMemorySaver())
```

What to say: "The custom router exists because the graph has two conditional paths after the agent: tools and grounding correction. The built-in `tools_condition` only knows about tools."

## `_as_text`

This is at line 213. LangChain message content can be a string or a list of content blocks. `_as_text` joins the text blocks and ignores non-text blocks. It keeps the trace code from failing when a model returns structured content.

## `run_question`

This is at line 227.

1. Create a fresh thread id.
2. Start a timer.
3. Invoke the graph with the human message and a recursion limit of 8.
4. Read the message list.
5. Walk the messages and record the role and content.
6. For AI messages with tool calls, record each call and store it by id.
7. For tool messages, attach the result to the matching call.
8. Scan backward for the last AI message without tool calls and use it as the final answer.
9. Return the trace dictionary.

What to say: "The pairing by id is needed because the model can emit two tool calls in one message. The copyright trace does exactly that."

## Likely `agent.py` questions

**Why `reasoning=False`?**

Qwen3 models can spend tokens on a hidden thinking pass. The task is short tool selection and a grounded answer, so the thinking pass adds latency without a measured benefit. Setting it false keeps the run predictable.

**Why `temperature=0`?**

The task is factual and the policy is explicit. A deterministic setting reduces variation between runs and makes traces easier to compare.

**Why `num_ctx=8192`?**

The system prompt, the message history, and four retrieved chunks fit comfortably. The chunks are capped at 1,400 characters each in the tool output, so the total stays well below the limit.

**Why `num_predict=512`?**

It caps a single generation. The sample answers are short, and a confused model should not be allowed to write for minutes.

**What does `bind_tools` do?**

It converts the Python tool schemas into the model's tool API. The model can then return a structured `tool_calls` list instead of free text.

**What does `ToolNode` do?**

It reads the tool calls from the last AI message, executes the matching Python functions, and appends a `ToolMessage` for each result. `handle_tool_errors=True` turns an exception into an observation.

**What happens if a tool fails?**

The error text goes back to the model as a tool result. The model can try another tool, correct its arguments, or tell the user. The graph does not crash on a tool exception.

**What happens if the model calls two tools at once?**

`ToolNode` executes both and returns two `ToolMessage` objects. `run_question` pairs each result with its call by `tool_call_id`. The copyright trace shows this.

**Why a custom router instead of `tools_condition`?**

The graph needs to route to `correct` when the answer uses an ungrounded key. `tools_condition` only distinguishes tool calls from no tool calls. The custom router handles both decisions.

**What does the checkpointer do?**

It saves the graph state per `thread_id`. In this project it uses `InMemorySaver`, so state lives for the process. The Streamlit app could use it for multi-turn conversations, but the current app sends each question on a fresh thread.

**Why `recursion_limit=8`?**

It caps the number of graph steps. A normal question uses two model calls and one tool node. A correction adds one more model call. The limit leaves room for a second tool round without allowing a loop.

**Why only one correction?**

The observed failure was fixed by one correction. A second retry would add latency and could still fail. The counter makes the behavior bounded and easy to explain.

**Why a `HumanMessage` for the correction?**

The model already treats human messages as user feedback. A correction written as a user message is the simplest way to get it to revise the answer. A `SystemMessage` would also work, but it would change the role hierarchy.

**Why not use a JSON schema or constrained decoding?**

That would be a stronger solution for the copyright case, but it would constrain every answer, including prose explanations. The validator is a targeted post-check. A structured output mode is a reasonable future improvement.

**Why does the validator check the whole tool context and not the top chunk?**

It checks whether the key appears anywhere in the retrieved evidence. A key that appears in a lower-ranked chunk is still supported by the tool result. The limitation is that an unrelated chunk could contain the same word. A stricter version would check the top chunk only or ask the model to cite a chunk.

**Why not hard-code the copyright answer?**

That would pass one test and fail the design goal. The validator is general: it checks identifiers against the retrieved context. It does not know the word `copyright` in advance.

**Why qwen2.5 when `config.py` defaults to qwen3?**

The notebook sets `CHAT_MODEL` before importing `src.config`. The final run uses qwen2.5 because qwen3 skipped retrieval on the navigation question. The config default is the lab model and the fallback. To run the repo locally with the same model, export `CHAT_MODEL=qwen2.5:7b-instruct`.

**What if the model skips retrieval?**

The graph still answers. The evaluation marks the policy check as failed. A future version could add a gate that requires a docs tool for docs questions. The current design trusts the model plus the prompt, and the trace makes a bad decision visible.

**What if the final answer is empty?**

`run_question` returns an empty string. The Streamlit app displays "(no answer)". A production version should retry or raise.

**Why `InMemorySaver` instead of a persistent checkpointer?**

The notebook and the demo are single-process. An in-memory saver is enough. A production app would use SQLite or Postgres so conversations survive restarts.

**Why does the app not keep context between turns?**

`add_turn` calls `run_question` without a thread id, so each question gets a fresh thread. The checkpointer exists, but the app does not reuse the thread. The fix is to store a thread id in `st.session_state` and pass it to `run_question`. That would enable follow-ups.

**What is the difference between the system prompt and the tool descriptions?**

The system prompt states the policy for the whole conversation. The tool descriptions state what each tool does and when it is useful. The model sees both. Repeating the key rules in both places helps a small model.

**What would you change in `agent.py`?**

Add a policy gate for docs questions, persist the checkpointer, add token and cost logging, and replace the regex validator with a claim-level verifier. The current file is deliberately small so the behavior is easy to trace.

---

# Part C: the bonuses

## Bonus 1: CLIP image search

### What it is

CLIP has an image encoder and a text encoder trained to put matching images and captions close together in one vector space. I use `clip-ViT-B-32` through SentenceTransformers. The image vectors are 512-dimensional. The collection is `mkdocs_images` in the same Chroma directory as the text collection, with cosine distance.

The index contains the 10 PNG screenshots in `docs/img/`. The SVG and Python files are skipped.

### Code walkthrough

`src/images.py`:

- `get_clip_model()` at line 42 lazily loads the model once and caches it in `_MODEL`.
- `image_files()` at line 51 filters the directory by raster suffix.
- `build_image_index()` at line 55 opens each image, converts to RGB, encodes with `normalize_embeddings=True`, creates the Chroma collection, and adds ids, vectors, filenames, and metadata.
- The metadata includes `source`, `filename`, and `caption`.
- `search_images()` at line 99 encodes the text query with the same model and queries the collection for the top k.

The captions are hand-written in `CAPTIONS`. They give the language model a description of an image it cannot see. They also give the text encoder a natural-language anchor, which is better than a filename.

### How to demonstrate it

After the notebook has run, add a cell:

```python
from src.images import search_images
from IPython.display import Image, display

for query in ["color mode toggle menu", "search box and results", "Windows Python installer PATH"]:
    print("\nQUERY:", query)
    for hit in search_images(query, k=3):
        print(hit)

display(Image(filename="/kaggle/working/mkdocs/docs/img/color_mode_toggle_menu.png", width=500))
```

Expected output from the final run:

```text
QUERY: color mode toggle menu
{'rank': 1, 'filename': 'color_mode_toggle_menu.png', 'source': 'docs/img/color_mode_toggle_menu.png', 'caption': 'Header menu with the colour/color mode toggle (sun and moon icons)', 'score': 0.3024}
{'rank': 2, 'filename': 'mkdocs_theme_dark_mode.png', ... 'score': 0.233}
{'rank': 3, 'filename': 'site-name.png', ... 'score': 0.2314}

QUERY: search box and results
{'rank': 1, 'filename': 'search.png', ... 'score': 0.2637}

QUERY: Windows Python installer PATH
{'rank': 1, 'filename': 'win-py-install.png', ... 'score': 0.3247}
```

The top hit is correct in all three probes. The scores are lower than text scores because CLIP uses a contrastive scale, not a probability scale. A score around 0.30 is a good match.

### How to test it

Run the cell above. Then test a query that should not match anything visual, such as "how do I configure the nav?" The image tool may still return the nearest image, because CLIP always returns neighbors. That is a limitation: the image tool has no relevance threshold. The agent should use it only for visual questions.

A good live test:

```python
search_images("dark mode", k=3)
```

The dark theme screenshot should rank near the top. Print the hits and point to the top image, then show it:

```python
display(Image(filename="/kaggle/working/mkdocs/docs/img/mkdocs_theme_dark_mode.png", width=500))
```

### Likely bonus 1 questions

**Why CLIP and not a captioning model?**

CLIP is one model for both text and images. A captioning model would generate text, then a text embedding model would index that text. That adds a second model and a lossy caption step. CLIP is a direct fit for text-to-image retrieval.

**Why are the scores low?**

CLIP is trained with a contrastive objective. The absolute cosine value is not calibrated like a text embedding similarity. The ranking is what matters. A score of 0.30 can be the best match in a set of 10 images.

**Why captions if CLIP already embeds the image?**

The chat model cannot see the image. The caption gives it a description. The caption also helps the text encoder match a natural-language query. The image vector and the text vector are still the primary match.

**What happens with a screenshot that has text?**

CLIP is weak at reading small text. A query about the exact text inside a screenshot may fail. OCR or a vision-language model would be needed for that.

**Why only 10 images?**

That is the number of raster screenshots in `docs/img/`. The SVG and Python files are not images. The index is small because the corpus is small.

**How would you scale the image index?**

Use the same Chroma collection with more images, add a relevance threshold, and consider a stronger multimodal model. For a large catalog, store thumbnails and use a two-stage retrieval.

---

## Bonus 2: the Streamlit app

### What it is

`app.py` is a Streamlit chat interface over the same agent. It uses the persisted Chroma index and the same `build_agent` and `run_question` functions. It shows the final answer, the tool calls, the tool results, and images returned by the image tool.

### How to demonstrate it

The final run already launched the app and captured a screenshot. Show:

```python
from IPython.display import Image, display
display(Image(filename="/kaggle/working/artifacts/app_screenshot.png", width=900))
```

The screenshot shows the question "How do I add a page to the navigation?", the answer, the source citations, and an expander labeled "Tool calls: search_mkdocs_docs".

To show that the app is actually running, start it again in a cell:

```python
import subprocess, sys, time, requests

log = open("/kaggle/working/streamlit-demo.log", "w")
proc = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", "app.py",
     "--server.headless=true", "--server.port=8501",
     "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"],
    cwd="/kaggle/working", stdout=log, stderr=subprocess.STDOUT,
)

for _ in range(30):
    try:
        r = requests.get("http://127.0.0.1:8501/_stcore/health", timeout=2)
        if r.ok:
            print("health:", r.text)
            break
    except Exception:
        time.sleep(2)
```

Expected output:

```text
health: ok
```

Kaggle does not expose port 8501 to your browser, so the screenshot is the visual proof. On a local machine, open <http://localhost:8501>.

### How to test it

1. Start the app with the cell above.
2. Check the health endpoint.
3. Show the screenshot.
4. If you are running locally, open the URL and ask one of the sample questions.
5. Check that the tool expander shows the tool name and arguments.
6. Ask the image question and check that the screenshot appears under the answer.

A good live test on Kaggle is to call the same functions directly:

```python
trace = run_question(agent, "Give me the copyright line for my mkdocs.yml with the current year.")
print(trace["tool_sequence"])
print(trace["final_answer"])
```

### Likely bonus 2 questions

**Why Streamlit instead of FastAPI?**

Streamlit gives a chat interface, session state, file rendering, and a sidebar with little code. FastAPI would be better for a machine-to-machine API, but the bonus asks for an application. The agent itself is independent of the UI.

**Is the app deployed publicly?**

No. It runs locally or on Kaggle. A public deployment would need a hosted model and embedding service because the free hosting environments do not provide Ollama or a GPU.

**Why does the app use `st.cache_resource`?**

It caches the graph and the Ollama client across reruns. Streamlit reruns the script on every interaction. Rebuilding the agent each time would be wasteful.

**Why does the app store turns in `st.session_state`?**

Streamlit reruns the script from top to bottom. Session state keeps the conversation visible across reruns.

**How does the `?q=` parameter work?**

The app reads `st.query_params.get("q")`, asks the question once, sets `auto_asked`, and reruns. This is how Playwright takes a deterministic screenshot.

**Does the app support follow-up questions?**

Not currently. Each `run_question` call uses a fresh thread. The fix is to store a thread id in `st.session_state` and pass it to `run_question`, so the checkpointer can reuse the message history.

**Why did the screenshot fail the first time?**

Kaggle's IPython environment already runs an asyncio loop. Playwright's synchronous API tries to start its own loop and raises "Sync API inside asyncio loop". The async API with top-level `await` works. A later attempt failed because the browser was missing system libraries, so the final notebook runs `playwright install-deps` with a timeout.

---

# Part D: five-minute live demo

Use this order. It covers the four required question types and both bonuses.

### 1. Show the graph (20 seconds)

Open `docs/graph.png` or run:

```python
from IPython.display import Image, display
display(Image(filename="/kaggle/working/artifacts/graph.png", width=900))
```

Say: "The agent node calls the model with tools bound. The tools node executes the calls. The correct node checks for invented config keys. The router sends tool calls to tools and ungrounded answers to correct."

### 2. Docs-only question (30 seconds)

```python
t = run_question(agent, "How do I add a page to the navigation?")
print("tools:", t["tool_sequence"])
print(t["final_answer"][:700])
```

Expected: `tools: ['search_mkdocs_docs']`. The answer shows a `nav:` YAML block and cites `writing-your-docs.md`.

### 3. Time-only question (15 seconds)

```python
t = run_question(agent, "What's today's date?")
print("tools:", t["tool_sequence"])
print(t["final_answer"])
```

Expected: `tools: ['get_time']`. The answer uses the real date from the tool.

### 4. Both-tools question (30 seconds)

```python
t = run_question(agent, "Give me the copyright line for my mkdocs.yml with the current year.")
print("tools:", t["tool_sequence"])
print("messages:", t["n_messages"])
print(t["final_answer"])
```

Expected: both tools. The final answer is `copyright: ...` with the current year. In the recorded run the trace had 7 messages because the validator corrected the first answer. A fresh run may have 5 to 8 depending on whether the model makes the same mistake.

### 5. No-tool question (15 seconds)

```python
t = run_question(agent, "Hi, what can you help me with?")
print("tools:", t["tool_sequence"])
print(t["final_answer"][:400])
```

Expected: `tools: []`. The agent answers directly.

### 6. Image search (30 seconds)

```python
from src.images import search_images
from IPython.display import Image, display

for h in search_images("color mode toggle menu", k=3):
    print(h)
display(Image(filename="/kaggle/working/mkdocs/docs/img/color_mode_toggle_menu.png", width=500))
```

Expected: the top hit is `color_mode_toggle_menu.png` at about 0.302. The image is the sun and moon toggle menu.

### 7. Streamlit proof (20 seconds)

Show `artifacts/app_screenshot.png` and run the health check if the app is still up:

```python
import requests
print(requests.get("http://127.0.0.1:8501/_stcore/health", timeout=2).text)
```

Expected: `ok`.

### 8. Show the artifacts (20 seconds)

Open `artifacts/traces.md` and `artifacts/retrieval_samples.md`. Point to the tool arguments, the retrieved context, and the final answer.

---

# Part E: rapid-fire questions

**What is agentic RAG?**

The model decides whether and when to retrieve. Retrieval is a tool, not a fixed first step. The agent can also call a clock or an image search and can chain tools.

**Why not always retrieve?**

A greeting or a time question does not need the docs. Retrieval would add irrelevant context and latency. The time and greeting rows in `retrieval_samples.md` show what a naive retriever would have returned.

**What is the vector database?**

Chroma, persistent client, collection `mkdocs_docs`, cosine distance. A second collection `mkdocs_images` holds the CLIP vectors.

**What is the distance metric?**

Cosine. Chroma stores distance, and the code reports `1 - distance` as cosine similarity.

**Why cosine?**

Embedding direction carries meaning. Vector length can vary with text length or model normalization. Cosine ignores length.

**What is the embedding model?**

`nomic-embed-text`, 768 dimensions, with `search_document:` and `search_query:` prefixes.

**What is a chunk?**

A heading section with a breadcrumb, cleaned for embedding. The average is 896 characters.

**Why 98 chunks?**

Nine Markdown files, two of them link-only stubs. The seven content files produce 98 sections.

**What is the graph?**

`START -> agent -> tools -> agent` for tool calls, and `agent -> correct -> agent` for an ungrounded answer. `END` when the answer is grounded or no docs tool was used.

**What is the model?**

`qwen2.5:7b-instruct` through Ollama. `qwen3:4b-instruct` is the fallback. The final run used qwen2.5.

**Why not GPT-4 or Claude?**

No API key, no per-token cost, and the user asked for a local, reproducible run. A hosted model would be a reasonable comparison if the project needed higher accuracy.

**What is the biggest weakness?**

The model's decision to call the retrieval tool. A small model can skip it. The evaluation catches the failure, but the graph does not force a retrieval.

**What is the second weakness?**

The grounding validator checks identifiers, not prose. A false claim that uses known keys can pass.

**How do you know it works?**

Seven of seven tool-policy checks passed. The copyright retrieval ranks first. The traces show the tool arguments and final answers. The artifacts are committed.

**Show me a failure.**

The qwen3 run answered the navigation question without calling the tool and cited a file it had not read. The qwen2.5 run wrote `site_copyright` after retrieving `copyright`; the validator corrected it. Both are documented in the report.

**What would you do with more time?**

A labeled evaluation set, a policy gate, a learned reranker, token-aware chunking, and a claim-level verifier.

**What is the bonus?**

CLIP image search over 10 screenshots and a Streamlit app. Both were run on Kaggle.

**Why are the CLIP scores low?**

CLIP uses a contrastive scale. The ranking is more meaningful than the absolute value. The top hit was correct in all three probes.

**How do you test the image search?**

Run `search_images("color mode toggle menu", k=3)`. The top hit is `color_mode_toggle_menu.png`. Run `search_images("search box", k=3)`. The top hit is `search.png`.

**How do you test the app?**

Start it with `streamlit run app.py`, check `/_stcore/health`, and ask a sample question. On Kaggle, show the screenshot and the health response.

**Does the app keep context?**

No. Each question uses a fresh thread. The checkpointer could support follow-ups, but the app does not pass a thread id.

**Can it answer about plugins?**

Only if the user guide mentions them. Third-party plugin docs are outside the corpus.

**Can it answer in another language?**

The model may, but the corpus and embedding model are English. Retrieval will be weaker for non-English questions.

**What happens if the docs change?**

Rebuild the index. The corpus commit is pinned, so the current artifacts are reproducible.

**What is the cost?**

No API cost. The cost is compute, either a Kaggle GPU session or a local machine. The final question set took 47 seconds of model and tool time on the T4.

**What is the first thing you would fix?**

Add a labeled evaluation set. Seven questions show the happy path. They do not measure general answer quality.

---

# Part F: what not to claim

Do not claim that the system answers every MkDocs question. It covers the user guide at one commit.

Do not claim that the validator proves an answer is true. It checks configuration identifiers against the retrieved text.

Do not claim that Chroma uses exact search. It uses an HNSW index. For 98 vectors the result is effectively exact, but the index is approximate in general.

Do not claim that nomic returns unit vectors. The code relies on cosine comparison, not on a pre-normalized vector.

Do not claim that the app is publicly deployed. It runs locally or on Kaggle.

Do not claim that qwen3 was the final model. It was the first attempt and remains the fallback. The final run used qwen2.5.

Do not claim that the Kaggle notebook is public. It is private. The executed notebook is committed in the repository.

Do not claim that the CLIP score is a probability. It is a cosine ranking score.

---

# Part G: one-page cheat sheet

```text
Corpus: mkdocs/mkdocs user guide, commit 2862536793b3c67d9d83c33e0dd6d50a791928f8
Files: 9 Markdown files, 7 with content
Chunks: 98, average 896.3 chars, median 983, min 143, max 1639, 69 with code
Chunking: H2-H4 heading sections, breadcrumb, max 1600 chars, 160 overlap, min 60
Embeddings: nomic-embed-text, 768 dimensions, search_document / search_query prefixes
Vector DB: Chroma persistent, mkdocs_docs and mkdocs_images, cosine distance
Retrieval: 0.70 cosine + 0.15 IDF lexical + 0.15 heading match, top 4
Chat model: qwen2.5:7b-instruct, temperature 0, 8192 context, 512 predict
Graph: agent -> tools -> agent, agent -> correct -> agent, END
Tools: search_mkdocs_docs, get_time, search_mkdocs_images
Validator: YAML/backtick keys must appear in tool results, one correction
Results: 7/7 policy checks, 47.14 s total, 6.73 s average
CLIP: clip-ViT-B-32, 512 dimensions, 10 images, top score 0.302
App: Streamlit, screenshot in artifacts/app_screenshot.png, health /_stcore/health
Executed notebook: notebooks/mkdocs_guide_agent.ipynb
Full report: REPORT.md
```

## If you only have one minute

Say this:

"I split the MkDocs user guide at its headings because the guide is a reference, one option per section. Each chunk carries its heading path, so a short section like copyright is still intelligible. I cleaned the Markdown, embedded the chunks with nomic-embed-text, and stored them in Chroma with cosine distance. Cosine alone missed the short copyright section, so I added a lexical and heading rerank. The agent is a LangGraph ReAct loop with three tools. It decides when to retrieve, reads the clock, and searches screenshots. I used qwen2.5 because qwen3 skipped retrieval on a docs question, and I added a validator because qwen2.5 invented a config key. The final run passed all seven tool-policy checks, and both bonuses were run on Kaggle."
