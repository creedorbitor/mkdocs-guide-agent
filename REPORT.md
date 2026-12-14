# MkDocs Guide Agent: full design report

This report explains how the MkDocs Guide Agent works, why each design choice was made, and what evidence supports the claims. It starts with the problem and the vocabulary needed to follow the rest, then walks through the data pipeline, retrieval, the agent, the image search, the Streamlit app, and the evaluation. The end has a decision log, a glossary, a FAQ, and the exact checks used to verify the repository.

The short version: the system is a LangGraph agent that uses a local 7B chat model and three tools. One tool retrieves sections from the MkDocs user guide through a Chroma index built with nomic-embed-text. One tool reads the real clock. One tool searches documentation screenshots with CLIP. On the final Kaggle GPU run, all seven sample questions called the expected tools, and the agent produced a grounded copyright line with the current year.

## Contents

1. [Project facts](#1-project-facts)
2. [The problem and the requirements](#2-the-problem-and-the-requirements)
3. [Terms used in this report](#3-terms-used-in-this-report)
4. [Environment and constraints](#4-environment-and-constraints)
5. [The data source](#5-the-data-source)
6. [Cleaning Markdown for retrieval](#6-cleaning-markdown-for-retrieval)
7. [Chunking](#7-chunking)
8. [Embeddings](#8-embeddings)
9. [Chroma and the distance metric](#9-chroma-and-the-distance-metric)
10. [Retrieval, the baseline failure, and hybrid reranking](#10-retrieval-the-baseline-failure-and-hybrid-reranking)
11. [What the vector database returned](#11-what-the-vector-database-returned)
12. [The agent model](#12-the-agent-model)
13. [The agent graph](#13-the-agent-graph)
14. [The prompt and the tool policy](#14-the-prompt-and-the-tool-policy)
15. [The tools](#15-the-tools)
16. [The grounding validator](#16-the-grounding-validator)
17. [Trace capture](#17-trace-capture)
18. [The sample questions and their answers](#18-the-sample-questions-and-their-answers)
19. [Bonus 1: CLIP image search](#19-bonus-1-clip-image-search)
20. [Bonus 2: the Streamlit application](#20-bonus-2-the-streamlit-application)
21. [Evaluation](#21-evaluation)
22. [Reproducibility](#22-reproducibility)
23. [Limitations and risks](#23-limitations-and-risks)
24. [Decision log](#24-decision-log)
25. [FAQ](#25-faq)
26. [Glossary](#26-glossary)
27. [Where each deliverable lives](#27-where-each-deliverable-lives)
28. [Verification appendix](#28-verification-appendix)
29. [What I would improve next](#29-what-i-would-improve-next)

---

## 1. Project facts

| Item | Value |
|---|---|
| Repository | <https://github.com/creedorbitor/mkdocs-guide-agent> |
| Executed notebook | [`notebooks/mkdocs_guide_agent.ipynb`](notebooks/mkdocs_guide_agent.ipynb) |
| Kaggle run | <https://www.kaggle.com/code/neediq/mkdocs-guide-agent> (private) |
| Corpus | `mkdocs/mkdocs` user guide, commit `2862536793b3c67d9d83c33e0dd6d50a791928f8` |
| Corpus size | 9 Markdown files, 7 files with content, 98 chunks |
| Chat model | `qwen2.5:7b-instruct` through Ollama |
| Embedding model | `nomic-embed-text`, 768 dimensions |
| Vector database | ChromaDB persistent client, cosine distance |
| Image model | `clip-ViT-B-32` through SentenceTransformers |
| Agent framework | LangGraph |
| UI | Streamlit |
| Hardware | Kaggle Tesla T4, Python 3.13.16, CUDA available |
| Final policy result | 7 of 7 questions used the expected tools |
| Final question latency | 6.7 seconds average, 47.1 seconds total |

The repository contains the source, the executed notebook, the artifacts from the final run, and the README that summarizes the seven required deliverables. A short defense guide for the chunking method, `agent.py`, and the bonus demonstrations is in `DEFENSE.md`. This report is the longer explanation behind those files.

---

## 2. The problem and the requirements

MkDocs is a static site generator for project documentation. A project describes its pages and settings in a `mkdocs.yml` file, writes the page bodies in Markdown under a `docs/` directory, and runs `mkdocs build` or `mkdocs serve` to produce a website. Its user guide explains installation, writing pages, navigation, configuration options, themes, localization, and deployment.

The lab asks for an agent that helps people use MkDocs and gives it two tools:

- `search_mkdocs_docs(query)`: retrieval over `docs/user-guide/*.md` in the MkDocs repository.
- `get_time(timezone)`: the current date and time.

The sample questions must cover four cases:

| Need | Example |
|---|---|
| Docs only | "How do I add a page to the navigation?" |
| Time only | "What's today's date?" |
| Both tools | "Give me the copyright line for my mkdocs.yml with the current year." |
| No tool | "Hi, what can you help me with?" |

The submission also asks for the chunking method, cleaning rules, embedding model, vector database and metric, retrieved context for the sample questions, the agent graph, and the full traces. The two bonus tasks are a multimodal image index and a running application.

I treated the tool policy as a first-class requirement. A docs answer produced without retrieval is a failure even if the text happens to be correct, because the system has no evidence for it. The evaluation therefore checks which tools were called, not only whether the final prose sounds plausible.

The second success criterion is grounding. A model that knows MkDocs from pretraining can invent a configuration key or reuse an old year. The final answer must come from the retrieved text and the real clock.

---

## 3. Terms used in this report

An embedding is a list of numbers that represents a piece of text. Texts with similar meaning have vectors that point in similar directions. The model that produces the vectors is called an embedding model. `nomic-embed-text` turns a chunk into 768 numbers.

Cosine similarity measures the angle between two vectors. A value near 1 means the vectors point in almost the same direction. A value near 0 means they are unrelated. Cosine distance is `1 - cosine similarity`, so a smaller distance means a closer match. Chroma stores distances.

A vector database stores embeddings and returns the nearest ones for a query. Chroma is the vector database in this project. It also stores the original text and metadata beside each vector.

Retrieval-Augmented Generation, or RAG, means retrieving relevant text and putting it into the model's prompt before asking for an answer. The retrieval step supplies facts that the model did not memorize or that changed after training.

A chunk is a piece of a document that gets its own embedding. A good chunk is small enough to be specific and large enough to contain a complete answer.

An agent is a loop around a language model. The model can request tools, the harness runs them, and the results go back to the model. The loop continues until the model answers without requesting another tool.

A tool is a Python function with a name, a description, and an argument schema. The model sees the schema, not the implementation. LangChain's `@tool` decorator turns a function into a tool definition.

LangGraph models the loop as a graph. Nodes do work, edges decide what happens next, and a shared state carries the message list. The graph in this project has an `agent` node, a `tools` node, and a `correct` node.

A checkpointer saves the message state for a thread. In this project it lets each sample question run on its own thread while the graph keeps a message history during that run.

CLIP is a model trained to put images and text in one vector space. A text query and a matching image end up close together, which makes text-to-image search possible.

---

## 4. Environment and constraints

The work ran on Kaggle because the local machine has 6.4 GB of RAM and no Ollama installation. Pulling a 7B model and running it locally would have competed with the desktop and would not have matched the requested setup. Kaggle provides a Tesla T4, 16 GB of GPU memory, 20 GB of working disk, and internet access. The final notebook prints:

```text
Linux-6.18.55+-x86_64-with-glibc2.39
Python 3.13.16
torch 2.11.0+cu130 | CUDA True
GPU: Tesla T4
/kaggle/working: 20G
```

The notebook installs Ollama from its GitHub release, starts `ollama serve`, and pulls the models. This takes a few minutes but keeps the whole system reproducible from one notebook. No hosted model API was used. That avoids API keys, per-token cost, and a dependency on a provider that might change.

The final run used Python 3.13.16 with:

| Package | Version printed by the run |
|---|---|
| langchain-core | 1.7.0 |
| chromadb | 1.5.9 |
| streamlit | 1.68.0 |
| Ollama | 0.40.21 |
| torch | 2.11.0+cu130 |

`langgraph` does not expose a reliable `__version__` in this environment, so the notebook prints `?` for it. The code uses the LangGraph APIs that were current in the Kaggle image, including `StateGraph`, `MessagesState`, `ToolNode`, and `InMemorySaver`.

The notebook has two paths for the chat model. It first tries `qwen2.5:7b-instruct`, then `qwen3:4b-instruct`, then `qwen2.5:3b-instruct`. The fallback order exists because model tags and Kaggle network conditions can change. The final run selected `qwen2.5:7b-instruct`.

The run time depends on the model pull and the GPU. The final GPU run took about 11 minutes from push to completion. The earlier CPU run took about 34 minutes. The index build itself took 25.2 seconds on the GPU run, and the CLIP image index took 48.0 seconds, including the model download.

---

## 5. The data source

The notebook clones the MkDocs repository with a shallow clone and records the commit:

```text
2862536793b3c67d9d83c33e0dd6d50a791928f8
```

The corpus is `docs/user-guide/*.md`. There are nine Markdown files:

| File | Lines | Chunks |
|---|---:|---:|
| `choosing-your-theme.md` | 229 | 6 |
| `cli.md` | 8 | 0 |
| `configuration.md` | 1,289 | 51 |
| `customizing-your-theme.md` | 226 | 6 |
| `deploying-your-docs.md` | 223 | 9 |
| `installation.md` | 107 | 4 |
| `localizing-your-theme.md` | 63 | 4 |
| `README.md` | 21 | 0 |
| `writing-your-docs.md` | 540 | 18 |

`cli.md` and `README.md` are link-only stubs. They produce no chunks because their bodies are empty after cleaning. The other seven files produce 98 chunks. The configuration file dominates the corpus because most of the user guide is a reference for individual `mkdocs.yml` options.

The image corpus is `docs/img/`. It contains 10 raster screenshots in PNG format, plus `plugin-events.svg` and `plugin-events.py`. The SVG and Python files are skipped because the CLIP model used here expects raster images. The screenshots are copied to the repository only where needed for the README; the index is built from the clone at runtime.

The corpus is intentionally limited to the user guide. The developer guide, plugin documentation, and the wider MkDocs ecosystem are outside the lab's scope. A user who asks about a plugin published by a third party will get an answer only if the user guide mentions it.

The corpus is a snapshot. If MkDocs changes an option name or adds a page, the index must be rebuilt. The README states this, and `scripts/build_index.py` rebuilds from a fresh clone.

---

## 6. Cleaning Markdown for retrieval

The cleaning step turns a Markdown section into plain text for the embedding model. It runs twice in the pipeline, once when a chunk is built and once when the chunk is stored. The cleaned text is what the user sees in the tool result, so cleaning affects both retrieval and generation.

The goal is to remove markup and navigation noise while keeping the words a user would search for: prose, option names, default values, and YAML or command examples.

The rules, in the order they run:

| Input | Action | Reason |
|---|---|---|
| YAML front matter | Remove | Page metadata, never an answer. |
| HTML comments | Remove | Editorial notes, never rendered. |
| HTML entities | Decode with `html.unescape` | `&copy;` becomes `©`, matching the rendered page. |
| Reference link definitions | Remove | They contain URLs, not answer text. |
| Fenced code markers | Remove the fence lines, keep the code | Code and YAML are often the answer. |
| Code block contents | Preserve, except trailing whitespace | The exact config snippet matters. |
| HTML tags | Remove | `<b>`, `<br>`, `<script>` and similar tags are presentation. |
| Badges | Remove | Badge images and links are decorative. |
| Images | Replace with `[image: alt]` | Alt text can help retrieval; image paths do not. |
| Markdown links | Keep the link text, drop the target | `[deploy guide](https://...)` becomes `deploy guide`. |
| Reference links | Keep the link text | Same reason. |
| Shortcut reference links | Keep the link text | `[Bootstrap]` becomes `Bootstrap`. |
| Autolinks | Remove | `<https://...>` is a URL with no answer text. |
| Bare URLs | Remove outside code | Long URL tokens crowd out the sentence. |
| Admonition markers | Convert to `Note: Title` | `!!! note "Before you deploy"` is presentation. |
| Heading hashes | Remove the hashes, keep the text | The heading text carries meaning. |
| Heading anchors | Remove `{: #id }` | The anchor is markup. |
| Blockquote marker | Remove one leading `>` | The quoted words still matter. |
| Emphasis markers | Remove `**`, `*`, `_` around words | Presentation only. Underscores inside identifiers are protected. |
| Inline code backticks | Remove the backticks, keep the code text | The code text is often a key or command. |
| Trailing attribute blocks | Remove | `{: .class }` is presentation. |
| Multiple spaces and blank lines | Collapse | Smaller, cleaner embedding text. |

The inline code handling deserves a note. A naive order would strip links before protecting inline code, so a Markdown link written inside backticks would lose its target and turn into plain text. The implementation first replaces each inline code span with a placeholder, cleans the rest of the line, then restores the code text without backticks. This keeps code examples intact.

The actual output for the synthetic example in the notebook:

Raw:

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

Cleaned:

```text
Deploying

Note: Before you deploy
Run mkdocs build first, then see the deploy guide.
image: screenshot
Tip: the gh-deploy command pushes to GitHub Pages.

site_name: My Project
copyright: Copyright © 2026
```

The real corpus example, the `### copyright` section, becomes:

```text
Configuration > Project information > copyright

Set the copyright information to be included in the documentation by the theme.

default: null
```

The code keeps URLs inside code fences because they can be real configuration values. For example, `repo_url: https://github.com/example/project` is a meaningful value. The cleaner only removes URLs in prose.

The implementation uses regular expressions rather than a full Markdown parser. The corpus is known, and the regexes are easier to audit for this specific set of constructs. The tradeoff is that unusual nested Markdown can slip through. A parser such as `markdown-it-py` would handle edge cases better, at the cost of more code and more places where the rendered text and the source text diverge. For a production system, a parser plus a targeted HTML cleanup would be the safer choice.

---

## 7. Chunking

The chunker uses the heading structure of the MkDocs user guide. Each heading of level 2 or higher starts a chunk. The chunk runs until the next heading of any level. That means an H2 introduction is separate from its H3 children, and each H3 option gets its own chunk.

The algorithm in `src/chunking.py`:

1. Read the file and normalize line endings.
2. Scan lines for ATX headings (`#` through `######`). Track fenced code blocks so a `#` inside YAML or bash is not treated as a heading.
3. Strip heading anchors such as `{: #copyright }`.
4. Use the first H1 as the page title.
5. Emit an introduction chunk for text between the H1 and the first section heading.
6. Maintain a stack of headings to compute the breadcrumb for each section.
7. For each heading of level 2 or higher, take the body from the line after the heading to the line before the next heading.
8. Clean the body with `clean_markdown`.
9. Split the cleaned body if it is longer than 1,600 characters.
10. Prefix each piece with the breadcrumb and a part suffix such as `(part 1/2)`.
11. Compute a deterministic chunk id from the source, breadcrumb, part number, and the first 80 characters of the body.
12. Store metadata: source, page title, breadcrumb, section, heading level, part, number of parts, character count, word count, code flag, chunk index, and chunk id.

The breadcrumb is what makes small sections useful. The raw section body for `copyright` is only one sentence and a default value. The heading path adds the fact that this is the `Configuration > Project information > copyright` option. The embedded text becomes:

```text
Configuration > Project information > copyright

Set the copyright information to be included in the documentation by the theme.

default: null
```

The page title is also used in the breadcrumb. For a section in `writing-your-docs.md`, the path might be:

```text
Writing your docs > File layout > Configure Pages and Navigation
```

Long sections are split at the last paragraph break, line break, sentence end, or space inside the allowed window. The splitter starts from at least half of the maximum length, finds the best boundary before the hard limit, and overlaps 160 characters with the next piece. This keeps a sentence or a code line from being cut in the middle when a boundary exists.

The parameters:

| Parameter | Value | Why |
|---|---:|---|
| Maximum chunk size | 1,600 characters | About 300 to 400 English tokens, small enough to be specific and large enough for a config option plus an example. Fits comfortably in the 8,192-token model window. |
| Minimum chunk size | 60 characters | Drops empty or near-empty fragments after cleaning. A tiny section that still has content is kept through the fallback. |
| Overlap | 160 characters | About 10 percent of the maximum. Preserves context at split boundaries without duplicating too much text. |
| Top k | 4 | Four sections give the model enough context for most questions without flooding the prompt. |

The resulting statistics:

```json
{
  "n_chunks": 98,
  "n_pages": 7,
  "avg_chars": 896.3,
  "min_chars": 143,
  "max_chars": 1639,
  "median_chars": 983,
  "with_code": 69
}
```

The maximum is 1,639 rather than 1,600 because the breadcrumb and part suffix are added after the length check. That overshoot is small and deliberate. The limit applies to the body, not the final prefixed text.

Why this method fits the corpus:

The user guide is organized as a reference. Each configuration option has its own heading, and each task has its own section. A question such as "How do I add a page to the navigation?" maps directly to the section named "Configure Pages and Navigation". A fixed 512-token window would cut through option lists and could put `### copyright` next to unrelated options. A heading chunk keeps the option and its explanation together.

The method also makes the source citation easy. Every chunk knows its file and heading path, so the tool can return `docs/user-guide/configuration.md` and `Configuration > Project information > copyright`.

The method has limits. A heading with a long table can still produce a large chunk, and the splitter may cut the table. A configuration option with only a heading and a one-line default can be too small to retrieve well on its own, which is why the breadcrumb and the hybrid reranker matter. The H2 introduction and its H3 children can overlap in topic, so the agent may see both the overview and the detailed option. That duplication is acceptable for a small corpus.

The chunker does not use token counts. Character counts were enough because the corpus is English prose with short code examples. A production system would use the embedding model's tokenizer and a token-based budget.

---

## 8. Embeddings

The embedding model is `nomic-embed-text`, served by Ollama. It produces 768-dimensional vectors and supports a long context. The model card recommends task prefixes:

- `search_document: ` for passages that will be indexed.
- `search_query: ` for questions.

The implementation adds the prefixes in `src/embeddings.py`. The indexer sends batches of 32 texts to Ollama's `/api/embed` endpoint. The query path sends one question with the query prefix. The response is a list of vectors, one per input.

The prefixes matter because the model was trained with them. A document and a question play different roles, and the prefix tells the model which role it is encoding. Without the prefixes, retrieval still works, but the scores and rankings can be worse.

The model runs locally through Ollama, so the notebook does not need an API key. It is small enough to run on the Kaggle CPU and fast enough on the T4. The same model handles every chunk and every query, which keeps the vector space consistent.

Why not use a hosted embedding model:

A hosted model would add a network dependency, a secret, and a per-token cost. The lab's spirit is local and reproducible. The project also already needs Ollama for the chat model, so using Ollama for embeddings adds no new service.

Why not use CLIP for text retrieval:

CLIP is trained for image-text alignment. It can embed text, but its text encoder is not optimized for fine-grained prose retrieval over configuration options. Nomic is trained for text retrieval and performs better on this corpus. CLIP is used only for the image collection.

Why 768 dimensions:

That is the output size of `nomic-embed-text`. The index is small (98 chunks), so a larger vector would add storage and compute without a measured need. A 768-dimensional vector is a reasonable tradeoff between expressiveness and speed.

Cosine similarity is scale-invariant. The embedding step does not explicitly normalize vectors, but Chroma's cosine space normalizes internally. The report does not claim that nomic returns unit vectors; it claims that cosine comparison works on the direction of the vectors.

The embedding call has a 180-second timeout and raises on a non-2xx response. If Ollama is not running, the build fails with a clear error rather than writing a partial index.

The actual index build printed:

```text
embedding dimensions: 768
Indexed 98 chunks in 25.2s -> /kaggle/working/chroma
```

On the earlier CPU run it took 71.7 seconds. The difference is the hardware.

---

## 9. Chroma and the distance metric

ChromaDB is used through `chromadb.PersistentClient`. The database lives in a directory, not in a separate server. That fits Kaggle, where the notebook can write to `/kaggle/working/chroma` and the Streamlit app can read the same directory.

The collection is created with:

```python
collection = client.get_or_create_collection(
    name="mkdocs_docs",
    metadata={"hnsw:space": "cosine"},
)
```

`hnsw:space` tells Chroma to use cosine distance for the HNSW index. HNSW is an approximate nearest-neighbor index. For 98 vectors, exact search would also be fast, but Chroma uses the configured index and the result is the same in practice. The important part is the distance metric.

The build function:

1. Creates the persistent client.
2. Deletes an existing collection if `reset=True`, so a rebuild does not mix old and new chunks.
3. Creates or opens the collection with cosine space.
4. Embeds chunks in batches of 64.
5. Adds ids, embeddings, documents, and metadata in one call per batch.

The metadata is filtered to primitive values because Chroma accepts strings, ints, floats, booleans, and `None`. The `chroma_metadata` method drops anything else.

Each hit keeps:

| Field | Example |
|---|---|
| `source` | `docs/user-guide/configuration.md` |
| `page_title` | `Configuration` |
| `breadcrumb` | `Configuration > Project information > copyright` |
| `section` | `copyright` |
| `heading_level` | 3 |
| `part` | 1 |
| `n_parts` | 1 |
| `n_chars` | 143 |
| `n_words` | 22 |
| `has_code` | false |
| `chunk_index` | 7 |
| `chunk_id` | `4f2829579b121a25` |

Why Chroma rather than FAISS, pgvector, or a hosted vector database:

FAISS is a library, not a database. It would require a separate metadata store and more glue code for filtering and persistence. pgvector needs a Postgres server, which is more infrastructure than a 98-chunk corpus needs. A hosted service would add credentials and network calls. Chroma gives persistence, metadata, and cosine distance in one package, and it runs inside the notebook.

The tradeoff is that Chroma is an extra dependency and its API changes between major versions. The notebook pins the environment at run time and records the version it used.

The cosine score reported to the agent is `1 - distance`, so higher is better. The tool result also shows the original cosine and the heading score. The score is a ranking signal, not a probability. A score of 0.8 does not mean "80 percent likely to answer the question". It means the chunk ranked well under this combination of signals.

The index is small. The source chunks are stored as JSONL in `artifacts/chunks.jsonl`, so a reader can inspect the corpus without opening Chroma. The Chroma directory itself is not committed because it is derived data. `scripts/build_index.py` rebuilds it.

---

## 10. Retrieval, the baseline failure, and hybrid reranking

The first retrieval implementation used cosine similarity alone, with the top four chunks. It worked for navigation and deployment questions. It failed for the copyright question.

The specific failure: the query "copyright line in mkdocs.yml" was semantically closer to long prose about Markdown meta-data, file layout, and themes than to the 143-character `### copyright` section. In a tuning probe, the correct chunk had a cosine score of 0.619 while the top prose chunk had 0.709. The correct chunk was outside the top 24 candidates. That is a retrieval failure, and the model then wrote an answer from memory.

This is a known weakness of dense retrieval on short, exact identifiers. The embedding model compresses a section into 768 numbers. A short section with one repeated term can lose to a long section that shares many general words with the query.

The fix has two parts.

First, the candidate set is the whole collection for this corpus. There are 98 chunks, so reranking all of them is cheap. For a larger corpus, `search(..., pool_size=N)` reranks only the vector top N. The function signature keeps that option.

Second, the final score combines three signals:

```text
hybrid = 0.70 * cosine
       + 0.15 * IDF-weighted lexical coverage
       + 0.15 * heading match
```

The cosine term is the dense similarity. It captures meaning and paraphrases.

The lexical term is an IDF-weighted count of query terms that appear in the chunk. IDF stands for inverse document frequency. A term that appears in many chunks gets less weight; a rare term such as `copyright` gets more weight. The formula is:

```text
idf(term) = log(1 + N / (1 + df(term)))
```

where `N` is the number of candidate chunks and `df(term)` is the number of chunks containing the term. The lexical score for a chunk is the sum of the IDF weights of the query terms it contains, divided by the sum of all query-term IDF weights. The result is between 0 and 1.

The heading term is a separate score. It removes generic words such as `line`, `file`, `setting`, `config`, `mkdocs`, `yml`, and `documentation`, then checks how many of the remaining query terms appear in the chunk's breadcrumb. If the query is `copyright` and the breadcrumb ends in `copyright`, the heading score is 1.0. If the query is `navigation` and the breadcrumb contains `Configure Pages and Navigation`, the heading score is 1.0.

The heading term exists because the tiny section's body has the word once, but its heading is exactly the query. The body-only lexical signal was not enough to overcome the cosine gap. The heading signal is what moves the correct configuration option to the top.

The weights, 0.70, 0.15, and 0.15, are a design choice. They keep the dense score dominant, give exact-term matching enough influence to fix identifier queries, and keep the heading signal from overwhelming the content. They were chosen from a small tuning probe, not learned from labels. A production system would tune them on a labeled retrieval set.

The hybrid rerank changed the copyright ranking to:

| Rank | Chunk | Hybrid | Cosine | Lexical | Heading |
|---:|---|---:|---:|---:|---:|
| 1 | `Configuration > Project information > copyright` | 0.815 | 0.735 | 1.000 | 1.00 |
| 2 | `Writing with Markdown > Meta-Data` | 0.537 | 0.736 | 0.133 | 0.00 |

The cosine score of the correct chunk is slightly lower than the second chunk, but the lexical and heading signals put it first. The agent then received the correct option and the current year, and the final answer used `copyright` rather than an invented key after the grounding check.

The final retrieval table for the seven questions is in [section 11](#11-what-the-vector-database-returned). The full text for every hit is in `artifacts/retrieval_samples.md`.

The retrieval API returns a list of dictionaries with:

- `query`
- `rank`
- `score`
- `vector_score`
- `lexical_score`
- `section_score`
- `distance`
- `document`
- `source`
- `breadcrumb`
- `metadata`

The tool formats the top four hits with the source, breadcrumb, hybrid score, cosine score, heading score, and up to 1,400 characters of text per hit. The truncation keeps the prompt bounded. The full chunk text is still available in Chroma and in the JSON artifact.

The agent often rewrites a question into a short query. For example, "How do I add a page to the navigation?" becomes `navigation`. This helps retrieval, because the short query has fewer generic words. The trace shows the rewrite, and the retrieval report replays the exact query the agent used.

---

## 11. What the vector database returned

The report replays the exact query the agent sent for questions that used the docs tool. For time-only and greeting questions, it uses the raw question to show what a naive, always-retrieving RAG pipeline would have returned. For the image question, the docs retrieval is empty because that question uses the image collection.

| Question | Query sent | Top hit | Hybrid | Cosine | Lexical | Heading |
|---|---|---|---:|---:|---:|---:|
| How do I add a page to the navigation? | `navigation` | `Writing your docs > File layout > Configure Pages and Navigation` | 0.817 | 0.739 | 1.000 | 1.00 |
| What's today's date? | `What's today's date?` | `Writing with Markdown > YAML Style Meta-Data` | 0.435 | 0.528 | 0.434 | 0.00 |
| Give me the copyright line with the current year | `copyright` | `Configuration > Project information > copyright` | 0.815 | 0.735 | 1.000 | 1.00 |
| Hi, what can you help me with? | `Hi, what can you help me with?` | `Choosing your Theme > mkdocs` | 0.465 | 0.576 | 0.413 | 0.00 |
| How do I deploy my site to GitHub Pages? | `deploy GitHub Pages` | `Deploying your docs > GitHub Pages > Project Pages` | 0.873 | 0.819 | 1.000 | 1.00 |
| Which theme setting enables the colour mode toggle? | `colour mode toggle` | `Choosing your Theme > mkdocs` | 0.578 | 0.695 | 0.609 | 0.00 |
| Show me what the color mode toggle menu looks like | no docs query | no docs hits | n/a | n/a | n/a | n/a |

The navigation context returned to the agent began with:

```text
[1] docs/user-guide/writing-your-docs.md | Writing your docs > File layout > Configure Pages and Navigation (score 0.817, cosine 0.739, section 1.00)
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

The copyright context began with:

```text
[1] docs/user-guide/configuration.md | Configuration > Project information > copyright (score 0.815, cosine 0.735, section 1.00)
Configuration > Project information > copyright

Set the copyright information to be included in the documentation by the theme.

default: null
```

The deploy context began with:

```text
[1] docs/user-guide/deploying-your-docs.md | Deploying your docs > GitHub Pages > Project Pages (score 0.873, cosine 0.819, section 1.00)
Deploying your docs > GitHub Pages > Project Pages

Project Pages sites are simpler as the site files get deployed to a branch
within the project repository (gh-pages by default). …

mkdocs gh-deploy
```

The time-only and greeting rows are useful evidence for the agent design. A naive RAG system would have stuffed the top four chunks into the prompt for "What's today's date?" even though those chunks cannot answer the question. The agent did not call the docs tool for those questions, so the model never saw the irrelevant context. That is the practical difference between a RAG chain and an agent with retrieval as a tool.

The theme question shows a different case. The top hit is the `mkdocs` theme section, which contains both `color_mode` and `user_color_mode_toggle`. The heading score is 0.00 because the query words `colour`, `mode`, and `toggle` do not match the breadcrumb `Choosing your Theme > mkdocs`. The lexical body score is 0.609 and the cosine score is 0.695, enough to retrieve the section. The model then selected the specific key from the text.

The full retrieval report, including all four hits per question and the text of each hit, is in `artifacts/retrieval_samples.md`. The machine-readable version is `artifacts/retrieval_samples.json`. The probe queries used during tuning are in `artifacts/retrieval_probes.json`.

---

## 12. The agent model

The final run uses `qwen2.5:7b-instruct` through Ollama with:

```python
ChatOllama(
    model="qwen2.5:7b-instruct",
    base_url="http://127.0.0.1:11434",
    temperature=0.0,
    reasoning=False,
    num_ctx=8192,
    num_predict=512,
)
```

`temperature=0` makes the tool choice and wording as deterministic as the runtime allows. `num_ctx=8192` gives room for the system prompt, the message history, and four retrieved chunks. `num_predict=512` caps a single generation so a confused model cannot spend minutes writing an essay. `reasoning=False` turns off the thinking pass on models that support it.

The model choice changed during the project.

The first complete run used `qwen3:4b-instruct`, the model named in the lab. It passed six of the seven tool-policy checks. It failed the docs-only navigation question by answering from memory without calling `search_mkdocs_docs`. The trace had two messages: the human question and the AI answer. The answer cited `docs/user-guide/configuration.md`, a file the model had not read in that run. The citation was a plausible guess, not evidence. That is exactly the failure mode the lab's tool policy is meant to prevent.

The second run used `qwen2.5:7b-instruct`. It passed all seven checks. The model called the docs tool for every MkDocs question, called the clock for every date question, called both for the copyright question, and answered the greeting without a tool.

The final notebook keeps `qwen3:4b-instruct` as the first fallback because it is smaller and matches the lab. The pull order is:

```python
CHAT_CANDIDATES = ["qwen2.5:7b-instruct", "qwen3:4b-instruct", "qwen2.5:3b-instruct"]
```

The selected tag is written to the `CHAT_MODEL` environment variable before `src.config` is imported. That is why the final artifacts show qwen2.5 while the checked-in `src/config.py` still defaults to qwen3. Anyone running the repo locally should either set:

```bash
export CHAT_MODEL=qwen2.5:7b-instruct
```

or change the default in `src/config.py`. The README's local instructions pull qwen2.5; setting the environment variable makes the default match. The Streamlit sidebar also reads `CHAT_MODEL`, so the displayed model follows the environment.

Why not use a larger hosted model:

A larger model would probably follow the policy more reliably, but it would add an API dependency and a cost per question. The point of the project is a local, reproducible system. A 7B model with a clear prompt and a small validator handles the sample set. If the corpus grew to thousands of chunks and the questions became more open-ended, a larger model or a hosted model would be worth evaluating.

The tools supply the MkDocs facts. The model chooses which tools to call, reads the returned text, and writes a short answer.

---

## 13. The agent graph

The graph is built with LangGraph's `StateGraph`. The state is a message list plus a correction counter:

```python
class AgentState(MessagesState):
    corrections: int
```

`MessagesState` provides the `messages` list with the add-messages reducer. The `corrections` field counts how many times the grounding validator has sent an answer back. The counter prevents an endless correction loop.

The nodes:

| Node | Function | What it does |
|---|---|---|
| `agent` | `agent_node` | Prepends the system prompt, calls the model with the tools bound, and appends the AI message. |
| `tools` | `ToolNode` | Executes every tool call in the last AI message and appends a `ToolMessage` for each result. |
| `correct` | `correct_node` | Checks the last answer for configuration keys that do not appear in the tool results and sends a correction message if it finds any. |

The edges:

```text
START -> agent
agent -> tools        when the last AI message has tool calls
tools -> agent
agent -> correct      when the answer has an ungrounded key
correct -> agent
agent -> END          when the answer is grounded or no docs tool was used
```

The router is a custom function, not the built-in `tools_condition`. It has to do two jobs: send tool calls to the tools node, and send ungrounded answers to the correction node. A plain `tools_condition` only looks at tool calls. The custom router is:

```python
def route_after_agent(state):
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    if state.get("corrections", 0) >= 1:
        return END
    if _grounding_errors(_as_text(last.content), context(state)):
        return "correct"
    return END
```

The graph is compiled with `InMemorySaver()`. That checkpointer keeps the message state per thread. Each sample question runs on a fresh thread id, so one question cannot see another question's messages. Within a question, the graph can loop through `agent`, `tools`, `agent`, `correct`, `agent` while keeping the full history.

The recursion limit is 8. A normal single-tool question uses four messages and two model calls. A question that calls two tools in one turn uses one model call for the tool request and one for the final answer. A question that needs a correction uses one more model call. The limit leaves room for a second tool call without allowing a runaway loop.

The graph picture in the README is generated from the actual graph. The renderer first tries LangGraph's Mermaid export through mermaid.ink. If that fails, it draws a Graphviz graph with the same nodes and edges. On Kaggle the Mermaid service was unavailable, so the artifact used the Graphviz fallback. The Mermaid source is saved in `artifacts/graph.mmd`.

The graph image shows `START`, `agent`, `tools`, `correct`, and `END`. The `agent` node is labeled with the Ollama model, not a specific model tag, because the tag can change. The `tools` node lists the three tools. The `correct` node is labeled as a grounding validator.

---

## 14. The prompt and the tool policy

The system prompt has three parts: the tool policy, the grounding rules, and the answer style.

The tool policy tells the model when to use each tool:

1. Greetings and thanks: answer directly, no tool.
2. MkDocs facts: call `search_mkdocs_docs` before answering.
3. Current date, time, year, or day: call `get_time`.
4. Questions that need both: call both.
5. Screenshots or visual questions: call `search_mkdocs_images`.
6. Tool calls can happen more than once, one after another.

The policy includes a worked example for the copyright question. That example is there because the question asks for a config line and the current year, and the model needs to see that this is a two-tool case.

The grounding rules are stricter:

- Only state MkDocs facts that appear in the tool results.
- Copy configuration keys exactly from the retrieved heading.
- Do not invent, rename, or add options that are not in the context.
- Use the year returned by `get_time`.
- Report a default value when the retrieved chunk shows one.

The prompt names the exact failure that was observed:

```text
If a section heading is `### copyright`, the YAML key is exactly `copyright` - do not rename it or add other options.
```

That line tells the model that the pretraining memory is not the source of truth. It also tells the model what the wrong answer looks like, which helps it avoid the pattern it produced in an earlier run.

The answer style asks for short Markdown answers, source citations in the form `Source: docs/user-guide/...`, and a short YAML snippet for configuration questions. It asks the model to say when the context does not contain the answer.

The prompt is not a security boundary. A document could contain text that looks like an instruction, and the model might follow it. The corpus is the official MkDocs user guide, so the risk is low. For an untrusted corpus, the tool output should be labeled as data and the system prompt should explicitly say that text inside the data is not an instruction. That is a future improvement.

The prompt is also long. A 7B model can follow it, but every token costs context and latency. The policy is repeated in the tool descriptions, which is intentional. The model sees the tool descriptions at the point of the tool call, so a short reminder there helps.

---

## 15. The tools

The agent has three tools. Each is a Python function decorated with `@tool`, which gives it a name, a description, and a JSON schema for its arguments.

### `search_mkdocs_docs(query: str) -> str`

The search tool accepts one string. It strips the query, rejects an empty query with a short error message, and calls `search(query, k=4)`. If retrieval raises an exception, the tool returns an error string instead of crashing. If there are no hits, it returns "No matching MkDocs documentation sections were found." Otherwise it formats the hits with source, breadcrumb, scores, and text.

The description tells the model what the tool covers: installation, writing pages, navigation, `mkdocs.yml` options, themes, plugins, Markdown extensions, and deployment. It also says the tool returns the best matching sections with source and heading. A clear description is part of the tool contract. The model uses the description to decide whether the tool is relevant.

### `get_time(timezone: str = "local") -> str`

The time tool accepts an IANA timezone name or `local`. It uses `datetime.now().astimezone()` for local time and `datetime.now(ZoneInfo(tz_name))` for a named zone. It returns a human-readable string and an ISO timestamp:

```text
Wednesday 09 December 2026, 21:32:05 UTC (2026-12-09T21:32:05.293008+00:00)
```

The ISO timestamp is there so a downstream system can parse the result without relying on the prose format. The human-readable string gives the model the weekday and month it needs for a natural answer.

An invalid timezone returns an error string with an example of a valid IANA name. The model can then correct the argument or tell the user. A timezone database is provided by the operating system's `tzdata`; Kaggle's image has it.

The tool handles daylight saving time because `zoneinfo` uses the IANA database and the current date. It does not handle a user who says "tomorrow at 9" or a relative date. The tool returns the current time; date arithmetic is left to the model or a future tool.

### `search_mkdocs_images(query: str) -> str`

The image tool accepts a text query, embeds it with CLIP, and searches the `mkdocs_images` collection for the top three images. It returns a line per hit with rank, source path, caption, and cosine score:

```text
[1] docs/img/color_mode_toggle_menu.png | Header menu with the colour/color mode toggle (sun and moon icons) (cosine similarity 0.302)
```

The caption is stored as metadata when the index is built. It gives the model a short description of the image even though the model cannot see pixels. The Streamlit app parses the source path from the tool result and displays the actual image.

### Tool errors and the ToolNode

The `ToolNode` is created with `handle_tool_errors=True`. If a tool raises an exception that escapes its own try/except, LangGraph turns the exception into a `ToolMessage` observation. The model sees the error and can try another tool or explain the failure. This is better than crashing the graph in the middle of a question.

The tools also handle their own expected errors: empty queries, missing collections, and invalid timezones. The graph should not fail because a user asked for a place that is not in the timezone database.

---

## 16. The grounding validator

The validator exists because the model made a specific, repeatable mistake. After retrieval returned the correct `### copyright` section, qwen2.5 wrote:

```yaml
site_copyright: "Your organization name © 2026"
```

`site_copyright` is not an MkDocs configuration key. The model produced it from pretraining. The retrieval context had the right word, but the model preferred a pattern it had seen elsewhere. A prompt rule alone did not stop it.

The validator is a small function that extracts candidate configuration keys from the answer and checks them against the tool results.

The regexes:

```python
_YAML_KEY = re.compile(r"^\s{0,6}([a-z][a-z0-9_]{2,})\s*:", re.M)
_BACKTICK = re.compile(r"`([a-z][a-z0-9_]{2,})`")
```

The first regex finds YAML-like keys at the start of a line. The second finds backticked identifiers. The function lowercases the tool context and checks whether each candidate appears as a substring, either as written or with underscores replaced by spaces. A small allowlist skips language names and generic words such as `yaml`, `bash`, `http`, and `markdown`.

The check runs only when at least one tool message exists. A greeting or a time-only answer has no retrieved docs context, so there is nothing to validate. This avoids flagging ordinary words in a conversational answer.

When the check finds an unknown key, the `correct` node appends a human message:

```text
Your previous answer is not grounded in the tool results. These configuration keys do not appear anywhere in the retrieved MkDocs context: site_copyright.
Rewrite the answer now using ONLY keys that appear verbatim in the tool results. If a section heading is `### copyright`, the YAML key is exactly `copyright` - do not rename it or add other options. Use the date/year returned by get_time. Keep it short.
```

The graph returns to `agent`, which sees its previous answer and the correction. The final answer in the copyright trace is:

```yaml
copyright: "Your organization name © 2026"
```

The trace has seven messages: the human question, one AI message with two tool calls, two tool results, the first AI answer, the correction message, and the corrected AI answer. The tool calls were emitted in one AI turn, so the model asked for both tools at once. The `ToolNode` executed both and returned two observations. That is why the trace is shorter than a sequence with separate tool turns.

The validator has limits. It can flag a legitimate key that the context happens to spell differently, or a word in backticks that is not a configuration key. It can miss a hallucinated key that happens to appear somewhere in a long context, even if it appears in an unrelated section. It does not check prose claims or numbers. It is a targeted guard for the observed failure, not a general fact-checker.

A stronger design would constrain the model's output with a schema, or run a separate verifier that extracts every claim and checks it against the retrieved passages. That costs another model call and more complexity. For this corpus and this failure, the small validator was enough.

---

## 17. Trace capture

The trace function is `run_question` in `src/agent.py`. It:

1. Creates a fresh thread id if none is provided.
2. Starts a timer.
3. Invokes the graph with a `HumanMessage` and a recursion limit.
4. Reads the final message list from the graph result.
5. Walks the messages in order.
6. For each AI message, records the content and any tool calls.
7. Pairs each tool call with the later `ToolMessage` that has the same `tool_call_id`.
8. Finds the final answer by scanning backward for the last AI message with content and no tool calls.
9. Returns a dictionary with the question, thread id, chat model, tool sequence, tool calls, final answer, latency, message count, and serialized messages.

The pairing by id matters because a model can emit more than one tool call in one message. In the copyright trace, the AI message contains two calls, and the two tool results arrive as separate `ToolMessage` objects. A simpler implementation that assumed one call per turn would mispair the results.

The serialized messages keep the role, content, tool call ids, and tool call arguments. The JSON artifact is the full record. The Markdown artifact is a readable summary with tool results truncated to 1,200 characters and the final answer in full.

The trace report is deliberately honest about the tool policy. It shows the expected tools and the tools actually called side by side. A reader can see the qwen3 failure in the earlier run and the qwen2.5 pass in the final run.

---

## 18. The sample questions and their answers

The final run used seven questions: the four required cases plus three extras that exercise deployment, theme configuration, and the image tool.

| # | Need | Question | Tools called | Latency |
|---:|---|---|---|---:|
| 1 | Docs only | How do I add a page to the navigation? | `search_mkdocs_docs({"query": "navigation"})` | 14.45 s |
| 2 | Time only | What's today's date? | `get_time({"timezone": "local"})` | 1.50 s |
| 3 | Both | Give me the copyright line for my mkdocs.yml with the current year. | `get_time({"timezone": "local"})` and `search_mkdocs_docs({"query": "copyright"})` in one AI turn | 5.03 s |
| 4 | No tool | Hi, what can you help me with? | none | 1.61 s |
| 5 | Docs extra | How do I deploy my site to GitHub Pages? | `search_mkdocs_docs({"query": "deploy GitHub Pages"})` | 16.36 s |
| 6 | Docs extra | Which theme setting enables the colour mode toggle? | `search_mkdocs_docs({"query": "colour mode toggle"})` | 5.48 s |
| 7 | Image bonus | Show me what the color mode toggle menu looks like. | `search_mkdocs_images({"query": "color mode toggle menu"})` | 2.71 s |

### Question 1: navigation

The agent called `search_mkdocs_docs` with the short query `navigation`. The top hit was the `Configure Pages and Navigation` section. The answer explained the `nav` setting and showed a minimal YAML block:

```yaml
nav:
  - index.md
  - about.md
```

It also showed title overrides, nested sections, and the rule that paths are relative to `docs_dir`. The answer cited `docs/user-guide/writing-your-docs.md` and `docs/user-guide/configuration.md`. The final text included links to the official MkDocs site. Those links are not in the retrieved chunk; the model added them from memory. The facts they point to match the retrieved section, but the source citation is the local file.

### Question 2: today's date

The agent called `get_time` with `timezone="local"`. The tool returned:

```text
Wednesday 09 December 2026, 21:32:05 UTC (2026-12-09T21:32:05.293008+00:00)
```

The final answer was:

> Today's date and time is Wednesday, December 09, 2026, at 21:32 UTC.

This is a direct copy of the tool result in a shorter form. The model did not guess the date.

### Question 3: copyright line

The agent called both tools in one AI message. The time tool returned 21:32:07 UTC on 09 December 2026. The docs tool returned the `copyright` section at rank 1. The first answer used `site_copyright`, which triggered the correction node. The corrected answer was:

```yaml
copyright: "Your organization name © 2026"
```

Source: `docs/user-guide/configuration.md`.

The correction is visible in `artifacts/traces.json`: the first AI answer, the human correction message, and the final AI answer. The Markdown summary shows only the final answer and the tool calls. That is why the Markdown trace does not show the wrong key even though the JSON does.

### Question 4: greeting

The agent answered directly with a short list of things it can help with. It did not call a tool. The trace has two messages: the human question and the AI answer. This is the control case for the tool policy.

### Question 5: deployment

The agent called `search_mkdocs_docs` with `deploy GitHub Pages`. The top hit was the GitHub Pages section. The answer covered project pages, organization and user pages, the `gh-deploy` command, and a `CNAME` file for a custom domain. It cited `docs/user-guide/deploying-your-docs.md`.

### Question 6: colour mode toggle

The agent called `search_mkdocs_docs` with `colour mode toggle`. The top hit was the `mkdocs` theme section, which contains the `color_mode` and `user_color_mode_toggle` options. The answer correctly named `user_color_mode_toggle` and explained that it adds the toggle menu to the navigation bar.

### Question 7: image

The agent called `search_mkdocs_images` with `color mode toggle menu`. The top image was `docs/img/color_mode_toggle_menu.png` with a cosine score of 0.302. The answer embedded the image with Markdown and described the sun and moon icons.

### Full trace files

- `artifacts/traces.md` is the readable summary with tool calls, arguments, result excerpts, latencies, and final answers.
- `artifacts/traces.json` is the full message record, including the correction round.
- `artifacts/question_results.csv` is the policy table.
- `artifacts/run_manifest.json` records the models, commit, chunk stats, image count, and pass rate.


## 19. Bonus 1: CLIP image search

The image index uses `clip-ViT-B-32` through SentenceTransformers. CLIP has two encoders trained together: an image encoder and a text encoder. An image of a menu and the text "color mode toggle menu" land near each other in the same 512-dimensional space.

The image pipeline:

1. Find files in `docs/img/` with `.png`, `.jpg`, `.jpeg`, or `.webp`.
2. Open each image and convert it to RGB.
3. Encode all images with `normalize_embeddings=True`.
4. Store the vectors in a Chroma collection named `mkdocs_images` with cosine space.
5. Store the filename, source path, and a short caption as metadata.
6. At query time, encode the text with the same CLIP model and search for the nearest vectors.

The image set has 10 PNG screenshots:

| File | Caption |
|---|---|
| `color_mode_toggle_menu.png` | Header menu with the colour/color mode toggle (sun and moon icons) |
| `initial-layout.png` | Initial MkDocs site layout: header, navigation sidebar and content area |
| `mkdocs_theme_dark_mode.png` | The built-in MkDocs theme rendered in dark mode |
| `mkdocs_theme_light_mode.png` | The built-in MkDocs theme rendered in light mode |
| `multipage.png` | Multi-page documentation site with a navigation sidebar listing pages |
| `readthedocs.png` | The Read the Docs theme with its left sidebar and right-hand page outline |
| `screenshot.png` | A rendered MkDocs documentation page screenshot |
| `search.png` | The search box and search results in the MkDocs default theme |
| `site-name.png` | Site name in the header of the default MkDocs theme |
| `win-py-install.png` | Windows Python installer with the Add Python to PATH checkbox highlighted |

The captions are hand-written in `src/images.py`. They serve two purposes. The agent receives a caption with each image hit, which gives the language model a description of an image it cannot see. The caption also adds a text-side anchor for the image. CLIP's text encoder was trained on natural captions, so a short descriptive caption is a better match for a text query than a filename such as `color_mode_toggle_menu.png`.

The scores are lower than the text retrieval scores:

| Query | Top image | Cosine |
|---|---|---:|
| `color mode toggle menu` | `color_mode_toggle_menu.png` | 0.302 |
| `search box and results` | `search.png` | 0.264 |
| `Windows Python installer PATH` | `win-py-install.png` | 0.325 |

A CLIP cosine of 0.30 is a useful ranking signal, not a probability. The top hit was correct in all three probes. The second and third hits are often visually related but not the target. The app shows the actual images so the user can judge.

The index skips `plugin-events.svg` because it is a vector graphic and the model expects raster images. It skips `plugin-events.py` because it is source code. Supporting SVG would require rendering it to PNG first. Supporting code screenshots would require a different corpus.

The image tool is a third tool, separate from `search_mkdocs_docs`. The system prompt says to use it for questions about what a screen or screenshot looks like. The agent can combine it with the docs tool if a question needs both a visual and a configuration fact.

The limitations are the small image set, the coarse captions, and CLIP's lack of OCR. A question about the exact text inside a screenshot may not retrieve the right image. A screenshot question that needs a specific UI detail is also limited by the 512-dimensional representation.

---

## 20. Bonus 2: the Streamlit application

The Streamlit app is `app.py`. It reads the same Chroma directory and calls the same `build_agent` and `run_question` functions as the notebook. The goal is to prove that the system runs as an application, not only as a notebook.

The app flow:

1. `st.set_page_config` sets the title and layout.
2. `get_agent` is decorated with `@st.cache_resource`, so the LangGraph graph and its Ollama client are created once per server process, not on every rerun.
3. `st.session_state.turns` holds the list of traces for the current browser session.
4. The sidebar lists sample questions. Clicking one calls `add_turn` and reruns the app.
5. `st.query_params.get("q")` supports a pre-filled question. The app asks it once, sets `auto_asked`, and reruns. This is what Playwright uses for the screenshot.
6. Each turn renders a user message, an assistant message, a tool-call expander, and a latency caption.
7. The expander shows the tool name, arguments, and the first 2,000 characters of the result.
8. `_image_widgets` parses image paths from `search_mkdocs_images` results and renders the actual images with `st.image`.
9. `st.chat_input` accepts a new question and appends another turn.

The app displays the model, embedding model, Chroma path, and image path in the sidebar. If the Chroma directory is missing, it shows an error instead of failing with a stack trace.

The screenshot was taken on Kaggle by launching Streamlit headless:

```bash
streamlit run app.py \
  --server.headless=true \
  --server.port=8501 \
  --server.fileWatcherType=none \
  --browser.gatherUsageStats=false
```

The health check is `http://127.0.0.1:8501/_stcore/health`. The notebook waits for it, then uses Playwright to open:

```text
http://127.0.0.1:8501/?q=How%20do%20I%20add%20a%20page%20to%20the%20navigation%3F
```

Playwright waits for the text "Tool calls" to appear, waits a few seconds for the answer to settle, and takes a full-page screenshot. The result is `artifacts/app_screenshot.png` and is copied to `docs/app_screenshot.png` for the README.

The first screenshot attempt failed with:

```text
Error: It looks like you are using Playwright Sync API inside the asyncio loop.
Please use the Async API instead.
```

Kaggle's IPython environment already has a running asyncio loop, so the synchronous Playwright API cannot start its own loop. The fix was to use `playwright.async_api` with top-level `await`, which IPython supports. A second attempt failed because the browser was missing system libraries after I removed `playwright install-deps` to save time. The final notebook puts the dependency install back with a 300-second timeout, then launches Chromium with `--no-sandbox`.

The app is not deployed to a public URL. A Streamlit Community Cloud deployment would need the repo, the dependencies, Ollama, and a Chroma index, and Ollama is not available on the free tier. A hosted deployment would need a hosted model and embedding API. The local app and the screenshot demonstrate that the code runs. The README gives the local run command.

The app's spinner text still says "qwen3 plans" from an earlier version. It is cosmetic and does not affect the model selection. The sidebar shows the actual `CHAT_MODEL` value.

---

## 21. Evaluation

The evaluation has two layers: the tool-policy check and the artifact review.

The tool-policy check compares the tools the agent actually called with the tools the question should need. For each sample, `expected_tools` is a list. The trace is marked `expected_tools_called = expected.issubset(called)`. A second flag, `used_only_expected_tools = called.issubset(expected)`, catches a question that calls extra tools it did not need. The final table uses the first flag.

The seven cases:

| Need | Question | Expected | Called | Pass |
|---|---|---|---|---|
| Docs only | How do I add a page to the navigation? | `search_mkdocs_docs` | `search_mkdocs_docs` | yes |
| Time only | What's today's date? | `get_time` | `get_time` | yes |
| Both | Give me the copyright line with the current year | `get_time`, `search_mkdocs_docs` | both | yes |
| No tool | Hi, what can you help me with? | none | none | yes |
| Docs extra | How do I deploy to GitHub Pages? | `search_mkdocs_docs` | `search_mkdocs_docs` | yes |
| Docs extra | Which theme setting enables the colour mode toggle? | `search_mkdocs_docs` | `search_mkdocs_docs` | yes |
| Image | Show me what the color mode toggle menu looks like | `search_mkdocs_images` | `search_mkdocs_images` | yes |

The final `run_manifest.json` records `policy_pass_rate: 1.0`. The question latencies are 14.45, 1.50, 5.03, 1.61, 16.36, 5.48, and 2.71 seconds. The total is 47.14 seconds and the average is 6.73 seconds. These are wall-clock times on the T4 run and include model planning, tool execution, and answer generation.

What the evaluation does not measure:

- Whether every sentence in the answer is correct. The policy check only measures tool use.
- Whether the cited source contains every claim in the answer. The agent sometimes adds official documentation links from memory.
- Retrieval recall on a labeled set. There is no human-labeled query-to-chunk set in this project.
- Robustness to paraphrases, typos, multi-turn follow-ups, or adversarial questions.
- User satisfaction or answer readability.

The evaluation does show that the agent follows the tool policy on the target cases, that retrieval returns the correct section for the copyright question, and that the grounding validator corrects the observed hallucination.

The project went through several measured iterations:

| Iteration | Change | Result |
|---|---|---|
| 1 | Cosine retrieval, qwen3:4b-instruct | 6 of 7 policy checks. The navigation question answered from memory without retrieval. |
| 2 | Hybrid retrieval with heading score | The copyright section moved to rank 1. |
| 3 | qwen2.5:7b-instruct | 7 of 7 policy checks. The copyright answer still used `site_copyright`. |
| 4 | Grounding validator | The copyright answer was corrected to `copyright`. 7 of 7 with a 7-message copyright trace. |
| 5 | Async Playwright and dependency install | The app screenshot was captured successfully. |

The first iteration is the reason the project does not use qwen3:4b as the primary model. The third is the reason the validator exists. The final notebook contains the code and outputs for the final iteration.

For a stronger evaluation, I would build a set of 50 to 100 questions with a human-written answer and a set of gold chunks. I would measure retrieval recall at 4, citation accuracy, answer correctness on a 1 to 5 scale, and the rate of unsupported claims. I would also test multi-turn conversations, because the checkpointer exists but the sample set uses fresh threads.

---

## 22. Reproducibility

The exact environment is the Kaggle notebook. The executed notebook is committed with all outputs. To rebuild on Kaggle:

1. Open the notebook.
2. Enable GPU and internet.
3. Run all cells.

The notebook installs Ollama, pulls the models, clones MkDocs at the recorded commit, builds both Chroma collections, runs the seven questions, launches Streamlit, takes the screenshot, and writes the artifacts.

To run locally:

```bash
git clone https://github.com/creedorbitor/mkdocs-guide-agent.git
cd mkdocs-guide-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama serve
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text

export CHAT_MODEL=qwen2.5:7b-instruct
python scripts/build_index.py
python scripts/run_eval.py
streamlit run app.py
```

`scripts/build_index.py` clones `mkdocs/mkdocs` if the clone is missing, builds the chunk list, embeds it, writes `artifacts/chunks.jsonl` and `artifacts/chunk_stats.json`, and optionally builds the image index. `scripts/run_eval.py` runs the seven questions and writes the trace and retrieval reports.

The configuration can be overridden with environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PROJECT_ROOT` | `/kaggle/working` | Base directory for paths. |
| `MKDOCS_REPO` | `$PROJECT_ROOT/mkdocs` | Location of the MkDocs clone. |
| `ARTIFACTS_DIR` | `$PROJECT_ROOT/artifacts` | Output directory. |
| `CHROMA_DIR` | `$PROJECT_ROOT/chroma` | Persistent Chroma directory. |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server. |
| `CHAT_MODEL` | `qwen3:4b-instruct` | Chat model tag. The final run sets this to qwen2.5. |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model tag. |
| `CLIP_MODEL` | `clip-ViT-B-32` | Image model. |
| `TOP_K` | `4` | Number of chunks returned to the agent. |
| `MAX_CHUNK_CHARS` | `1600` | Chunk size limit. |
| `MIN_CHUNK_CHARS` | `60` | Minimum chunk size. |
| `CHUNK_OVERLAP_CHARS` | `160` | Overlap between split pieces. |

The checked-in `src/config.py` default for `CHAT_MODEL` is `qwen3:4b-instruct`. The notebook overrides it before importing the module. The final artifacts and the README use qwen2.5. This is the one place where the source default and the executed configuration differ, and it is deliberate: the notebook keeps the lab model as a fallback while the run uses the model that followed the tool policy.

The corpus commit is recorded in `src/config.py` as `MKDOCS_COMMIT` and in the manifest. The clone command is shallow, so the commit hash is the stable identifier. If the upstream repository force-pushes or removes the commit, the clone will need a different snapshot.

The artifacts are committed so the results can be inspected without rerunning the notebook. The Chroma directory is not committed because it is derived data and because its binary files are less useful than the JSONL chunks and the retrieval reports.

---

## 23. Limitations and risks

The corpus is the MkDocs user guide at one commit. It covers the core product, not third-party plugins or the developer guide. A question outside that scope will either get a nearby answer or a refusal.

The chunker is heading-based. It can split a long table or a code block at a poor boundary. The maximum chunk size is a character count, not a token count. The 1,600-character limit is tuned for English prose and this corpus.

The hybrid reranker uses hand-set weights. It fixed the observed copyright failure, but it has not been validated on a large labeled set. A different corpus or query style could need different weights. The heading score depends on the query sharing words with the heading, so a paraphrased query may not benefit.

The retrieval scores are not calibrated probabilities. A 0.8 hybrid score is a ranking score, not a confidence estimate. The agent is not told to threshold on a particular score; it reads the text and decides.

The chat model is a 7B model. It can follow the tool policy and the grounding rules on this sample, but it can still make mistakes. The grounding validator catches invented configuration keys, not false prose, wrong numbers, or wrong citations. The model sometimes adds official MkDocs links that were not in the retrieved text; those links are usually correct, but they are not evidence from the tool result.

The prompt and tool results are not a complete defense against prompt injection. The corpus is official documentation, so the risk is low. If the system indexed user-supplied pages, a page could contain text that looks like a system instruction. The tool output would need to be clearly delimited and the prompt would need to say that retrieved text is data, not instructions.

The Streamlit app has no authentication, no rate limiting, and no public deployment. It is a demo. A production deployment would need a hosted model, a hosted embedding service, and a vector database that can handle concurrent users.

The CLIP image search is limited to 10 screenshots and 512-dimensional embeddings. It is good for "what does this menu look like?" questions and weak for reading small text inside an image.

The evaluation covers seven questions. It does not cover multi-turn conversations, ambiguous questions, or adversarial inputs. The checkpointer supports multi-turn state, but the sample set deliberately uses fresh threads so each trace is independent.

---

## 24. Decision log

| Decision | Alternatives considered | Choice | Evidence and reason |
|---|---|---|---|
| Compute environment | Local machine, Colab, Kaggle, hosted VM | Kaggle GPU | Local machine has 6.4 GB RAM and no Ollama. Kaggle provides a T4, 20 GB disk, and internet. The user asked for Kaggle. |
| Chat runtime | Hosted API, llama.cpp, Ollama | Ollama | Ollama installs from one release, serves chat and embeddings, and has a simple HTTP API. No API keys. |
| Chat model | qwen3:4b, qwen2.5:7b, larger hosted models | qwen2.5:7b-instruct | qwen3:4b skipped retrieval on the navigation question. qwen2.5 passed 7 of 7. |
| Embedding model | nomic-embed-text, mxbai-embed-large, hosted | nomic-embed-text | Local, 768 dimensions, trained for retrieval, recommended task prefixes. |
| Vector database | FAISS, Chroma, pgvector, hosted | Chroma | Persistent, embedded, metadata support, cosine distance, no server. |
| Distance metric | Cosine, dot, Euclidean | Cosine | Direction captures meaning; vector length is not meaningful here. Chroma supports it directly. |
| Chunking | Fixed windows, sentence windows, heading sections | Heading sections with breadcrumbs | The corpus is organized by heading, and a section holds a complete answer plus its example. |
| Chunk size | 512 tokens, 1,000 chars, 1,600 chars | 1,600 chars | Holds a config option and its example; fits the model window; average chunk is 896 chars. |
| Cleaning | Raw Markdown, full parser, regex | Regex rules with code preserved | Removes URL and markup noise while keeping YAML and commands. Easier to audit for this corpus. |
| Retrieval | Cosine only, BM25 only, hybrid | Hybrid cosine, lexical, heading | Cosine alone put copyright outside the top 24. The heading boost moved it to rank 1. |
| Agent framework | Plain loop, LangChain agent, LangGraph | LangGraph | Explicit state, conditional edges, tool loop, checkpointer, and a graph picture. |
| Tool policy | Always retrieve, classifier router, LLM decides | LLM decides with a system prompt | The agent can skip retrieval for greetings and time questions. The sample set shows the policy works. |
| Grounding | Prompt only, validator, constrained decoding | Validator with one retry | The model invented `site_copyright` despite the prompt. The validator corrected it. |
| Image search | Caption search, CLIP, multimodal LLM | CLIP with captions | CLIP gives text-to-image search; captions give the agent a description. |
| UI | Notebook only, Gradio, Streamlit, FastAPI | Streamlit | Fast to build, session state, chat UI, image rendering, easy to screenshot. |
| Screenshot method | Manual, Selenium, Playwright sync, Playwright async | Playwright async | Kaggle runs an asyncio loop, so the sync API fails. The async API works with top-level await. |

---

## 25. FAQ

### Why not put the whole user guide in the prompt?

The user guide is about 2,700 lines and roughly 100,000 characters. It would consume most of the 8,192-token context and leave little room for the conversation. Retrieval selects four sections, which is enough for the sample questions and keeps the prompt bounded. A larger context model would change the tradeoff, but retrieval also gives source citations and keeps the prompt focused.

### Why not use a fixed-size chunk?

Fixed windows cut across headings and configuration options. A window could contain the end of one option and the start of another, and the embedding would mix them. Heading sections keep each option with its explanation and YAML example. The corpus is structured enough that this is the better default.

### Why 1,600 characters and 160 overlap?

1,600 characters is roughly 300 to 400 English tokens. That is large enough for a config option, its default, and a short example, and small enough to be specific. The overlap preserves a sentence or code line at the split boundary. The average chunk is 896 characters, so most chunks never hit the limit.

### Why not use token counts?

The embedding model and the chat model use tokenizers, and character counts are an approximation. For this corpus, the approximation is stable: English prose and short YAML. A production system would use the tokenizer and a token budget. The current code is simpler and the observed maximum is 1,639 characters.

### Why does the breadcrumb repeat the heading?

The heading is part of the chunk text, and the breadcrumb gives the parent context. A small section such as `### copyright` would otherwise be ambiguous. The duplication is a few words and it helps the embedding and the reader. The chunker drops consecutive duplicate names when the H2 and H3 have the same title.

### Why cosine instead of Euclidean?

Embeddings encode meaning in direction. The length of the vector can vary with the amount of text or the model's normalization. Cosine compares direction and ignores length. Euclidean compares the absolute position, which is not the property we care about. Dot product is related to cosine but is affected by vector length unless the vectors are normalized.

### Why Chroma instead of FAISS?

FAISS is a fast similarity search library. It does not store documents, metadata, or persistence by itself. Chroma gives all three in one embedded database. For 98 chunks, the performance difference is irrelevant. For a very large corpus, FAISS or a dedicated vector database might be faster or more scalable.

### Why not pgvector?

pgvector needs a Postgres server. That is more infrastructure than this project needs. Postgres is a good choice if the application already uses it and needs transactions, joins, or multi-tenant access. This project runs in one notebook and one local app.

### Why the hybrid reranker if the vector DB already uses cosine?

Cosine alone missed a short, exact identifier. The hybrid adds lexical and heading signals that dense embeddings are weak at. The base metric is still cosine; the hybrid is a reranking layer on top of the cosine candidates.

### Is this still RAG if there is a reranker?

Yes. Retrieval-Augmented Generation covers the retrieve-then-generate pattern. The reranker changes the order of the retrieved chunks before they go into the prompt. It does not change the fact that the answer is conditioned on retrieved text.

### Why qwen2.5 instead of qwen3?

qwen3:4b-instruct answered a docs question without calling the retrieval tool. It cited a file it had not read. qwen2.5:7b-instruct called the right tool on all seven questions. The model choice is based on the tool-policy result, not on a general benchmark.

### Why not a larger model?

A larger model would likely improve instruction following and answer quality. It would also increase memory, latency, and cost. The 7B model with a clear prompt and a small validator met the requirements. A production system could evaluate a larger model against the same trace set.

### Why temperature 0?

The task is factual and the tool policy is explicit. A deterministic setting reduces variation between runs and makes traces easier to compare. Temperature 0 does not guarantee identical output across hardware or model versions, but it removes one source of randomness.

### Why `num_predict=512`?

It caps a single answer. Without a cap, a confused model could generate a long answer and slow the run. The sample answers are short, and 512 tokens is enough for a YAML snippet and a few paragraphs.

### How does the agent decide when to call a tool?

The system prompt states the policy, and the model chooses. It sees the tool descriptions and the conversation. The model emits a tool call as a structured message. If it answers without a tool, the graph goes to the grounding check or to the end. The evaluation shows whether the choice matched the expected policy.

### What happens if the model calls the wrong tool?

The tool result comes back, and the model can decide to call another tool or answer. If it answers a docs question without retrieving, the policy check fails in the evaluation, but the graph does not force a retrieval. A future version could add a policy gate that requires a docs tool for docs questions.

### What happens if retrieval returns nothing?

The tool returns "No matching MkDocs documentation sections were found." The model is instructed to say that the context does not contain the answer. The grounding validator does not run if there are no tool messages.

### How are timezones handled?

The `get_time` tool accepts `local` or an IANA name such as `Europe/London`. It uses Python's `zoneinfo`, which reads the system tz database. An invalid name returns an error string with an example. Daylight saving time is handled by the tz database for the current date.

### How does the grounding validator work?

It extracts YAML-like keys and backticked identifiers from the answer, lowercases the tool results, and checks whether each identifier appears in the retrieved text. If a key is missing, the `correct` node sends a correction message and the agent rewrites the answer once. The validator only runs when a docs tool was used.

### Does the validator guarantee correctness?

No. It checks identifiers, not prose. A false statement that uses only known identifiers can pass. A correct statement that uses a synonym for an identifier can fail. It is a targeted guard for the observed `site_copyright` failure.

### What about prompt injection in the docs?

The corpus is the official MkDocs user guide, so the risk is low. The tool results are text from that corpus. The system prompt says to use the facts, and a future version should delimit tool output and state that retrieved text is data, not instructions. A hostile corpus would need a stronger defense.

### Why CLIP for images?

CLIP puts text and images in the same space, so a text question can retrieve a screenshot. The alternative is to caption every image with a vision model and use text embeddings. That would add another model and a captioning step. CLIP is a direct fit for the bonus.

### Why are the CLIP scores so low?

CLIP similarity scores are not calibrated like text embedding scores. A score around 0.30 can be a good match because the model was trained on a contrastive objective, not on a probability scale. The ranking matters more than the absolute value.

### Why Streamlit?

Streamlit provides a chat interface, session state, image rendering, and a sidebar with little code. The app is a demo, and Streamlit is a good fit for a single-process local demo. A production app would need authentication, rate limiting, and a hosted inference stack.

### Is the Streamlit app publicly deployed?

No. The app runs locally or on Kaggle. A public deployment would need a hosted model and embedding service because the free hosting environments do not provide Ollama or a GPU. The screenshot proves the app ran against the real index and model.

### Why does the notebook need internet?

It clones the MkDocs repository, downloads the Ollama binary, pulls the models, and downloads the CLIP weights from Hugging Face. After those steps, the agent runs locally. The notebook is not calling a hosted chat API for the answers.

### Can I run this without a GPU?

Yes, but it is slower. The CPU run took about 34 minutes for the full pipeline, compared with about 11 minutes on the T4. The 7B model is usable on CPU for a small number of questions, and the embedding model is fast on CPU. A GPU shortens the model load and generation time.

### What is the difference between the notebook and the source files?

The notebook writes the source files with `%%writefile` cells, imports them, and runs the pipeline. The repository contains the same source files plus the scripts and the artifacts. The notebook is the record of the run. The source files are the reusable implementation.

### How do I add a new tool?

Write a Python function with `@tool`, give it a clear docstring and typed arguments, add it to `TOOLS`, and rebuild the agent. The model sees the new tool schema automatically. If the tool needs a new graph path or a new validation rule, add it to the graph and the prompt.

### How do I add a new document set?

Point `USER_GUIDE_DIR` or `MKDOCS_REPO` at the new corpus, adjust the chunker if the heading structure differs, and rebuild the index. The rest of the pipeline is corpus-agnostic. The prompt and the tool description should change to describe the new domain.

### How would this scale to 100,000 chunks?

The current reranker processes all 98 chunks. At 100,000 chunks, querying all of them and reranking in Python would be too slow. The design would need a candidate union: vector top N plus a BM25 top N, then a cross-encoder or a learned reranker, then the top four. Chroma or another vector database would handle the first stage. The hybrid weights would be tuned on a labeled set.

### What is the cost per question?

There is no per-token API cost. The cost is compute: a Kaggle GPU session or a local machine. The final run used about 47 seconds of question time plus the one-time model load, index build, and image index. The notebook's GPU quota usage is visible in the Kaggle account.

### What is the most fragile part?

The tool policy. A small model can skip retrieval or call the wrong tool. The grounding validator covers one class of answer error but not the decision to retrieve. A policy gate or a larger model would make the tool use more reliable.

### What would you change first?

Add a labeled evaluation set for retrieval and answer correctness. Then add a policy gate or a stronger model for tool selection. Then replace the hand-tuned hybrid weights with a tuned reranker. The UI and the image index are secondary.

---

## 26. Glossary

| Term | Meaning |
|---|---|
| Agent | A model plus a loop that can call tools and use their results. |
| Chunk | A piece of a document that gets its own embedding. |
| CLIP | A model that maps text and images into one vector space. |
| Cosine distance | `1 - cosine similarity`; smaller means closer. |
| Cosine similarity | The cosine of the angle between two vectors; 1 means same direction. |
| Checkpointer | A LangGraph component that saves conversation state per thread. |
| Chroma | An embedded vector database used here. |
| Embedding | A vector representation of text or an image. |
| HNSW | A graph-based approximate nearest-neighbor index. |
| IDF | Inverse document frequency; a weight that favors rare terms. |
| LangGraph | A framework for building stateful agent graphs. |
| MessagesState | A LangGraph state with a list of messages and an add reducer. |
| Ollama | A local model server used for chat and embeddings. |
| RAG | Retrieval-Augmented Generation. |
| ReAct | A loop of reasoning, acting with a tool, and observing the result. |
| Reranker | A second scoring step that reorders retrieved candidates. |
| StateGraph | A LangGraph graph whose nodes read and write a shared state. |
| Tool | A function exposed to a model with a name, description, and schema. |
| ToolNode | A LangGraph node that executes tool calls. |
| Top k | The number of retrieved items passed to the model. |
| `zoneinfo` | Python's IANA timezone database interface. |

---

## 27. Where each deliverable lives

| Deliverable | Where |
|---|---|
| 1. Chunking method and why | Section 7, `src/chunking.py`, `artifacts/chunk_stats.json`, `artifacts/chunks.jsonl` |
| 2. Cleaning rules and why | Section 6, `src/cleaning.py`, `artifacts/cleaning_example.md` |
| 3. Embedding model | Section 8, `src/embeddings.py`, `artifacts/run_manifest.json` |
| 4. Vector database and metric | Section 9, `src/index.py`, `artifacts/run_manifest.json` |
| 5. Sample questions and retrieved context | Section 11, `artifacts/retrieval_samples.md`, `artifacts/retrieval_samples.json` |
| 6. Agent and graph picture | Section 13, `src/agent.py`, `artifacts/graph.png`, `artifacts/graph.mmd` |
| 7. Traces with tools, arguments, answers | Section 18, `artifacts/traces.md`, `artifacts/traces.json` |
| Bonus 1. CLIP image index | Section 19, `src/images.py`, `artifacts/image_probes.json` |
| Bonus 2. Running application | Section 20, `app.py`, `artifacts/app_screenshot.png` |
| Submission repo | <https://github.com/creedorbitor/mkdocs-guide-agent> |
| Executed notebook | `notebooks/mkdocs_guide_agent.ipynb` |

---

## 28. Verification appendix

The checks below were run against the repository after the final Kaggle run. The artifact commit at the time of the checks was `116a837070354c7e762a009aff45fe2735d47213`.

### Python syntax

```text
$ python3 -m py_compile src/*.py scripts/*.py app.py
py_compile: OK
```

### Artifact consistency

```text
$ python3 - <<'PY'
... load the JSON and CSV artifacts ...
PY
manifest policy_pass_rate: 1.0
questions: 7 | all policy_ok: True
traces: 7 | with final answer: 7
trace message counts: [4, 4, 7, 2, 4, 4, 4]
retrieval ids: 7 | with hits: 6
chunk stats: {'n_chunks': 98, 'n_pages': 7, 'avg_chars': 896.3, 'min_chars': 143, 'max_chars': 1639, 'median_chars': 983, 'with_code': 69}
chunks.jsonl lines: 98
image probe query groups: 3
notebook cells: 44 | cells with outputs: 31 | output objects: 60
```

The image probe artifact has three query groups, not three images. The manifest records `n_images: 10`, which matches the 10 PNG files in `docs/img/`.

### Repository status

```text
$ git log -1 --format='%H%n%ad%n%s' --date=iso
116a837070354c7e762a009aff45fe2735d47213
2026-12-10 01:39:45 +0200
README: use the public clone URL
```

The working tree was clean before the report was added. The report is a new commit on top of the artifact commit.

### Link check

The README links to its local files, the graph, the app screenshot, and the image. A regex check over the Markdown found no missing local targets. The only matches skipped were code examples (`url`, `path`, and `../img/search.png`) that are not links to repository files.

### Notebook outputs

The executed notebook has 44 cells, of which 31 have outputs (60 output objects). Its stdout includes:

```text
Policy pass rate: 100%
```

The executed notebook contains the final copyright answer:

```yaml
copyright: "Your organization name © 2026"
```

The notebook also contains the graph rendering, the retrieval tables, the image probes, the Streamlit health check, and the screenshot output.

### Repo availability

At the time of the checks:

```text
repo: 200
notebook raw: 200
graph: 200
```

The public repository and the raw files were reachable.

---

## 29. What I would improve next

The first improvement is a labeled evaluation set. Seven questions prove the happy path, not the general quality. A set of 50 to 100 MkDocs questions with gold answers and gold chunks would let me measure retrieval recall, answer correctness, citation accuracy, and the rate of unsupported claims. The tool-policy check would remain, but it would be one metric among several.

The second is a policy gate for retrieval. The agent's decision to call `search_mkdocs_docs` is the most fragile part of the system. A small rule-based gate could require a docs tool for questions that mention MkDocs concepts, with the model still choosing the query. A larger model is another option. The gate is cheaper and easier to test.

The third is a better reranker. The hybrid weights are hand-set and the heading score is simple. A cross-encoder trained on query-chunk pairs, or a tuned BM25 plus dense fusion, would likely improve ranking on a larger corpus. The current design is adequate for 98 chunks and one known failure, but it is not the final word.

The fourth is token-aware chunking. The character limit works for this corpus, but a tokenizer-based budget would be more portable. The chunker could also protect tables and code fences from being split, and it could merge tiny sibling sections when the merge improves retrieval.

The fifth is a stronger grounding layer. The current validator checks identifiers. A claim-level verifier could check every factual sentence against the retrieved text, and a structured output schema could force the model to separate the answer, the source, and the confidence. That would cost another model call or a more constrained decoder.

The sixth is deployment. The Streamlit app runs locally. A public version would need a hosted model, a hosted embedding service, a vector database with concurrent access, authentication, rate limiting, and logging. The notebook is a reproducible demo, not a production service.

The seventh is corpus expansion. The user guide is a good start. The developer guide, the plugin catalog, and versioned docs would make the agent useful for a wider set of questions. Each addition would need its own chunking and retrieval evaluation.

---

## 30. Closing summary

The system is small enough to inspect and complete enough to demonstrate the full pattern. It turns Markdown into cleaned sections, embeds them with a local retrieval model, stores them in Chroma with cosine distance, reranks the candidates with lexical and heading signals, and exposes retrieval as a tool to a LangGraph agent. The agent decides when to retrieve, when to read the clock, and when to search images. A grounding validator catches a specific hallucination that the prompt alone did not stop.

The final run passed all seven tool-policy checks. The copyright answer used the current year from `get_time` and the `copyright` key from the retrieved section. The full trace, including the correction round, is in `artifacts/traces.json`. The graph, the screenshot, the retrieval contexts, and the executed notebook are all in the repository.

The report is long because the system has several layers, and each layer has a reason. The reasons are backed by the artifacts: chunk counts, retrieval scores, tool calls, message counts, latencies, and the final answers. A reader can follow the same path from a Markdown file to a Chroma vector to a tool result to a grounded answer, and can rerun the notebook to reproduce it.
