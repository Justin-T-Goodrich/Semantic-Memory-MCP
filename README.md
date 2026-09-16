# Semantic Memory MCP

> A local-first, semantically-searchable long-term memory for any MCP-compatible LLM client.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-compatible-purple.svg)](https://modelcontextprotocol.io)

A lightweight [Model Context Protocol](https://modelcontextprotocol.io) server that gives Claude Code, Claude Desktop, Cursor, or any other MCP-compatible client a **persistent, semantically-searchable long-term memory** — so the model can remember your preferences, your project architecture, and the hard-won answers from past conversations.

Everything runs on your machine. Embeddings are generated locally with [`sentence-transformers`](https://www.sbert.net/), stored in SQLite with [`sqlite-vec`](https://github.com/asg017/sqlite-vec) for fast cosine-similarity search. **No API keys. No cloud. No data ever leaves your computer.**

---

## Why?

LLMs forget everything between conversations. The usual workarounds — re-pasting a system prompt, maintaining a `CLAUDE.md`, attaching files — only cover *static* context. They don't help when:

- You explained a non-obvious project convention three weeks ago and don't want to explain it again
- You want the assistant to remember *why* a past decision was made, not just what code resulted
- You spent tokens debugging something obscure and want that solution to be free next time

This server gives the model a **searchable scratchpad that survives across sessions**. Combined with a one-line system prompt instructing the model to query memory before answering and store useful findings as it goes, you get a steadily-improving collaborator instead of a goldfish.

---

## Features

- 🔒 **Local-first** — fully offline. No external API calls, no telemetry.
- 🧠 **Semantic search** — natural-language queries find *conceptually* similar memories, not just keyword matches.
- 🏷️ **Tags + filtering** — tag-scoped semantic search, plus chronological listing filtered by tag.
- 🪶 **Tiny footprint** — one Python file, one SQLite database, and the embedding model's cache (~90 MB for the default MiniLM model).
- 🔧 **Six tools** — `store`, `query`, `list`, `get`, `delete`, `update_tags`.
- 🤖 **Drop-in MCP** — works with Claude Code, Claude Desktop, Cursor, and any other MCP client over stdio.

---

## Quickstart

```bash
git clone https://github.com/Justin-T-Goodrich/Semantic-Memory-MCP.git
cd Semantic-Memory-MCP

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first launch downloads the embedding model (~80 MB, cached afterwards in `~/.cache/huggingface/`).

Then wire it up to your client (see [Connecting to a client](#connecting-to-a-client)).

---

## Connecting to a client

### Claude Code

Register the server with the CLI, using the venv's Python so the dependencies resolve:

```bash
claude mcp add semantic_memory --scope user \
  -e SEMANTIC_MEMORY_DB=/absolute/path/to/data/semantic_memory.db \
  -- /absolute/path/to/Semantic-Memory-MCP/.venv/bin/python3 \
     /absolute/path/to/Semantic-Memory-MCP/server.py
```

Run `/mcp` to verify the server connected — you should see six `memory_*` tools.

### Claude Desktop

Same shape, in `claude_desktop_config.json`:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

Restart Claude Desktop after editing.

### Cursor / other MCP clients

This server speaks standard stdio MCP. Point any compatible client at `python3 server.py` (using the venv's Python) and the same six tools become available.

---

## Configuration

Two environment variables, both optional:

| Variable                | Default                                    | Description                                                                                                              |
| ----------------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| `SEMANTIC_MEMORY_DB`    | `<repo>/data/semantic_memory.db`           | SQLite database path. Created on first run; parent directory auto-created.                                               |
| `SEMANTIC_MEMORY_MODEL` | `sentence-transformers/all-MiniLM-L6-v2`   | Any HuggingFace sentence-transformer with **384-dim** output. To use a different dimension, also edit `EMBEDDING_DIM` in `server.py`. |

---

## Tools

All tools return JSON strings.

### `memory_store`
Encodes the content and persists it for future semantic retrieval.

| Param     | Type           | Required | Description                                              |
| --------- | -------------- | -------- | -------------------------------------------------------- |
| `content` | `str`          | yes      | The memory text (1–10 000 chars).                        |
| `tags`    | `list[str]`    | no       | Categorisation tags (lower-cased and stripped on input). |

**Returns:** `{ success: true, memory: { id, content, created_at, tags } }`

### `memory_query`
Natural-language semantic search. Returns top-K most similar memories with cosine similarity scores in `[0, 1]`.

| Param         | Type     | Required | Description                                                       |
| ------------- | -------- | -------- | ----------------------------------------------------------------- |
| `query`       | `str`    | yes      | Natural-language query (1–1 000 chars).                           |
| `top_k`       | `int`    | no       | Number of results (default 5, max 50).                            |
| `tag_filter`  | `str`    | no       | Restrict results to memories with a matching tag (case-insensitive substring). See [Limitations](#limitations). |

**Returns:** `{ query, count, results: [{ id, content, created_at, tags, similarity }] }`

### `memory_list`
List memories chronologically (newest first), with optional tag filter and pagination.

| Param    | Type   | Required | Description                                       |
| -------- | ------ | -------- | ------------------------------------------------- |
| `tag`    | `str`  | no       | Substring-match (case-insensitive) on tag list.   |
| `limit`  | `int`  | no       | Page size (default 50, max 200).                  |
| `offset` | `int`  | no       | Pagination offset (default 0).                    |

**Returns:** `{ total, count, offset, has_more, memories: [...] }`

### `memory_get`
Fetch a single memory by ID.

### `memory_delete`
Delete a memory and its embedding by ID.

### `memory_update_tags`
Replace the tag list on an existing memory.

---

## Example: end-to-end

```jsonc
// Assistant calls memory_store
{
  "content": "Project uses pnpm, not npm — npm i breaks the workspace symlinks.",
  "tags": ["preference", "tooling", "monorepo"]
}
// → { "success": true, "memory": { "id": 42, ... } }

// Three weeks later, in a new conversation:
{
  "query": "what package manager should I use?"
}
// → returns memory id=42, ranked by cosine similarity
```

---

## Tips for getting the most out of it

The memory system shines when the assistant has clear instructions about **when to query** and **what to store**. A short paragraph in `CLAUDE.md` (or your client's equivalent) is usually enough:

> You have access to a semantic memory MCP server. **Before starting any task,** query memory for relevant context — past decisions, user preferences, project conventions. **Commit to memory often:** anything that took non-trivial effort to discover, anything you wouldn't want to re-derive next session.

### Auto-injecting memories with a `UserPromptSubmit` hook

In Claude Code, you can take this further with a `UserPromptSubmit` hook that runs a query automatically on every turn and injects the top results as context — so the model never has to remember to ask. This is **not** included in the repo; it's a pattern you'd add yourself. A sketch:

```python
# ~/.claude/hooks/memory_inject.py
# 1. Read the user's last few messages from the transcript path supplied by the hook
# 2. Run memory_query against the local DB (use the same model + dim as the server)
# 3. Print an <auto-memory>...</auto-memory> block to stdout — Claude Code prepends it to the prompt
```

This pattern turns the memory from "tool the model can use" into "context the model always has."

---

## How it works

1. **Encoding.** On `memory_store`, the content is passed through `sentence-transformers` and L2-normalised into a 384-dim float vector.
2. **Storage.** Metadata (id, content, created_at, tags) goes into the `memories` table; the embedding goes into a [`vec0`](https://github.com/asg017/sqlite-vec) virtual table, keyed by the same rowid.
3. **Retrieval.** On `memory_query`, the query is encoded the same way and `sqlite-vec` returns the K nearest neighbours by L2 distance. For unit-normalised vectors, `cos_sim = 1 − d²/2`, which is reported as a clamped `[0, 1]` score — `1.0` is identical, `0.0` is orthogonal/opposite.
4. **Tag filter.** When `tag_filter` is set, the server collects the ids whose tag JSON matches the substring, runs KNN with `k = top_k × 10`, then intersects the two sets in Python and truncates to `top_k`. The widened pool is a workaround for `vec0`, which requires `k` as a `WHERE` predicate and so cannot be pre-filtered by an arbitrary `JOIN` condition.

---

## Schema

```sql
-- Metadata
CREATE TABLE memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    content    TEXT    NOT NULL,
    created_at TEXT    NOT NULL,   -- ISO 8601 UTC
    tags       TEXT    NOT NULL DEFAULT '[]'  -- JSON array
);

-- Vectors (rowid = memories.id)
CREATE VIRTUAL TABLE memory_embeddings USING vec0(embedding float[384]);
```

---

## Limitations

Worth knowing before you rely on this:

- **Tag-filtered queries are best-effort.** Because the tag intersection happens *after* KNN (see [How it works](#how-it-works)), a tagged memory that doesn't rank in the global top `top_k × 10` by similarity won't be returned, even though it matches the tag. With a large database and a rare tag, use `memory_list(tag=...)` instead, which queries the metadata table directly and is exact.
- **KNN is a linear scan.** `sqlite-vec` `vec0` compares the query against every stored vector; there is no ANN index. This is entirely fine for the thousands-of-memories scale this is built for, and query cost grows linearly beyond that. No benchmarks are published here — measure it on your own data if it matters.
- **Tag matching is substring-based, not exact.** `LOWER(tags) LIKE '%x%'` is matched against the raw tags JSON, so the tag `ui` also matches `build` and `guide`. Choose distinctive tag names.
- **Single-writer, single-process.** One SQLite connection is shared across threads (`check_same_thread=False`) behind a single lock. Fine for one MCP client over stdio; not a concurrent multi-client server.
- **The embedding dimension is fixed at 384** to match the `vec0` table. Swapping `SEMANTIC_MEMORY_MODEL` for a model of a different width requires changing `EMBEDDING_DIM` and rebuilding the database — existing vectors are not migrated.
- **No update-content tool.** You can replace tags (`memory_update_tags`) or delete, but editing a memory's text means deleting it and storing the new version, which re-encodes it and assigns a new id.

---

## Roadmap

- [ ] Optional time-decay weighting for query results
- [ ] Bulk import / export (JSON-lines)
- [ ] Per-tag namespaces (separate memory pools)
- [ ] Pluggable embedding backends (OpenAI, Cohere, local Ollama)

PRs welcome.

---

## License

MIT — see [LICENSE](LICENSE).
