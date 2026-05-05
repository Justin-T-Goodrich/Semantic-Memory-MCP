#!/usr/bin/env python3
"""
Semantic Memory MCP Server

Stores and retrieves memories using natural language queries.
Uses SQLite with sqlite-vec for cosine similarity search and
HuggingFace sentence-transformers for semantic encoding.

Schema:
  memories(id, content, created_at, tags)
  memory_embeddings vec0(embedding float[384])  ← rowid matches memories.id
"""

import json
import os
import sqlite3
import struct
import threading
from datetime import datetime, timezone
from typing import List, Optional

import sqlite_vec
from pydantic import BaseModel, Field, ConfigDict, field_validator
from sentence_transformers import SentenceTransformer
from mcp.server.fastmcp import FastMCP

# ── Constants ─────────────────────────────────────────────────────────────────

_SERVER_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.environ.get(
    "SEMANTIC_MEMORY_DB",
    os.path.join(_SERVER_DIR, "data", "semantic_memory.db"),
)
MODEL_NAME = os.environ.get(
    "SEMANTIC_MEMORY_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
EMBEDDING_DIM  = 384
DEFAULT_TOP_K  = 5
MAX_TOP_K      = 50

# ── Initialisation ────────────────────────────────────────────────────────────

print(f"[semantic-memory] Loading model: {MODEL_NAME}", flush=True)
_model: SentenceTransformer = SentenceTransformer(MODEL_NAME)
print("[semantic-memory] Model ready.", flush=True)


def _init_db(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            content    TEXT    NOT NULL,
            created_at TEXT    NOT NULL,
            tags       TEXT    NOT NULL DEFAULT '[]'
        )
    """)
    db.execute(f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS memory_embeddings
        USING vec0(embedding float[{EMBEDDING_DIM}])
    """)
    db.commit()
    return db


_db: sqlite3.Connection = _init_db(DB_PATH)
_db_lock = threading.Lock()

# ── MCP Server ────────────────────────────────────────────────────────────────

mcp = FastMCP("semantic_memory_mcp")

# ── Helpers ───────────────────────────────────────────────────────────────────

def _encode(text: str) -> list:
    """Encode text → normalised float32 embedding."""
    return _model.encode(text, normalize_embeddings=True).tolist()


def _serialize(vector: list) -> bytes:
    """Pack float list into little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"{len(vector)}f", *vector)


def _cosine_sim(l2_distance: float) -> float:
    """
    Convert sqlite-vec L2 distance to cosine similarity.
    For unit-normalised vectors:  cos_sim = 1 - d_L2² / 2
    Clamped to [0, 1].
    """
    return round(max(0.0, 1.0 - (l2_distance ** 2) / 2), 4)


def _row_to_dict(row: sqlite3.Row, similarity: Optional[float] = None) -> dict:
    d = {
        "id":         row["id"],
        "content":    row["content"],
        "created_at": row["created_at"],
        "tags":       json.loads(row["tags"]),
    }
    if similarity is not None:
        d["similarity"] = similarity
    return d

# ── Pydantic Input Models ─────────────────────────────────────────────────────

class StoreMemoryInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    content: str = Field(
        ...,
        description="The memory text to store (e.g. 'User prefers dark mode')",
        min_length=1,
        max_length=10_000,
    )
    tags: Optional[List[str]] = Field(
        default_factory=list,
        description="Optional categorisation tags (e.g. ['preference', 'ui'])",
    )

    @field_validator("tags", mode="before")
    @classmethod
    def clean_tags(cls, v):
        if v is None:
            return []
        return [t.strip().lower() for t in v if t.strip()]


class QueryMemoryInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    query: str = Field(
        ...,
        description="Natural language query (e.g. 'what do I know about the X project?')",
        min_length=1,
        max_length=1_000,
    )
    top_k: Optional[int] = Field(
        default=DEFAULT_TOP_K,
        description=f"Number of results to return (default {DEFAULT_TOP_K}, max {MAX_TOP_K})",
        ge=1,
        le=MAX_TOP_K,
    )
    tag_filter: Optional[str] = Field(
        default=None,
        description="Optional tag to pre-filter results before vector search",
    )


class ListMemoriesInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    tag: Optional[str] = Field(
        default=None,
        description="Filter by tag (case-insensitive substring match)",
    )
    limit: Optional[int] = Field(default=50, description="Max results (1-200)", ge=1, le=200)
    offset: Optional[int] = Field(default=0, description="Pagination offset", ge=0)


class DeleteMemoryInput(BaseModel):
    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    id: int = Field(..., description="Memory ID to delete", gt=0)


class GetMemoryInput(BaseModel):
    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    id: int = Field(..., description="Memory ID to retrieve", gt=0)


class UpdateTagsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    id: int = Field(..., description="Memory ID to update", gt=0)
    tags: List[str] = Field(..., description="New tag list (replaces existing tags)")

    @field_validator("tags", mode="before")
    @classmethod
    def clean_tags(cls, v):
        return [t.strip().lower() for t in v if t.strip()]

# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool(
    name="memory_store",
    annotations={
        "title": "Store a Memory",
        "readOnlyHint":   False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint":  False,
    },
)
async def memory_store(params: StoreMemoryInput) -> str:
    """Store a new memory with semantic vector encoding.

    Encodes the content using a sentence-transformer model and persists it in
    SQLite with sqlite-vec for later semantic retrieval.

    Args:
        params (StoreMemoryInput):
            - content (str): Memory text (1-10 000 chars)
            - tags (Optional[List[str]]): Categorisation tags

    Returns:
        str: JSON — { success, memory: { id, content, created_at, tags } }

    Examples:
        - Store a preference: content="Prefers dark mode", tags=["preference"]
        - Store a note: content="Follow up with Alice on contract", tags=["work","todo"]
    """
    try:
        embedding  = _encode(params.content)
        created_at = datetime.now(timezone.utc).isoformat()
        tags_json  = json.dumps(params.tags or [])

        with _db_lock:
            cursor = _db.execute(
                "INSERT INTO memories (content, created_at, tags) VALUES (?, ?, ?)",
                (params.content, created_at, tags_json),
            )
            memory_id = cursor.lastrowid
            _db.execute(
                "INSERT INTO memory_embeddings (rowid, embedding) VALUES (?, ?)",
                (memory_id, _serialize(embedding)),
            )
            _db.commit()

        return json.dumps({
            "success": True,
            "memory": {
                "id":         memory_id,
                "content":    params.content,
                "created_at": created_at,
                "tags":       params.tags or [],
            },
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Failed to store memory: {e}"})


@mcp.tool(
    name="memory_query",
    annotations={
        "title": "Query Memories Semantically",
        "readOnlyHint":   True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint":  False,
    },
)
async def memory_query(params: QueryMemoryInput) -> str:
    """Retrieve the most semantically similar memories to a natural language query.

    Encodes the query, searches the sqlite-vec index using cosine similarity
    (via L2 distance on normalised vectors), and returns the top-K results.

    Args:
        params (QueryMemoryInput):
            - query (str): Natural language search query
            - top_k (Optional[int]): Results to return (default 5, max 50)
            - tag_filter (Optional[str]): Pre-filter by tag before vector search

    Returns:
        str: JSON — { query, count, results: [{ id, content, created_at, tags, similarity }] }
              similarity is in [0.0, 1.0]; 1.0 = identical

    Examples:
        - "things I need to follow up on at work"
        - "what do I know about the current project?"
        - "user interface preferences"
    """
    try:
        query_emb = _encode(params.query)
        top_k     = params.top_k or DEFAULT_TOP_K

        with _db_lock:
            if params.tag_filter:
                tag_like = f'%{params.tag_filter.lower()}%'
                # Fetch candidate rowids that match the tag, then do KNN on subset
                candidate_ids = {
                    row[0] for row in _db.execute(
                        "SELECT id FROM memories WHERE LOWER(tags) LIKE ?",
                        (tag_like,),
                    ).fetchall()
                }
                if not candidate_ids:
                    return json.dumps({"query": params.query, "results": [], "count": 0})

                # KNN across all (wider pool), then filter in Python by tag
                # sqlite-vec vec0 JOIN requires AND k=? in WHERE (not LIMIT)
                rows = _db.execute("""
                    SELECT me.rowid, me.distance, m.content, m.created_at, m.tags
                    FROM memory_embeddings me
                    JOIN memories m ON m.id = me.rowid
                    WHERE me.embedding MATCH ? AND k = ?
                    ORDER BY me.distance
                """, (_serialize(query_emb), top_k * 10)).fetchall()

                rows = [r for r in rows if r["rowid"] in candidate_ids][:top_k]
            else:
                rows = _db.execute("""
                    SELECT me.rowid, me.distance, m.content, m.created_at, m.tags
                    FROM memory_embeddings me
                    JOIN memories m ON m.id = me.rowid
                    WHERE me.embedding MATCH ? AND k = ?
                    ORDER BY me.distance
                """, (_serialize(query_emb), top_k)).fetchall()

        if not rows:
            return json.dumps({"query": params.query, "results": [], "count": 0})

        results = [
            {
                "id":         row["rowid"],
                "content":    row["content"],
                "created_at": row["created_at"],
                "tags":       json.loads(row["tags"]),
                "similarity": _cosine_sim(row["distance"]),
            }
            for row in rows
        ]

        return json.dumps({"query": params.query, "count": len(results), "results": results}, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Query failed: {e}"})


@mcp.tool(
    name="memory_list",
    annotations={
        "title": "List Memories",
        "readOnlyHint":   True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint":  False,
    },
)
async def memory_list(params: ListMemoriesInput) -> str:
    """List stored memories with optional tag filtering and pagination.

    Args:
        params (ListMemoriesInput):
            - tag (Optional[str]): Filter by tag (substring, case-insensitive)
            - limit (Optional[int]): Max results (default 50, max 200)
            - offset (Optional[int]): Pagination offset (default 0)

    Returns:
        str: JSON — { total, count, offset, has_more, memories: [...] }
    """
    try:
        with _db_lock:
            if params.tag:
                like = f'%{params.tag.lower()}%'
                rows = _db.execute(
                    "SELECT id, content, created_at, tags FROM memories WHERE LOWER(tags) LIKE ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (like, params.limit, params.offset),
                ).fetchall()
                total = _db.execute(
                    "SELECT COUNT(*) FROM memories WHERE LOWER(tags) LIKE ?", (like,)
                ).fetchone()[0]
            else:
                rows = _db.execute(
                    "SELECT id, content, created_at, tags FROM memories ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (params.limit, params.offset),
                ).fetchall()
                total = _db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

        memories = [
            {"id": r["id"], "content": r["content"], "created_at": r["created_at"], "tags": json.loads(r["tags"])}
            for r in rows
        ]

        return json.dumps({
            "total":    total,
            "count":    len(memories),
            "offset":   params.offset,
            "has_more": total > (params.offset or 0) + len(memories),
            "memories": memories,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Failed to list memories: {e}"})


@mcp.tool(
    name="memory_get",
    annotations={
        "title": "Get Memory by ID",
        "readOnlyHint":   True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint":  False,
    },
)
async def memory_get(params: GetMemoryInput) -> str:
    """Retrieve a single memory by its ID.

    Args:
        params (GetMemoryInput):
            - id (int): Memory ID

    Returns:
        str: JSON — { id, content, created_at, tags }
    """
    try:
        with _db_lock:
            row = _db.execute(
                "SELECT id, content, created_at, tags FROM memories WHERE id = ?", (params.id,)
            ).fetchone()

        if not row:
            return json.dumps({"error": f"Memory id={params.id} not found"})

        return json.dumps(
            {"id": row["id"], "content": row["content"], "created_at": row["created_at"], "tags": json.loads(row["tags"])},
            indent=2,
        )

    except Exception as e:
        return json.dumps({"error": f"Failed to get memory: {e}"})


@mcp.tool(
    name="memory_delete",
    annotations={
        "title": "Delete a Memory",
        "readOnlyHint":   False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint":  False,
    },
)
async def memory_delete(params: DeleteMemoryInput) -> str:
    """Delete a memory by ID. Removes it from both the metadata and vector tables.

    Args:
        params (DeleteMemoryInput):
            - id (int): Memory ID to delete

    Returns:
        str: JSON — { success, deleted_id } or { error }
    """
    try:
        with _db_lock:
            if not _db.execute("SELECT id FROM memories WHERE id = ?", (params.id,)).fetchone():
                return json.dumps({"error": f"Memory id={params.id} not found"})

            _db.execute("DELETE FROM memories WHERE id = ?", (params.id,))
            _db.execute("DELETE FROM memory_embeddings WHERE rowid = ?", (params.id,))
            _db.commit()

        return json.dumps({"success": True, "deleted_id": params.id})

    except Exception as e:
        return json.dumps({"error": f"Failed to delete memory: {e}"})


@mcp.tool(
    name="memory_update_tags",
    annotations={
        "title": "Update Memory Tags",
        "readOnlyHint":   False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint":  False,
    },
)
async def memory_update_tags(params: UpdateTagsInput) -> str:
    """Replace the tags on an existing memory.

    Args:
        params (UpdateTagsInput):
            - id (int): Memory ID to update
            - tags (List[str]): New tag list (replaces all existing tags)

    Returns:
        str: JSON — { success, id, tags } or { error }
    """
    try:
        tags_json = json.dumps(params.tags)

        with _db_lock:
            result = _db.execute(
                "UPDATE memories SET tags = ? WHERE id = ?", (tags_json, params.id)
            )
            if result.rowcount == 0:
                return json.dumps({"error": f"Memory id={params.id} not found"})
            _db.commit()

        return json.dumps({"success": True, "id": params.id, "tags": params.tags})

    except Exception as e:
        return json.dumps({"error": f"Failed to update tags: {e}"})


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run()
