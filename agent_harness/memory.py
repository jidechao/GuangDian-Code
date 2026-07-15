"""Cross-session memory: SQLite FTS5 + trigram tokenizer.

should_remember: keyword sieve (pure string match, no model call).
extract_memory: model-based extraction of structured memory items.
MemoryStore: consolidate (dedup + store) and retrieve (FTS5 BM25).
"""

import json
import os
import sqlite3

from .compression import _extract_text
from .hooks import register_hook
from .prompt import PromptSection, register_section

# Keywords that signal a conversation contains reusable conclusions.
_REMEMBER_KEYWORDS = (
    "最终原因", "结论", "解决方案", "总结", "发现",
    "关键问题", "根本原因", "解决了", "原因是", "决定",
)

_EXTRACT_SYSTEM = (
    "You are a memory extractor. Read the conversation transcript and extract "
    "reusable, conclusive knowledge (decisions, root causes, solutions, findings). "
    'Return a JSON array of objects with keys: "summary" (str), '
    '"applicable_when" (str), "confidence" (float 0-1). '
    "If nothing worth remembering, return []."
)


class MemoryStore:
    """SQLite FTS5 store with trigram tokenizer for Chinese full-text search."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memories USING fts5("
            "summary, applicable_when, confidence, tokenize='trigram')"
        )

    def store(self, summary: str, applicable_when: str = "", confidence: float = 0.5):
        self.conn.execute(
            "INSERT INTO memories (summary, applicable_when, confidence) "
            "VALUES (?, ?, ?)",
            (summary, applicable_when, confidence),
        )
        self.conn.commit()

    def consolidate(self, memory_entry: dict) -> bool:
        """Dedup against existing summaries, then store. Returns True if stored."""
        summary = memory_entry.get("summary", "")
        if not summary:
            return False
        existing = {row[0] for row in self.conn.execute("SELECT summary FROM memories")}
        if summary in existing:
            return False
        self.store(
            summary,
            memory_entry.get("applicable_when", ""),
            memory_entry.get("confidence", 0.5),
        )
        return True

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """FTS5 MATCH + BM25 ordering. Short queries (< 3 chars) return []."""
        if len(query) < 3:
            return []
        # Escape FTS5 syntax by wrapping in double quotes (phrase query).
        safe = query.replace('"', '""')
        try:
            rows = self.conn.execute(
                "SELECT summary, applicable_when, confidence FROM memories "
                "WHERE memories MATCH ? ORDER BY bm25(memories) LIMIT ?",
                (f'"{safe}"', top_k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            {"summary": r[0], "applicable_when": r[1], "confidence": r[2]}
            for r in rows
        ]

    def close(self):
        self.conn.close()


# -- Keyword sieve ------------------------------------------------------------

def should_remember(conversation_text: str) -> bool:
    """Pure string-match keyword filter. No model call."""
    return any(kw in conversation_text for kw in _REMEMBER_KEYWORDS)


# -- Model-based extraction ---------------------------------------------------

def extract_memory(ctx, raw_content: str, tags: str = "") -> list[dict]:
    """Ask the model to extract structured memory items from conversation text.

    Returns a list of {summary, applicable_when, confidence} dicts, or [] on
    parse failure.
    """
    prompt = f"[tags: {tags}]\n{raw_content}" if tags else raw_content
    resp = ctx.client.messages.create(
        model=ctx.model,
        max_tokens=1024,
        system=_EXTRACT_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text = _extract_text(resp.content)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []


# -- SessionEnd hook ----------------------------------------------------------

def _session_end_hook(messages=None, session_context=None, **kwargs):
    """Extract and store memories when a session ends."""
    if not messages or not session_context:
        return
    transcript = "\n".join(
        f"[{m.get('role', '?')}] {_extract_text(m.get('content', ''))}"
        for m in messages
    )
    if not should_remember(transcript):
        return
    db_path = os.path.join(session_context.workspace_root, ".agent_memory.db")
    store = MemoryStore(db_path)
    try:
        items = extract_memory(session_context, transcript)
        for item in items:
            store.consolidate(item)
    except Exception:
        pass  # memory extraction must not crash shutdown
    finally:
        store.close()


# -- Prompt section -----------------------------------------------------------

def _relevant_memories_content(ctx) -> str:
    """Retrieve and format memories relevant to the current user query."""
    query = getattr(ctx, "current_query", "")
    if not query:
        return ""
    db_path = os.path.join(ctx.workspace_root, ".agent_memory.db")
    if not os.path.exists(db_path):
        return ""
    store = MemoryStore(db_path)
    try:
        results = store.retrieve(query, top_k=3)
    finally:
        store.close()
    if not results:
        return ""
    lines = ["## Relevant Memories"]
    for r in results:
        lines.append(f"- {r['summary']} (when: {r['applicable_when']})")
    return "\n".join(lines)


def _has_memories(ctx) -> bool:
    db_path = os.path.join(ctx.workspace_root, ".agent_memory.db")
    return os.path.exists(db_path) and os.path.getsize(db_path) > 0


# Module-level registration (runs on import)
register_section(PromptSection(
    name="relevant_memories",
    content_fn=_relevant_memories_content,
    priority=40,
    condition_fn=_has_memories,
))
register_hook("SessionEnd", _session_end_hook)
