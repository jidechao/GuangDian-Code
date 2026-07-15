"""Tests for memory system: FTS5 trigram store, keyword sieve, extraction, dedup."""

import json
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import agent_harness.memory as mem
from agent_harness.memory import (
    MemoryStore,
    should_remember,
    extract_memory,
)


# -- MemoryStore init + store -------------------------------------------------

def test_store_init_creates_fts_table():
    store = MemoryStore(":memory:")
    tables = store.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    store.close()
    assert any("memories" in t[0] for t in tables)


def test_store_and_retrieve():
    store = MemoryStore(":memory:")
    store.store("database connection timeout", "high load", 0.8)
    results = store.retrieve("database connection")
    assert len(results) == 1
    assert results[0]["summary"] == "database connection timeout"
    assert results[0]["confidence"] == 0.8
    store.close()


# -- FTS5 trigram Chinese search ----------------------------------------------

def test_fts_trigram_chinese_search_hit():
    store = MemoryStore(":memory:")
    store.store("连接池配置过小导致超时", "高并发场景", 0.9)
    results = store.retrieve("配置过小")
    assert len(results) == 1
    assert "连接池" in results[0]["summary"]
    store.close()


def test_fts_trigram_chinese_no_match():
    store = MemoryStore(":memory:")
    store.store("数据库优化方案", "性能调优", 0.7)
    results = store.retrieve("前端框架")  # no shared trigrams
    assert len(results) == 0
    store.close()


def test_fts_trigram_multiple_results_bm25():
    store = MemoryStore(":memory:")
    store.store("连接池配置过小导致超时", "", 0.9)
    store.store("连接池配置建议增大", "", 0.7)
    results = store.retrieve("连接池配置")
    assert len(results) == 2
    store.close()


def test_retrieve_short_query_returns_empty():
    store = MemoryStore(":memory:")
    store.store("some memory here", "", 0.5)
    assert store.retrieve("ab") == []
    store.close()


def test_retrieve_top_k_limit():
    store = MemoryStore(":memory:")
    for i in range(5):
        store.store(f"memory item number {i}", "", 0.5)
    results = store.retrieve("memory item", top_k=2)
    assert len(results) <= 2
    store.close()


# -- should_remember keyword filter -------------------------------------------

def test_should_remember_positive():
    assert should_remember("最终原因是连接池太小")
    assert should_remember("结论：这个方案可行")
    assert should_remember("解决方案是增加超时时间")
    assert should_remember("根本原因找到了")


def test_should_remember_negative():
    assert not should_remember("hello world")
    assert not should_remember("")
    assert not should_remember("just chatting about weather")


# -- extract_memory (mock ctx.client) -----------------------------------------

def _mock_ctx(json_text):
    resp = SimpleNamespace(content=[SimpleNamespace(type="text", text=json_text)])
    client = MagicMock()
    client.messages.create.return_value = resp
    return SimpleNamespace(model="test", client=client)


def test_extract_memory_returns_structured():
    payload = json.dumps([
        {"summary": "root cause: pool too small", "applicable_when": "high load", "confidence": 0.9}
    ])
    ctx = _mock_ctx(payload)
    items = extract_memory(ctx, "some conversation transcript")
    assert len(items) == 1
    assert items[0]["summary"] == "root cause: pool too small"
    ctx.client.messages.create.assert_called_once()


def test_extract_memory_empty_on_parse_failure():
    ctx = _mock_ctx("not valid json at all")
    items = extract_memory(ctx, "transcript")
    assert items == []


def test_extract_memory_tags_in_prompt():
    ctx = _mock_ctx("[]")
    extract_memory(ctx, "transcript", tags="debugging")
    call_kwargs = ctx.client.messages.create.call_args
    sent_messages = call_kwargs.kwargs.get("messages")
    assert "debugging" in sent_messages[0]["content"]


# -- consolidate dedup --------------------------------------------------------

def test_consolidate_stores_new():
    store = MemoryStore(":memory:")
    entry = {"summary": "new finding", "applicable_when": "always", "confidence": 0.8}
    assert store.consolidate(entry) is True
    results = store.retrieve("new finding")
    assert len(results) == 1
    store.close()


def test_consolidate_skips_duplicate():
    store = MemoryStore(":memory:")
    entry = {"summary": "duplicate finding", "applicable_when": "always", "confidence": 0.8}
    assert store.consolidate(entry) is True
    assert store.consolidate(entry) is False
    results = store.retrieve("duplicate finding")
    assert len(results) == 1
    store.close()


def test_consolidate_empty_summary_skipped():
    store = MemoryStore(":memory:")
    assert store.consolidate({"summary": ""}) is False
    store.close()


# -- SessionEnd hook registration ---------------------------------------------

def test_session_end_event_in_hooks():
    from agent_harness.hooks import HOOKS
    assert "SessionEnd" in HOOKS


def test_session_end_hook_registered():
    import agent_harness.memory  # noqa: F401 -- trigger registration
    from agent_harness.hooks import HOOKS, register_hook
    # Other test modules clear HOOKS via _reset_hooks(); re-register to test.
    register_hook("SessionEnd", agent_harness.memory._session_end_hook)
    assert agent_harness.memory._session_end_hook in HOOKS["SessionEnd"]


def test_session_end_hook_noop_without_keywords():
    """When transcript has no remember keywords, the hook returns without
    calling the model."""
    import agent_harness.memory  # noqa: F401
    from agent_harness.hooks import trigger_hooks, register_hook
    register_hook("SessionEnd", agent_harness.memory._session_end_hook)
    client = MagicMock()
    ctx = SimpleNamespace(
        workspace_root=tempfile.mkdtemp(),
        model="test",
        client=client,
    )
    messages = [{"role": "user", "content": "hello world"}]
    trigger_hooks("SessionEnd", messages=messages, session_context=ctx)
    client.messages.create.assert_not_called()


def test_session_end_hook_stores_memory():
    """When transcript has keywords + model returns items, the hook stores
    them in the DB."""
    import agent_harness.memory  # noqa: F401
    from agent_harness.hooks import trigger_hooks, register_hook
    register_hook("SessionEnd", agent_harness.memory._session_end_hook)
    payload = json.dumps([
        {"summary": "root cause found", "applicable_when": "always", "confidence": 0.9}
    ])
    resp = SimpleNamespace(content=[SimpleNamespace(type="text", text=payload)])
    client = MagicMock()
    client.messages.create.return_value = resp
    workspace = tempfile.mkdtemp()
    ctx = SimpleNamespace(workspace_root=workspace, model="test", client=client)
    messages = [{"role": "user", "content": "最终原因是配置问题"}]
    trigger_hooks("SessionEnd", messages=messages, session_context=ctx)

    db_path = os.path.join(workspace, ".agent_memory.db")
    store = MemoryStore(db_path)
    results = store.retrieve("root cause")
    store.close()
    assert len(results) == 1
    assert "root cause" in results[0]["summary"]


# -- relevant_memories prompt section -----------------------------------------

def test_relevant_memories_section_registered():
    from agent_harness.prompt import SECTIONS
    names = [s.name for s in SECTIONS]
    assert "relevant_memories" in names


def test_relevant_memories_content_empty_without_query():
    from agent_harness.memory import _relevant_memories_content
    ctx = SimpleNamespace(workspace_root="/tmp", current_query="")
    assert _relevant_memories_content(ctx) == ""


def test_relevant_memories_content_returns_matches():
    from agent_harness.memory import _relevant_memories_content
    workspace = tempfile.mkdtemp()
    db_path = os.path.join(workspace, ".agent_memory.db")
    store = MemoryStore(db_path)
    store.store("连接池大小不足导致超时", "高并发", 0.9)
    store.close()
    ctx = SimpleNamespace(workspace_root=workspace, current_query="连接池大小")
    content = _relevant_memories_content(ctx)
    assert "Relevant Memories" in content
    assert "连接池" in content
