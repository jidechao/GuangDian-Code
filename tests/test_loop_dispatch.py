"""Tests for loop tool dispatch: readonly concurrent, side-effect serial."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from agent_harness import hooks
from agent_harness.tools import builtin  # noqa: F401 -- registers tools


def _reset_hooks():
    for name in hooks.HOOKS:
        hooks.HOOKS[name] = []


def _ctx(tmp_path):
    return SimpleNamespace(workspace_root=str(tmp_path), model="test", client=MagicMock())


def test_readonly_tools_all_execute(tmp_path):
    _reset_hooks()
    from agent_harness.loop import _dispatch_tools

    for i in range(3):
        (tmp_path / f"f{i}.txt").write_text(f"content {i}", encoding="utf-8")

    blocks = [
        SimpleNamespace(id=f"r{i}", name="read_file", input={"path": f"f{i}.txt"})
        for i in range(3)
    ]

    results = _dispatch_tools(blocks, _ctx(tmp_path))

    assert len(results) == 3
    for i in range(3):
        assert f"content {i}" in results[f"r{i}"]["content"]
    _reset_hooks()


def test_side_effect_tools_all_execute(tmp_path):
    _reset_hooks()
    from agent_harness.loop import _dispatch_tools

    blocks = [
        SimpleNamespace(id="w1", name="write_file", input={"path": "a.txt", "content": "A"}),
        SimpleNamespace(id="w2", name="write_file", input={"path": "b.txt", "content": "B"}),
    ]

    results = _dispatch_tools(blocks, _ctx(tmp_path))

    assert len(results) == 2
    assert (tmp_path / "a.txt").read_text() == "A"
    assert (tmp_path / "b.txt").read_text() == "B"
    _reset_hooks()


def test_mixed_readonly_and_side_effect(tmp_path):
    _reset_hooks()
    from agent_harness.loop import _dispatch_tools

    (tmp_path / "existing.txt").write_text("data", encoding="utf-8")

    blocks = [
        SimpleNamespace(id="read", name="read_file", input={"path": "existing.txt"}),
        SimpleNamespace(id="write", name="write_file", input={"path": "new.txt", "content": "created"}),
    ]

    results = _dispatch_tools(blocks, _ctx(tmp_path))

    assert len(results) == 2
    assert "data" in results["read"]["content"]
    assert "Wrote" in results["write"]["content"]
    assert (tmp_path / "new.txt").exists()
    _reset_hooks()
