"""Tests for prompt assembly: priority sorting, condition filtering, empty."""

from types import SimpleNamespace

from agent_harness.prompt import (
    SECTIONS,
    PromptSection,
    assemble_system_prompt,
)


def _ctx():
    return SimpleNamespace(workspace_root="/tmp", model="test")


def _restore_sections():
    """Snapshot/restore helper: save the default sections, restore after."""
    saved = list(SECTIONS)
    yield saved
    SECTIONS[:] = saved


# Priority sorting

def test_priority_sort_higher_first():
    gen = _restore_sections()
    saved = next(gen)
    try:
        SECTIONS[:] = []
        SECTIONS.append(PromptSection(name="low", content_fn=lambda ctx: "LOW", priority=10))
        SECTIONS.append(PromptSection(name="high", content_fn=lambda ctx: "HIGH", priority=100))
        SECTIONS.append(PromptSection(name="mid", content_fn=lambda ctx: "MID", priority=50))
        prompt = assemble_system_prompt(_ctx())
        assert prompt == "HIGH\n\nMID\n\nLOW"
    finally:
        SECTIONS[:] = saved


def test_priority_equal_preserves_insertion_order():
    """Stable sort: same-priority sections keep registration order."""
    gen = _restore_sections()
    saved = next(gen)
    try:
        SECTIONS[:] = []
        SECTIONS.append(PromptSection(name="a", content_fn=lambda ctx: "A", priority=50))
        SECTIONS.append(PromptSection(name="b", content_fn=lambda ctx: "B", priority=50))
        prompt = assemble_system_prompt(_ctx())
        assert prompt == "A\n\nB"
    finally:
        SECTIONS[:] = saved


# Condition filtering

def test_condition_false_excludes_section():
    gen = _restore_sections()
    saved = next(gen)
    try:
        SECTIONS[:] = []
        SECTIONS.append(PromptSection(name="always", content_fn=lambda ctx: "KEEP", priority=100))
        SECTIONS.append(PromptSection(name="conditional", content_fn=lambda ctx: "DROP", priority=90, condition_fn=lambda ctx: False))
        prompt = assemble_system_prompt(_ctx())
        assert prompt == "KEEP"
    finally:
        SECTIONS[:] = saved


def test_condition_true_includes_section():
    gen = _restore_sections()
    saved = next(gen)
    try:
        SECTIONS[:] = []
        SECTIONS.append(PromptSection(name="conditional", content_fn=lambda ctx: "INCLUDED", priority=90, condition_fn=lambda ctx: True))
        prompt = assemble_system_prompt(_ctx())
        assert prompt == "INCLUDED"
    finally:
        SECTIONS[:] = saved


def test_condition_none_always_included():
    gen = _restore_sections()
    saved = next(gen)
    try:
        SECTIONS[:] = []
        SECTIONS.append(PromptSection(name="no_condition", content_fn=lambda ctx: "PRESENT", priority=100))
        prompt = assemble_system_prompt(_ctx())
        assert prompt == "PRESENT"
    finally:
        SECTIONS[:] = saved


# Empty sections

def test_empty_sections_returns_empty_string():
    gen = _restore_sections()
    saved = next(gen)
    try:
        SECTIONS[:] = []
        assert assemble_system_prompt(_ctx()) == ""
    finally:
        SECTIONS[:] = saved


def test_empty_content_excluded_from_join():
    gen = _restore_sections()
    saved = next(gen)
    try:
        SECTIONS[:] = []
        SECTIONS.append(PromptSection(name="real", content_fn=lambda ctx: "A", priority=100))
        SECTIONS.append(PromptSection(name="blank", content_fn=lambda ctx: "", priority=90))
        prompt = assemble_system_prompt(_ctx())
        assert prompt == "A"
    finally:
        SECTIONS[:] = saved


# Default sections registered at import time

def test_base_identity_registered():
    names = [s.name for s in SECTIONS]
    assert "base_identity" in names


def test_safety_rules_registered():
    names = [s.name for s in SECTIONS]
    assert "safety_rules" in names


def test_assembled_prompt_contains_base_identity():
    prompt = assemble_system_prompt(_ctx())
    assert "helpful AI assistant" in prompt


def test_assembled_prompt_contains_safety_rules():
    prompt = assemble_system_prompt(_ctx())
    assert "Safety Rules" in prompt


def test_base_identity_higher_priority_than_safety():
    bi = next(s for s in SECTIONS if s.name == "base_identity")
    sr = next(s for s in SECTIONS if s.name == "safety_rules")
    assert bi.priority > sr.priority


# -- skill_manifest section (ticket 01) --------------------------------------

def test_skill_manifest_section_registered():
    import agent_harness.skill_manifest  # registers section via side-effect
    names = [s.name for s in SECTIONS]
    assert "skill_manifest" in names


def test_skill_manifest_not_in_prompt_without_skills():
    import agent_harness.skill_manifest  # noqa: F401 -- registers section
    import tempfile
    ctx = SimpleNamespace(workspace_root=tempfile.mkdtemp())
    prompt = assemble_system_prompt(ctx)
    assert "Skill Manifest" not in prompt


def test_skill_manifest_in_prompt_with_skills(tmp_path):
    import agent_harness.skill_manifest  # noqa: F401 -- registers section
    skills_dir = tmp_path / ".agent_skills" / "demo"
    skills_dir.mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text(
        chr(45) * 3 + "\nname: demo\ndescription: A demo skill\n" + chr(45) * 3 + "\nBody",
        encoding="utf-8",
    )
    ctx = SimpleNamespace(workspace_root=str(tmp_path))
    prompt = assemble_system_prompt(ctx)
    assert "## Skill Manifest" in prompt
    assert "- demo: A demo skill" in prompt


# -- current_time section + cached prompt (prompt cache support) -------------

def test_current_time_in_assemble_system_prompt():
    """assemble_system_prompt includes Current time at the end."""
    ctx = SimpleNamespace(workspace_root="/tmp")
    prompt = assemble_system_prompt(ctx)
    assert "Current time:" in prompt


def test_current_time_is_dynamic():
    """Two calls produce different timestamps (proves it's not hardcoded)."""
    import time as _time
    ctx = SimpleNamespace(workspace_root="/tmp")
    p1 = assemble_system_prompt(ctx)
    _time.sleep(1.1)
    p2 = assemble_system_prompt(ctx)
    # Extract the time lines
    t1 = [l for l in p1.split("\n") if "Current time:" in l][0]
    t2 = [l for l in p2.split("\n") if "Current time:" in l][0]
    assert t1 != t2, "timestamp should differ across calls"


def test_cached_prompt_returns_blocks_with_cache_control():
    """assemble_system_prompt_cached returns list of blocks; first has cache_control."""
    from agent_harness.prompt import assemble_system_prompt_cached
    ctx = SimpleNamespace(workspace_root="/tmp")
    blocks = assemble_system_prompt_cached(ctx)
    assert isinstance(blocks, list)
    assert len(blocks) == 2, f"expected stable + time blocks, got {len(blocks)}"
    # First block: stable prefix with cache_control
    assert blocks[0]["type"] == "text"
    assert "cache_control" in blocks[0]
    assert blocks[0]["cache_control"]["type"] == "ephemeral"
    assert "You are a helpful AI assistant" in blocks[0]["text"]
    # Second block: time, no cache_control
    assert blocks[1]["type"] == "text"
    assert "cache_control" not in blocks[1]
    assert "Current time:" in blocks[1]["text"]


def test_cached_prompt_stable_block_excludes_time():
    """The cached (first) block must NOT contain 'Current time'."""
    from agent_harness.prompt import assemble_system_prompt_cached
    ctx = SimpleNamespace(workspace_root="/tmp")
    blocks = assemble_system_prompt_cached(ctx)
    assert "Current time:" not in blocks[0]["text"]
    assert "Current time:" in blocks[1]["text"]
