"""Tests for SkillManifest: directory scan, front-matter parse, load_skill tool.

Covers ticket 01 acceptance criteria:
- list_skills scans .agent_skills/*/SKILL.md, parses front-matter
- load_skill_content returns body + directory absolute path header
- unknown skill returns error string
- no skill directory -> empty list
- load_skill tool registered as readonly
- prompt section condition/content
"""

import os
from types import SimpleNamespace

import agent_harness.skill_manifest  # noqa: F401 -- side-effect: registers tool + section
from agent_harness.skill_manifest import SkillManifest, _parse_front_matter
from agent_harness.tools import _REGISTRY, get_handler, get_schemas, is_readonly

_SEP = chr(45) * 3  # YAML front-matter delimiter (avoids patch-tool confusion)


def _make_skill(workspace, dir_name, name=None, description="", body=""):
    """Create a skill directory with SKILL.md."""
    skill_dir = os.path.join(workspace, ".agent_skills", dir_name)
    os.makedirs(skill_dir, exist_ok=True)
    front = _SEP + "\n"
    if name is not None:
        front += f"name: {name}\n"
    if description:
        front += f"description: {description}\n"
    front += _SEP + "\n"
    with open(os.path.join(skill_dir, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write(front + body)


# -- front-matter parsing ----------------------------------------------------

def test_parse_front_matter_basic():
    text = _SEP + "\nname: my-skill\ndescription: A test skill\n" + _SEP + "\nBody here."
    meta, body = _parse_front_matter(text)
    assert meta["name"] == "my-skill"
    assert meta["description"] == "A test skill"
    assert body == "Body here."


def test_parse_front_matter_quoted_values():
    text = _SEP + '\nname: "quoted-name"\ndescription: \'quoted desc\'\n' + _SEP + "\nBody"
    meta, _ = _parse_front_matter(text)
    assert meta["name"] == "quoted-name"
    assert meta["description"] == "quoted desc"


def test_parse_front_matter_no_front_matter():
    meta, body = _parse_front_matter("Just some content.")
    assert meta == {}
    assert body == "Just some content."


def test_parse_front_matter_missing_description():
    text = _SEP + "\nname: only-name\n" + _SEP + "\nBody"
    meta, body = _parse_front_matter(text)
    assert meta["name"] == "only-name"
    assert meta.get("description", "") == ""
    assert body == "Body"


# -- list_skills directory scan ----------------------------------------------

def test_list_skills_empty_when_no_directory(tmp_path):
    assert SkillManifest(str(tmp_path)).list_skills() == []


def test_list_skills_finds_skills(tmp_path):
    _make_skill(str(tmp_path), "code-review", name="code-review",
                description="Review code changes")
    _make_skill(str(tmp_path), "deploy", name="deploy",
                description="Deploy to production")
    skills = SkillManifest(str(tmp_path)).list_skills()
    assert len(skills) == 2
    names = [s["name"] for s in skills]
    assert "code-review" in names
    assert "deploy" in names
    assert skills[0]["description"] == "Review code changes"


def test_list_skills_ignores_dirs_without_skill_md(tmp_path):
    _make_skill(str(tmp_path), "real-skill", name="real-skill",
                description="A real skill")
    os.makedirs(str(tmp_path / ".agent_skills" / "empty-dir"), exist_ok=True)
    skills = SkillManifest(str(tmp_path)).list_skills()
    assert len(skills) == 1
    assert skills[0]["name"] == "real-skill"


def test_list_skills_defaults_name_to_dir_name(tmp_path):
    _make_skill(str(tmp_path), "no-name-field", description="No name field")
    skills = SkillManifest(str(tmp_path)).list_skills()
    assert len(skills) == 1
    assert skills[0]["name"] == "no-name-field"


# -- load_skill_content ------------------------------------------------------

def test_load_skill_content_returns_body_and_path(tmp_path):
    _make_skill(str(tmp_path), "my-skill", name="my-skill",
                body="Full skill content here.")
    result = SkillManifest(str(tmp_path)).load_skill_content("my-skill")
    assert "[Skill: my-skill | dir:" in result
    assert "Full skill content here." in result


def test_load_skill_content_path_is_absolute(tmp_path):
    _make_skill(str(tmp_path), "my-skill", name="my-skill", body="content")
    result = SkillManifest(str(tmp_path)).load_skill_content("my-skill")
    dir_part = result.split("dir: ")[1].split("]")[0]
    assert os.path.isabs(dir_part)


def test_load_skill_content_strips_front_matter(tmp_path):
    _make_skill(str(tmp_path), "my-skill", name="my-skill",
                description="A desc", body="Body only.")
    result = SkillManifest(str(tmp_path)).load_skill_content("my-skill")
    assert "name: my-skill" not in result
    assert "description:" not in result
    assert "Body only." in result


def test_load_skill_content_nonexistent_returns_error(tmp_path):
    result = SkillManifest(str(tmp_path)).load_skill_content("nonexistent")
    assert "not found" in result.lower()


def test_load_skill_content_live_rescan(tmp_path):
    """Skills added after manifest creation are visible (no caching)."""
    manifest = SkillManifest(str(tmp_path))
    assert manifest.list_skills() == []
    _make_skill(str(tmp_path), "new-skill", name="new-skill",
                description="Added later")
    skills = manifest.list_skills()
    assert len(skills) == 1
    assert skills[0]["name"] == "new-skill"


# -- load_skill tool registration --------------------------------------------

def test_load_skill_in_registry():
    assert "load_skill" in _REGISTRY


def test_load_skill_is_readonly():
    assert is_readonly("load_skill") is True


def test_load_skill_schema_has_skill_name_param():
    schema = next(s for s in get_schemas() if s["name"] == "load_skill")
    assert "skill_name" in schema["input_schema"]["properties"]
    assert "skill_name" in schema["input_schema"]["required"]
    assert "session_context" not in schema["input_schema"]["properties"]


def test_load_skill_tool_dispatch(tmp_path):
    _make_skill(str(tmp_path), "test-tool", name="test-tool", body="Tool body")
    ctx = SimpleNamespace(workspace_root=str(tmp_path))
    result = get_handler("load_skill")(skill_name="test-tool", session_context=ctx)
    assert "[Skill: test-tool | dir:" in result
    assert "Tool body" in result


def test_load_skill_tool_dispatch_nonexistent(tmp_path):
    ctx = SimpleNamespace(workspace_root=str(tmp_path))
    result = get_handler("load_skill")(skill_name="nope", session_context=ctx)
    assert "not found" in result.lower()


# -- Prompt section ----------------------------------------------------------

def test_skill_manifest_section_registered():
    from agent_harness.prompt import SECTIONS
    names = [s.name for s in SECTIONS]
    assert "skill_manifest" in names


def test_skill_manifest_section_priority_below_team_directory():
    from agent_harness.prompt import SECTIONS
    sm = next(s for s in SECTIONS if s.name == "skill_manifest")
    td = next(s for s in SECTIONS if s.name == "team_directory")
    assert sm.priority < td.priority


def test_skill_manifest_condition_false_without_skills(tmp_path):
    from agent_harness.prompt import SECTIONS
    sm = next(s for s in SECTIONS if s.name == "skill_manifest")
    ctx = SimpleNamespace(workspace_root=str(tmp_path))
    assert sm.condition_fn(ctx) is False


def test_skill_manifest_condition_true_with_skills(tmp_path):
    from agent_harness.prompt import SECTIONS
    _make_skill(str(tmp_path), "a-skill", name="a-skill", description="desc")
    sm = next(s for s in SECTIONS if s.name == "skill_manifest")
    ctx = SimpleNamespace(workspace_root=str(tmp_path))
    assert sm.condition_fn(ctx) is True


def test_skill_manifest_content_empty_without_skills(tmp_path):
    from agent_harness.skill_manifest import _skill_manifest_content
    ctx = SimpleNamespace(workspace_root=str(tmp_path))
    assert _skill_manifest_content(ctx) == ""


def test_skill_manifest_content_lists_skills(tmp_path):
    from agent_harness.skill_manifest import _skill_manifest_content
    _make_skill(str(tmp_path), "alpha", name="alpha", description="First skill")
    _make_skill(str(tmp_path), "beta", name="beta", description="Second skill")
    ctx = SimpleNamespace(workspace_root=str(tmp_path))
    content = _skill_manifest_content(ctx)
    assert "## Skill Manifest" in content
    assert "- alpha: First skill" in content
    assert "- beta: Second skill" in content
