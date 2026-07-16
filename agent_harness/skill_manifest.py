"""Skill Manifest: discover skills, inject manifest into system prompt, load on demand.

Skill directories live at workspace_root/.agent_skills/<skill-name>/SKILL.md.
Front-matter has only two fields: name + description (the sole trigger basis).
list_skills() is called fresh every assemble_system_prompt -- no caching.
"""

import os

from .prompt import PromptSection, register_section
from .tools import tool


def _parse_front_matter(text: str) -> tuple[dict, str]:
    """Parse simple YAML front-matter (name + description only).

    Returns (metadata dict, body text after front-matter).
    Falls back to ({}, original_text) when no valid front-matter is found.
    """
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    front = parts[1].strip()
    body = parts[2].lstrip("\n")
    meta = {}
    for line in front.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, body


class SkillManifest:
    """Scans workspace_root/.agent_skills/<name>/SKILL.md for skill definitions.

    Each call to list_skills / load_skill_content does a live directory scan.
    No caching -- skills added mid-session are immediately visible.
    """

    def __init__(self, workspace_root: str):
        self.workspace_root = workspace_root
        self.skills_dir = os.path.join(workspace_root, ".agent_skills")

    def list_skills(self) -> list[dict]:
        """Live scan .agent_skills/*/SKILL.md, parse front-matter.

        Returns [{name, description}] sorted by directory name.
        """
        if not os.path.isdir(self.skills_dir):
            return []
        skills: list[dict] = []
        for entry in sorted(os.listdir(self.skills_dir)):
            skill_md = os.path.join(self.skills_dir, entry, "SKILL.md")
            if not os.path.isfile(skill_md):
                continue
            try:
                with open(skill_md, "r", encoding="utf-8") as f:
                    text = f.read()
            except OSError:
                continue
            meta, _ = _parse_front_matter(text)
            name = meta.get("name", entry)
            description = meta.get("description", "")
            skills.append({"name": name, "description": description})
        return skills

    def load_skill_content(self, skill_name: str) -> str:
        """Return SKILL.md body prefixed with skill directory absolute path.

        Format: '[Skill: {name} | dir: {abs_path}]\n\n{body}'
        Lets the model access bundled resources via read_file/glob/grep.
        Returns error string if skill not found.
        """
        skill_dir = os.path.join(self.skills_dir, skill_name)
        skill_md = os.path.join(skill_dir, "SKILL.md")
        if not os.path.isfile(skill_md):
            return f"Error: skill '{skill_name}' not found."
        with open(skill_md, "r", encoding="utf-8") as f:
            text = f.read()
        meta, body = _parse_front_matter(text)
        name = meta.get("name", skill_name)
        abs_path = os.path.abspath(skill_dir)
        return f"[Skill: {name} | dir: {abs_path}]\n\n{body}"


@tool(readonly=True)
def load_skill(skill_name: str, session_context=None) -> str:
    """Load a skill's full SKILL.md content by name.

    Returns the skill body prefixed with its directory path, so bundled
    resources (references/scripts/assets) can be accessed via read_file/glob/grep.
    """
    manifest = SkillManifest(session_context.workspace_root)
    return manifest.load_skill_content(skill_name)


# ---------------------------------------------------------------------------
# Prompt section: skill manifest (one line per skill)
# ---------------------------------------------------------------------------

def _skill_manifest_condition(ctx) -> bool:
    return len(SkillManifest(ctx.workspace_root).list_skills()) > 0


def _skill_manifest_content(ctx) -> str:
    skills = SkillManifest(ctx.workspace_root).list_skills()
    if not skills:
        return ""
    lines = ["## Skill Manifest"]
    for s in skills:
        lines.append(f"- {s['name']}: {s['description']}")
    return "\n".join(lines)


register_section(PromptSection(
    name="skill_manifest",
    content_fn=_skill_manifest_content,
    priority=45,
    condition_fn=_skill_manifest_condition,
))
