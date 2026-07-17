"""Unit tests for WorktreeManager (ticket 03 -- Phase D).

Per-task git worktree isolation. Each test gets a throwaway git repo via
pytest tmp_path + git init, then exercises create/cleanup/conflict paths.
"""

import os
import subprocess

import pytest

from agent_harness.worktree import WorktreeManager


def _init_repo(path) -> None:
    """Create a real git repo at *path* with an initial commit on main."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True, env=env)
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True, env=env)


def _branches(path) -> set[str]:
    out = subprocess.run(
        ["git", "-C", str(path), "branch", "--format=%(refname:short)"],
        capture_output=True, text=True,
    ).stdout
    return set(out.split())


def _worktrees(path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(path), "worktree", "list", "--porcelain"],
        capture_output=True, text=True,
    ).stdout
    return [os.path.normpath(ln.split()[1]) for ln in out.splitlines() if ln.startswith("worktree ")]


# === create_worktree: branches from main ===

def test_create_worktree_branches_from_main(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo))
    wt_path = wm.create_worktree("task_abc")

    assert os.path.isdir(wt_path)
    assert "task-task_abc" in _branches(repo)
    assert os.path.normpath(wt_path) in _worktrees(repo)


def test_create_worktree_path_is_separate_dir(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo))
    wt_path = wm.create_worktree("task_1")
    assert os.path.normpath(wt_path) != os.path.normpath(str(repo))


def test_create_worktree_has_initial_content(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo))
    wt_path = wm.create_worktree("task_42")
    assert os.path.exists(os.path.join(wt_path, "README.md"))


# === cleanup_worktree merge_back=True: merge then delete ===

def test_cleanup_merge_back_success(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo))
    wt_path = wm.create_worktree("task_ok")

    with open(os.path.join(wt_path, "file.txt"), "w") as f:
        f.write("new content")
    subprocess.run(["git", "-C", wt_path, "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", wt_path, "commit", "-m", "work"], check=True, capture_output=True)

    result = wm.cleanup_worktree("task_ok", merge_back=True)

    assert "merged" in result.lower() or "merge" in result.lower()
    assert wt_path not in _worktrees(repo)
    assert "task-task_ok" not in _branches(repo)
    log = subprocess.run(
        ["git", "-C", str(repo), "log", "--oneline"],
        capture_output=True, text=True,
    ).stdout
    assert "work" in log


def test_cleanup_merge_back_creates_merge_commit(tmp_path):
    """--no-ff always creates a merge commit (no fast-forward)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo))
    wt_path = wm.create_worktree("task_ff")
    with open(os.path.join(wt_path, "f.txt"), "w") as f:
        f.write("x")
    subprocess.run(["git", "-C", wt_path, "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", wt_path, "commit", "-m", "change"], check=True, capture_output=True)
    wm.cleanup_worktree("task_ff", merge_back=True)
    parents = subprocess.run(
        ["git", "-C", str(repo), "rev-list", "--parents", "-n", "1", "HEAD"],
        capture_output=True, text=True,
    ).stdout.split()
    assert len(parents) == 3  # commit + 2 parents = merge


# === cleanup_worktree merge_back=False: delete only ===

def test_cleanup_no_merge_back_deletes_only(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo))
    wt_path = wm.create_worktree("task_fail")
    with open(os.path.join(wt_path, "junk.txt"), "w") as f:
        f.write("unfinished")

    wm.cleanup_worktree("task_fail", merge_back=False)

    assert wt_path not in _worktrees(repo)
    assert "task-task_fail" not in _branches(repo)


# === merge conflict: preserve crime scene ===

def test_cleanup_conflict_preserves_worktree_and_branch(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo))
    wt_path = wm.create_worktree("task_conflict")

    with open(os.path.join(repo, "README.md"), "w") as f:
        f.write("main side\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "main change"], check=True, capture_output=True)

    with open(os.path.join(wt_path, "README.md"), "w") as f:
        f.write("worktree side\n")
    subprocess.run(["git", "-C", wt_path, "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", wt_path, "commit", "-m", "wt change"], check=True, capture_output=True)

    result = wm.cleanup_worktree("task_conflict", merge_back=True)

    assert "conflict" in result.lower()
    assert "task-task_conflict" in _branches(repo)
    assert os.path.normpath(wt_path) in _worktrees(repo)


# === custom worktree_base ===

def test_custom_worktree_base(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    wm = WorktreeManager(str(repo), worktree_base="wt")
    wt_path = wm.create_worktree("task_x")
    norm = wt_path.replace("\\", "/")
    assert "/wt/" in norm


# === BUG-2 regression: worktree works on non-main default branch ===

def _init_repo_master(path) -> None:
    """Create a git repo whose default branch is 'master' (not 'main')."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}
    subprocess.run(["git", "init", "-b", "master", str(path)], check=True, capture_output=True, env=env)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True, env=env)
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True, env=env)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True, env=env)

def test_worktree_detects_master_branch(tmp_path):
    """WorktreeManager should detect and use 'master' when that is the
    repo's default branch instead of 'main' (BUG-2)."""
    repo = tmp_path / "repo_master"
    repo.mkdir()
    _init_repo_master(repo)
    wm = WorktreeManager(str(repo))
    assert wm.main_branch == "master"

    wt_path = wm.create_worktree("task_mm")
    assert os.path.isdir(wt_path)
    assert os.path.exists(os.path.join(wt_path, "README.md"))

    # Make a change in the worktree, commit, then merge back
    with open(os.path.join(wt_path, "file.txt"), "w") as f:
        f.write("content")
    subprocess.run(["git", "-C", wt_path, "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", wt_path, "commit", "-m", "work"], check=True, capture_output=True)
    result = wm.cleanup_worktree("task_mm", merge_back=True)
    assert "merge" in result.lower()
    assert "task-task_mm" not in _branches(repo)
