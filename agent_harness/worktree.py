"""WorktreeManager: per-task git worktree isolation (Phase D, level 17).

Each claimed task gets its own git worktree branched from main, so two tasks
can never write to the same files. On success the branch merges back into
main with --no-ff and the worktree/branch are cleaned up. On failure or merge
conflict both are preserved as a "crime scene" (ADR 0002) for manual inspection.
"""

import subprocess


class WorktreeManager:
    """Create and clean up per-task git worktrees.

    repo_path: absolute path to the main repository.
    worktree_base: directory name (relative to repo_path's parent) holding
        worktrees. Defaults to "worktrees".
    """

    def __init__(self, repo_path: str, worktree_base: str = "worktrees"):
        self.repo_path = repo_path
        self.branch_name = lambda task_id: f"task-{task_id}"
        self.main_branch = self._detect_main_branch()
        # Worktrees live *outside* the main working tree so they don't pollute
        # the agent's file view. Sibling dir: <parent>/worktrees/<branch>.
        import os
        parent = os.path.dirname(os.path.abspath(repo_path))
        self._wt_root = os.path.join(parent, worktree_base)

    def _detect_main_branch(self) -> str:
        """Detect the repo's main branch name (main/master/trunk).

        Falls back to 'main' when none is found (e.g. empty repo).
        """
        for candidate in ("main", "master", "trunk"):
            proc = subprocess.run(
                ["git", "-C", self.repo_path, "show-ref", "--verify", "--quiet",
                 f"refs/heads/{candidate}"],
                capture_output=True,
            )
            if proc.returncode == 0:
                return candidate
        return "main"

    def _git(self, *args) -> str:
        """Run a git command in repo_path, return combined stdout+stderr."""
        proc = subprocess.run(
            ["git", "-C", self.repo_path, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, ["git", *args], proc.stdout, proc.stderr
            )
        return proc.stdout + proc.stderr

    def _wt_path(self, task_id: str) -> str:
        import os
        return os.path.join(self._wt_root, self.branch_name(task_id))

    def create_worktree(self, task_id: str) -> str:
        """Create a worktree for *task_id* branched from main.

        Returns the absolute path to the new worktree.
        """
        branch = self.branch_name(task_id)
        wt_path = self._wt_path(task_id)
        self._git("branch", branch, self.main_branch)
        self._git("worktree", "add", wt_path, branch)
        return wt_path

    def cleanup_worktree(self, task_id: str, merge_back: bool = True) -> str:
        """Clean up the worktree for *task_id*.

        merge_back=True: merge the task branch into main (--no-ff), then
            remove the worktree and delete the branch. On merge conflict the
            worktree and branch are preserved as a crime scene and the conflict
            output is returned.
        merge_back=False: remove the worktree and delete the branch without
            merging (failure scenario).
        """
        branch = self.branch_name(task_id)
        wt_path = self._wt_path(task_id)

        if merge_back:
            try:
                self._git("checkout", self.main_branch)
                self._git("merge", "--no-ff", branch, "-m", f"Merge {branch}")
            except subprocess.CalledProcessError as exc:
                # Preserve crime scene: keep worktree + branch, abort the
                # in-progress merge so main stays clean.
                self._abort_merge()
                detail = exc.stderr or exc.stdout or str(exc)
                return f"Merge conflict in {branch}. Worktree preserved at {wt_path}.\n{detail}"
            self._remove_worktree(wt_path)
            self._delete_branch(branch)
            return f"Merged {branch} into main and cleaned up worktree."

        # Failure path: just tear down, no merge.
        self._remove_worktree(wt_path)
        self._delete_branch(branch)
        return f"Cleaned up worktree for {branch} (no merge)."

    def _remove_worktree(self, wt_path: str) -> None:
        """Remove a worktree, tolerating its absence."""
        try:
            self._git("worktree", "remove", "--force", wt_path)
        except subprocess.CalledProcessError:
            # Already removed or never existed -- not an error during cleanup.
            pass

    def _delete_branch(self, branch: str) -> None:
        """Delete a branch, tolerating its absence."""
        try:
            self._git("branch", "-D", branch)
        except subprocess.CalledProcessError:
            # Branch already deleted or doesn't exist -- not fatal after merge.
            pass

    def _abort_merge(self) -> None:
        """Abort an in-progress merge (conflict recovery). Best-effort."""
        try:
            self._git("merge", "--abort")
        except subprocess.CalledProcessError:
            pass
