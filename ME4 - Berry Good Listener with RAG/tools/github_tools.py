#!/usr/bin/env python3
"""
Safe GitHub CLI (`gh`) & Git Tools for Berry Good Listener w/ RAG (ME4).

Section 10 rules:
- Allowed: create repo, commit, normal push, enable & publish GitHub Pages, open PRs, status.
- Hard-blocked: delete repo, force push, history rewrite (rebase, reset --hard, filter-branch),
  secret changes (`gh secret`), and `gh api` calls using DELETE.
- Tokens NEVER appear in prompts, return strings, or logs.
- Redundancy confirmation enforced on create repo, push, and publish Pages.
- After pushing or publishing Pages, instructs Berry to ask whether to open the URL in Chromium.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Optional

from agent.conversation_log import scrub_secrets
from coding.sandbox import DangerousCommandError, WorkspaceSandbox
from config import BASE_DIR
from tools.registry import ToolContext, register_tool


_LAST_GITHUB_STATUS = {"repo": "", "branch": "", "dirty": False, "last_push": "", "pages_url": ""}


def check_github_command_safety(argv: list[str]) -> None:
    """Defense-in-depth validator blocking destructive git/gh operations."""
    if not argv:
        raise DangerousCommandError("Empty GitHub/git command.")
    exe = Path(argv[0]).name.lower()
    if exe not in ("gh", "git"):
        raise DangerousCommandError(f"Only gh/git allowed here, got '{exe}'.")

    low = [str(a).lower() for a in argv[1:]]
    joined = " ".join(low)

    if exe == "gh":
        if len(low) >= 2 and low[0] == "repo" and low[1] == "delete":
            raise DangerousCommandError("Blocked: deleting GitHub repositories is strictly forbidden.")
        if low and low[0] == "secret":
            raise DangerousCommandError("Blocked: modifying GitHub secrets is strictly forbidden.")
        if low and low[0] == "api":
            if any(tok in low for tok in ("-xdelete", "delete")) or re.search(r"(-x|--method)\s+delete\b", joined):
                raise DangerousCommandError("Blocked: gh api DELETE requests are strictly forbidden.")
    elif exe == "git":
        if any(tok in low for tok in ("--force", "-f", "--force-with-lease", "filter-branch", "filter-repo")):
            raise DangerousCommandError("Blocked: force push and history rewrite are strictly forbidden.")
        if "rebase" in low:
            raise DangerousCommandError("Blocked: git rebase (history rewrite) is strictly forbidden.")
        if "reset" in low and "--hard" in low:
            raise DangerousCommandError("Blocked: git reset --hard is strictly forbidden.")


def _run_safe_gh_git(argv: list[str], cwd: Path, timeout_s: float = 30.0) -> subprocess.CompletedProcess:
    check_github_command_safety(argv)
    return subprocess.run(
        argv,
        cwd=str(cwd),
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def get_cached_git_summary(workspace_dir: Optional[Path] = None) -> dict:
    """Returns concise repo/branch/dirty/push/Pages summary for LCD page 1."""
    ws = Path(workspace_dir or (BASE_DIR / "workspace"))
    # Prefer most recently modified git repo inside workspace, else ME4 root
    target = BASE_DIR
    if ws.exists():
        repos = [p.parent for p in ws.glob("*/.git")]
        if repos:
            target = max(repos, key=lambda p: p.stat().st_mtime)
    try:
        br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(target), capture_output=True, text=True, timeout=2).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(target), capture_output=True, text=True, timeout=2).stdout.strip()
        _LAST_GITHUB_STATUS["repo"] = target.name
        _LAST_GITHUB_STATUS["branch"] = br or "main"
        _LAST_GITHUB_STATUS["dirty"] = bool(st)
    except Exception:
        pass
    return dict(_LAST_GITHUB_STATUS)


@register_tool(
    group="github",
    slow=True,
    ack_phrase="Creating the GitHub repository now.",
    confirm=True,
    confirm_label="create a GitHub repository",
)
def github_create_repo(ctx: ToolContext, project_dir: str, repo_name: str, private: bool = False) -> str:
    """
    Initializes a git repo in workspace/<project_dir> and creates a GitHub repository via gh CLI.
    project_dir: Subfolder name inside workspace/.
    repo_name: New repository name on GitHub.
    private: Set true for a private repo (default public).
    """
    sb = WorkspaceSandbox(BASE_DIR / "workspace")
    target = sb.resolve_path(project_dir, must_exist=True)
    if not (target / ".git").exists():
        _run_safe_gh_git(["git", "init", "-b", "main"], target)
    vis = "--private" if private else "--public"
    res = _run_safe_gh_git(["gh", "repo", "create", repo_name.strip(), vis, "--source=.", "--remote=origin"], target)
    out = scrub_secrets((res.stdout or "") + " " + (res.stderr or "")).strip()
    if res.returncode != 0:
        return f"GitHub create repo failed: {out[:240]}"
    url = out.splitlines()[0].strip() if out else f"https://github.com/{repo_name}"
    _LAST_GITHUB_STATUS["repo"] = repo_name
    return f"Created GitHub repo '{repo_name}' ({url})."


@register_tool(
    group="github",
    slow=True,
    ack_phrase="Committing and pushing to GitHub now.",
    confirm=True,
    confirm_label="commit and push to GitHub",
)
def github_commit_and_push(ctx: ToolContext, project_dir: str, commit_message: str, branch: str = "main") -> str:
    """
    Stages all files inside workspace/<project_dir>, commits, and performs a normal (non-force) push.
    project_dir: Subfolder inside workspace/.
    commit_message: Concise commit message.
    branch: Target branch name (default 'main').
    """
    sb = WorkspaceSandbox(BASE_DIR / "workspace")
    target = sb.resolve_path(project_dir, must_exist=True)
    _run_safe_gh_git(["git", "add", "-A"], target)
    _run_safe_gh_git(["git", "commit", "-m", commit_message.strip()], target)
    res = _run_safe_gh_git(["git", "push", "-u", "origin", branch.strip()], target)
    out = scrub_secrets((res.stdout or "") + " " + (res.stderr or "")).strip()
    if res.returncode != 0:
        return f"Git push failed: {out[:240]}"
    url_res = _run_safe_gh_git(["gh", "repo", "view", "--json", "url", "-q", ".url"], target)
    repo_url = scrub_secrets(url_res.stdout.strip()) if url_res.returncode == 0 else ""
    _LAST_GITHUB_STATUS["last_push"] = "OK"
    ask = f" Ask the user if they would like to open {repo_url} in the browser on the Pi screen." if repo_url else ""
    return f"Committed and pushed '{project_dir}' to origin/{branch}.{ask}"


@register_tool(
    group="github",
    slow=True,
    ack_phrase="Publishing to GitHub Pages now.",
    confirm=True,
    confirm_label="enable and publish GitHub Pages",
)
def github_publish_pages(ctx: ToolContext, project_dir: str, branch: str = "main") -> str:
    """
    Enables GitHub Pages on the repository for workspace/<project_dir> and returns the live Pages URL.
    project_dir: Subfolder inside workspace/ linked to a GitHub remote.
    branch: Branch to publish from (default 'main').
    """
    sb = WorkspaceSandbox(BASE_DIR / "workspace")
    target = sb.resolve_path(project_dir, must_exist=True)
    nwo_res = _run_safe_gh_git(["gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"], target)
    if nwo_res.returncode != 0 or "/" not in nwo_res.stdout:
        return "Could not determine GitHub repository nameWithOwner. Push the repo first."
    nwo = nwo_res.stdout.strip()
    owner, repo = nwo.split("/", 1)
    # POST to enable Pages (never DELETE)
    _run_safe_gh_git(
        [
            "gh",
            "api",
            "-X",
            "POST",
            f"repos/{nwo}/pages",
            "-f",
            f"source[branch]={branch.strip()}",
            "-f",
            "source[path]=/",
        ],
        target,
    )
    pages_url = f"https://{owner.lower()}.github.io/{repo}/"
    _LAST_GITHUB_STATUS["pages_url"] = pages_url
    return (
        f"GitHub Pages enabled for {nwo} at {pages_url}. "
        f"Ask the user if they would like to open {pages_url} in the browser on the Pi screen."
    )


@register_tool(group="github", slow=True, ack_phrase="Opening the pull request now.")
def github_open_pr(ctx: ToolContext, project_dir: str, title: str, body: str = "") -> str:
    """Opens a pull request for the current branch in workspace/<project_dir> via gh CLI."""
    sb = WorkspaceSandbox(BASE_DIR / "workspace")
    target = sb.resolve_path(project_dir, must_exist=True)
    res = _run_safe_gh_git(["gh", "pr", "create", "--title", title.strip(), "--body", body.strip() or title.strip()], target)
    out = scrub_secrets((res.stdout or "") + " " + (res.stderr or "")).strip()
    if res.returncode != 0:
        return f"Could not open PR: {out[:240]}"
    return f"Pull request created: {out[:200]}"
