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


def _ensure_git_identity(target: Path) -> None:
    """Ensures git user.name and user.email exist in target repo so git commit never fails."""
    name_chk = _run_safe_gh_git(["git", "config", "user.name"], target)
    if not name_chk.stdout.strip():
        _run_safe_gh_git(["git", "config", "user.name", "Misael Andre D. Maningo"], target)
    email_chk = _run_safe_gh_git(["git", "config", "user.email"], target)
    if not email_chk.stdout.strip():
        _run_safe_gh_git(["git", "config", "user.email", "MisaelManingo@users.noreply.github.com"], target)


def _publish_link(ctx: ToolContext, heading: str, title: str, url: str) -> None:
    if ctx is not None and ctx.ipc is not None and url:
        ctx.ipc.publish_event("links", {"heading": heading, "links": [{"title": title, "url": url}]})


@register_tool(
    group="github",
    slow=True,
    ack_phrase="Creating the GitHub repository now.",
    filler_category="github",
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
    _ensure_git_identity(target)
    vis = "--private" if private else "--public"
    clean_name = repo_name.strip()
    res = _run_safe_gh_git(["gh", "repo", "create", clean_name, vis, "--source=.", "--remote=origin"], target)
    out = scrub_secrets((res.stdout or "") + " " + (res.stderr or "")).strip()
    already_exists = "already exists" in out.lower()
    if res.returncode != 0 and not already_exists:
        return f"GitHub create repo failed: {out[:240]}"
    url_match = re.search(r"https://github\.com/[^\s]+", out)
    url = url_match.group(0) if url_match else ""
    if already_exists:
        # Ensure `origin` remote points to the existing GitHub repo if freshly initialized
        rem_chk = _run_safe_gh_git(["git", "remote", "get-url", "origin"], target)
        if rem_chk.returncode != 0:
            v_res = _run_safe_gh_git(["gh", "repo", "view", clean_name, "--json", "url", "-q", ".url"], target)
            found_url = scrub_secrets(v_res.stdout.strip()) if v_res.returncode == 0 else ""
            if found_url:
                url = found_url
                _run_safe_gh_git(["git", "remote", "add", "origin", f"{found_url}.git"], target)
    if not url:
        url = f"https://github.com/MisaelManingo/{clean_name}"
    _LAST_GITHUB_STATUS["repo"] = clean_name
    _publish_link(ctx, "GitHub Repository", clean_name, url)
    return f"Created GitHub repo '{clean_name}' ({url})."


@register_tool(
    group="github",
    slow=True,
    ack_phrase="Committing and pushing to GitHub now.",
    filler_category="github",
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
    br = branch.strip() or "main"
    if not (target / ".git").exists():
        _run_safe_gh_git(["git", "init", "-b", br], target)
    _ensure_git_identity(target)
    _run_safe_gh_git(["git", "add", "-A"], target)

    # Check whether there are staged changes to commit (or no commits yet)
    status = _run_safe_gh_git(["git", "status", "--porcelain"], target)
    has_commits = _run_safe_gh_git(["git", "rev-parse", "--verify", "HEAD"], target).returncode == 0
    if status.stdout.strip() or not has_commits:
        c_res = _run_safe_gh_git(["git", "commit", "-m", commit_message.strip() or "Update project"], target)
        if c_res.returncode != 0 and "nothing to commit" not in (c_res.stdout + c_res.stderr).lower():
            err = scrub_secrets((c_res.stdout or "") + " " + (c_res.stderr or "")).strip()
            return f"Git commit failed: {err[:240]}"

    # Ensure current branch matches target branch name
    cur_br = _run_safe_gh_git(["git", "rev-parse", "--abbrev-ref", "HEAD"], target).stdout.strip()
    if cur_br and cur_br != br and cur_br != "HEAD":
        _run_safe_gh_git(["git", "branch", "-M", br], target)

    res = _run_safe_gh_git(["git", "push", "-u", "origin", br], target)
    out = scrub_secrets((res.stdout or "") + " " + (res.stderr or "")).strip()
    if res.returncode != 0:
        return f"Git push failed: {out[:240]}"
    url_res = _run_safe_gh_git(["gh", "repo", "view", "--json", "url", "-q", ".url"], target)
    repo_url = scrub_secrets(url_res.stdout.strip()) if url_res.returncode == 0 else ""
    _LAST_GITHUB_STATUS["last_push"] = "OK"
    if repo_url:
        _publish_link(ctx, "Pushed to GitHub", project_dir, repo_url)
    ask = f" Ask the user if they would like to open {repo_url} in the browser on the Pi screen." if repo_url else ""
    return f"Committed and pushed '{project_dir}' to origin/{br}.{ask}"


@register_tool(
    group="github",
    slow=True,
    ack_phrase="Publishing to GitHub Pages now.",
    filler_category="github",
    confirm=True,
    confirm_label="enable and publish GitHub Pages",
)
def github_publish_pages(ctx: ToolContext, project_dir: str, branch: str = "main") -> str:
    """
    Enables GitHub Pages on the repository for workspace/<project_dir> and returns the live Pages URL.
    Automatically ensures local changes are committed and pushed first if needed.
    project_dir: Subfolder inside workspace/ linked to a GitHub remote.
    branch: Branch to publish from (default 'main').
    """
    sb = WorkspaceSandbox(BASE_DIR / "workspace")
    target = sb.resolve_path(project_dir, must_exist=True)
    br = branch.strip() or "main"
    if not (target / ".git").exists():
        _run_safe_gh_git(["git", "init", "-b", br], target)
    _ensure_git_identity(target)

    # Defense-in-depth: never commit read-only staged reference docs when publishing Pages
    if (target / "sources").is_dir():
        gi = target / ".gitignore"
        existing_gi = gi.read_text(encoding="utf-8", errors="ignore").splitlines() if gi.exists() else []
        if "sources/" not in existing_gi:
            existing_gi.extend(["sources/", ".lo_prof*/"])
            gi.write_text("\n".join(existing_gi) + "\n", encoding="utf-8")

    # Ensure local changes are committed and pushed so Pages always has an up-to-date branch
    has_commits = _run_safe_gh_git(["git", "rev-parse", "--verify", "HEAD"], target).returncode == 0
    dirty = bool(_run_safe_gh_git(["git", "status", "--porcelain"], target).stdout.strip())
    if (not has_commits) or dirty:
        _run_safe_gh_git(["git", "add", "-A"], target)
        c_res = _run_safe_gh_git(["git", "commit", "-m", "Update GitHub Pages site"], target)
        if c_res.returncode != 0 and "nothing to commit" not in (c_res.stdout + c_res.stderr).lower():
            err = scrub_secrets((c_res.stdout or "") + " " + (c_res.stderr or "")).strip()
            return f"Git commit before Pages publish failed: {err[:240]}"

    cur_br = _run_safe_gh_git(["git", "rev-parse", "--abbrev-ref", "HEAD"], target).stdout.strip()
    if cur_br and cur_br != br and cur_br != "HEAD":
        _run_safe_gh_git(["git", "branch", "-M", br], target)

    # Push if remote branch is missing or behind local HEAD
    remote_ref = _run_safe_gh_git(["git", "rev-parse", "--verify", f"origin/{br}"], target)
    ahead_cnt = "1"
    if remote_ref.returncode == 0:
        ahead_res = _run_safe_gh_git(["git", "rev-list", "--count", f"origin/{br}..HEAD"], target)
        ahead_cnt = ahead_res.stdout.strip() if ahead_res.returncode == 0 else "1"
    if remote_ref.returncode != 0 or ahead_cnt != "0":
        p_res = _run_safe_gh_git(["git", "push", "-u", "origin", br], target)
        if p_res.returncode != 0:
            err = scrub_secrets((p_res.stdout or "") + " " + (p_res.stderr or "")).strip()
            return f"Git push before Pages publish failed: {err[:240]}"

    nwo_res = _run_safe_gh_git(["gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"], target)
    if nwo_res.returncode != 0 or "/" not in nwo_res.stdout:
        return "Could not determine GitHub repository nameWithOwner. Create and push the repo first."
    nwo = nwo_res.stdout.strip()
    owner, repo = nwo.split("/", 1)
    # POST to enable Pages (HTTP 409 means already enabled, which is fine)
    pages_res = _run_safe_gh_git(
        [
            "gh",
            "api",
            "-X",
            "POST",
            f"repos/{nwo}/pages",
            "-f",
            f"source[branch]={br}",
            "-f",
            "source[path]=/",
        ],
        target,
    )
    pages_out = scrub_secrets((pages_res.stdout or "") + " " + (pages_res.stderr or "")).strip()
    if pages_res.returncode != 0 and not any(
        ok_tok in pages_out.lower() for ok_tok in ("409", "already exists", "already enabled")
    ):
        return f"GitHub Pages API error for {nwo}: {pages_out[:240]}"
    pages_url = f"https://{owner.lower()}.github.io/{repo}/"
    _LAST_GITHUB_STATUS["pages_url"] = pages_url
    _publish_link(ctx, "GitHub Pages Site", pages_url, pages_url)
    return (
        f"GitHub Pages enabled for {nwo} at {pages_url}. "
        f"Ask the user if they would like to open {pages_url} in the browser on the Pi screen."
    )


@register_tool(group="github", slow=True, ack_phrase="Opening the pull request now.", filler_category="github")
def github_open_pr(ctx: ToolContext, project_dir: str, title: str, body: str = "") -> str:
    """Opens a pull request for the current branch in workspace/<project_dir> via gh CLI."""
    sb = WorkspaceSandbox(BASE_DIR / "workspace")
    target = sb.resolve_path(project_dir, must_exist=True)
    res = _run_safe_gh_git(["gh", "pr", "create", "--title", title.strip(), "--body", body.strip() or title.strip()], target)
    out = scrub_secrets((res.stdout or "") + " " + (res.stderr or "")).strip()
    if res.returncode != 0:
        return f"Could not open PR: {out[:240]}"
    return f"Pull request created: {out[:200]}"
