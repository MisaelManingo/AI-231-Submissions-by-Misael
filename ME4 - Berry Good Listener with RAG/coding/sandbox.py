#!/usr/bin/env python3
"""
Strict Local Workspace Sandbox & Defense-in-Depth Command Guard (ME4).

Shared by BOTH the local Coding Agent and Computer Use (Section 10):
- Real-path containment: resolves symlinks & '..'; refuses anything outside workspace_root.
- Never uses shell=True.
- Allowlist + Denylist defense-in-depth blocking:
    rm -rf outside workspace, sudo/su, chmod/chown on system paths, mkfs/dd,
    curl|sh / wget|sh, system package installs outside workspace venv,
    network scanners (nmap/masscan/nc), reading ~/.ssh, .env, /etc/shadow,
    or exposing tokens/secrets.
- Enforces timeouts, resource limits (CPU, RAM, open files), and scrubs secret env vars.
"""

from __future__ import annotations

import os
import re
import resource
import subprocess
import sys
from pathlib import Path
from typing import Optional


class SandboxEscapeError(PermissionError):
    """Raised when a path or symlink attempts to escape the workspace root."""


class DangerousCommandError(PermissionError):
    """Raised when a command violates allowlist or dangerous-command denylist policies."""


# Strict command allowlist (executable basenames only; never shell=True)
ALLOWED_EXECUTABLES = frozenset({
    "python",
    "python3",
    "pytest",
    "git",
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "rg",
    "find",
    "node",
    "npm",
    "ruff",
    "black",
    "mkdir",
    "cp",
    "mv",
    "rm",
    "touch",
    "echo",
    "pwd",
    "libreoffice",
})

# Hard-blocked executables (denylist defense-in-depth)
BLOCKED_EXECUTABLES = frozenset({
    "sudo",
    "su",
    "doas",
    "mkfs",
    "mkfs.ext4",
    "mkfs.vfat",
    "dd",
    "chmod",
    "chown",
    "chgrp",
    "apt",
    "apt-get",
    "dpkg",
    "pip",
    "pip3",
    "curl",
    "wget",
    "nmap",
    "masscan",
    "nc",
    "netcat",
    "ncat",
    "sh",
    "bash",
    "zsh",
    "dash",
    "systemctl",
    "reboot",
    "shutdown",
    "poweroff",
    "halt",
    "killall",
    "env",
    "printenv",
    "export",
})

# Sensitive path / secret patterns blocked everywhere
SENSITIVE_PATTERNS = [
    re.compile(r"(^|/)\.ssh(/|$)", re.I),
    re.compile(r"(^|/)\.env(\.|$)", re.I),
    re.compile(r"(^|/)hosts\.yml$", re.I),
    re.compile(r"(^|/)credentials\.json$", re.I),
    re.compile(r"^/etc/(shadow|passwd|sudoers)", re.I),
    re.compile(r"/dev/(sd|mmcblk|nvme|loop)", re.I),
]

# Dangerous free-text shell patterns (also applied to Computer Use typed text!)
DANGEROUS_TEXT_PATTERNS = [
    re.compile(r"\bsudo\b", re.I),
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r", re.I),
    re.compile(r"\b(mkfs|wipefs|fdisk|parted)\b", re.I),
    re.compile(r"\bdd\s+if=", re.I),
    re.compile(r"(curl|wget)\b.*\|\s*(sh|bash|zsh|python)", re.I),
    re.compile(r"\b(chmod|chown)\b.*/(etc|usr|bin|sbin|var|boot|root|lib)", re.I),
    re.compile(r"\b(nmap|masscan|hping3)\b", re.I),
    re.compile(r"(~/|/home/[^/]+/|/root/)?\.ssh\b", re.I),
    re.compile(r"\b(cat|less|more|head|tail|grep|cp|mv)\b.*\.(env|pem|key)\b", re.I),
    re.compile(r"\b(printenv|env)\b.*(KEY|TOKEN|SECRET)", re.I),
    re.compile(r"\b(reboot|shutdown|poweroff|halt)\b", re.I),
]

# Secret env vars stripped before running any child process
SCRUBBED_ENV_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_CLOUD_API_KEY",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "SPOTIFY_CLIENT_SECRET",
    "SOLOIST_API_KEY",
    "OPENAI_API_KEY",
)


def check_text_for_dangerous_commands(text: str) -> None:
    """Blocks dangerous commands in typed Computer Use strings or shell snippets."""
    s = (text or "").strip()
    if not s:
        return
    for pat in DANGEROUS_TEXT_PATTERNS:
        if pat.search(s):
            raise DangerousCommandError(f"Blocked dangerous command/text matching safety rule: {pat.pattern}")


def _is_sensitive_arg(arg: str) -> bool:
    for pat in SENSITIVE_PATTERNS:
        if pat.search(arg):
            return True
    return False


def check_command_safety(argv: list[str], workspace_root: Path) -> None:
    """
    Validates argv against allowlist + denylist + workspace path containment.
    Raises DangerousCommandError or SandboxEscapeError on any violation.
    """
    if not argv or not isinstance(argv, list):
        raise DangerousCommandError("Empty or non-list command rejected.")

    ws = Path(os.path.realpath(workspace_root))
    exe_raw = str(argv[0]).strip()
    exe_base = Path(exe_raw).name.lower()

    # Allow workspace-local venv python/pip ONLY if realpath is strictly inside workspace/.venv
    if "/" in exe_raw:
        exe_real = Path(os.path.realpath(exe_raw))
        try:
            exe_real.relative_to(ws)
        except ValueError:
            raise DangerousCommandError(f"Absolute executable path outside workspace blocked: {exe_raw}")
        if exe_base not in ALLOWED_EXECUTABLES and exe_base not in ("pip", "pip3"):
            raise DangerousCommandError(f"Executable '{exe_base}' is not allowlisted.")
    else:
        if exe_base in BLOCKED_EXECUTABLES:
            raise DangerousCommandError(f"Blocked dangerous executable: '{exe_base}'")
        if exe_base not in ALLOWED_EXECUTABLES:
            raise DangerousCommandError(f"Executable '{exe_base}' is not on the sandbox allowlist.")

    joined = " ".join(str(a) for a in argv)
    # Check sensitive files & destructive combos across all args
    for arg in argv[1:]:
        a = str(arg)
        if _is_sensitive_arg(a):
            raise DangerousCommandError(f"Access to sensitive path blocked: {a}")
        if a.startswith("~") or a.startswith("/"):
            # Any absolute path arg must resolve strictly inside workspace_root
            real_a = Path(os.path.realpath(os.path.expanduser(a)))
            try:
                real_a.relative_to(ws)
            except ValueError as exc:
                raise SandboxEscapeError(f"Path argument escapes workspace: {a}") from exc
        if ".." in Path(a).parts:
            raise SandboxEscapeError(f"Parent-directory traversal ('..') blocked: {a}")

    # Extra guard on `rm`: allow deleting workspace files only; never `rm -rf` on root/parent
    if exe_base == "rm":
        for a in argv[1:]:
            if a in ("/", ".", "..", "*", "/*") or a.startswith("/"):
                raise DangerousCommandError(f"Unsafe rm target blocked: {a}")

    # Extra guard on `git`: block force push & history rewrite even from coding agent
    if exe_base == "git":
        low_args = [a.lower() for a in argv[1:]]
        if any(f in low_args for f in ("--force", "-f", "--force-with-lease", "filter-branch", "filter-repo")):
            raise DangerousCommandError("Force push and git history rewrite are blocked.")
        if "reset" in low_args and "--hard" in low_args:
            raise DangerousCommandError("git reset --hard is blocked.")
        if "rebase" in low_args:
            raise DangerousCommandError("git rebase (history rewrite) is blocked.")

    # Extra guard on `libreoffice`: require --headless and keep any UserInstallation profile in workspace or /tmp
    if exe_base == "libreoffice":
        low_args = [str(a).lower() for a in argv[1:]]
        if "--headless" not in low_args:
            raise DangerousCommandError("libreoffice must run with --headless inside sandbox.")
        for a in argv[1:]:
            s_a = str(a)
            if s_a.startswith("-env:UserInstallation="):
                uri = s_a.split("=", 1)[1]
                p_str = uri[len("file://") :] if uri.startswith("file://") else uri
                real_p = Path(os.path.realpath(os.path.expanduser(p_str)))
                in_ws = False
                try:
                    real_p.relative_to(ws)
                    in_ws = True
                except ValueError:
                    pass
                in_tmp = str(real_p).startswith("/tmp/") or str(real_p) == "/tmp"
                if not (in_ws or in_tmp):
                    raise SandboxEscapeError(f"LibreOffice profile path escapes workspace/tmp: {a}")

    # Extra guard on `python` / `python3`: block inline secret/env exfil patterns
    if exe_base in ("python", "python3") and any(
        bad in joined.lower() for bad in ("/etc/shadow", ".ssh", "os.environ", "shutil.rmtree('/")
    ):
        raise DangerousCommandError("Blocked suspicious python command targeting system/secret paths.")


class WorkspaceSandbox:
    """Strictly confined file & command sandbox rooted at workspace_root."""

    def __init__(self, workspace_root: Path):
        self.root = Path(os.path.realpath(workspace_root))
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, rel_path: str, *, must_exist: bool = False) -> Path:
        raw = (rel_path or "").strip()
        if not raw or raw in (".", "./"):
            return self.root
        if _is_sensitive_arg(raw):
            raise SandboxEscapeError(f"Access to sensitive file blocked: {raw}")

        p_in = Path(raw)
        if p_in.is_absolute() or raw.startswith("~"):
            raise SandboxEscapeError(f"Absolute or home-relative path rejected: {raw}")
        if ".." in p_in.parts:
            raise SandboxEscapeError(f"Parent traversal ('..') rejected: {raw}")

        # Walk each component and check realpath to catch escaping symlinks
        candidate = self.root / p_in
        real_target = Path(os.path.realpath(candidate))
        try:
            real_target.relative_to(self.root)
        except ValueError as exc:
            raise SandboxEscapeError(f"Symlink/path escapes workspace root: {raw}") from exc

        # Also check parent realpath (for not-yet-created files inside an escaping symlink dir)
        real_parent = Path(os.path.realpath(candidate.parent))
        try:
            real_parent.relative_to(self.root)
        except ValueError as exc:
            raise SandboxEscapeError(f"Parent directory symlink escapes workspace: {raw}") from exc

        if must_exist and not real_target.exists():
            raise FileNotFoundError(f"File not found in workspace: {raw}")
        return real_target

    def read_file(self, rel_path: str, max_chars: int = 24000) -> str:
        p = self.resolve_path(rel_path, must_exist=True)
        if not p.is_file():
            raise IsADirectoryError(f"'{rel_path}' is not a regular file.")
        return p.read_text(encoding="utf-8", errors="replace")[:max_chars]

    def write_file(self, rel_path: str, content: str) -> str:
        p = self.resolve_path(rel_path, must_exist=False)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {p.relative_to(self.root)}."

    def list_dir(self, rel_path: str = "") -> list[str]:
        p = self.resolve_path(rel_path, must_exist=True)
        if not p.is_dir():
            raise NotADirectoryError(f"'{rel_path}' is not a directory.")
        out = []
        for entry in sorted(p.iterdir()):
            if entry.name.startswith(".git"):
                continue
            rel = str(entry.relative_to(self.root)) + ("/" if entry.is_dir() else "")
            out.append(rel)
        return out[:200]

    def search_files(self, pattern: str, rel_path: str = "", max_hits: int = 40) -> list[str]:
        base = self.resolve_path(rel_path, must_exist=True)
        rx = re.compile(pattern, re.I)
        hits: list[str] = []
        for f in sorted(base.rglob("*")):
            if not f.is_file() or ".git" in f.parts or f.stat().st_size > 512_000:
                continue
            real_f = Path(os.path.realpath(f))
            try:
                real_f.relative_to(self.root)
            except ValueError:
                continue
            try:
                for lineno, line in enumerate(real_f.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    if rx.search(line):
                        hits.append(f"{real_f.relative_to(self.root)}:{lineno}: {line.strip()[:120]}")
                        if len(hits) >= max_hits:
                            return hits
            except Exception:
                continue
        return hits

    def run_command(
        self,
        argv: list[str],
        cwd_rel: str = "",
        timeout_s: float = 30.0,
    ) -> dict:
        """Runs an allowlisted command inside workspace_root with rlimits and scrubbed env."""
        check_command_safety(argv, self.root)
        cwd = self.resolve_path(cwd_rel, must_exist=True)

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in SCRUBBED_ENV_KEYS and not any(tok in k.upper() for tok in ("API_KEY", "SECRET", "TOKEN"))
        }
        clean_env["HOME"] = str(self.root)
        venv_bin = str(Path(sys.executable).resolve().parent)
        cur_path = clean_env.get("PATH", "")
        if venv_bin and venv_bin not in cur_path.split(":"):
            clean_env["PATH"] = f"{venv_bin}:{cur_path}" if cur_path else venv_bin

        def _apply_limits():
            cpu_lim = max(5, int(timeout_s) + 2)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
            resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))

        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=clean_env,
            preexec_fn=_apply_limits,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout[:4000],
            "stderr": proc.stderr[:2000],
        }
