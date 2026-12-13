"""Skill management -- SKILL.md-compatible skills for Tema_Q-Agent.

v12.0.0: introduces a ``skill/`` directory at the workspace root (or
the Tema_Q-Agent repo root) where users can drop SKILL.md-format
skills.  Each skill is a folder containing a ``SKILL.md`` file with
YAML frontmatter (``name``, ``description``) and a Markdown body with
instructions.

Skills can be used in three ways:

  1. **Auto-invoke (default).**  The system prompt lists every
     available skill with its ``description``.  When the user's task
     matches a skill, the model reads ``skill/<name>/SKILL.md`` via
     the built-in ``read`` tool and follows the instructions.
     No explicit command is needed.

  2. **Explicit slash command.**  The user types ``/<skill_name>`` in
     the prompt input.  The skill content is loaded and activated for
     the session (appended to the system prompt).  Optional arguments
     after the command become the user prompt for the turn:
     ``/<skill_name> <prompt>``.

  3. **On-demand fetch.**  If ``/<skill_name>`` refers to a skill that
     is not present locally, the agent tries to download it from
     ``https://github.com/ek15072809/<skill_name>`` automatically
     (within Python, before any LLM call) and install it into
     ``skill/<skill_name>/``.

SKILL.md format (standard frontmatter + body)::

    ---
    name: my-skill
    description: Use this skill when the user asks to ...
    ---

    # My Skill

    Detailed instructions for the model ...

The ``name`` field is optional (the directory name is used as
fallback).  The ``description`` field is shown in the system prompt so
the model can decide when to auto-invoke.  The body can reference
other files in the same directory (e.g. ``scripts/foo.py``); the model
can read them with ``read("skill/<name>/scripts/foo.py")``.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich.console import Console

# --- configuration ---------------------------------------------------------

#: Name of the directory that holds skills.
SKILL_DIR_NAME = "skill"

#: Name of the skill definition file inside each skill folder.
SKILL_FILENAME = "SKILL.md"

#: v13.0.0: skills are published as sub-folders of a single repo,
#: ``Tema_Q-Agent-skill``.  Each skill lives at
#: ``https://github.com/ek15072809/Tema_Q-Agent-skill/tree/main/<name>``.
#: We download the whole repo archive and extract just the ``<name>``
#: sub-folder into ``skill/<name>/``.
GITHUB_SKILL_REPO = "Tema_Q-Agent-skill"

#: Base URL shown to the user in error messages.
GITHUB_SKILL_URL_TEMPLATE = (
    "https://github.com/ek15072809/{repo}/tree/main/{name}".format(
        repo=GITHUB_SKILL_REPO, name="{name}",
    )
)

#: GitHub codeload archive URLs (tried in order).  The archive contains
#: the *entire* repo; :func:`fetch_skill_from_github` extracts only the
#: ``<name>/`` sub-folder.
GITHUB_ARCHIVE_URLS = [
    "https://codeload.github.com/ek15072809/{repo}/zip/refs/heads/main",
    "https://codeload.github.com/ek15072809/{repo}/zip/refs/heads/master",
]

#: Network timeout (seconds) for fetching a skill from GitHub.
FETCH_TIMEOUT = 20

#: Maximum SKILL.md size in bytes (matches the standard 32 KB limit).
MAX_SKILL_MD_BYTES = 32 * 1024


# --- data structures -------------------------------------------------------


@dataclass
class SkillInfo:
    """Metadata for a discovered skill."""

    name: str
    description: str
    path: Path  # absolute path to SKILL.md
    body: str = ""  # full Markdown body (without frontmatter)

    @property
    def dir(self) -> Path:
        return self.path.parent


# --- path resolution -------------------------------------------------------


def _package_parent() -> Path:
    """Return the directory containing the ``temaq_agent`` package."""
    return Path(__file__).resolve().parent.parent


def _pip_skill_dir() -> Path:
    """v16.0.0: return the centralised skill directory used in pip mode.

    When the agent is installed via pip, skills live under
    ``~/.temaq/skill`` regardless of the launch directory.  This lets
    the user maintain a single skill library instead of per-project
    ``skill/`` folders scattered across the filesystem.
    """
    from .config import TEMAQ_HOME
    skill_dir = TEMAQ_HOME / SKILL_DIR_NAME
    skill_dir.mkdir(parents=True, exist_ok=True)
    return skill_dir


def skill_search_paths(workspace: Path) -> List[Path]:
    """Return the list of directories to search for skills, in priority order.

    v16.0.0: in pip-installed mode the search list is reduced to a
    single centralised directory ``~/.temaq/skill`` so the same skill
    library is available no matter where the user launches ``temaq``.

    Cloned-repo behaviour is unchanged:
      1. ``<workspace>/skill`` -- the user's project (primary).
      2. ``<package_parent>/skill`` -- the Tema_Q-Agent repo root (for
         bundled skills shipped with the agent itself).
    """
    from .config import IS_PIP_INSTALLED
    if IS_PIP_INSTALLED:
        return [_pip_skill_dir()]
    return [
        Path(workspace) / SKILL_DIR_NAME,
        _package_parent() / SKILL_DIR_NAME,
    ]


def primary_skill_dir(workspace: Path) -> Path:
    """The directory where fetched/new skills are written.

    v14.1.0: fetched skills are installed into the project root's
    ``skill/`` directory (i.e. ``<Tema_Q-Agent>/skill/``), NOT the
    workspace.  This keeps skills separate from the user's working
    files.  The directory is created automatically on first use.

    v16.0.0: in pip-installed mode skills are written to the
    centralised ``~/.temaq/skill`` directory so they are shared across
    all projects.
    """
    from .config import IS_PIP_INSTALLED
    if IS_PIP_INSTALLED:
        return _pip_skill_dir()
    skill_dir = _package_parent() / SKILL_DIR_NAME
    skill_dir.mkdir(parents=True, exist_ok=True)
    return skill_dir


def resolve_skill_path(rel: str, workspace: Path) -> Optional[Path]:
    """Resolve a ``skill/...`` relative path to an absolute path.

    Searches the skill search paths in priority order (workspace first,
    then the project/repo root).  Returns the first existing match, or
    ``None`` if nothing was found.

    ``rel`` may be:
      * ``"skill"`` or ``"skill/"`` -- returns the first existing
        skill directory itself.
      * ``"skill/<name>"`` -- returns the skill folder.
      * ``"skill/<name>/<file>"`` -- returns a file inside a skill.
      * ``"<name>/<file>"`` (without the ``skill/`` prefix) -- also
        accepted for convenience.
    """
    norm = rel.replace("\\", "/").strip("/")
    # Strip a leading "skill/" prefix.
    if norm == "skill" or norm == "":
        for base in skill_search_paths(workspace):
            if base.is_dir():
                return base
        return None
    if norm.startswith("skill/"):
        norm = norm[len("skill/"):]
    for base in skill_search_paths(workspace):
        candidate = base / norm
        if candidate.exists():
            return candidate
    return None


# --- SKILL.md parsing ------------------------------------------------------

_FRONTMATTER_RE = re.compile(
    r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL,
)


def _parse_yaml_lite(text: str) -> Dict[str, str]:
    """Parse a tiny subset of YAML (``key: value`` lines).

    Used as a fallback when ``pyyaml`` is not installed.  Only handles
    flat string values (no nesting, no lists), which covers the
    ``name`` / ``description`` fields used by SKILL.md frontmatter.
    """
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip()
        val = val.strip()
        # Strip surrounding quotes.
        if len(val) >= 2 and val[0] in "\"'" and val[-1] == val[0]:
            val = val[1:-1]
        if key:
            out[key] = val
    return out


def _parse_frontmatter(text: str) -> Tuple[Dict[str, str], str]:
    """Split SKILL.md text into (frontmatter_dict, body).

    If there is no leading ``---`` block, returns ``({}, text)``.
    """
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw_fm, body = m.group(1), m.group(2)
    try:
        import yaml  # type: ignore
        fm = yaml.safe_load(raw_fm) or {}
        if not isinstance(fm, dict):
            fm = _parse_yaml_lite(raw_fm)
    except Exception:
        fm = _parse_yaml_lite(raw_fm)
    # Normalise values to strings.
    return {str(k): str(v) for k, v in fm.items()}, body


def parse_skill_md(text: str, fallback_name: str = "") -> Optional[SkillInfo]:
    """Parse SKILL.md content into a :class:`SkillInfo`.

    Returns ``None`` if the content is empty or unparseable.
    """
    if not text or not text.strip():
        return None
    if len(text.encode("utf-8")) > MAX_SKILL_MD_BYTES:
        # Truncate to the limit rather than rejecting outright, so an
        # oversized skill still loads (just with a truncated body).
        text = text.encode("utf-8")[:MAX_SKILL_MD_BYTES].decode(
            "utf-8", errors="ignore",
        )
    fm, body = _parse_frontmatter(text)
    name = fm.get("name") or fallback_name
    name = name.strip().lower().replace(" ", "-")
    description = fm.get("description", "").strip()
    return SkillInfo(
        name=name,
        description=description,
        path=Path(),  # filled in by the caller
        body=body.strip(),
    )


# --- discovery -------------------------------------------------------------


def discover_skills(workspace: Path) -> Dict[str, SkillInfo]:
    """Scan all skill search paths and return ``{name: SkillInfo}``.

    Skills found earlier in the search order take precedence over
    later duplicates.  A directory qualifies as a skill if it contains
    a ``SKILL.md`` file.
    """
    out: Dict[str, SkillInfo] = {}
    for base in skill_search_paths(workspace):
        if not base.is_dir():
            continue
        try:
            entries = sorted(base.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir():
                continue
            skill_md = entry / SKILL_FILENAME
            if not skill_md.is_file():
                continue
            name = entry.name
            if name in out:
                continue  # earlier search path wins
            try:
                text = skill_md.read_text(
                    encoding="utf-8", errors="replace",
                )
            except OSError:
                continue
            info = parse_skill_md(text, fallback_name=name)
            if info is None:
                continue
            info.path = skill_md.resolve()
            # The directory name is the canonical skill name (it is
            # what the slash command uses).  Override the frontmatter
            # ``name`` if it differs.
            info.name = name
            out[name] = info
    return out


def load_skill_content(name: str, workspace: Path) -> Optional[str]:
    """Return the full SKILL.md body for *name*, or ``None`` if missing."""
    for base in skill_search_paths(workspace):
        skill_md = base / name / SKILL_FILENAME
        if skill_md.is_file():
            try:
                text = skill_md.read_text(
                    encoding="utf-8", errors="replace",
                )
            except OSError:
                return None
            info = parse_skill_md(text, fallback_name=name)
            if info is not None:
                info.path = skill_md.resolve()
                return _format_skill_for_prompt(info, workspace)
            return text
    return None


def _format_skill_for_prompt(info: SkillInfo, workspace: Path) -> str:
    """Format a skill's content for injection into the system prompt."""
    header = f"# Skill: {info.name}"
    if info.description:
        header += f"\n# {info.description}"
    header += f"\n# (source: skill/{info.name}/{SKILL_FILENAME})"
    if info.body:
        return header + "\n\n" + info.body
    return header


# --- GitHub fetch ----------------------------------------------------------


def _safe_extract_zip(zip_bytes: bytes, dest: Path) -> bool:
    """Extract a zip archive into *dest*, preventing zip-slip.

    The archive's top-level directory (e.g. ``<name>-main/``) is
    stripped so that files land directly under *dest*.  Returns
    ``True`` on success, ``False`` on error.
    """
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = zf.namelist()
            if not names:
                return False
            # Determine the common top-level prefix (the repo folder).
            top_prefix = None
            for n in names:
                if not n or n.endswith("/"):
                    continue
                parts = n.split("/")
                if len(parts) < 2:
                    top_prefix = None
                    break
                candidate = parts[0] + "/"
                if top_prefix is None:
                    top_prefix = candidate
                elif top_prefix != candidate:
                    top_prefix = None
                    break
            for n in names:
                if n.endswith("/"):
                    continue
                # Strip the top-level prefix if present.
                rel = n
                if top_prefix and n.startswith(top_prefix):
                    rel = n[len(top_prefix):]
                if not rel:
                    continue
                target = (dest / rel).resolve()
                # Zip-slip guard.
                try:
                    target.relative_to(dest_resolved)
                except ValueError:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        return True
    except Exception:
        return False


def _safe_extract_subfolder(
    zip_bytes: bytes, dest: Path, subfolder: str,
) -> bool:
    """Extract only ``<subfolder>/`` from a zip archive into *dest*.

    v13.0.0: the skill repo archive contains many top-level folders
    (one per skill).  We only want the one named *subfolder*.  The
    archive's top-level repo directory (e.g. ``Tema_Q-Agent-skill-main/``)
    is stripped first, then only entries under ``<subfolder>/`` are
    extracted, landing directly under *dest*.

    Returns ``True`` if at least one file was extracted, ``False``
    otherwise.
    """
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    sub_lower = subfolder.lower()
    extracted_any = False
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = zf.namelist()
            if not names:
                return False
            # Determine the common top-level prefix (the repo folder).
            top_prefix = None
            for n in names:
                if not n or n.endswith("/"):
                    continue
                parts = n.split("/")
                if len(parts) < 2:
                    top_prefix = None
                    break
                candidate = parts[0] + "/"
                if top_prefix is None:
                    top_prefix = candidate
                elif top_prefix != candidate:
                    top_prefix = None
                    break
            for n in names:
                if n.endswith("/"):
                    continue
                rel = n
                if top_prefix and n.startswith(top_prefix):
                    rel = n[len(top_prefix):]
                if not rel:
                    continue
                # Only extract entries inside <subfolder>/.
                first_part = rel.split("/", 1)
                if not first_part:
                    continue
                if first_part[0].lower() != sub_lower:
                    continue
                # Strip the "<subfolder>/" prefix so files land at dest/.
                if len(first_part) > 1:
                    rel_inside = first_part[1]
                else:
                    continue  # the folder entry itself
                if not rel_inside:
                    continue
                target = (dest / rel_inside).resolve()
                try:
                    target.relative_to(dest_resolved)
                except ValueError:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_any = True
        return extracted_any
    except Exception:
        return False


def fetch_skill_from_github(
    name: str, workspace: Path, console: Optional[Console] = None,
) -> bool:
    """Download a skill from GitHub and install it into ``skill/<name>/``.

    v13.0.0: skills are published as sub-folders of the
    ``Tema_Q-Agent-skill`` repo.  This function downloads the whole
    repo archive (trying ``main`` first, then ``master``) and extracts
    only the ``<name>/`` sub-folder into ``skill/<name>/``.

    Returns ``True`` on success.  Errors are reported to *console* (if
    given) and the function returns ``False``.
    """
    name = name.strip().strip("/")
    if not name or "/" in name:
        if console:
            console.print(f"[red]Invalid skill name:[/] {name!r}")
        return False

    dest = primary_skill_dir(workspace) / name
    if dest.exists() and (dest / SKILL_FILENAME).is_file():
        # Already present (e.g. a race or a re-fetch request).
        return True

    last_err = ""
    for url_tmpl in GITHUB_ARCHIVE_URLS:
        url = url_tmpl.format(repo=GITHUB_SKILL_REPO)
        try:
            if console:
                console.print(
                    f"[dim]  fetching skill '{name}' from "
                    f"{GITHUB_SKILL_REPO}...[/]"
                )
            req = urllib.request.Request(
                url, headers={"User-Agent": "Tema_Q-Agent/skill-fetch"},
            )
            with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
                if resp.status != 200:
                    last_err = f"HTTP {resp.status} for {url}"
                    continue
                data = resp.read()
            if not data:
                last_err = "empty archive"
                continue
            # Clean any partial previous attempt.
            if dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            # v13.0.0: extract only the <name>/ sub-folder.
            if not _safe_extract_subfolder(data, dest, name):
                last_err = (
                    f"sub-folder '{name}' not found in repo archive"
                )
                continue
            if (dest / SKILL_FILENAME).is_file():
                if console:
                    # v14.1.0: show the path relative to the project
                    # root (where skill/ now lives) for a cleaner
                    # display.
                    try:
                        rel = dest.relative_to(_package_parent())
                    except ValueError:
                        rel = dest
                    console.print(
                        f"[green]  installed skill '{name}' -> {rel}[/]"
                    )
                return True
            last_err = "no SKILL.md found in extracted folder"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code} ({exc.reason})"
            continue
        except Exception as exc:
            last_err = str(exc)
            continue

    if console:
        console.print(
            f"[red]  could not fetch skill '{name}':[/] {last_err}\n"
            f"[dim]  tried: {GITHUB_SKILL_URL_TEMPLATE.format(name=name)}[/]"
        )
    # Clean up a failed extraction.
    if dest.exists() and not (dest / SKILL_FILENAME).is_file():
        shutil.rmtree(dest, ignore_errors=True)
    return False


# --- system prompt index ---------------------------------------------------


def build_skills_index(workspace: Path) -> str:
    """Build the ``AVAILABLE SKILLS`` block for the system prompt.

    Returns an empty string if no skills are installed.
    """
    skills = discover_skills(workspace)
    if not skills:
        return ""
    lines = [
        "\n--- AVAILABLE SKILLS (v12.0.0) ---",
        "Skills are reusable instruction sets.  When the user's task",
        "matches a skill's description, READ its SKILL.md with the",
        "`read` tool (path: skill/<name>/SKILL.md) and follow the",
        "instructions inside.  You can also read other files in the",
        "skill's directory (skill/<name>/<file>).  The user may also",
        "activate a skill explicitly by typing /<name>.",
        "Skills:",
    ]
    for name in sorted(skills):
        info = skills[name]
        desc = info.description or "(no description)"
        if len(desc) > 120:
            desc = desc[:117] + "..."
        lines.append(f"  {name} -- {desc}")
    return "\n".join(lines)


# --- slash-command integration --------------------------------------------


def try_activate_skill(
    cmd: str,
    arg: str,
    runtime,
    console: Console,
) -> Tuple[bool, Optional[str]]:
    """Handle a ``/<skill_name>`` slash command.

    Returns ``(is_skill, remaining_prompt)``:

    * ``(False, None)`` -- *cmd* is not a skill command.
    * ``(True, None)`` -- skill activated; no turn to run.
    * ``(True, "<text>")`` -- skill activated; run a turn with *text*.
    """
    name = cmd.lstrip("/").strip()
    if not name or " " in name:
        return False, None
    # Don't shadow built-in commands.
    from .cui_fix import SLASH_COMMANDS as _FIX_CMDS
    if cmd in _FIX_CMDS:
        return False, None

    workspace = runtime.workspace
    content = load_skill_content(name, workspace)
    if content is None:
        # Try fetching from GitHub.
        if not fetch_skill_from_github(name, workspace, console):
            return False, None
        content = load_skill_content(name, workspace)
        if content is None:
            return False, None

    # Activate the skill (append to the runtime's active-skill list).
    if not hasattr(runtime, "_active_skills"):
        runtime._active_skills = []
    # Avoid duplicates.
    if content not in runtime._active_skills:
        runtime._active_skills.append(content)
    # Update full_system so the skill is visible in subsequent LLM calls.
    _refresh_full_system(runtime)

    console.print(
        f"[green]skill activated:[/] [bold cyan]{name}[/]"
        + (f"  [dim]({arg})[/]" if arg else "")
    )
    if arg:
        return True, arg
    return True, None


def _refresh_full_system(runtime) -> None:
    """Rebuild ``runtime.full_system`` to include active skills.

    The base system prompt (agent prompt + environment + rules + MCP +
    skills index) is stored in ``runtime._base_system``.  Active skills
    are appended on every refresh.  If ``_base_system`` is not yet set
    (first call), it is initialised from the current ``full_system``
    minus any previously-appended active-skill block.
    """
    if not hasattr(runtime, "_base_system") or runtime._base_system is None:
        runtime._base_system = runtime.full_system
    base = runtime._base_system
    active = getattr(runtime, "_active_skills", [])
    if active:
        block = (
            "\n\n--- ACTIVE SKILL (user-invoked) ---\n"
            + "\n\n---\n\n".join(active)
        )
        runtime.full_system = base + block
    else:
        runtime.full_system = base


def resolve_inline_skill(
    text: str,
    runtime,
    console: Console,
) -> Optional[str]:
    """Handle a ``/<skill_name>`` embedded in a ``--prompt`` string.

    If *text* starts with ``/`` and matches a skill, the skill is
    activated and the remainder of the text is returned as the prompt
    to run.  If the skill is activated with no remainder, ``None`` is
    returned (no turn to run).  If *text* is not a skill command, it is
    returned unchanged.
    """
    stripped = text.lstrip()
    if not stripped.startswith("/"):
        return text
    parts = stripped.split(maxsplit=1)
    cmd = parts[0]
    arg = parts[1].strip() if len(parts) > 1 else ""
    is_skill, remaining = try_activate_skill(cmd, arg, runtime, console)
    if not is_skill:
        return text  # not a skill; let the normal flow handle it
    return remaining  # may be None (skill activated, no turn)


def list_skills_text(workspace: Path) -> str:
    """Return a human-readable summary of installed skills for ``/skills``."""
    skills = discover_skills(workspace)
    if not skills:
        return (
            "[dim]No skills installed.[/]\n"
            "[dim]  Drop a skill folder into ./skill/ (each with a[/]\n"
            "[dim]  SKILL.md) or type /<name> to auto-fetch from[/]\n"
            "[dim]  https://github.com/ek15072809/<name>[/]"
        )
    lines = ["[bold cyan]Installed skills:[/]"]
    for name in sorted(skills):
        info = skills[name]
        desc = info.description or "(no description)"
        try:
            rel = info.path.relative_to(workspace)
        except ValueError:
            rel = info.path
        lines.append(f"  [bold]{name}[/] -- {desc}")
        lines.append(f"    [dim]{rel}[/]")
    return "\n".join(lines)
