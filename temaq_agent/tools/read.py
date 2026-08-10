"""read tool -- read a file from the workspace.

v6.2.0: paths starting with ``sample/`` are treated as references to
bundled read-only templates (``temaq_agent/sample/``).  The tool reads
the template directly from the package -- it never writes to it.

v12.0.0: paths starting with ``skill/`` are treated as references to
the skill directory (searched in the workspace first, then the project
root).  This lets the agent read SKILL.md and auxiliary files from
skill folders that live outside the workspace sandbox.

v18.0.0: native Excel / CSV / TSV support.  When the ``filePath``
extension is ``.xlsx``, ``.xlsm``, ``.csv`` or ``.tsv``, the tool
parses the file in-process and returns a plain-text representation
(sheet names + tab-separated rows for spreadsheets, raw text for CSV /
TSV).  This lets the LLM read structured data files directly with
``read(filePath="report.xlsx")`` instead of falling back to fragile
``bash(python -c "import openpyxl; ...")`` invocations that broke on
shell-quoting and produced empty ``Exit code 0`` loops.  ``start`` /
``end`` still work as 1-indexed line numbers on the resulting text.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import sandbox
from . import Tool, ToolContext
from ..config import DENY


# v18.0.0: spreadsheet / delimited-file extensions handled natively.
# Detection is case-insensitive on the suffix.
_SPREADSHEET_EXTS = {".xlsx", ".xlsm"}
_CSV_EXTS = {".csv"}
_TSV_EXTS = {".tsv", ".tab"}

# v18.0.0: safety caps so a pathological spreadsheet (tens of thousands
# of rows, very wide cells) does not blow up the LLM context window.
# These are generous defaults: 500 rows ~ a typical small-to-medium
# report; 500 chars/cell ~ a paragraph.  The runtime further truncates
# tool results to 6000 chars, so the effective limit is lower anyway.
_MAX_SPREADSHEET_ROWS = 500
_MAX_CELL_CHARS = 500


def _sample_template_path(rel: str) -> Path | None:
    """Return the absolute path of a bundled ``sample/`` template."""
    pkg_root = Path(__file__).resolve().parent.parent
    candidate = pkg_root / rel
    if candidate.is_file():
        return candidate
    return None


def _detect_file_kind(path: str) -> str:
    """v18.0.0: return ``'spreadsheet'``, ``'csv'``, ``'tsv'`` or
    ``'text'`` based on the file extension.
    """
    suffix = Path(path).suffix.lower()
    if suffix in _SPREADSHEET_EXTS:
        return "spreadsheet"
    if suffix in _CSV_EXTS:
        return "csv"
    if suffix in _TSV_EXTS:
        return "tsv"
    return "text"


def _truncate_cell(value: Any) -> str:
    """v18.0.0: stringify a cell value and cap it at ``_MAX_CELL_CHARS``
    so a single very long cell does not dominate the output.
    """
    if value is None:
        return ""
    s = str(value)
    if len(s) > _MAX_CELL_CHARS:
        return s[:_MAX_CELL_CHARS] + "…"
    return s


def _read_spreadsheet(file_path: Path) -> Tuple[str, int, Optional[str]]:
    """v18.0.0: read an ``.xlsx`` / ``.xlsm`` workbook with openpyxl and
    return ``(text, total_lines, error)``.

    The text representation is::

        [Sheet: <name>]
        <row 1, tab-separated>
        <row 2, tab-separated>
        ...
        [Sheet: <name2>]
        ...

    Empty cells become empty strings; ``None`` becomes ``""``.  Each
    sheet is capped at ``_MAX_SPREADSHEET_ROWS`` rows and the cap is
    noted inline so the LLM knows there is more data it can request
    with a narrower ``start``/``end`` range.

    openpyxl is imported lazily so the agent still starts when the
    optional dependency is absent -- in that case an error string is
    returned telling the user to install it.
    """
    try:
        import openpyxl  # type: ignore
    except ImportError:
        return (
            "",
            0,
            "openpyxl is not installed.  Install it with:  pip install openpyxl",
        )
    try:
        # data_only=True so formula cells return their cached value
        # instead of the formula string.  read_only=True streams the
        # file instead of loading it all into memory, which matters
        # for large workbooks.
        wb = openpyxl.load_workbook(
            file_path, data_only=True, read_only=True,
        )
    except Exception as exc:
        return "", 0, f"cannot open spreadsheet: {exc}"
    out_lines: List[str] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            out_lines.append(f"[Sheet: {sheet_name}]")
            row_count = 0
            for row in ws.iter_rows(values_only=True):
                if row_count >= _MAX_SPREADSHEET_ROWS:
                    out_lines.append(
                        f"... [truncated: sheet has more than "
                        f"{_MAX_SPREADSHEET_ROWS} rows.  Use start/end "
                        f"to read a specific row range.]"
                    )
                    break
                cells = [_truncate_cell(c) for c in row]
                out_lines.append("\t".join(cells))
                row_count += 1
            out_lines.append("")  # blank line between sheets
    finally:
        wb.close()
    text = "\n".join(out_lines)
    return text, len(out_lines), None


def _read_delimited(
    file_path: Path, delimiter: str,
) -> Tuple[str, int, Optional[str]]:
    """v18.0.0: read a delimited text file (CSV / TSV) with the stdlib
    ``csv`` module and return ``(text, total_lines, error)``.

    The file is re-emitted as tab-separated text regardless of the
    input delimiter, so the LLM sees a uniform column separator.  This
    also normalises quoting (``csv`` handles RFC 4180 quoting, embedded
    newlines, etc.) which a naive ``read_text`` would leave as-is and
    confuse the LLM.
    """
    try:
        # Use utf-8-sig to strip a BOM if present (common in Excel-
        # exported CSVs), then fall back to errors='replace' for
        # mixed-encoding files.
        raw = file_path.read_bytes()
        text = raw.decode("utf-8-sig", errors="replace")
    except Exception as exc:
        return "", 0, f"cannot read file: {exc}"
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    out_lines: List[str] = []
    row_count = 0
    for row in reader:
        if row_count >= _MAX_SPREADSHEET_ROWS:
            out_lines.append(
                f"... [truncated: file has more than "
                f"{_MAX_SPREADSHEET_ROWS} rows.]"
            )
            break
        cells = [_truncate_cell(c) for c in row]
        out_lines.append("\t".join(cells))
        row_count += 1
    text_out = "\n".join(out_lines)
    return text_out, len(out_lines), None


def _apply_line_range(
    text: str, start: int, end: int,
) -> Tuple[str, int, int]:
    """v18.0.0: apply 1-indexed ``start`` / ``end`` line range to
    ``text`` and return ``(snippet, start, end)``.  Mirrors the
    existing read-tool line-range logic so spreadsheet / CSV output
    is paged the same way as plain text.
    """
    lines = text.splitlines()
    if not lines:
        return "", start, 0
    end_clamped = min(len(lines), end) if end > 0 else len(lines)
    snippet = "\n".join(lines[start - 1: end_clamped])
    return snippet, start, end_clamped


class ReadTool(Tool):
    name = "read"
    description = (
        "Read the contents of a file inside the workspace.  Supports optional "
        "start/end 1-indexed line range.  Use this before editing any file.  "
        "v6.2.0: paths starting with 'sample/' read from the bundled "
        "read-only template directory (temaq_agent/sample/).  "
        "v12.0.0: paths starting with 'skill/' read from the skill "
        "directory (skill/<name>/SKILL.md).  "
        "v18.0.0: natively parses .xlsx/.xlsm (via openpyxl), .csv and .tsv "
        "files into tab-separated text -- do NOT use bash/python to read "
        "spreadsheets, call read(filePath='report.xlsx') directly."
    )
    parameters = {
        "type": "object",
        "properties": {
            "filePath": {"type": "string", "description": "Path inside the workspace (or 'sample/<name>' for a bundled template, or 'skill/<name>/<file>' for a skill file).  .xlsx/.xlsm/.csv/.tsv are parsed natively."},
            "start":    {"type": "integer", "description": "1-indexed start line (optional)."},
            "end":      {"type": "integer", "description": "1-indexed end line (optional)."},
        },
        "required": ["filePath"],
    }

    def execute(self, args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        path = args["filePath"]
        state = ctx.permission.check("read", path)
        if state == DENY:
            return {"error": "read denied by permission"}

        # v6.2.0: read from bundled sample/ template if applicable.
        if path.replace("\\", "/").startswith("sample/"):
            tpl = _sample_template_path(path.replace("\\", "/"))
            if tpl is None:
                return {"error": f"template not found: {path}"}
            try:
                text = tpl.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                return {"error": f"read template failed: {exc}"}
            lines = text.splitlines()
            start = max(1, int(args.get("start", 1)))
            end = min(len(lines), int(args.get("end", len(lines)))) if lines else 0
            snippet = "\n".join(lines[start - 1: end]) if lines else ""
            return {"content": snippet, "lines": [start, end],
                    "total": len(lines), "template": str(path)}

        # v12.0.0: read from skill/ directory (workspace or project root).
        if path.replace("\\", "/").startswith("skill/"):
            from ..skills import resolve_skill_path
            skill_path = resolve_skill_path(path, ctx.workdir)
            if skill_path is None or not skill_path.is_file():
                return {"error": f"skill file not found: {path}"}
            try:
                text = skill_path.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                return {"error": f"read skill failed: {exc}"}
            lines = text.splitlines()
            start = max(1, int(args.get("start", 1)))
            end = min(len(lines), int(args.get("end", len(lines)))) if lines else 0
            snippet = "\n".join(lines[start - 1: end]) if lines else ""
            return {"content": snippet, "lines": [start, end],
                    "total": len(lines), "skill": str(path)}

        ok, why = sandbox.check_path(path, ctx.workdir)
        if not ok:
            return {"error": why}

        file_path = Path(path)

        # v18.0.0: dispatch on file extension BEFORE the generic
        # read_text() path so spreadsheets and delimited files are
        # parsed natively.  This is the fix for the "Exit code 0" loop
        # where the LLM kept trying ``bash(python -c "import
        # openpyxl; ...")`` to read .xlsx files and failing on shell
        # quoting / truncation.
        kind = _detect_file_kind(path)
        start = max(1, int(args.get("start", 1) or 1))
        # end=0 or unset means "to the end of the file".
        raw_end = args.get("end", 0)
        try:
            end = int(raw_end) if raw_end else 0
        except (TypeError, ValueError):
            end = 0

        if kind == "spreadsheet":
            if not file_path.is_file():
                return {"error": f"file not found: {path}"}
            text, total, err = _read_spreadsheet(file_path)
            if err:
                return {"error": err, "filePath": str(path)}
            if end <= 0:
                end = total
            snippet, start, end = _apply_line_range(text, start, end)
            return {
                "content": snippet, "lines": [start, end],
                "total": total, "filePath": str(path),
                "format": "spreadsheet",
            }

        if kind in ("csv", "tsv"):
            if not file_path.is_file():
                return {"error": f"file not found: {path}"}
            delim = "\t" if kind == "tsv" else ","
            text, total, err = _read_delimited(file_path, delim)
            if err:
                return {"error": err, "filePath": str(path)}
            if end <= 0:
                end = total
            snippet, start, end = _apply_line_range(text, start, end)
            return {
                "content": snippet, "lines": [start, end],
                "total": total, "filePath": str(path),
                "format": kind,
            }

        # Default: plain text (existing v1.0 behaviour).
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            if end <= 0:
                end = len(lines)
            end = min(len(lines), end) if lines else 0
            snippet = "\n".join(lines[start - 1: end]) if lines else ""
            return {"content": snippet, "lines": [start, end],
                    "total": len(lines)}
        except FileNotFoundError:
            return {"error": f"file not found: {path}"}
        except Exception as exc:
            return {"error": f"read failed: {exc}"}
