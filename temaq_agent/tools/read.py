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
import os
import signal
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import sandbox
from . import Tool, ToolContext
from ..config import DENY, MAX_TOOL_TIMEOUT_SECONDS


# v18.0.0: spreadsheet / delimited-file extensions handled natively.
# Detection is case-insensitive on the suffix.
_SPREADSHEET_EXTS = {".xlsx", ".xlsm"}
_CSV_EXTS = {".csv"}
_TSV_EXTS = {".tsv", ".tab"}
# v19.2.0: attachment formats gated by settings (see user_config).
_PDF_EXTS = {".pdf"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_IMAGE_MIMES = {".png": "image/png", ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg", ".gif": "image/gif",
                ".webp": "image/webp", ".bmp": "image/bmp"}

# v19.0.0: raised caps so the LLM can read larger files in ONE shot
# instead of falling back to bash (which was producing Exit code 0
# loops).  2000 rows × ~80 chars/row ~ 160 KB before the runtime's
# 6000-char truncation kicks in.  The runtime was the real bottleneck --
# it truncates tool results to 6000 chars.  We now signal "complete"
# in the result so the runtime knows NOT to truncate.
_MAX_SPREADSHEET_ROWS = 2000
_MAX_CELL_CHARS = 500

# v19.0.0: marker returned in the result dict so the runtime can
# bypass its 6000-char truncation for spreadsheet / CSV / TSV reads.
# These formats are dense and the LLM needs the full content to
# understand them -- truncation was the root cause of the "LLM doesn't
# understand the file" bug.  The runtime checks for this key and skips
# truncation when present.
_COMPLETE_FLAG = "_complete_read"


def _sample_template_path(rel: str) -> Path | None:
    """Return the absolute path of a bundled ``sample/`` template."""
    pkg_root = Path(__file__).resolve().parent.parent
    candidate = pkg_root / rel
    if candidate.is_file():
        return candidate
    return None


def _read_pdf_text(file_path: Path) -> Tuple[str, int, Optional[str]]:
    """Extract PDF text.  Prefers pypdf/PyPDF2 when installed; otherwise
    a stdlib fallback that inflates content streams and pulls Tj/TJ
    strings (good enough for simple text PDFs, no new dependency)."""
    try:
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception:
            from PyPDF2 import PdfReader  # type: ignore
        reader = PdfReader(str(file_path))
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
        text = "\n".join(pages)
        return text, len(text.splitlines()), None
    except Exception:
        pass
    try:
        import re
        import zlib as _zlib
        data = file_path.read_bytes()
    except Exception as exc:
        return "", 0, f"cannot read PDF: {exc}"
    chunks: List[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        raw = m.group(1)
        try:
            raw = _zlib.decompress(raw)
        except Exception:
            pass
        for sm in re.finditer(rb"\((?:\\.|[^()\\]){0,2000}\)\s*Tj", raw):
            s = sm.group(0)
            inner = s[1:s.rfind(b")")]
            inner = inner.replace(rb"\(", b"(").replace(rb"\)", b")") \
                         .replace(rb"\\", b"\\")
            chunks.append(inner.decode("latin-1", errors="replace"))
        for sm in re.finditer(rb"\[(.*?)\]\s*TJ", raw, re.S):
            parts = re.findall(rb"\((?:\\.|[^()\\]){0,2000}\)", sm.group(1))
            line = b"".join(p[1:-1] for p in parts)
            chunks.append(line.decode("latin-1", errors="replace"))
    text = "\n".join(c for c in chunks if c.strip())
    if not text:
        return "", 0, ("no extractable text in PDF (scanned/image PDF? "
                       "install the pdf extra: pip install \"temaq-agent[pdf]\")")
    return text, len(text.splitlines()), None


def _image_info(file_path: Path) -> Dict[str, Any]:
    import struct
    info: Dict[str, Any] = {"format": file_path.suffix.lstrip(".").upper(),
                            "size_bytes": file_path.stat().st_size}
    try:
        head = file_path.read_bytes()[:32]
        if head.startswith(b"\x89PNG") and len(head) >= 24:
            w, h = struct.unpack(">II", head[16:24])
            info["width"], info["height"] = w, h
        elif head[:6] in (b"GIF87a", b"GIF89a") and len(head) >= 10:
            w, h = struct.unpack("<HH", head[6:10])
            info["width"], info["height"] = w, h
    except Exception:
        pass
    return info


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

    v19.0.0: emits a 3-line header before the data so the LLM has
    context without needing a second read:

        [File: report.xlsx | Sheets: Sheet1, Sheet2 | Rows: 1234 | Cols: 8]
        [Showing first 2000 rows per sheet.  Use start/end to page.]
        [Sheet: Sheet1]
        <row 1, tab-separated>
        ...

    The header does NOT count toward ``_MAX_SPREADSHEET_ROWS``.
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
        # v19.0.0: build a summary header so the LLM knows the file's
        # shape without needing to issue a second exploratory read.
        sheet_names = list(wb.sheetnames)
        total_rows_all = 0
        max_cols = 0
        for sheet_name in sheet_names:
            ws = wb[sheet_name]
            # ws.max_row / ws.max_column are O(1) metadata reads.
            total_rows_all += ws.max_row or 0
            max_cols = max(max_cols, ws.max_column or 0)
        out_lines.append(
            f"[File: {file_path.name} | Sheets: {', '.join(sheet_names)} "
            f"| Total rows: {total_rows_all} | Max cols: {max_cols}]"
        )
        out_lines.append(
            f"[Showing first {_MAX_SPREADSHEET_ROWS} rows per sheet. "
            f"Use start/end to page through specific rows.]"
        )
        for sheet_name in sheet_names:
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

    v19.0.0: emits a 2-line header (file name + total row count) so
    the LLM has the same shape-context as the spreadsheet path.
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
    total_rows = 0
    # v19.0.0: first pass to count total rows (cheap, just iterates).
    # We do this in the same loop as emission to avoid reading twice.
    header_emitted = False
    # Pre-compute the format label so the f-string below does not need
    # a backslash inside its expression part (Python < 3.12 forbids
    # backslashes inside f-string expressions).
    fmt_label = "TSV" if delimiter == "\t" else "CSV"
    for row in reader:
        total_rows += 1
        if not header_emitted:
            out_lines.append(
                f"[File: {file_path.name} | Format: {fmt_label} "
                f"| Total rows: counting...]"
            )
            header_emitted = True
        if row_count >= _MAX_SPREADSHEET_ROWS:
            # Don't break yet -- keep counting total rows.
            continue
        cells = [_truncate_cell(c) for c in row]
        out_lines.append("\t".join(cells))
        row_count += 1
    # Patch the header with the real total.
    if header_emitted:
        out_lines[0] = (
            f"[File: {file_path.name} | Format: {fmt_label} "
            f"| Total rows: {total_rows} | "
            f"Showing first {min(row_count, _MAX_SPREADSHEET_ROWS)}]"
        )
        if total_rows > _MAX_SPREADSHEET_ROWS:
            out_lines.append(
                f"... [truncated: file has {total_rows} rows total. "
                f"Use start/end to page through specific rows.]"
            )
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
        "spreadsheets, call read(filePath='report.xlsx') directly.  "
        "v19.2.0: .pdf extracts text and image files load into vision "
        "models, both only when enabled in settings."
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
            # v19.0.0: mark this read as "complete" so the runtime does
            # NOT truncate it to 6000 chars.  Spreadsheets are dense and
            # the LLM needs the full content to understand them.
            return {
                "content": snippet, "lines": [start, end],
                "total": total, "filePath": str(path),
                "format": "spreadsheet",
                _COMPLETE_FLAG: True,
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
                _COMPLETE_FLAG: True,
            }

        # v19.2.0: PDF / image attachments, gated by settings.  When
        # disabled the tool refuses so no context is spent on content
        # the model cannot use.
        suffix = Path(path).suffix.lower()
        if suffix in _PDF_EXTS:
            if not getattr(ctx, "enable_pdf_input", False):
                return {"error": "PDF input is disabled in settings "
                                 "(enable_pdf_input). Tell the user."}
            if not file_path.is_file():
                return {"error": f"file not found: {path}"}
            text, total, err = _read_pdf_text(file_path)
            if err:
                return {"error": err, "filePath": str(path)}
            if end <= 0:
                end = total
            snippet, start, end = _apply_line_range(text, start, end)
            return {"content": snippet, "lines": [start, end],
                    "total": total, "filePath": str(path), "format": "pdf"}

        if suffix in _IMAGE_EXTS:
            if not getattr(ctx, "enable_image_input", False):
                return {"error": "image input is disabled in settings "
                                 "(enable_image_input) -- this model may "
                                 "not support vision, so the image was "
                                 "not loaded into context. Tell the user."}
            if not file_path.is_file():
                return {"error": f"file not found: {path}"}
            info = _image_info(file_path)
            if info["size_bytes"] > 10 * 1024 * 1024:
                return {"error": "image too large (>10MB): "
                                 f"{path}"}
            dims = ""
            if "width" in info:
                dims = f", {info['width']}x{info['height']}"
            return {
                "content": (f"[image loaded: {Path(path).name} "
                            f"({_IMAGE_MIMES.get(suffix, 'image')}{dims}, "
                            f"{info['size_bytes']} bytes). "
                            f"It is attached to the next model call.]"),
                "lines": [1, 1], "total": 1,
                "filePath": str(path), "format": "image",
                # Consumed by AgentRuntime (popped before the tool
                # result is stored) to build the multimodal message.
                "_image_path": path.replace("\\", "/"),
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
