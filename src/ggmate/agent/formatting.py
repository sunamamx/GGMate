"""Plain-text formatting utilities for chat platforms that do not render Markdown."""

from __future__ import annotations

import re

_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_UNORDERED_LIST_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*$")

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_ITALIC_STAR_RE = re.compile(r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*")
_BOLD_STAR_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)")
_ITALIC_STAR_RE = re.compile(r"(?<![*\d])\*(?=\S)(?!\*)([^*\n]+?)(?<=\S)\*(?![*\d])")
_STRIKETHROUGH_RE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")


def _clean_inline_markdown(text: str) -> str:
    """Strip inline Markdown markers while preserving natural punctuation and math."""
    out = _IMAGE_RE.sub(lambda m: m.group(1).strip(), text)
    out = _LINK_RE.sub(
        lambda m: m.group(1).strip()
        if m.group(1).strip() == m.group(2).strip()
        else f"{m.group(1).strip()} ({m.group(2).strip()})",
        out,
    )
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _BOLD_ITALIC_STAR_RE.sub(r"\1", out)
    out = _BOLD_STAR_RE.sub(r"\1", out)
    out = _BOLD_UNDER_RE.sub(r"\1", out)
    out = _ITALIC_STAR_RE.sub(r"\1", out)
    out = _STRIKETHROUGH_RE.sub(r"\1", out)
    return out


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [_clean_inline_markdown(cell.strip()) for cell in stripped.split("|")]


def _format_markdown_table(header_line: str, data_lines: list[str]) -> list[str]:
    """Flatten a Markdown table into mobile-bubble-friendly bullet lines."""
    headers = _split_table_row(header_line)
    formatted: list[str] = []

    for raw_row in data_lines:
        cells = _split_table_row(raw_row)
        if not any(cells):
            continue
        if len(cells) == 1:
            formatted.append(f"• {cells[0]}")
            continue
        if len(cells) == 2:
            left, right = cells[0], cells[1]
            if left and right:
                formatted.append(f"• {left}：{right}")
            else:
                formatted.append(f"• {left or right}")
            continue

        lead = cells[0]
        details: list[str] = []
        for idx in range(1, len(cells)):
            val = cells[idx]
            if not val:
                continue
            col_name = headers[idx] if idx < len(headers) else ""
            if col_name:
                details.append(f"{col_name} {val}")
            else:
                details.append(val)
        if lead and details:
            formatted.append(f"• {lead}：{'，'.join(details)}")
        elif lead:
            formatted.append(f"• {lead}")
        elif details:
            formatted.append(f"• {'，'.join(details)}")

    return formatted


def markdown_to_plain_text(text: str) -> str:
    """Convert common Markdown syntax into clean plain text suitable for QQ/WeChat bubbles."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    out_lines: list[str] = []
    in_code_block = False
    i = 0
    total = len(lines)

    while i < total:
        line = lines[i]

        if _CODE_FENCE_RE.match(line):
            in_code_block = not in_code_block
            i += 1
            continue

        if in_code_block:
            out_lines.append(line)
            i += 1
            continue

        # Detect Markdown table: header row with '|' followed by separator row
        if "|" in line and i + 1 < total and _TABLE_SEPARATOR_RE.match(lines[i + 1]):
            header_line = line
            i += 2
            data_lines: list[str] = []
            while i < total and "|" in lines[i] and lines[i].strip():
                if not _TABLE_SEPARATOR_RE.match(lines[i]):
                    data_lines.append(lines[i])
                i += 1
            table_lines = _format_markdown_table(header_line, data_lines)
            if table_lines:
                out_lines.extend(table_lines)
            else:
                # Fallback if table had only header
                headers = [h for h in _split_table_row(header_line) if h]
                if headers:
                    out_lines.append(" / ".join(headers))
            continue

        if _HR_RE.match(line):
            out_lines.append("")
            i += 1
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            title = _clean_inline_markdown(heading_match.group(1).strip())
            if title.startswith("【") and title.endswith("】"):
                out_lines.append(title)
            else:
                out_lines.append(f"【{title}】")
            i += 1
            continue

        blockquote_match = _BLOCKQUOTE_RE.match(line)
        if blockquote_match:
            line = blockquote_match.group(1)

        list_match = _UNORDERED_LIST_RE.match(line)
        if list_match:
            indent, item_body = list_match.group(1), list_match.group(2)
            out_lines.append(f"{indent}• {_clean_inline_markdown(item_body)}")
            i += 1
            continue

        out_lines.append(_clean_inline_markdown(line))
        i += 1

    result = "\n".join(out_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()
