"""Pure, zero-dependency, XSS-safe Markdown to HTML renderer."""

import html
import re

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_UL_RE = re.compile(r"^[-*]\s+(.+)$")
_OL_RE = re.compile(r"^\d+\.\s+(.+)$")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def _render_inline(escaped_text: str) -> str:
    """Render inline code and bold on already HTML-escaped text."""
    code_spans: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        placeholder = f"\x00CODE{len(code_spans)}\x00"
        code_spans.append(f"<code>{match.group(1)}</code>")
        return placeholder

    stashed = _INLINE_CODE_RE.sub(_stash_code, escaped_text)
    rendered = _BOLD_RE.sub(r"<strong>\1</strong>", stashed)
    for index, span in enumerate(code_spans):
        rendered = rendered.replace(f"\x00CODE{index}\x00", span)
    return rendered


def render_markdown(text: str) -> str:
    """Convert a safe subset of Markdown to HTML, escaping all input first."""
    if not text or not text.strip():
        return ""

    escaped = html.escape(text, quote=True)
    lines = escaped.splitlines()

    blocks: list[str] = []
    paragraph_lines: list[str] = []
    list_kind: str | None = None
    list_items: list[str] = []
    in_code = False
    code_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            joined = " ".join(paragraph_lines)
            blocks.append(f"<p>{_render_inline(joined)}</p>")
            paragraph_lines.clear()

    def flush_list() -> None:
        nonlocal list_kind
        if list_kind and list_items:
            items_html = "".join(f"<li>{_render_inline(item)}</li>" for item in list_items)
            blocks.append(f"<{list_kind}>{items_html}</{list_kind}>")
        list_kind = None
        list_items.clear()

    def flush_code() -> None:
        nonlocal in_code
        body = "\n".join(code_lines)
        blocks.append(f"<pre><code>{body}</code></pre>")
        code_lines.clear()
        in_code = False

    for raw_line in lines:
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            if in_code:
                flush_code()
            else:
                flush_paragraph()
                flush_list()
                in_code = True
            continue

        if in_code:
            code_lines.append(raw_line)
            continue

        if not stripped:
            flush_paragraph()
            flush_list()
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            flush_paragraph()
            flush_list()
            level = len(heading.group(1))
            blocks.append(f"<h{level}>{_render_inline(heading.group(2).strip())}</h{level}>")
            continue

        ul_match = _UL_RE.match(stripped)
        if ul_match:
            flush_paragraph()
            if list_kind and list_kind != "ul":
                flush_list()
            list_kind = "ul"
            list_items.append(ul_match.group(1).strip())
            continue

        ol_match = _OL_RE.match(stripped)
        if ol_match:
            flush_paragraph()
            if list_kind and list_kind != "ol":
                flush_list()
            list_kind = "ol"
            list_items.append(ol_match.group(1).strip())
            continue

        flush_list()
        paragraph_lines.append(stripped)

    if in_code:
        flush_code()
    flush_paragraph()
    flush_list()

    return "\n".join(blocks)
