from src.web.markdown import render_markdown


def test_render_markdown_headings_h1_to_h4():
    md = "# Title\n## Executive Summary\n### Details\n#### Note"
    html = render_markdown(md)

    assert "<h1>Title</h1>" in html
    assert "<h2>Executive Summary</h2>" in html
    assert "<h3>Details</h3>" in html
    assert "<h4>Note</h4>" in html


def test_render_markdown_unordered_lists_dash_and_asterisk():
    md = "- First item\n- Second item\n\n* Alpha\n* Beta"
    html = render_markdown(md)

    assert "<ul>" in html
    assert "<li>First item</li>" in html
    assert "<li>Second item</li>" in html
    assert "<li>Alpha</li>" in html
    assert "<li>Beta</li>" in html


def test_render_markdown_ordered_list():
    md = "1. First conclusion\n2. Second conclusion\n3. Third conclusion"
    html = render_markdown(md)

    assert "<ol>" in html
    assert "<li>First conclusion</li>" in html
    assert "<li>Second conclusion</li>" in html
    assert "<li>Third conclusion</li>" in html


def test_render_markdown_bold_and_inline_code():
    md = "Use **strict** mode with `python -m src.cli.main` and `**literal**`."
    html = render_markdown(md)

    assert "<strong>strict</strong>" in html
    assert "<code>python -m src.cli.main</code>" in html
    assert "<code>**literal**</code>" in html


def test_render_markdown_fenced_code_block():
    md = "Example:\n\n```python\ndef hello():\n    return '**hi**'\n```"
    html = render_markdown(md)

    assert "<pre><code>" in html
    assert "def hello():" in html
    assert "<strong>" not in html


def test_render_markdown_escapes_script_tags_and_html():
    md = "## Summary\n\n<script>alert('xss')</script>\n\n- <img src=x onerror=alert(1)>"
    html = render_markdown(md)

    assert "<script>" not in html
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html
    assert "<img " not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
