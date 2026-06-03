import os
import re


def pdf_renderer_node(state: dict, output_path: str) -> dict:
    report = state.get("generated_report")
    if not report:
        return {}

    try:
        from weasyprint import HTML
    except (ImportError, OSError):
        return {"pdf_path": output_path, "renderer_fallback": True}

    html_content = _markdown_to_html(report)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    HTML(string=html_content).write_pdf(output_path)

    return {"pdf_path": output_path}


def _markdown_to_html(text: str) -> str:
    html = _basic_md_to_html(text)

    css = """
    <style>
        body { font-family: 'Helvetica Neue', Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 40px; color: #333; }
        h1 { color: #1a1a1a; border-bottom: 2px solid #2563eb; padding-bottom: 12px; font-size: 24px; }
        h2 { color: #2563eb; margin-top: 36px; font-size: 18px; }
        h3 { color: #374151; margin-top: 24px; font-size: 16px; }
        table { width: 100%; border-collapse: collapse; margin: 16px 0; }
        th { background: #f3f4f6; text-align: left; padding: 8px 12px; font-weight: 600; }
        td { padding: 8px 12px; border-bottom: 1px solid #e5e7eb; }
        blockquote { border-left: 4px solid #d1d5db; margin: 16px 0; padding: 0 16px; color: #6b7280; }
        hr { border: none; border-top: 1px solid #e5e7eb; margin: 24px 0; }
        strong { color: #111827; }
        .referral { background: #fef3c7; border-left: 4px solid #f59e0b; padding: 12px; margin: 16px 0; }
    </style>
    """
    return f"<html><head><meta charset='utf-8'>{css}</head><body>{html}</body></html>"


def _basic_md_to_html(text: str) -> str:
    lines = text.split("\n")
    html_lines = []
    in_table = False
    in_thead = False

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("---"):
            html_lines.append("<hr>")
            continue

        if stripped.startswith("# "):
            html_lines.append(f"<h1>{stripped[2:]}</h1>")
            continue
        if stripped.startswith("## "):
            html_lines.append(f"<h2>{stripped[3:]}</h2>")
            continue
        if stripped.startswith("### "):
            html_lines.append(f"<h3>{stripped[4:]}</h3>")
            continue

        if stripped.startswith("> "):
            html_lines.append(f"<blockquote><p>{_inline_md(stripped[2:])}</p></blockquote>")
            continue

        if stripped.startswith("**⚠️"):
            html_lines.append(f"<div class='referral'><p>{_inline_md(stripped)}</p></div>")
            continue

        if "|" in stripped and stripped.startswith("|"):
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if all(c.startswith("---") or c.startswith(":--") for c in cells):
                html_lines.append("</thead><tbody>")
                continue
            if not in_table:
                html_lines.append("<table><thead>")
                in_table = True
                in_thead = True
            tag = "th" if in_thead else "td"
            html_lines.append(f"<tr>{''.join(f'<{tag}>{_inline_md(c)}</{tag}>' for c in cells)}</tr>")
            if in_thead:
                html_lines.append("</thead>")
                in_thead = False
            continue
        else:
            if in_table:
                html_lines.append("</tbody></table>")
                in_table = False
                in_thead = False

        if stripped.startswith("- "):
            html_lines.append(f"<li>{_inline_md(stripped[2:])}</li>")
            continue

        if stripped:
            html_lines.append(f"<p>{_inline_md(stripped)}</p>")
        else:
            if html_lines and not html_lines[-1].startswith("<hr") and not html_lines[-1].startswith("</table"):
                pass

    if in_table:
        html_lines.append("</tbody></table>")

    return "\n".join(html_lines)


def _inline_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text
