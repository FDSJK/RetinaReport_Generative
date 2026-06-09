import os
import re
import base64


def pdf_renderer_node(state: dict, output_path: str) -> dict:
    report = state.get("generated_report")
    if not report:
        return {}

    try:
        from weasyprint import HTML
    except (ImportError, OSError):
        return {"pdf_path": output_path, "renderer_fallback": True}

    html_content = _markdown_to_html(report, os.path.dirname(output_path) or ".")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    HTML(string=html_content).write_pdf(output_path)

    return {"pdf_path": output_path}


def _image_to_data_uri(path: str) -> str:
    if not os.path.exists(path):
        return ""
    try:
        ext = os.path.splitext(path)[1].lower()
        mime_map = {
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".gif": "image/gif", ".bmp": "image/bmp",
        }
        mime = mime_map.get(ext, "image/jpeg")
        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{encoded}"
    except (IOError, OSError):
        return ""


def _embed_html_images(text: str, base_dir: str) -> str:
    def _replace_img_src(match):
        src = match.group(2)
        if src.startswith("data:"):
            return match.group(0)
        full_path = os.path.join(base_dir, src) if not os.path.isabs(src) else src
        data_uri = _image_to_data_uri(full_path)
        if data_uri:
            return match.group(0).replace(f'src="{src}"', f'src="{data_uri}"')
        return match.group(0)

    return re.sub(r'(<img[^>]*src=")([^"]+)(")', _replace_img_src, text)


def _markdown_to_html(text: str, base_dir: str = ".") -> str:
    html = _basic_md_to_html(text)
    html = _embed_html_images(html, base_dir)

    css = """
    <style>
        @page { size: A4 landscape; margin: 15mm; }
        body { font-family: 'Helvetica Neue', Arial, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; color: #333; }
        h1 { color: #1a1a1a; border-bottom: 2px solid #2563eb; padding-bottom: 12px; font-size: 22px; }
        table { width: 100%; border-collapse: collapse; margin: 12px 0; }
        td { padding: 8px 12px; border: 1px solid #d1d5db; font-size: 13px; vertical-align: top; }
        img { max-width: 300px; height: auto; }
        blockquote { border-left: 4px solid #d1d5db; margin: 12px 0; padding: 0 14px; color: #6b7280; font-size: 12px; }
        hr { border: none; border-top: 1px solid #e5e7eb; margin: 16px 0; }
        strong { color: #111827; }
    </style>
    """
    return f"<html><head><meta charset='utf-8'>{css}</head><body>{html}</body></html>"


html_tags = frozenset({"table", "tr", "td", "th", "thead", "tbody",
                         "caption", "colgroup", "col", "tfoot"})


def _is_html_tag_line(stripped: str) -> bool:
    m = re.match(r'</?(\w+)', stripped)
    if m and m.group(1) in html_tags:
        return True
    return bool(re.match(r'<(t[dh])\b', stripped))


def _basic_md_to_html(text: str) -> str:
    lines = text.split("\n")
    html_lines = []
    in_md_table = False
    in_thead = False

    for line in lines:
        stripped = line.strip()

        if _is_html_tag_line(stripped):
            if in_md_table:
                html_lines.append("</tbody></table>")
                in_md_table = False
                in_thead = False
            html_lines.append(stripped)
            continue

        img_match = re.match(r'!\[(.*?)\]\((.*?)\)', stripped)
        if img_match:
            alt = img_match.group(1)
            src = img_match.group(2)
            data_uri = _image_to_data_uri(src)
            if data_uri:
                html_lines.append(f'<img src="{data_uri}" alt="{alt}" style="max-width:48%">')
            else:
                html_lines.append(f'<p><em>（{alt}图像不可用：{src}）</em></p>')
            continue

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

        if "|" in stripped and stripped.startswith("|"):
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if all(c.startswith("---") or c.startswith(":--") for c in cells):
                html_lines.append("</thead><tbody>")
                continue
            if not in_md_table:
                html_lines.append("<table><thead>")
                in_md_table = True
                in_thead = True
            tag = "th" if in_thead else "td"
            html_lines.append(f"<tr>{''.join(f'<{tag}>{_inline_md(c)}</{tag}>' for c in cells)}</tr>")
            if in_thead:
                html_lines.append("</thead>")
                in_thead = False
            continue
        else:
            if in_md_table:
                html_lines.append("</tbody></table>")
                in_md_table = False
                in_thead = False

        if stripped.startswith("- "):
            html_lines.append(f"<li>{_inline_md(stripped[2:])}</li>")
            continue

        if stripped:
            html_lines.append(f"<p>{_inline_md(stripped)}</p>")
        else:
            if html_lines and not html_lines[-1].startswith("<hr") and not html_lines[-1].startswith("</table"):
                pass

    if in_md_table:
        html_lines.append("</tbody></table>")

    return "\n".join(html_lines)


def _inline_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text
