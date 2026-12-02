"""A small Markdown reader for the repository's documents: tables, headings, lists, code, inline marks.

Only what the documents in docs/, results/ and spec/ use. Raw HTML in a document is escaped, never passed through.
"""
import os
import re
from html import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_URL = "https://github.com/BrendanJamesLynskey/Decoder_Architecture_Explorer"


def blob_url(path):
    """GitHub link for a repository path (a directory gets /tree/)."""
    kind = "tree" if os.path.isdir(os.path.join(ROOT, path)) else "blob"
    return f"{REPO_URL}/{kind}/main/{path}"


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def split_row(line):
    """Cells of one table row; `\\|` is a literal bar."""
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") and not s.endswith("\\|") else s
    return [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", s)]


def tables(text):
    """Every table as (preceding heading, header cells, rows)."""
    out, head, lines, i = [], "", text.split("\n"), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            head = ln.lstrip("# ").strip()
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            hdr, rows = split_row(ln), []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                r = split_row(lines[i])
                if len(r) != len(hdr):
                    raise SystemExit(f"mdlite: table under '{head}' has a row of {len(r)} cells, header has {len(hdr)}: {lines[i][:80]}")
                rows.append(r)
                i += 1
            out.append((head, hdr, rows))
            continue
        i += 1
    return out


def sections(text, level=2):
    """Split on headings of exactly `level`: (title, body) pairs, plus the text before the first one."""
    pre, cur, items = [], None, []
    pat = re.compile(r"^" + "#" * level + r" (.+)$")
    for ln in text.split("\n"):
        m = pat.match(ln)
        if m:
            if cur is not None:
                items.append((cur[0], "\n".join(cur[1]).strip("\n")))
            cur = (m.group(1).strip(), [])
        elif cur is None:
            pre.append(ln)
        else:
            cur[1].append(ln)
    if cur is not None:
        items.append((cur[0], "\n".join(cur[1]).strip("\n")))
    return "\n".join(pre).strip("\n"), items


def inline(s, base=""):
    """Inline marks to HTML: `code`, **bold**, *italic*, [text](link). Relative links become repository links."""
    parts = re.split(r"(`[^`]+`)", s)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 2:
            out.append("<code>" + escape(p[1:-1], quote=False) + "</code>")
            continue
        p = escape(p, quote=False)
        p = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: link(m.group(1), m.group(2), base), p)
        p = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", p)
        p = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<i>\1</i>", p)
        out.append(p)
    return "".join(out)


def link(text, url, base):
    if re.match(r"https?://", url):
        return f'<a href="{url}">{text}</a>'
    if url.startswith("#"):
        return text
    path = os.path.normpath(os.path.join(base, url.split("#")[0]))
    if not os.path.exists(os.path.join(ROOT, path)):
        raise SystemExit(f"mdlite: link target {path} does not exist (from {base or '.'})")
    return f'<a href="{blob_url(path)}">{text}</a>'


_n = [0]


def table_html(hdr, rows, label, base="", cls="", row_ids=None):
    _n[0] += 1
    label = f"{label} (table {_n[0]})"
    h = [f'<div class="tw" tabindex="0" role="region" aria-label="{escape(label)}, scrolls sideways"><table class="{cls}"><thead><tr>']
    h += [f'<th scope="col">{inline(c, base) or "<span class=sr>Item</span>"}</th>' for c in hdr]
    h.append("</tr></thead><tbody>")
    for n, r in enumerate(rows):
        rid = f' id="{row_ids[n]}"' if row_ids else ""
        h.append(f"<tr{rid}>" + "".join(f"<td>{inline(c, base)}</td>" for c in r) + "</tr>")
    h.append("</tbody></table></div>")
    return "".join(h)


LI = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")


def _list(lines, i, base):
    """Parse a list starting at lines[i]; returns (html, next index)."""
    indent = len(LI.match(lines[i]).group(1))
    ordered = LI.match(lines[i]).group(2)[0].isdigit()
    items = []
    while i < len(lines):
        m = LI.match(lines[i])
        if m and len(m.group(1)) == indent:
            items.append([m.group(3), ""])
            i += 1
        elif m and len(m.group(1)) > indent and items:
            sub, i = _list(lines, i, base)
            items[-1][1] += sub
        elif lines[i].startswith(" ") and lines[i].strip() and items and not m:
            items[-1][0] += " " + lines[i].strip()
            i += 1
        else:
            break
    tag = "ol" if ordered else "ul"
    return f"<{tag}>" + "".join(f"<li>{inline(t, base)}{sub}</li>" for t, sub in items) + f"</{tag}>", i


def blocks(text, base="", label="table", ids=None):
    """Render a Markdown fragment (no headings above level 3 expected) to HTML."""
    lines, i, out, para = text.split("\n"), 0, [], []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para), base) + "</p>")
            para.clear()

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            out.append('<pre class="log" tabindex="0">' + escape("\n".join(code), quote=False) + "</pre>")
        elif ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            flush()
            hdr, rows = split_row(ln), []
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                r = split_row(lines[i])
                if len(r) != len(hdr):
                    raise SystemExit(f"mdlite: bad table row: {lines[i][:80]}")
                rows.append(r)
                i += 1
            out.append(table_html(hdr, rows, label, base))
        elif LI.match(ln):
            flush()
            html, i = _list(lines, i, base)
            out.append(html)
        elif ln.startswith("#"):
            flush()
            out.append('<h3 class="sub">' + inline(ln.lstrip("# "), base) + "</h3>")
            i += 1
        elif ln.startswith(">"):
            flush()
            q = []
            while i < len(lines) and lines[i].startswith(">"):
                q.append(lines[i].lstrip("> "))
                i += 1
            out.append("<blockquote>" + blocks("\n".join(q), base, label) + "</blockquote>")
        elif ln.strip() == "---":
            flush()
            i += 1
        elif not ln.strip():
            flush()
            i += 1
        else:
            para.append(ln.strip())
            i += 1
    flush()
    return "".join(out)
