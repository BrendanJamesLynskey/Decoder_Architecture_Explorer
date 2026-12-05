"""Drawer layout for every page: each section shows its finding and one key figure; method lines, caveats, tables and
further figures sit in <details class="drawer"> elements that keep their content in the page (so the number trace still
covers them). Applied by build.py to every page body after the placeholders are filled. Standard library only."""
import html
import re

D = re.compile(r"<details\b|</details>|<section\b|<figure class=\"fig\"|<div class=\"tw\"[^>]*>\s*<table|<div class=\"finding\">|<li class=\"find\">|<p class=\"callout\" id=\"corrected\">")
SEC = re.compile(r"<section\b")


def drawer(summary, inner, did=None):
    i = f' id="{did}"' if did else ""
    return f'<details class="drawer"{i}><summary>{summary}</summary>{inner}</details>'


def plain(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def last_heading(text):
    m = None
    for m in re.finditer(r"<h[2-4][^>]*>(.*?)</h[2-4]>", text, re.S):
        pass
    return plain(m.group(1)) if m else "Table"


def drawerise(body):
    out, pos, depth, seen_fig, seen_tab, count = [], 0, 0, False, False, 0
    while True:
        m = D.search(body, pos)
        if not m:
            out.append(body[pos:])
            break
        t = m.group(0)
        if t.startswith("<details"):
            depth += 1; out.append(body[pos:m.end()]); pos = m.end(); continue
        if t == "</details>":
            depth -= 1; out.append(body[pos:m.end()]); pos = m.end(); continue
        if t.startswith("<section"):
            seen_fig = seen_tab = False; out.append(body[pos:m.end()]); pos = m.end(); continue
        out.append(body[pos:m.start()])
        if t.startswith('<div class="finding">'):
            end = body.index("</div>", m.end())
            inner = body[m.end():end]
            if "<div" in inner:
                out.append(body[m.start():end + 6]); pos = end + 6; continue
            h = re.match(r"\s*(<h3>.*?</h3>)\s*(<p>.*?</p>)?(.*)$", inner, re.S)
            if not h or not h.group(3).strip():
                out.append(body[m.start():end + 6]); pos = end + 6; continue
            count += 1
            out.append('<div class="finding">' + h.group(1) + (h.group(2) or "") + drawer("Method, caveat and detail", h.group(3), None) + "</div>")
            pos = end + 6; continue
        if t.startswith('<li class="find">'):
            end = body.index("</li>", m.end())
            inner = body[m.end():end]
            h = re.match(r"\s*(<b>.*?</b>)\s*(.*)$", inner, re.S)
            if depth or not h or not h.group(2).strip():
                out.append(body[m.start():end + 5]); pos = end + 5; continue
            out.append('<li class="find">' + h.group(1) + drawer("Numbers, ranges and caveat", h.group(2)) + "</li>")
            pos = end + 5; continue
        if t.startswith('<p class="callout" id="corrected">'):
            end = body.index("</p>", m.end())
            inner = body[m.end():end]
            short = '<p class="oneline"><b>Corrected 5 Dec 2026.</b> An earlier version of this section rested on a capacity probe that understated one design; the figures below are the corrected ones.</p>'
            out.append(short + f'<details class="drawer" id="corrected"><summary>The full correction, with the old and new figures</summary><p class="callout">{inner}</p></details>')
            pos = end + 4; continue
        if t.startswith("<figure"):
            end = body.index("</figure>", m.end()) + 9
            fig = body[m.start():end]
            if depth == 0 and seen_fig:
                cap = re.search(r"<figcaption>(.*?)</figcaption>", fig, re.S)
                out.append(drawer("Chart: " + (plain(cap.group(1))[:140] if cap else "figure"), fig))
            else:
                if depth == 0:
                    seen_fig = True
                out.append(fig)
            pos = end; continue
        if t.startswith('<div class="tw"'):
            end = body.index("</table>", m.end()) + 8
            end = body.index("</div>", end) + 6
            tab = body[m.start():end]
            if depth == 0 and (seen_fig or seen_tab):
                out.append(drawer("Table: " + last_heading(body[:m.start()]), tab))
            else:
                if depth == 0:
                    seen_tab = True
                out.append(tab)
            pos = end; continue
    return "".join(out)


FINDS = [("screen", "Biggest win", "r4", "R4 system sim", "li"), ("tools", "Tool calls", "r4", "R4 system sim", "h3"),
         ("memory", "Memory hierarchy", "r4", "R4 system sim", "h3"), ("speed-capacity", "Speed-first or capacity-first", "r4", "R4 system sim", "h3")]


def answers(body):
    """The short answer panel: one plain line per headline, taken from the generated findings, never reworded."""
    rows = []
    for sid, name, cls, tag, kind in FINDS:
        m = re.search(r'<section id="%s"[^>]*>(.*?)</section>' % sid, body, re.S)
        if not m:
            continue
        sec = m.group(1)
        if kind == "li":
            f = re.findall(r'<li class="find"><b>(.*?)</b>', sec, re.S)
            txt = f[1] if len(f) > 1 else f[0]
        else:
            txt = re.search(r"<h3>(.*?)</h3>", sec, re.S).group(1)
            if sid == "speed-capacity":
                txt = txt.split(";")[0] + "."
        rows.append((name, txt, cls, tag, "#" + sid))
    import screen
    rows.append(("GPU check", screen.gpu_answer(), "rn", "R1-GPU measured, R4 prediction", "#gpus"))
    rows.append(("Hardware test engine", "The test engine measures one mechanism's cycle and power cost, in RTL simulation; it is too small to show a system gain and no board result exists yet.", "r2", "R2 RTL simulation", "#hardware"))
    li = "".join(f'<li><span class="an">{n}</span><span class="at">{t} <span class="mtag {c}">{g}</span></span><a href="{h}">Detail</a></li>' for n, t, c, g, h in rows)
    return f'<section class="answers" id="answers"><div class="wrap"><h2 class="h-sm">The answers in brief</h2><ol class="anslist">{li}</ol></div></section>'


SECT = re.compile(r'(<section\b[^>]*\bid="([^"]+)"[^>]*><div class="wrap">\s*)(<h2[^>]*>.*?</h2>)(.*?)(\s*</div>\s*</section>)', re.S)
KEEP = {"spec", "verification"}


def fold_sections(body, min_chars=2500):
    """Method and test-engine pages: a section keeps its heading and first paragraph; the rest of a long section sits in one
    drawer named after the heading (links to anything inside open it)."""
    def one(m):
        pre, sid, h2, rest, post = m.groups()
        if sid in KEEP or len(rest) < min_chars:
            return m.group(0)
        p = re.match(r"\s*(<p\b[^>]*>.*?</p>)", rest, re.S)
        head = p.group(1) if p else ""
        tail = rest[p.end():] if p else rest
        return pre + h2 + head + drawer("Detail: " + plain(h2)[:120], tail, "d-" + sid) + post
    return SECT.sub(one, body)


SRCP = re.compile(r'<details\b|</details>|<p class="src[^"]*">.*?</p>', re.S)


def fold_lever(body):
    """The twelve lever pages: each section keeps its heading, finding sentence and one figure. Method paragraphs (p.src) of a section
    move into one drawer named "Method and sources" at its end; a second paragraph and the term list of "What it is" go in a drawer;
    the evidence table and further reading sit in drawers. Nothing is deleted."""
    def one(m):
        pre, sid, inner, post = m.groups()
        if sid == "summary":
            return m.group(0)
        if sid in ("evidence", "reading"):
            h = re.match(r"\s*(<div class=\"wrap\">\s*<h2[^>]*>.*?</h2>)(.*)$", inner, re.S)
            if not h:
                return m.group(0)
            lead = ('<p>Each rung\'s result, with its method, error or sensitivity, and evidence file.</p>' if sid == "evidence"
                    else '<p>Papers and background reading for this lever.</p>')
            title = "Evidence table, rung by rung" if sid == "evidence" else "Papers and background"
            return pre + h.group(1) + lead + drawer(title, h.group(2), "d-" + sid) + post
        extra = []
        if sid == "what":
            k = re.match(r'(\s*<div class="wrap">\s*<h2[^>]*>.*?</h2>\s*<p>.*?</p>)\s*(<p>.*?</p>)?(.*)$', inner, re.S)
            if k and k.group(2):
                extra.append(k.group(2))
                inner = k.group(1) + k.group(3)
            t = re.search(r'<p class="terms">.*?</p>', inner, re.S)
            if t:
                extra.append(t.group(0))
                inner = inner.replace(t.group(0), "", 1)
        out, pos, depth, srcs = [], 0, 0, []
        while True:
            q = SRCP.search(inner, pos)
            if not q:
                out.append(inner[pos:]); break
            t = q.group(0)
            if t.startswith("<details"):
                depth += 1; out.append(inner[pos:q.end()]); pos = q.end(); continue
            if t == "</details>":
                depth -= 1; out.append(inner[pos:q.end()]); pos = q.end(); continue
            out.append(inner[pos:q.start()])
            if depth:
                out.append(t)
            else:
                srcs.append(t)
            pos = q.end()
        inner = "".join(out)
        add = ""
        if extra:
            add += drawer("More detail and terms", "".join(extra), "d-" + sid)
        if srcs:
            add += drawer("Method and sources", "".join(srcs), "m-" + sid)
        if not add:
            return m.group(0)
        # the wrap div closes at the end of inner (post begins with the closing wrap)
        return pre + inner + add + post
    return re.sub(r'(<section\b[^>]*\bid="([^"]+)"[^>]*>)(.*?)(</div>\s*</section>)', one, body, flags=re.S)
