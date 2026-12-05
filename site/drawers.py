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


def answers(approaches=False):
    """The short answer panel: one plain line per headline, taken from the generated findings, never reworded."""
    import arch
    import crossover
    import screen
    import cards
    import flow
    import entrant
    reads = re.findall(r'<li class="find"><b>(.*?)</b>', screen.readings(), re.S)
    rows = [("Which improvement pays most?", reads[1], "r4", "R4 system sim", "/what-pays#screen"),
            ("Is the tool or the model the slow part?", cards.title_of(arch.tools_headlines()[0]) + " (simulated on the author's traces; 42% to 48% in public timed traces).", "r4", "R4 system sim", "/levers/tool-calls"),
            ("How firm is the HBM chip's cost lead?", cards.title_of(arch.memory_headlines()[0]) + ".", "r4", "R4 system sim", "/levers/memory-hierarchy"),
            ("Speed-first or capacity-first: which is cheaper?", entrant.exception_short(), "r4", "R4 system sim", "/levers/speed-vs-capacity", "36 of 36", "RQ-15"),
            ("Do real GPU runs match the predictions?", screen.gpu_answer(), "rn", "R1-GPU measured, R4 prediction", "/gpu-check"),
            ("Can the test engine show a system gain?", "The test engine measures one mechanism's cycle and power cost, in RTL simulation; it is too small to show a system gain and no board result exists yet.", "r2", "R2 RTL simulation", "/hardware")]
    icon = ('<svg class="gico" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3 8.5l3.2 3.2L13 4.8" fill="none" stroke="currentColor" stroke-width="2"/></svg>')
    arch_g = (f'<div class="agrp"><h3 class="agh">Architecture <span>What to build, and why</span></h3>'
              f'<ol class="anslist cards">{flow.cards(rows[:4])}</ol></div>')
    val_g = (f'<div class="agrp valid"><h3 class="agh">{icon}Is this study valid? <span>How far the answers can be trusted</span></h3>'
             f'<ol class="anslist cards">{flow.cards(rows[4:])}</ol></div>')
    return f'<section class="answers" id="answers"><div class="wrap"><h2 class="h-sm">Questions for building a new agentic system</h2><div class="agroups">{arch_g}{val_g}</div></div></section>'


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


# ---- authored structure for long drawers ------------------------------------------------------------------------------
LONG = 150
ROWS = ["What was run", "Inputs", "Seeds and repeats", "Source"]


def _bal(s):
    return len(re.findall(r"<(?!/)(?!br)[a-zA-Z]", s)) == len(re.findall(r"</", s))


def _row_of(sent):
    sent = re.sub(r"^(\s*<[^>]+>)*\s*Source:\s*", "", sent) if False else sent
    if re.match(r"\s*(<[^>]+>\s*)*(Source|Sources|Rebuilt from|Write-up)\b", sent) or ("<a " in sent and re.search(r"(?i)\b(source|write-up|rebuilt|commit)\b|results/", sent) and len(sent) < 400):
        return "Source"
    if re.search(r"(?i)\bseeds?\b|repeats?\b|one run per|one run\b|matched pairs", sent) and not re.search(r"(?i)commit|\bsweep\b", sent) and len(re.sub(r"<[^>]+>", "", sent)) < 150:
        return "Seeds and repeats"
    if re.search(r"(?i)commit|\bsweep\b|\bcells\b|instances|simulated runs|\bruns?\b|\bprobe", sent) and not re.search(r"(?i)assum|datasheet|illustrat", sent):
        return "What was run"
    if re.search(r"(?i)\binputs?\b|assum|workload|\btrace|preset|datasheet|illustrat|prices", sent):
        return "Inputs"
    return "What was run"


def method_rows(paras):
    import flow
    rows = {k: [] for k in ROWS}
    for inner in paras:
        inner = re.sub(r"^\s*<b>Method\.?</b>\s*", "", inner)
        sents = flow.split_sentences(inner)
        if not all(_bal(s) for s in sents):
            sents = [inner]
        pieces = []
        for s in sents:
            parts = re.split(r"(?<=[;,]) (?=(?:seeds?|one seed|two seeds|one run)\b)", s)
            pieces += parts if all(_bal(p) for p in parts) else [s]
        for s in pieces:
            k = _row_of(s)
            s = re.sub(r"^\s*Source:\s*", "", s.strip()) if k == "Source" else s.strip()
            rows[k].append(s)
    out = []
    for k in ROWS:
        if rows[k]:
            out.append(f"<div><dt>{k}</dt><dd>{' '.join(rows[k])}</dd></div>")
    return '<p class="dsub">Method</p><dl class="mrows">' + "".join(out) + "</dl>"


def caveat_list(paras):
    import flow
    items = []
    for inner in paras:
        inner = re.sub(r"^\s*<b>Caveats?\.?</b>\s*", "", inner)
        sents = flow.split_sentences(inner)
        if not all(_bal(s) for s in sents):
            sents = [inner]
        items += [s.strip() for s in sents if s.strip()]
    return '<p class="dsub">Caveats</p><ul class="caveats">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def assumption_table(ul):
    lis = re.findall(r"<li>(.*?)</li>", ul, re.S)
    rows = []
    for li in lis:
        m = re.match(r"((?:(?!<).){3,70}?):\s+(.*)$", li, re.S)
        rows.append((m.group(1), m.group(2)) if m else ("General", li))
    return ('<div class="tw" tabindex="0" role="region" aria-label="Assumptions, scrolls sideways"><table class="assume"><thead><tr><th scope="col">Assumption</th><th scope="col">What is assumed, and what it affects</th></tr></thead><tbody>'
            + "".join(f'<tr><th scope="row">{a}</th><td>{b}</td></tr>' for a, b in rows) + "</tbody></table></div>")


def structure_inner(inner, summary):
    import flow
    blocks = flow.split_blocks(inner)
    srcs, cavs, first_src, first_cav, out = [], [], None, None, []
    for b in blocks:
        name, attrs = flow.head_of(b)
        m = re.match(r"\s*<p\b([^>]*)>(.*)</p>\s*$", b, re.S)
        if m and re.search(r'class="src"', m.group(1)):
            if first_src is None:
                first_src = len(out); out.append(None)
            srcs.append(m.group(2)); continue
        if m and re.search(r'class="caveat"', m.group(1)):
            if first_cav is None:
                first_cav = len(out); out.append(None)
            cavs.append(m.group(2)); continue
        if name == "div" and 'class="finding"' in attrs:
            mm = re.match(r"(?s)^(\s*<div[^>]*>)(.*)(</div>\s*)$", b)
            if mm:
                b = mm.group(1) + structure_inner(mm.group(2), summary) + mm.group(3)
        if name == "ul" and re.search(r"(?i)assum", summary) and 'class=' not in attrs:
            t = assumption_table(b)
            if t:
                b = t
        out.append(b)
    if first_src is not None:
        out[first_src] = method_rows(srcs)
    if first_cav is not None:
        out[first_cav] = caveat_list(cavs)
    return "".join(out)


def structure(body):
    """Method as labelled rows, caveats as bullets, assumptions as a table, in every drawer over 150 words."""
    import flow
    DET = re.compile(r"(?s)^(\s*<details\b[^>]*>\s*<summary>(.*?)</summary>)(.*)(</details>\s*)$")

    def proc(fragment, force=False):
        out = []
        for b in flow.split_blocks(fragment):
            name, attrs = flow.head_of(b)
            if name == "details":
                m = DET.match(b)
                if not m:
                    out.append(b); continue
                big = flow.wc(flow.strip_nontext(m.group(3))) > LONG
                inner = proc(m.group(3), force or big)
                if (big or force or re.search(r"(?i)assum", m.group(2))) and 'class="dsub"' not in inner:
                    inner = structure_inner(inner, m.group(2))
                out.append(m.group(1) + inner + m.group(4))
            elif name in ("div", "section", "li", "ul", "ol", "dl", "figure") and "<details" in b:
                m = re.match(r"(?s)^(\s*<[^>]+>)(.*)(</\w+>\s*)$", b)
                out.append(m.group(1) + proc(m.group(2), force) + m.group(3) if m else b)
            else:
                out.append(b)
        return "".join(out)
    return proc(body)
