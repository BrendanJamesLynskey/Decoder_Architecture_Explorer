"""Flow pass for every page: drawers closed, a visible-text budget per page, paragraphs of at most 70 words, an "In short"
opening for long drawers, plain labels, and tap or hover explanations for the rung tags. Everything moved out of sight is
kept in a closed drawer on the same page (so the number trace still covers it); nothing is deleted. Also the home page's
hero graphic and key-number cards, drawn from the INV-03 tables. Standard library only."""
import html
import json
import re

from mdlite import read

TAG = re.compile(r"<(/?)([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>")
VOID = {"br", "img", "hr", "input", "meta", "link", "source", "col", "wbr"}
BUDGET = {"index.html": 700, "instrument.html": 500, "decisions.html": 500}   # every other page: 300
PARA_MAX = 70
DRAWER_SHORT = 150


def budget_for(path):
    return BUDGET.get(path, 300)


def split_blocks(s):
    """Top-level elements (and loose text) of an HTML fragment, in order."""
    out, depth, start = [], 0, 0
    for m in TAG.finditer(s):
        close, name, attrs = m.group(1), m.group(2).lower(), m.group(3)
        if name in VOID or attrs.rstrip().endswith("/"):
            if depth == 0:
                out.append(s[start:m.end()]); start = m.end()
            continue
        depth += -1 if close else 1
        if depth < 0:
            depth = 0
        if depth == 0:
            out.append(s[start:m.end()]); start = m.end()
    if s[start:].strip():
        out.append(s[start:])
    return out


def head_of(block):
    m = TAG.search(block)
    return (m.group(2).lower(), m.group(3)) if m else ("", "")


def skip_in_count(name, attrs):
    return (name in ("details", "svg", "figure", "table", "script", "style", "nav", "header", "footer", "canvas", "h1", "h2")
            or re.search(r'class="[^"]*\b(anim|calc|tw|fig|only-wide|only-narrow|whatgrid|rchips|sr|lgrid|jump|tcards)\b', attrs) is not None
            or re.search(r'id="(anim|calc)-', attrs) is not None)


def words_of(fragment):
    """Words a reader sees without opening anything: not inside a drawer, a chart, a table, a calculator or an animation."""
    n = 0
    for b in split_blocks(fragment):
        name, attrs = head_of(b)
        if not name:
            n += len(html.unescape(re.sub(r"<[^>]+>", " ", b)).split()); continue
        if skip_in_count(name, attrs):
            continue
        inner = re.match(r"\s*<[^>]+>(.*)</\w+>\s*$", b, re.S)
        if inner and TAG.search(inner.group(1)) and name not in ("p", "li", "dd", "dt", "h1", "h2", "h3", "h4", "summary", "span", "a", "b"):
            n += words_of(inner.group(1))
        else:
            n += len(html.unescape(re.sub(r"<[^>]+>", " ", b)).split())
    return n


def main_of(page):
    m = re.search(r"<main[^>]*>(.*)</main>", page, re.S)
    return m.group(1) if m else page


def find_close(s, start):
    depth = 0
    for m in re.finditer(r"<details\b|</details>", s[start:]):
        depth += 1 if m.group(0) != "</details>" else -1
        if depth == 0:
            return start + m.end()
    return len(s)


# ---- 1. drawers closed ---------------------------------------------------------------------------------------------
def close_all(body):
    return re.sub(r"(<details\b[^>]*?)\s+open(?=[\s>])", r"\1", body)


# ---- 2. paragraphs of at most 70 words -----------------------------------------------------------------------------
ABBR = ("e.g.", "i.e.", "vs.", "Fig.", "approx.", "etc.", "No.", "cf.")


def split_sentences(inner):
    toks = re.split(r"(<[^>]+>)", inner)
    out, cur = [], ""
    for i, t in enumerate(toks):
        if t.startswith("<"):
            cur += t; continue
        parts = re.split(r"(?<=[.!?])(\s+)(?=[A-Z0-9`(])", t)
        for j in range(0, len(parts), 2):
            seg = parts[j]
            cur += seg
            if j + 1 < len(parts):
                if seg.endswith(ABBR) or re.search(r"\b[A-Z]\.$", seg):
                    cur += parts[j + 1]
                else:
                    out.append(cur); cur = ""
    if cur.strip():
        out.append(cur)
    return out


def wc(s):
    return len(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def split_para(m):
    attrs, inner = m.group(1) or "", m.group(2)
    if wc(inner) <= PARA_MAX or "<ul" in inner or "<table" in inner:
        return m.group(0)
    sents = split_sentences(inner)
    chunks, cur = [], ""
    for s in sents:
        if cur and wc(cur) + wc(s) > PARA_MAX:
            chunks.append(cur); cur = s
        else:
            cur = (cur + " " + s).strip() if cur else s
    if cur:
        chunks.append(cur)
    # tags opened in one chunk must close in it: only split when each chunk is balanced
    bal = all(len(re.findall(r"<(?!/)(?!br)[a-z]", c)) == len(re.findall(r"</", c)) for c in chunks)
    if len(chunks) == 1 and bal:
        bul = clause_list(attrs, chunks[0])
        if bul:
            return bul
    if len(chunks) < 2 or not bal:
        return m.group(0)
    return "".join(f"<p{attrs}>{c.strip()}</p>" for c in chunks)


def clause_cuts(text):
    """Offsets after a ';' or ':' that is outside brackets and outside tags, followed by a space."""
    depth, cuts, intag = 0, [], False
    for i, ch in enumerate(text):
        if ch == "<": intag = True
        elif ch == ">": intag = False
        elif intag: continue
        elif ch in "([": depth += 1
        elif ch in ")]": depth = max(0, depth - 1)
        elif ch in ";:" and depth == 0 and text[i + 1:i + 2] == " ":
            cuts.append(i + 1)
    return cuts


def clause_list(attrs, inner):
    cuts = clause_cuts(inner)
    if not cuts:
        return None
    pieces, last = [], 0
    for c in cuts:
        pieces.append(inner[last:c].strip()); last = c
    pieces.append(inner[last:].strip())
    pieces = [x for x in pieces if x]
    if len(pieces) < 2 or any(len(re.findall(r"<(?!/)(?!br)[a-z]", x)) != len(re.findall(r"</", x)) for x in pieces):
        return None
    lead, items = pieces[0], pieces[1:]
    items = [x[:-1].rstrip() + ("." if x.endswith(";") else x[-1]) if x.endswith(";") else x for x in items]
    return f"<p{attrs}>{lead}</p><ul class=\"clauses\">" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def split_paragraphs(body):
    return re.sub(r"<p((?:\s[^>]*)?)>((?:(?!</p>).)*)</p>", split_para, body, flags=re.S)


# ---- 3. "In short" opening for a long drawer -------------------------------------------------------------------------
def in_short(body):
    out, pos = [], 0
    for m in re.finditer(r'<details\b[^>]*>\s*<summary>.*?</summary>', body, re.S):
        if m.start() < pos:
            continue
        end = find_close(body, m.start())
        inner = body[m.end():end - len("</details>")]
        pm = re.match(r"\s*<p((?:\s[^>]*)?)>(.*?)</p>", inner, re.S)
        if not pm or wc(strip_nontext(inner)) <= DRAWER_SHORT or 'class="inshort"' in inner[:200] or 'class="terms"' in pm.group(1):
            continue
        sents = split_sentences(pm.group(2))
        if len(sents) < 2 and wc(pm.group(2)) < 25:
            continue
        first, rest = sents[0], " ".join(s.strip() for s in sents[1:])
        new = f'<p class="inshort"><b>In short.</b> {first.strip()}</p>' + (f"<p{pm.group(1)}>{rest}</p>" if rest else "")
        out.append((m.end() + pm.start(), m.end() + pm.end(), new))
        pos = m.end() + pm.end()
    for a, b, new in reversed(out):
        body = body[:a] + new + body[b:]
    return body


def strip_nontext(s):
    s = re.sub(r"(?is)<(table|svg|figure|script|style)\b.*?</\1>", " ", s)
    return s


# ---- 4. the budget fold ---------------------------------------------------------------------------------------------
SECT = re.compile(r'(<section\b([^>]*)>\s*<div class="wrap">)(.*?)(</div>\s*</section>)', re.S)
EXEMPT_ID = {"top", "answers", "summary", "hero-graphic", "levers", "more", "topics"}


def first_sentence(p_html):
    m = re.match(r"\s*<p((?:\s[^>]*)?)>(.*)</p>\s*$", p_html, re.S)
    if not m:
        return "", p_html, ""
    sents = split_sentences(m.group(2))
    return m.group(1), sents[0], " ".join(x.strip() for x in sents[1:])


def is_visual(name, attrs, b):
    return name in ("figure", "svg") or (name == "div" and ("<svg" in b or "<table" in b) and "anim" not in attrs and "calc" not in attrs)


def fold_section(inner, title, level, hero=False):
    blocks = split_blocks(inner)
    keep, rest, seen_text, seen_vis, seen_h2 = [], [], False, False, False
    for b in blocks:
        name, attrs = head_of(b)
        if not name:
            rest.append(b); continue
        if name in ("h2",) and not seen_h2:
            seen_h2 = True; keep.append(b); continue
        if 'class="dr-ctl"' in attrs:
            keep.append(b); continue
        if hero and (name == "h1" or re.search(r'class="(kicker|lead|stats)"', attrs)):
            keep.append(b); continue
        if name == "details" or name == "nav":
            keep.append(b) if name == "nav" else rest.append(b); continue
        if re.search(r'class="[^"]*\b(anim|calc)\b', attrs) or re.search(r'id="(anim|calc)-', attrs):
            keep.append(b); continue
        if is_visual(name, attrs, b):
            if not seen_vis:
                seen_vis = True; keep.append(b)
            else:
                rest.append(b)
            continue
        if name == "p" and not seen_text and "class=" not in attrs.replace('class="lead"', ""):
            seen_text = True
            if level == 1:
                keep.append(b)
            elif level == 2:
                a, first, more = first_sentence(b)
                keep.append(f"<p{a}>{first.strip()}</p>")
                if more:
                    rest.append(f"<p{a}>{more}</p>")
            else:
                rest.append(b)
            continue
        if name == "p" and not seen_text:
            seen_text = True
            if level == 1:
                keep.append(b)
            else:
                a, first, more = first_sentence(b)
                keep.append(f"<p{a}>{first.strip()}</p>") if level == 2 else rest.append(b)
                if level == 2 and more:
                    rest.append(f"<p{a}>{more}</p>")
            continue
        rest.append(b)
    if not "".join(rest).strip():
        return inner
    real = [x for x in rest if x.strip()]
    if len(real) == 1 and head_of(real[0])[0] == "details":
        return "".join(keep) + real[0]
    d = f'<details class="drawer more" id="more-{re.sub(chr(91)+"^a-z0-9"+chr(93)+"+", "-", title.lower()).strip("-")[:40]}"><summary>More: {title}</summary>{"".join(rest)}</details>'
    return "".join(keep) + d


def sectionise(body, level, ids_taken):
    def one(m):
        pre, attrs, inner, post = m.groups()
        sid = re.search(r'id="([^"]+)"', attrs)
        hero = bool(sid and sid.group(1) == "top" and "stats" in inner)
        if not hero and ((sid and sid.group(1) in EXEMPT_ID) or re.search(r'class="[^"]*\b(hero|answers|lsum)\b', attrs)):
            return m.group(0)
        h = re.search(r"<h2[^>]*>(.*?)</h2>", inner, re.S)
        title = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", h.group(1)))).strip() if h else "this section"
        title = re.sub(r"^\d+\.\s*", "", title)
        nm = re.search(r'data-name="([^"]+)"', attrs)
        if nm:
            title = nm.group(1)
        new = fold_section(inner, title if not hero else "how to read this page", level, hero)
        # a drawer id must stay unique on the page
        new = re.sub(r'id="(more-[^"]+)"', lambda mm: f'id="{mm.group(1)}{(sid.group(1) if sid else "")}"', new, count=1)
        return pre + new + post
    return SECT.sub(one, body)


def fold_to_budget(body, path):
    limit = budget_for(path)
    best = body
    if words_of(body) <= limit:
        return body
    for level in (1, 2, 3):
        cand = sectionise(body, level, set())
        best = cand
        if words_of(cand) <= limit:
            break
    return best


# ---- 5. plain labels and rung explanations -----------------------------------------------------------------------------
RUNG = {"r1": "R1: measured on real hardware (a GPU)", "r2": "R2: measured in RTL simulation of the test engine",
        "r3": "R3: from the model of the test engine, calibrated on R2", "r4": "R4: from the system simulation, driven by agent traces",
        "rn": "Not a measured rung: a check of a prediction or a state"}
SUBS = [(r"\b[Tt]he screen\b", lambda m: m.group(0)[0] + "he simulation study"), (r"\bScreen\b(?! figures)", "Simulation"), (r"\bScreen figures\b", "Simulation figures")]


def plain_labels(page):
    parts = re.split(r"(<[^>]+>)", page)
    out, skip = [], 0
    for t in parts:
        if t.startswith("<"):
            low = t.lower()
            if re.match(r"<(script|style)\b", low): skip += 1
            elif re.match(r"</(script|style)\b", low): skip -= 1
            out.append(t); continue
        if skip:
            out.append(t); continue
        for pat, rep in SUBS:
            t = re.sub(pat, rep, t)
        out.append(t)
    page = "".join(out)

    def tag(m):
        cls = m.group(1)
        key = next((k for k in RUNG if re.search(r"\b" + k + r"\b", cls)), None)
        return m.group(0) if not key or "title=" in m.group(0) else f'<span class="mtag {cls}" tabindex="0" title="{RUNG[key]}">'
    return re.sub(r'<span class="mtag ([^"]*)">', tag, page)


# ---- 6. home: hero graphic and key-number cards -------------------------------------------------------------------------
def trace_rows():
    """Per-class figures from INV-03: median steps per task, median model time per step, the ratio of total tool wait to
    total model time, the token-weighted cached share, and (interactive only) the median gap before the person replies."""
    t = read("results/investigation/inv03_real_traces.md")
    ratio = re.search(r"interactive ([\d.]+); unattended ([\d.]+)", t)
    think = re.search(r"Human think time\*\* \(interactive\): median gap ([\d,]+) s, mean ([\d,]+) s", t)
    rows = []
    for key, name, r in (("interactive coding", "Interactive coding", ratio and ratio.group(1)),
                         ("unattended coding", "Unattended coding", ratio and ratio.group(2))):
        m = re.search(r"\| " + key + r" [^|]*\|[^|]*\|[^|]*\|[^|]*\| (\d+)[^|]*\|[^|]*\|[^|]*\| ([\d.]+)%[^|]*\|[^|]*\|[^|]*\| ([\d.]+) \|", t)
        if not (m and r):
            raise SystemExit("flow.py: the INV-03 class table or wait ratios were not found in results/investigation/inv03_real_traces.md")
        w = re.search(r"\| " + key + r" [^|]*\|(?:[^|]*\|){8} ([\d.]+) / ([\d.]+) \|", t)
        rows.append({"wait_p50": w.group(1) if w else "?", "wait_p90": w.group(2) if w else "?", "name": name, "steps": int(m.group(1)), "cached": m.group(2), "model_s": float(m.group(3)), "ratio": float(r),
                     "person_s": float(think.group(1).replace(",", "")) if (think and key == "interactive coding") else 0.0,
                     "person_mean_s": float(think.group(2).replace(",", "")) if (think and key == "interactive coding") else 0.0})
    if not think:
        raise SystemExit("flow.py: the INV-03 human think time was not found")
    return rows


def _mins(sec):
    return f"{sec / 60:.0f} min" if sec >= 600 else f"{sec / 60:.1f} min"


def _dur(sec):
    """A duration for a segment label: seconds under two minutes, minutes above."""
    return f"{sec:.0f} s" if sec < 120 else (f"{sec / 60:.1f} min" if sec < 600 else f"{sec / 60:.0f} min")


def _stats():
    return json.loads(read("results/investigation/inv03_trace_stats.json"))["classes"]


def _model_name(key):
    m = re.fullmatch(r"claude-([a-z]+)-(\d+)-(\d+)", key)
    return f"Claude {m.group(1).capitalize()} {m.group(2)}.{m.group(3)}" if m else key


def _segments(r):
    """The share-of-task segments of one class: (class, name, seconds, share, tip). Median calls x median model time; tool = ratio x model total; the person's median gap."""
    model = r["steps"] * r["model_s"]
    tool = model * r["ratio"]
    total = model + tool + r["person_s"]
    segs = [("hm", "model", model, "Model time: every model call of the task, prefill then decode"),
            ("hw", "tool wait", tool, "Tool wait: the model is idle, its KV is kept or parked")]
    if r["person_s"]:
        segs.append(("hp", "waiting for the person", r["person_s"], "Waiting for the person to read and reply (median gap)"))
    return total, [(c, n, s, s / total, tip) for c, n, s, tip in segs]


def hero_svg(narrow):
    W = 360 if narrow else 720
    pad = 16
    rows = trace_rows()
    fs = 13
    bh = 30
    did = "n" if narrow else "w"
    titles = {0: "one interactive turn", 1: "one unattended brief"}
    built = []
    for idx, r in enumerate(rows):
        total, segs = _segments(r)
        built.append((idx, r, total, segs))
    out = []
    usable = W - 2 * pad
    y = 12
    n = 0
    body = []
    grid_top = y
    for idx, r, total, segs in built:
        body.append(f'<text x="{pad}" y="{y + 12}" font-size="{fs}" font-weight="650" fill="currentColor">{titles[idx].capitalize()}, about {_mins(total)}</text>')
        yb = y + 22
        x = pad
        outside = []
        for c, name, sec, share, tip in segs:
            w = usable * share
            label = f"{share * 100:.0f}% \u00b7 {_dur(sec)}"
            body.append(f'<g class="hseg" style="--i:{n}"><rect x="{x:.1f}" y="{yb}" width="{w:.1f}" height="{bh}" rx="2" class="{c}"><title>{tip}: {label}</title></rect></g>')
            n += 1
            need = len(label) * 7.2 + 12
            if w >= need:
                body.append(f'<text x="{x + w / 2:.1f}" y="{yb + 20}" text-anchor="middle" class="seglab {"onblue" if c == "hm" else ""} hlab" style="--i:{n}">{label}</text>')
            else:
                outside.append((x + w / 2, label, len(label) * 6.6))
            x += w
        for j, (cx, label, tw) in enumerate(outside):
            ly = yb + bh + (22 if j % 2 == 0 else 40)
            tx = min(max(cx, pad + tw / 2), W - pad - tw / 2)
            body.append(f'<line x1="{cx:.1f}" y1="{yb + bh}" x2="{cx:.1f}" y2="{ly - 12}" class="leader hlab" style="--i:{n}"/>')
            body.append(f'<text x="{tx:.1f}" y="{ly}" text-anchor="middle" class="outlab hlab" style="--i:{n}">{label}</text>')
        y += 22 + bh + (48 if outside else 14) + 8
    ax = y
    grid = []
    for t in (0, 25, 50, 75, 100):
        gx = pad + usable * t / 100
        anchor = "start" if t == 0 else ("end" if t == 100 else "middle")
        grid.append(f'<line x1="{gx:.1f}" y1="{grid_top}" x2="{gx:.1f}" y2="{ax}" class="grid"/>')
        grid.append(f'<text x="{gx:.1f}" y="{ax + 14}" text-anchor="{anchor}" class="mut axl">{t}%</text>')
    grid.append(f'<text x="{W / 2:.0f}" y="{ax + 30}" text-anchor="middle" class="mut axl">share of the task\'s time, both bars on one scale</text>')
    ly = ax + 44
    items = [("hm", "model"), ("hw", "tool wait"), ("hp", "waiting for the person")]
    lx, leg = pad, []
    for cls, label in items:
        wlab = 16 + 6.4 * len(label) + 14
        leg.append(f'<rect x="{lx:.0f}" y="{ly}" width="12" height="10" class="{cls}"/><text x="{lx + 16:.0f}" y="{ly + 9}">{label}</text>')
        lx += wlab
    H = ly + 18
    i, u = rows
    desc = (f'<desc id="hg-d{did}">Two bars on one 0 to 100 percent scale. One interactive turn, about {_mins(built[0][2])}: '
            + ", ".join(f'{name} {share * 100:.0f}% ({_dur(sec)})' for c, name, sec, share, tip in built[0][3])
            + f'. One unattended brief, about {_mins(built[1][2])}: '
            + ", ".join(f'{name} {share * 100:.0f}% ({_dur(sec)})' for c, name, sec, share, tip in built[1][3]) + ' (INV-03).</desc>')
    out.append(f'<svg class="herochart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="hg-t hg-d{did}"><title id="hg-t">Where the time of one agent task goes</title>' + desc)
    out.append("".join(grid))
    out.append("".join(body))
    out.append(f'<g font-size="{fs - 1}" fill="currentColor">{"".join(leg)}</g>')
    out.append("</svg>")
    return "".join(out)


def inv03_models():
    """One line under the INV-03 class table: the model behind each class, from the model field of each step."""
    cl = _stats()
    names = {"interactive": "interactive coding", "unattended": "unattended coding", "subagent": "sub-agents", "eda_headless": "hardware-design agent"}
    parts = []
    for k, label in names.items():
        sh = cl[k].get("model_share_of_steps")
        if sh:
            parts.append(f"{label}: " + ", ".join(f"{_model_name(m)} {v * 100:.0f}%" for m, v in sorted(sh.items(), key=lambda kv: -kv[1]) if v >= 0.005))
    return ('<p class="src"><b>Model per class</b>, share of steps (counted from the model field of each step; shares under 0.5% left out): ' + "; ".join(parts) +
            '. Call length depends on the model as well as the task, so compare the classes with that in mind.</p>')


ACTS = [("The model call", "Prefill and decode: what the engine computes.", ["prefix-reuse", "prefill-mode", "disaggregation", "speculative", "token-mask", "precision", "kv-precision", "weights-placement", "parallelism", "concurrency"]),
        ("The tool wait", "The model is idle while a tool runs.", ["park-resume", "idle-power"])]


def hero_graphic(doc):
    names = {lv["slug"]: lv["name"] for lv in doc["levers"]}
    acts = "".join(
        f'<div class="acts"><h3 class="sub">{t}</h3><p class="src">{d}</p><ul class="chips">'
        + "".join(f'<li><a href="/levers/{s}">{html.escape(re.sub(r" [(].*$", "", names[s]))}</a></li>' for s in sl if s in names) + "</ul></div>" for t, d, sl in ACTS)
    rows = trace_rows()
    i, u = rows
    cl = _stats()
    ms = {k: cl[k]["model_share_of_steps"] for k in ("interactive", "unattended", "subagent")}

    def share(d, key):
        return f"{d[key] * 100:.0f}%"

    def med(k, f):
        return int(cl[k][f]["p50"] + 0.5) if isinstance(cl[k][f], dict) else int(cl[k][f] + 0.5)
    sub_other = (1 - ms["subagent"]["claude-sonnet-5-5"] - ms["subagent"]["claude-opus-5-5"]) * 100
    pub = re.search(r"([\d.]+)% of the input of later steps", read("results/investigation/inv11_public_traces.md"))
    if not pub:
        raise SystemExit("flow.py: the INV-11 prefix share was not found in results/investigation/inv11_public_traces.md")
    ti, tu = _segments(i)[0], _segments(u)[0]
    intro = ('<p class="hero-intro">Agents are used in two ways: interactively, with a person reading and replying between turns, '
             'or unattended, working through one brief alone. One task of each, from the author\'s own sessions, as shares of the task\'s time:</p>')
    reading = ('<details class="drawer" id="hero-reading"><summary>How to read the chart</summary>'
               '<p class="inshort"><b>In short:</b> both bars are the whole task on one 0 to 100 percent scale, split into model time, tool wait and waiting for the person.</p><ul>'
               f'<li><b>A task.</b> Interactive: one human turn, a median {i["steps"]} model calls, about {_mins(ti)}. Unattended: the whole brief, a median {u["steps"]} calls, about {_mins(tu)}. '
               'The absolute time is printed on each segment, so the two bars share a scale of share, not of seconds.</li>'
               f'<li><b>How each segment is computed.</b> Model time is the median calls times the median model time per call ({i["model_s"]} s interactive, {u["model_s"]} s unattended). '
               f'Tool wait is the ratio of total tool wait to total model time ({i["ratio"]} interactive, {u["ratio"]} unattended) times that model time. '
               'The person\'s wait is the median gap before a reply. Each share is the segment over the three added together.</li>'
               f'<li><b>The person.</b> After the last call of an interactive turn the session waits for the person: a median {i["person_s"]:.0f} s (mean {i["person_mean_s"]:,.0f} s). '
               'It is counted apart from the tool wait. For the hardware it is the longest idle period of all: the session\'s KV must be kept, parked or rebuilt.</li>'
               f'<li><b>Why the tool share differs so much.</b> The typical wait is short in both (median {i["wait_p50"]} s interactive, {u["wait_p50"]} s unattended); '
               f'the difference is the long tail (90th percentile {i["wait_p90"]} s against {u["wait_p90"]} s). '
               'Unattended agents run builds and tests themselves and sleep while polling long jobs, so a few long waits dominate. A reading: in interactive work the person tends to start long jobs and reply later, '
               'and that time is the person\'s wait, not a tool wait.</li>'
               f'<li><b>Which model.</b> Interactive sessions ran {_model_name("claude-opus-5-5")} ({share(ms["interactive"], "claude-opus-5-5")} of steps); '
               f'unattended sessions ran {_model_name("claude-sonnet-5-5")} ({share(ms["unattended"], "claude-sonnet-5-5")}). '
               f'Sub-agents ran mostly {_model_name("claude-sonnet-5-5")} ({share(ms["subagent"], "claude-sonnet-5-5")}) and {_model_name("claude-opus-5-5")} ({share(ms["subagent"], "claude-opus-5-5")}), others under {max(1, round(sub_other + 0.49))}%. '
               'Counted from the model field of each step.</li>'
               f'<li><b>Call length.</b> {u["model_s"]} s against {i["model_s"]} s per call. The unattended sessions ran the smaller model, which is expected to answer faster, so the gap is not evidence of simpler tasks. '
               f'Per step, unattended calls write a little less ({med("unattended", "output_tokens_per_step")} against {med("interactive", "output_tokens_per_step")} output tokens, medians), '
               f'take in more new input ({med("unattended", "new_input_tokens_per_step"):,} against {med("interactive", "new_input_tokens_per_step"):,}) '
               f'and run on shorter contexts ({round(med("unattended", "total_input_tokens_per_step") / 1000)}k against {round(med("interactive", "total_input_tokens_per_step") / 1000)}k total input). '
               'The two classes differ in model and in task, so these sessions cannot separate the two effects; a model-matched comparison is under way (research question RQ-16).</li>'
               f'<li><b>Cached input.</b> {i["cached"]}% of the interactive input and {u["cached"]}% of the unattended input was already cached (token-weighted, the provider\'s cache accounting).</li>'
               f'<li><b>What is general.</b> The input-heavy shape, with nearly all of each step\'s input a prefix already seen, also appears in public coding-agent trajectories '
               f'({pub.group(1)}% of later-step input, an upper bound; <a href="https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab/blob/main/results/investigation/inv11_public_traces.md">INV-11</a>). '
               'The absolute times are specific to one provider\'s models and one author\'s work.</li>'
               '<li><b>Source.</b> INV-03 (<code class="brk">results/investigation/inv03_real_traces.md</code>, <a href="/what-pays#workload">workload detail</a>); one author\'s sessions, one provider.</li></ul></details>')
    return ('<section class="herofig" id="hero-graphic"><div class="wrap"><h2 class="h-sm">An agent task over time, and where each lever acts</h2>' + intro +
            '<figure class="fig hero-fig"><div class="only-wide">' + hero_svg(False) + '</div><div class="only-narrow">' + hero_svg(True) + "</div>"
            '<figcaption>Measured on the author\'s own agent sessions (INV-03). Both bars are shares of the task\'s own time, with the absolute time on each segment. Method: median calls times median model time per call; tool wait is the measured ratio of tool wait to model time times that; the person\'s wait is the median gap (INV-03).</figcaption></figure>'
            + reading +
            f'<details class="drawer" id="where-levers"><summary>Which levers act on the model call, and which on the tool wait</summary><div class="actrow">{acts}</div></details></div></section>')


NUM_RE = re.compile(r"(\d[\d,.]*\s?(?:%|percent|times|x|×)|\b\d+ of \d+\b)")


def cards(rows):
    """rows: (name, text, tagclass, tagtext, href). A card with the key number large, one line of label, the rung tag and a link."""
    out = []
    for n, t, c, g, h in rows:
        plain_t = re.sub(r"<[^>]+>", "", t)
        m = NUM_RE.search(plain_t)
        big = f'<span class="kn">{html.escape(m.group(1).strip())}</span>' if m else ""
        out.append(f'<li class="card"><span class="an">{n}</span>{big}<span class="at">{t}</span><span class="mtag {c}">{g}</span><a href="{h}">Detail</a></li>')
    return "".join(out)


def flow(body, path):
    body = close_all(body)
    body = split_paragraphs(body)
    body = fold_to_budget(body, path)
    import headings
    body = headings.retitle(body, path)
    body = split_paragraphs(in_short(body))
    import drawers
    body = drawers.structure(body)
    return plain_labels(body)


def check(page, path):
    """Rules 1 to 4 for one built page; returns error strings."""
    errs = []
    if re.search(r"<details\b[^>]*\sopen[\s>]", page):
        errs.append("a <details> is open by default (rule 1)")
    n, lim = words_of(main_of(page)), budget_for(path)
    if n > lim:
        errs.append(f"{n} visible words outside closed drawers, budget {lim} (rule 2)")
    for p in re.findall(r"<p(?:\s[^>]*)?>((?:(?!</p>).)*)</p>", main_of(page), re.S):
        if wc(p) > PARA_MAX + 15 and "<table" not in p:
            errs.append(f"a paragraph of {wc(p)} words (limit {PARA_MAX}): {html.unescape(re.sub('<[^>]+>', '', p))[:60]!r} (rule 3)")
    if re.search(r">\s*Screen\s*<|The screen:", page):
        errs.append("the label 'Screen' is back (rule 4)")
    return errs
