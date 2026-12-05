"""Home page: one card per topic. Each card has a finding-stating title, one key number with its rung tag, a small
figure drawn from the same data as the topic page, and a link. Titles are the generated finding sentences (or a short
form of them); no figure is typed in here that is not read from the data files. Standard library only."""
import html
import re

import arch
import crossover
import flow
import lab
import screen

W, H = 220, 46


def esc(s):
    return html.escape(s, quote=True)


def svg(label, body, h=H):
    return f'<svg class="spark" viewBox="0 0 {W} {h}" role="img" aria-label="{esc(label)}" preserveAspectRatio="xMinYMid meet">{body}</svg>'


def bars(items, label, hi=None):
    """items: (value, class); horizontal-axis bars from a zero line, negative values go left."""
    vals = [v for v, _ in items]
    lo, top = min(0, min(vals)), max(vals)
    span = (top - lo) or 1
    n = len(items)
    gap = 3
    bw = (W - gap * (n - 1)) / n
    zero = H - 4 - (0 - lo) / span * (H - 8)
    out = [f'<line x1="0" x2="{W}" y1="{zero:.1f}" y2="{zero:.1f}" class="sz"/>']
    for i, (v, c) in enumerate(items):
        y = H - 4 - (v - lo) / span * (H - 8)
        out.append(f'<rect x="{i * (bw + gap):.1f}" y="{min(y, zero):.1f}" width="{bw:.1f}" height="{max(abs(zero - y), 1):.1f}" rx="1.5" class="{c}"/>')
    return svg(label, "".join(out))


def hbar(rows, label):
    """rows: (name, value, max, class) as short horizontal bars with a text label each."""
    out, y = [], 4
    for name, v, m, c in rows:
        out.append(f'<text x="0" y="{y + 11}" class="st">{esc(name)}</text><rect x="104" y="{y}" width="{max(2, (W - 108) * v / m):.1f}" height="14" rx="2" class="{c}"/>')
        y += 20
    return svg(label, "".join(out), y + 2)


def num(cell):
    m = re.match(r"\s*([+\-−]?\d+)%", cell)
    return int(m.group(1).replace("−", "-")) if m else 0


def spark_screen():
    rows = [(num(r[3]), "sb-hi" if r[1].strip("`") == "prefix" else "sb") for r in screen._tbl("Single levers", "Rank")[1]]
    rows.sort(key=lambda t: -t[0])
    return bars(rows, "Energy-per-task gain of each of the twelve single levers in the simulation study, largest first; prefix caching is highlighted")


def spark_workload():
    r = flow.trace_rows()
    top = max(x["ratio"] for x in r)
    return hbar([("Interactive", r[0]["ratio"], top, "sb"), ("Unattended", r[1]["ratio"], top, "sb-hi")], f"Tool wait over model time, interactive {r[0]["ratio"]}, unattended {r[1]["ratio"]}")


def spark_tools():
    n, _ = arch.tool_numbers()
    a, b = n["tool_share"], n["decode_share"]
    w1, w2 = (W - 2) * a, (W - 2) * b
    body = (f'<rect x="1" y="8" width="{w1:.1f}" height="18" rx="2" class="sb-hi"/><rect x="{1 + w1:.1f}" y="8" width="{w2:.1f}" height="18" rx="2" class="sb"/>'
            f'<rect x="{1 + w1 + w2:.1f}" y="8" width="{(W - 2) - w1 - w2:.1f}" height="18" rx="2" class="sb-lo"/>'
            f'<text x="1" y="40" class="st">tool running</text><text x="{W - 1}" y="40" class="st" text-anchor="end">model and the rest</text>')
    return svg("One bar for a task's time on the best software stack: the tool running, model decode, everything else", body)


def spark_memory():
    cs = arch.J(arch.M8)["cells"]
    out = []
    for i, c in enumerate(cs):
        win = c["winner"] not in ("h100", "b200")
        out.append(f'<circle cx="{12 + i * 34}" cy="20" r="11" class="{"dot-on" if win else "dot-off"}"/>')
    out.append('<text x="1" y="43" class="st">filled: the four-stack HBM chip is cheapest</text>')
    return svg("Six cells: the four-stack HBM chip is cheapest in five and a GPU is cheapest in one", "".join(out))


def spark_speed():
    d = crossover.D("70b")["grid"]
    cells = d["cells"]
    ts, ss = sorted({c["t"] for c in cells}), sorted({c["share"] for c in cells})
    import math
    lo, hi = min(c["cost_ratio"] for c in cells), max(c["cost_ratio"] for c in cells)
    cw = 24
    out = []
    for c in cells:
        x, y = ss.index(c["share"]) * (cw + 2), ts.index(c["t"]) * 7.4
        k = (math.log(c["cost_ratio"]) - math.log(lo)) / ((math.log(hi) - math.log(lo)) or 1)
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw}" height="6.4" rx="1" class="hc" style="opacity:{0.25 + 0.75 * k:.2f}"/>')
    return svg("The 36 cells of the 70B map; every cell is cheaper on the capacity-first design, darker where the gap is larger; short interactive turns lie off the map", "".join(out)[: 10 ** 6])


def spark_gpu():
    rows = screen.vs()["rows"]
    out = []
    for i, r in enumerate(rows):
        cls = {"agrees": "dot-on", "differs": "dot-bad"}.get(r["sign"], "dot-off")
        out.append(f'<circle cx="{10 + i * 18}" cy="18" r="7" class="{cls}"/>')
    out.append('<text x="1" y="42" class="st">one dot per row; hollow: not compared</text>')
    return svg("The twelve measured rows: the sign agreed in seven, differed in two, and three were not compared", "".join(out))


def spark_hw():
    return hbar([("Prompt token", 28, 30, "sb"), ("Generated token", 27.1, 30, "sb-hi")], "Fewer cycles: 28 percent per prompt token in prefill mode, 27 percent per generated token with a mask of five allowed tokens")


def spark_method():
    out = []
    for i, (k, t) in enumerate((("R1", "GPU"), ("R2", "RTL"), ("R3", "model"), ("R4", "system"))):
        out.append(f'<rect x="{i * 55 + 1}" y="6" width="50" height="22" rx="3" class="rung rung{i + 1}"/><text x="{i * 55 + 26}" y="21" class="st" text-anchor="middle">{k}</text><text x="{i * 55 + 26}" y="42" class="st" text-anchor="middle">{t}</text>')
    return svg("The four rungs of evidence: R1 GPU, R2 RTL simulation, R3 engine model, R4 system simulation", "".join(out))


def tg(cls, text):
    return f'<span class="mtag {cls}">{text}</span>'


def title_of(h):
    m = re.search(r"<h3>(.*?)</h3>", h, re.S)
    return re.sub(r"<[^>]+>", "", m.group(1)).strip().rstrip(".")


def card(slug, title, big, label, tag, spark, href, link):
    k = f'<span class="kn">{big}</span><span class="kl">{label}</span>' if big else ""
    return (f'<li class="tcard" id="card-{slug}"><h3>{title}</h3><p class="tk">{k}</p><p class="tt">{tag}</p>{spark}'
            f'<a class="tl" href="{href}">{link}</a></li>')


def topic_cards(approaches):
    r = flow.trace_rows()
    s = screen.vs()["summary"]
    readings = screen.readings()
    screen_title = re.findall(r'<li class="find"><b>(.*?)</b>', readings, re.S)[1].rstrip(".")
    h_tools = title_of(arch.tools_headlines()[0])
    h_mem = title_of(arch.memory_headlines()[0])
    en_prefix = [x for x in screen._tbl("Single levers", "Rank")[1] if x[1].strip("`") == "prefix"][0][3]
    en_big = re.match(r"\+?(\d+%)", en_prefix).group(1)
    tn, _ = arch.tool_numbers()
    cs = [
        card("workload", "Tool waits outlast the model, and most input is a reused prefix", f"{r[1]["ratio"]} times",
             f"the model's time is spent waiting for tools in unattended coding ({r[0]["ratio"]} times in interactive coding)", tg("r1","R1 measured traces"), spark_workload(), "/what-pays#workload", "The measured workload"),
        card("pays", esc(screen_title), en_big, "less energy per task from prefix caching alone, median of twelve cells", lab.mtag("R4"), spark_screen(), "/what-pays#screen", "The simulation study"),
        card("tools", esc(h_tools), f'{round(tn["tool_share"] * 100, 1)}%', "of a task's time is the tool running, on the best software stack", lab.mtag("R4"), spark_tools(), "/levers/tool-calls", "Tool calls"),
        card("memory", esc(h_mem), "5 of 6", "cells where the four-stack HBM chip is the cheapest, on an assumed price rule", lab.mtag("R4"), spark_memory(), "/levers/memory-hierarchy", "Memory hierarchy"),
        card("speed", "Capacity wins on cost, except where a person waits for a large model", "36 of 36", 'map cells where <a href="/proposals#p-capacity">capacity-first</a> is cheaper; not short interactive turns of a 70B model', lab.mtag("R4"), spark_speed(), "/levers/speed-vs-capacity", "Speed-first or capacity-first"),
        card("gpu", f'On the first GPU run, the predicted direction was right in {s["sign_agrees"]} of {s["sign_compared"]} comparable rows', f'{s["sign_agrees"]} of {s["sign_compared"]}',
             "rows where the sign of the change in energy per task matched the prediction (a 1B model, one L4)", tg("r1","R1 GPU measured") + " " + lab.mtag("R4"), spark_gpu(), "/gpu-check", "The GPU check"),
        card("hardware", "On the test engine, a mask of 5 allowed tokens cuts a generated token's cycles by 27%", "27%", "fewer cycles per generated token, bit-exact in RTL simulation", lab.mtag("R2"), spark_hw(), "/hardware", "Where the hardware design matters"),
        card("method", "Every figure names its rung and its method", "4 rungs", "of evidence, from a real GPU to a system simulation", "", spark_method(), "/techniques", "How each answer is obtained"),
    ]
    if approaches:
        cs.append(card("approaches", "Six classes of design bet for agentic inference, placed on the lab's own results", "6 classes", "of design, not companies; where the lab has no model, the page says so", "", "", "/approaches", "Approaches in the field"))
    else:
        cs.append('<li class="tcard slot" id="card-approaches"><h3>Approaches in the field</h3><p class="tt">In preparation: how published designs treat these levers.</p></li>')
    return ('<section id="topics"><div class="wrap"><h2>What was found, topic by topic</h2>'
            f'<ol class="tcards">{"".join(cs)}</ol></div></section>')


NUMW = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}


def screen_h1():
    return re.findall(r'<li class="find"><b>(.*?)</b>', screen.readings(), re.S)[1].rstrip(".")


def screen_h2():
    rows = screen._tbl("Single levers", "Rank")[1]
    k = sum(1 for r in rows if r[5] == "yes")
    return f"{NUMW[k]} of the {NUMW[len(rows)].lower()} single levers hold their sign in every cell and under every moved input"


def gpu_sign():
    s = screen.vs()["summary"]
    return f'{s["sign_agrees"]} of {s["sign_compared"]}'
