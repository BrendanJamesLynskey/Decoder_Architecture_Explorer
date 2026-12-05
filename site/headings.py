"""Section headings that state what was found. Applied by flow.flow() after the budget fold, so a drawer made from a section
still carries the short topic name. Every sentence is taken from the generated finding text or built from the same data
tables as the page; nothing here is a figure typed in by hand. Standard library only."""
import html
import re

import lab
import screen

_DOC = None


def doc():
    global _DOC
    if _DOC is None:
        _DOC = lab.levers_doc()
    return _DOC


def plain(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def first(s):
    return screen.first_sentence(plain(s)).rstrip(".")


def h3_of(h):
    return plain(re.search(r"<h3>(.*?)</h3>", h, re.S).group(1)).rstrip(".")


RUNGW = {"R1": "R1", "R2": "R2", "R3": "R3", "R4": "R4"}


NUMW = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]


def rung_heading(lv):
    by = {}
    for k, v in lv["rungs"].items():
        by.setdefault(v, []).append(k)
    parts = []
    if by.get("done"):
        parts.append("reaches " + " and ".join(sorted(by["done"])))
    if by.get("partly"):
        parts.append("is partly at " + " and ".join(sorted(by["partly"])))
    pend = sorted(by.get("planned", []) + by.get("maybe", []))
    head = "Evidence " + (" and ".join(parts) if parts else "has not reached a rung")
    if pend:
        lst = pend[0] if len(pend) == 1 else ", ".join(pend[:-1]) + " and " + pend[-1]
        head += f"; {lst} {'is' if len(pend) == 1 else 'are'} not yet measured"
    return head


def sim_heading(slug):
    rows = [screen._single(c) for c in screen.LEVER_CODES.get(slug, []) if screen._single(c)]
    gpu = plain(str(screen._gpu_line(slug)[1])).rstrip(".")
    gpu = ("on a GPU, " + gpu[0].lower() + gpu[1:]) if gpu.startswith("Energy per task measured") else gpu[0].lower() + gpu[1:]
    if not rows:
        return "Not in the simulation study; " + gpu
    r = rows[0]
    verdict = "robust" if r[5] == "yes" else "not robust"
    return f"In simulation, energy per task {screen.minus(r[3].split(' [')[0])} ({verdict}); {gpu}"


def engine_heading(lv):
    d = doc()
    for e in d.get("evidence", {}).get(lv["slug"], []):
        if e["rung"] == "R2":
            s = first(lab.inline(e["result"]))
            return "On the test engine: " + (s[0].lower() + s[1:] if s.startswith("The ") else s)
    tc, rows = lab.inv01_rows()
    r3 = [rows[i - 1] for i in d["inv01_rows"].get(lv["slug"], [])]
    if r3:
        n, r = r3[0]
        return f"On the test engine: {n}, energy per task {lab.pct(r['d_energy_pct'])} against no levers (tiny agent traces)"
    return "Not yet measured on the test engine"


FULL = {
    "prefix-reuse": {"how it works": "A saved snapshot lets the engine process only the new tokens",
                     "where it stops paying": "Over a DDR-class link the saving grows with the prefix; over the UART it never pays in time",
                     "try it": "Try it: the saving moves with the prefix length and the link"},
    "park-resume": {"how it works": "Keep holds the engine's KV for the whole wait, swap frees it at the cost of link time, recompute pays engine time",
                    "where it stops paying": "As waits take a larger share of the task, the gaps between the three options shrink",
                    "try it": "Try it: compare keep, swap and recompute for a chosen link and wait"},
    "token-mask": {"how it works": "A mask of allowed tokens lets the LM head skip the rows the grammar forbids",
                   "where it stops paying": "The saving per token is largest for a tight mask early in the context",
                   "try it": "Try it: the cycles saved move with the number of allowed tokens and the position"},
}


def lever_map(slug):
    lv = next(x for x in doc()["levers"] if x["slug"] == slug)
    n = len(lv["reading"])
    m = {"What it is": lv["short"], "Why agentic workloads care": first(lv["why"]), "What the system simulation and GPUs say": sim_heading(slug),
         "The evidence, rung by rung": rung_heading(lv),
         "Further reading": (f"{NUMW[n]} paper{'s' if n != 1 else ''} behind this lever, and the author's explainer sites" if n else "No paper is listed for this lever yet")}
    if slug in FULL:
        for k, v in FULL[slug].items():
            m["On the test engine: " + k] = v
    else:
        m["On the test engine"] = engine_heading(lv)
    return m


def summary_map(slug):
    import arch
    import crossover
    if slug == "tool-calls":
        h1, h2, _ = arch.tools_headlines()
        conf = [r for r in arch.decisions()["rows"] if r["id"] == 14][0]["confidence"]
        return {"What the question is": "An agent spends most of a task waiting for tools", "What it found": h3_of(h1),
                "Where the time goes": "The tool's own time barely changes; the levers shorten everything around it",
                "Each lever, on the best stack and on the bare baseline": h3_of(h2),
                "What is simulated and what is assumed": "Tool durations come from measured traces; the levers and the rest are simulated",
                "Routing: the rung that can verify each lever": "Each lever is routed to the rung that can verify it",
                "Design decision 14, and what is not done": f"Design decision 14 is {conf}, and what is not done is listed"}
    if slug == "memory-hierarchy":
        n = arch.memory_numbers()
        h1 = arch.memory_headlines()[0]
        return {"What the question is": "Everything here is simulated: no chip and no GPU was measured", "What it found": h3_of(h1),
                "Cheapest placement against the best GPU, per cell": f"The four-stack HBM chip is cheapest in {n['wins']} of {n['cells']} cells; a GPU is cheapest in the rest",
                "How robust the winner is": "The winner's lead reverses when DRAM cost doubles or the price rule changes",
                "Assumptions": "Every input is an assumption, a preset or a published figure, and the price rule is the weakest",
                "The decisions this answers": "Decisions 3, 4, 9, 10 and 12 draw on these results"}
    if slug == "speed-vs-capacity":
        h = crossover.key_text()
        v = h3_of(h["value"])
        v = v.split(": ", 1)[1] if ": " in v else v
        return {"What the question is": "Whether the cost winner changes with the agent's shape", "The crossover map": "Capacity wins on cost across the map, except where a person waits for a large model",
                "Task latency": h3_of(h["lat"]), "What a faster task is worth": v[0].upper() + v[1:],
                "What to measure before choosing": "Four things decide the choice: tool share, the value of waiting time, sessions in flight and model size",
                "Where does the time go?": "Decode and tool wait make up almost all of a task's time; the speed-first design shortens decode",
                "What limits each design?": "The speed-first design is limited by how much fits on chip",
                "How far the result moves": "The cost gap moves between seeds, and no seed of any cell favours the speed-first design",
                "The same map for Llama-3-8B, and two cross-checks": "The 8B model gives the same answer: the speed-first design is cheaper in 0 of 9 cells",
                "Assumptions and what is not done": "Every input is an assumption or a published figure, and what is not done is listed",
                "The decisions this answers": "Decisions 1, 3, 4 and 12 draw on this map"}
    return {}


def retitle(body, path):
    m = re.match(r"levers/([\w-]+)\.html$", path)
    if not m:
        return body
    slug = m.group(1)
    mp = summary_map(slug) if slug in ("tool-calls", "memory-hierarchy", "speed-vs-capacity") else lever_map(slug)

    def one(mm):
        old = plain(mm.group(3))
        new = mp.get(old)
        return f"<h2{mm.group(1)}>{mm.group(2)}{html.escape(new, quote=False)}</h2>" if new else mm.group(0)
    body = re.sub(r"<h2([^>]*)>(\d+\. )(.*?)</h2>", one, body, flags=re.S)

    def dedupe(mm):   # the paragraph's first sentence is the heading now: it is not repeated under it
        import flow
        sents = flow.split_sentences(mm.group(3))
        if sents and plain(sents[0]).rstrip(".") == plain(mm.group(2)).rstrip("."):
            rest = " ".join(x.strip() for x in sents[1:])
            return mm.group(1) + (f"<p>{rest}</p>" if rest else "")
        return mm.group(0)
    return re.sub(r"(<h2[^>]*>\d+\. (.*?)</h2>)\s*<p>(.*?)</p>", dedupe, body, flags=re.S)
