#!/usr/bin/env python3
"""Build site/public/ from the repository's documents, so the numbers cannot drift from them.

  python3 site/build.py            build site/public/ (fails on a bad fact, a missing evidence path, a number that is
                                   not in the data and evidence files, or a forbidden word)
  python3 site/build.py --check    build in memory; exit 1 if site/public is stale or any check fails (CI)

Reads: docs/*.md, docs/decisions.yaml, results/*, spec/layer_norm/*, model/precision_sweep.py, README.md and the CI
workflow. site/src/index.html is the page; {{fact:key}} in it becomes a link to the document the figure came from, and
the build fails if the figure is not in that document. Every number in the visible text must occur in one of the
source files, be computed by the build from a source table, or be listed in site/numbers_allow.txt with a reason.
Python standard library and PyYAML only.
"""
import glob
import html
import os
import re
import hashlib
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mdlite import ROOT, blob_url, read  # noqa: E402
import sections  # noqa: E402
from facts import FACTS  # noqa: E402

PUBLIC = os.path.join(HERE, "public")
STATIC = ["style.css", "app.js", "favicon.svg", "vercel.json"]
FORBIDDEN = ["added later", "post hoc", "post-hoc", "posthoc", "labelled as added"]
# Names that must never appear are checked by hash, so this public file does not spell them out: SHA-256 (first 16 hex
# digits) of each lower-case word sequence of one to three words. Add one with hashlib.sha256(b"name").hexdigest()[:16].
FORBIDDEN_SHA = {"1d508b2a8c330d96", "039ddbf8683afd2c", "89815ade6d5de4c2"}
WORDS = re.compile(r"\b(we|our|us)\b", re.I)
SOURCES = ["docs/*.md", "docs/decisions.yaml", "results/*.md", "results/*.json", "results/ln_power/README.md", "results/ln_acceptance/README.md", "results/ln_acceptance/v21/README.md", "results/vivado_2026_1/README.md", "results/ooc_token_engine_20.0ns_summary.txt",
           "spec/layer_norm/spec.md", "spec/layer_norm/spec.yaml", "model/precision_sweep.py", "notebooks/precision_sweep_colab.ipynb", "README.md",
           ".github/workflows/regression.yml", "results/precision_sweep/*.json", "results/precision_sweep/*.md", "results/precision_sweep_3000/*.md"]
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def fact(key):
    disp, doc, needle = FACTS[key]
    if needle not in read(doc):
        sys.exit(f"build.py: fact '{key}': {needle!r} is not in {doc}")
    return f'<a class="fact" href="{blob_url(doc)}" title="source: {doc}">{html.escape(disp)}</a>'


def norm(tok):
    t = tok.replace(",", "")
    return str(int(t)) if t.isdigit() else t


def numbers_in(text):
    return {norm(m) for m in NUM.findall(text)}


def visible(page):
    page = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", page)
    page = re.sub(r"(?is)<head>.*?</head>", " ", page)
    page = re.sub(r"<[^>]+>", " ", page)
    return html.unescape(page)


def allowed():
    out = {}
    for line in read("site/numbers_allow.txt").splitlines():
        body, _, reason = line.partition("#")
        for tok in body.split():
            out[norm(tok)] = reason.strip()
        if body.strip() and not reason.strip():
            sys.exit("numbers_allow.txt: every entry needs a reason after '#'")
    return out


def check_page(page):
    errors = []
    text = visible(page)
    low = page.lower()
    for w in FORBIDDEN:
        if w in low:
            errors.append(f"forbidden text: {w!r}")
    toks = re.findall(r"[a-z0-9]+", low)
    for n in (1, 2, 3):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if hashlib.sha256(g.encode()).hexdigest()[:16] in FORBIDDEN_SHA:
                errors.append(f"forbidden name (hashed list), near: {' '.join(toks[max(0, i - 4):i])!r}")
    for m in WORDS.finditer(text):
        ctx = text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")
        errors.append(f"first-person word {m.group(0)!r}: ...{ctx}...")
    corpus = set()
    for pat in SOURCES:
        for f in glob.glob(os.path.join(ROOT, pat)):
            corpus |= numbers_in(open(f, encoding="utf-8", errors="replace").read())
    ok = corpus | set(allowed()) | {norm(k) for k in sections.DERIVED}
    bad = sorted({t for t in numbers_in(text) if t not in ok}, key=lambda s: [float(x) for x in s.split(".") if x] if s.count(".") > 1 else [float(s)])
    if bad:
        errors.append("numbers shown that are in no source file (add the source, or an entry with a reason to site/numbers_allow.txt): " + ", ".join(bad))
    return errors


def build():
    tpl = read("site/src/index.html")
    parts = sections.all_sections()
    page = re.sub(r"\{\{fact:(\w+)\}\}", lambda m: fact(m.group(1)), tpl)
    sections.agents_consistency()
    for k, v in parts.items():
        page = page.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[^}]+\}\}", page)
    if left:
        sys.exit(f"build.py: unfilled placeholders {sorted(set(left))}")
    files = {"index.html": page}
    for n in STATIC:
        files[n] = read("site/" + n)
    return files


def main():
    files = build()
    errs = check_page(files["index.html"])
    for w in sections.WARNINGS:
        print("warning:", w)
    if errs:
        print("\n".join("FAIL " + e for e in errs))
        sys.exit(1)
    if "--check" in sys.argv:
        stale = [n for n, c in files.items() if not os.path.exists(os.path.join(PUBLIC, n)) or open(os.path.join(PUBLIC, n), encoding="utf-8").read() != c]
        if stale:
            sys.exit(f"site/public is stale: {', '.join(stale)} differ from build.py's output; run python3 site/build.py")
        print("site/public is up to date; numbers, facts, evidence paths and wording checked")
        return
    os.makedirs(PUBLIC, exist_ok=True)
    for n, c in files.items():
        with open(os.path.join(PUBLIC, n), "w", encoding="utf-8") as f:
            f.write(c)
    print("wrote", ", ".join(files), f"({sum(len(c) for c in files.values()) // 1024} KB); {len(sections.DERIVED)} derived numbers")


if __name__ == "__main__":
    main()
