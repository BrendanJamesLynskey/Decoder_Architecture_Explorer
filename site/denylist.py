"""Leak guard: names that must never appear in site/public (competitor, vendor, product and person names).

The public repository must not spell the names out, so the committed list is hashes only: `denylist_sha.txt`, one
`<16 hex digits of SHA-256 of the lower-case word sequence>  <scope>` per line. `scope` is `all` (every page) or `approaches`
(only /approaches, where even a measurement vendor's name is kept out). A name of one to four words is matched against every
run of words of the page's whole text, markup and attributes included (words are [a-z0-9]+, so "d-Matrix" is "d matrix").

The plain-text list is private and stays outside the repository: the file named by $SITE_DENYLIST, else
`_handoff/rigpa_demo/site_denylist.txt` in the sandbox the repository sits in. One name per line; `approaches: <name>` for the
page-only scope; `#` starts a comment. Keep the hashes in step with it:

  python3 site/denylist.py --sync                rewrite denylist_sha.txt from the private list
  python3 site/denylist.py --add "some name"     append a name to the private list and resync (prefix `approaches: ` for the page scope)
  python3 site/denylist.py --scan                scan site/public with the private list in plain text (names shown), for the planner

Standard library only.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHA_FILE = os.path.join(HERE, "denylist_sha.txt")
MAXN = 4


def private_path():
    env = os.environ.get("SITE_DENYLIST")
    if env:
        return env
    root = os.path.dirname(os.path.dirname(HERE))          # the sandbox that holds the repository (or its worktree's parent)
    for base in (root, os.path.expanduser("~/Claude_sandbox")):
        p = os.path.join(base, "_handoff", "rigpa_demo", "site_denylist.txt")
        if os.path.exists(p):
            return p
    return os.path.join(os.path.expanduser("~/Claude_sandbox"), "_handoff", "rigpa_demo", "site_denylist.txt")


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def h(seq):
    return hashlib.sha256(" ".join(seq).encode()).hexdigest()[:16]


def load_hashes():
    out = {}
    if os.path.exists(SHA_FILE):
        for line in open(SHA_FILE, encoding="utf-8"):
            line = line.split("#")[0].strip()
            if line:
                digest, _, scope = line.partition(" ")
                out.setdefault(digest, set()).add(scope.strip() or "all")
    return out


def load_private():
    """[(name, scope)] from the private list; empty when the file is not there."""
    p = private_path()
    out = []
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.split("#")[0].strip()
            if not line:
                continue
            scope = "all"
            m = re.match(r"approaches:\s*(.+)$", line, re.I)
            if m:
                scope, line = "approaches", m.group(1).strip()
            out.append((line, scope))
    return out


def sync():
    rows = sorted({(h(words(n)), s) for n, s in load_private() if words(n)})
    with open(SHA_FILE, "w", encoding="utf-8") as f:
        f.write("# SHA-256 (first 16 hex digits) of each lower-case word sequence that must not appear in site/public.\n"
                "# Scope: all pages, or approaches (only /approaches). Regenerate with: python3 site/denylist.py --sync\n")
        for d, s in rows:
            f.write(f"{d} {s}\n")
    return len(rows)


def check(page_html, path):
    """Errors for one built page: a word sequence whose hash is on the list, in scope for this page."""
    hashes = load_hashes()
    toks = words(page_html)
    errs = []
    scope_ok = {"all"} | ({"approaches"} if path.endswith("approaches.html") else set())
    for n in range(1, MAXN + 1):
        for i in range(len(toks) - n + 1):
            d = h(toks[i:i + n])
            if d in hashes and hashes[d] & scope_ok:
                errs.append(f"leak guard: a name on the deny-list (hash {d}) appears, near: {' '.join(toks[max(0, i - 4):i + n + 2])!r}")
    return errs


def scan_plain(public_dir):
    bad = []
    for root, _, files in os.walk(public_dir):
        for fn in files:
            if fn.endswith((".html", ".js", ".css", ".json", ".svg")):
                p = os.path.join(root, fn)
                t = words(open(p, encoding="utf-8", errors="replace").read())
                joined = " " + " ".join(t) + " "
                for name, scope in load_private():
                    if scope == "approaches" and not fn.startswith("approaches"):
                        continue
                    if " " + " ".join(words(name)) + " " in joined:
                        bad.append((os.path.relpath(p, public_dir), name))
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--sync"]:
        print("wrote", sync(), "hashes to", SHA_FILE)
    elif a[:1] == ["--add"] and len(a) > 1:
        p = private_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(a[1] + "\n")
        print("wrote", sync(), "hashes")
    elif a[:1] == ["--scan"]:
        res = scan_plain(os.path.join(HERE, "public"))
        for f, n in res:
            print(f"{f}: {n}")
        sys.exit(1 if res else 0)
    else:
        sys.exit(__doc__)
