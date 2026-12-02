#!/usr/bin/env python3
"""Compare the token engine RTL (rtl/decoder/token_engine.sv) with model/golden_engine.py, bit for bit, in iverilog.

    python3 scripts/engine_vs_rtl.py [--cases 1,2] [--tokens 24] [--jobs 2]
    .venv/bin/python scripts/engine_vs_rtl.py --ckpt model/checkpoints/qat_s1.pt --cases 0 --tokens 40

A case is a weight set plus a command list. Cases >= 1 use random Q8.8 weights (model/test_golden_engine.py
rand_engine, seed = case: the same recipe as model/test_golden_engine.py). Case 0 uses --ckpt (needs torch). Each command list mixes greedy and top-k tokens with
random k (1..8), seed writes and sequence resets; case 0 also starts with a real validation prompt. With
--full-context the list runs a sequence to position 127 and then tries a 129th token (REQ-FUN-3).
Compared per token: refusal, output token, context_full, embedding, both layer outputs, final LayerNorm, all 512
logits, and for top-k the candidate IDs, their probabilities, r and the probability total.
Last line: ENGINE_VS_RTL tokens=<n> mismatches=<m>.
"""
import argparse
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
from golden import to16  # noqa: E402
from golden_engine import VOCAB, MAX_SEQ_LEN  # noqa: E402

RTL = ["transformer_pkg", "bram_sp", "bram_dp", "kv_cache_bram", "processing_element", "systolic_array", "exp_lut",
       "softmax_unit", "layer_norm", "multi_head_attention_stream", "feed_forward_stream",
       "transformer_decoder_stream", "transformer_decoder_top_stream", "token_engine"]
BUILD = os.path.join(ROOT, "build", "engine_compare")
NO_SCOPE = False


def make_engine(case, ckpt):
    if case == 0:
        from golden_engine import GoldenEngine
        return GoldenEngine.from_checkpoint(ckpt)
    return rand_engine(case)


def rand_engine(seed):
    """Random Q8.8 engine (same recipe as model/test_golden_engine.py, which runs its checks on import)."""
    from golden import GoldenDecoderLayer
    from golden_engine import GoldenEngine
    r = random.Random(seed)
    q = lambda sd: to16(int(round(r.gauss(0, sd) * 256)))
    mat = lambda a, b, sd: [[q(sd) for _ in range(b)] for _ in range(a)]
    vec = lambda n, mu, sd: [to16(int(round(r.gauss(mu, sd) * 256))) for _ in range(n)]
    layers = [GoldenDecoderLayer(mat(64, 64, .15), mat(64, 64, .15), mat(64, 64, .15), mat(64, 64, .15),
                                 mat(64, 256, .15), mat(256, 64, .1), vec(256, 0, .1), vec(64, 0, .1),
                                 vec(64, 1, .1), vec(64, 0, .1), vec(64, 1, .1), vec(64, 0, .1)) for _ in range(2)]
    return GoldenEngine(mat(VOCAB, 64, .5), mat(MAX_SEQ_LEN, 64, .1), layers, vec(64, 1, .1), vec(64, 0, .1))


def make_commands(case, ntok, full_context):
    r = random.Random(1000 + case)
    cmds = [("S", r.getrandbits(32))]
    if full_context:
        cmds += [("T", r.randrange(VOCAB), 0, 1) for _ in range(MAX_SEQ_LEN)]
        cmds += [("T", 5, 0, 1), ("R",), ("T", 7, 1, 4)]
        return cmds
    if case == 0:
        import numpy as np
        val = np.memmap(os.path.join(ROOT, "data", "val.bin"), dtype=np.uint16, mode="r")
        cmds += [("T", int(t), 0, 1) for t in val[509771:509771 + 8]]
    while sum(1 for c in cmds if c[0] == "T") < ntok:
        x = r.random()
        if x < 0.05:
            cmds.append(("R",))
        elif x < 0.10:
            cmds.append(("S", r.choice([0, r.getrandbits(32)])))
        else:
            mode = 1 if r.random() < 0.6 else 0
            k = r.randint(1, 8)
            cmds.append(("T", r.randrange(VOCAB), mode, k))
    return cmds


def golden_run(eng, cmds):
    """Expected dump records, one per T command."""
    from golden_engine import SEED_ZERO_SUBST
    eng.reset(seed=0)
    eng.rng = SEED_ZERO_SUBST          # the RTL's reset value
    out = []
    for c in cmds:
        if c[0] == "R":
            rng = eng.rng
            eng.reset()
            eng.rng = rng
        elif c[0] == "S":
            eng.rng = (c[1] & 0xFFFFFFFF) or SEED_ZERO_SUBST
        else:
            tok, mode, k = c[1], c[2], c[3]
            if eng.context_full:
                out.append({"refused": True, "pos": eng.p})
                continue
            p = eng.p
            nxt = eng.step(tok, mode="topk" if mode else "greedy", k=k)
            I = eng.last
            rec = {"refused": False, "pos": p, "out": nxt, "full": int(eng.context_full),
                   "embedding": I["embedding"], "layer0": I["layers"][0], "layer1": I["layers"][1],
                   "lnf": I["lnf"], "logits": I["logits"]}
            if I["sample"]["mode"] == "topk":
                d = I["sample"]
                rec["topk_id"] = [v for v, _ in d["topk"]]
                rec["topk_probs"] = d["probs"]
                rec["draw"] = [d["r"], d["total"]]
            out.append(rec)
    return out


def images(eng):
    l0 = eng.layers[0].to_image()
    l1 = eng.layers[1].to_image()
    g = [0] * 0xA080
    for v in range(VOCAB):
        for d in range(64):
            g[v * 64 + d] = eng.tok[v][d]
    for p in range(MAX_SEQ_LEN):
        for d in range(64):
            g[0x8000 + p * 64 + d] = eng.pos[p][d]
    for d in range(64):
        g[0xA000 + d] = eng.lnf_g[d]
        g[0xA040 + d] = eng.lnf_b[d]
    return l0, l1, g


def build():
    os.makedirs(BUILD, exist_ok=True)
    exe = os.path.join(BUILD, "tb_engine_compare")
    subprocess.run(["iverilog", "-g2012", "-o", exe] + [os.path.join(ROOT, "rtl", "decoder", m + ".sv") for m in RTL] +
                   [os.path.join(ROOT, "tb", "decoder", "tb_engine_compare.sv")], check=True)
    return exe


def run_sim(exe, case, eng, cmds):
    d = os.path.join(BUILD, "case%d" % case)
    os.makedirs(d, exist_ok=True)
    for name, img in zip(("w0", "w1", "wg"), images(eng)):
        open(os.path.join(d, name + ".hex"), "w").write("\n".join("%04x" % (v & 0xFFFF) for v in img) + "\n")
    with open(os.path.join(d, "cmds.txt"), "w") as f:
        for c in cmds:
            f.write(c[0] if c[0] == "R" else ("S %08x" % c[1]) if c[0] == "S" else "T %d %d %d" % c[1:])
            f.write("\n")
    out = os.path.join(d, "rtl_dump.txt")
    cmd = ([] if NO_SCOPE else ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "nice", "-n", "10"]) + [
        "vvp", "-n", exe, "+W0=" + os.path.join(d, "w0.hex"), "+W1=" + os.path.join(d, "w1.hex"),
        "+WG=" + os.path.join(d, "wg.hex"), "+CFILE=" + os.path.join(d, "cmds.txt"), "+OFILE=" + out]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(os.path.join(d, "sim.log"), "w").write(r.stdout + r.stderr)
    return out, time.time() - t0


def parse(path):
    toks, cur = [], None
    for line in open(path):
        w = line.split()
        if not w or w[0] in ("RESET", "SEED"):
            continue
        if w[0] == "TOKEN":
            if "TIMEOUT" in w:
                toks.append({"timeout": True}); cur = None; continue
            if "REFUSED" in w:
                toks.append({"refused": True, "pos": int(w[4])}); cur = None; continue
            cur = {"refused": False, "pos": int(w[3]), "cycles": int(w[5]), "out": int(w[7]), "full": int(w[9])}
            toks.append(cur)
        elif cur is not None:
            vals = [None if ("x" in t or "z" in t) else int(t, 16) for t in w[1:]]
            if w[0] in ("topk_id", "draw"):
                cur[w[0]] = vals
            else:
                cur[w[0]] = [None if v is None else to16(v) for v in vals]
    return toks


def compare(case, exp, got):
    bad = 0
    for i, e in enumerate(exp):
        g = got[i] if i < len(got) else None
        diffs = []
        if g is None or g.get("timeout"):
            diffs.append("no RTL output")
        else:
            for key in ("refused", "pos", "out", "full", "embedding", "layer0", "layer1", "lnf", "logits",
                        "topk_id", "topk_probs", "draw"):
                if key in e and e[key] != g.get(key):
                    ev, gv = e[key], g.get(key)
                    if isinstance(ev, list) and isinstance(gv, list):
                        j = next((j for j, (a, b) in enumerate(zip(ev, gv)) if a != b), min(len(ev), len(gv)))
                        diffs.append("%s[%d] gold=%s rtl=%s" % (key, j, ev[j:j + 1], gv[j:j + 1]))
                    else:
                        diffs.append("%s gold=%s rtl=%s" % (key, ev, gv))
        if diffs:
            bad += 1
        tag = "refused" if e.get("refused") else "out %3d%s" % (e["out"], " topk" if "topk_id" in e else "")
        print("case %d token %3d pos %3d %-14s %s%s" % (case, i, e["pos"], tag, "OK" if not diffs else "MISMATCH",
              "" if not diffs else "\n    " + "\n    ".join(diffs[:6])) + (
              "  cycles=%d" % g["cycles"] if g and not diffs and not e.get("refused") and "cycles" in g else ""))
    return len(exp), bad


def main():
    global NO_SCOPE
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="1,2")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "model", "checkpoints", "float_s1.pt"))
    ap.add_argument("--full-context", action="store_true")
    ap.add_argument("--no-scope", action="store_true")
    a = ap.parse_args()
    NO_SCOPE = a.no_scope
    cases = [int(c) for c in a.cases.split(",")]
    setup = {}
    for c in cases:
        eng = make_engine(c, a.ckpt)
        cmds = make_commands(c, a.tokens, a.full_context)
        setup[c] = (eng, cmds, golden_run(eng, cmds))
    exe = build()
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from golden_vs_rtl import wait_for_load
    wait_for_load(timeout=6 * 3600)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {c: ex.submit(run_sim, exe, c, setup[c][0], setup[c][1]) for c in cases}
        res = {c: f.result() for c, f in futs.items()}
    total = bad = 0
    for c in cases:
        out, secs = res[c]
        print("--- case %d (%s) sim %.0f s" % (c, "checkpoint" if c == 0 else "random weights", secs))
        n, b = compare(c, setup[c][2], parse(out) if os.path.exists(out) else [])
        total += n; bad += b
    print("ENGINE_VS_RTL tokens=%d mismatches=%d" % (total, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
