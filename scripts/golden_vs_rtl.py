#!/usr/bin/env python3
"""Compare model/golden.py against the streaming decoder RTL, bit for bit, in iverilog.

For each seed: generate random Q8.8 weights and token embeddings, write them as hex, run
tb/decoder/tb_golden_compare.sv (transformer_decoder_top_stream, weights loaded over the weight bus), and compare
the final output AND every internal intermediate of every token with the golden model.

    python3 scripts/golden_vs_rtl.py                     # default: seeds 1-4, 16 positions each (+ restart on seed 4)
    python3 scripts/golden_vs_rtl.py --seeds 1,2,3 --positions 16 --jobs 3
    python3 scripts/golden_vs_rtl.py --check-model-only  # no simulation: run the golden model only

Profiles (chosen per seed, see make_case): real = gaussian weights, sd 0.1..0.5 in real units;
mixed = real, but Wq/Wk/W1/b1 uniform over the full int16 range; full = every tensor and the tokens full range;
trained (seed 0, needs torch: .venv/bin/python) = layer 0 of model/checkpoints/float_s1.pt rounded to Q8.8, fed the
real token + position embeddings of one validation window (D9 regression on real weights).
A seed >= 4 also runs a second sequence from position 0 without reset (stale KV memory, see GOLDEN_NOTES.md).
Also asserts, on the RTL dump, the D1/D2 regression at seq_pos 0 (softmax [1.0, 0, ...], head_out == V).
Last line: GOLDEN_VS_RTL tokens=<n> mismatches=<m>   (a token mismatches if ANY compared field differs).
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
from golden import GoldenDecoderLayer, to16, IMAGE_WORDS, N_HEADS, D_HEAD  # noqa: E402

RTL = ["transformer_pkg", "bram_sp", "bram_dp", "kv_cache_bram", "processing_element", "systolic_array",
       "exp_lut", "softmax_unit", "rst_sync", "clk_gate", "ln_core", "layer_norm", "multi_head_attention_stream", "feed_forward_stream",
       "transformer_decoder_stream", "transformer_decoder_top_stream"]
BUILD = os.path.join(ROOT, "build", "golden_compare")
NO_SCOPE = False             # --no-scope (CI): run vvp directly, without systemd-run
PROFILE_OF_SEED = {0: "trained", 1: "real", 2: "real", 3: "mixed"}   # seeds >= 4 -> full
TRAINED_CKPT = os.path.join(ROOT, "model", "checkpoints", "float_s1.pt")   # --ckpt to change (seed 0 only)
TRAINED_LAYER = 0
TRAINED_WINDOW = 509771      # data/val.bin offset; trained layer 0 saturates scores and x - max from position 3


def make_case(seed, positions):
    """Returns (golden layer, token list [(pos, emb)], profile)."""
    rnd = random.Random(seed)
    profile = PROFILE_OF_SEED.get(seed, "full")
    if profile == "trained":                 # needs torch: run with .venv/bin/python
        from trained_case import load_layer, window_tokens
        ck = TRAINED_CKPT
        toks = window_tokens(ck, os.path.join(ROOT, "data", "val.bin"), TRAINED_WINDOW, positions)
        for li in range(TRAINED_LAYER):          # a later layer gets the golden outputs of the layers before it
            prev = load_layer(ck, li)
            toks = [(p, prev.step(e, p)) for p, e in toks]
        return load_layer(ck, TRAINED_LAYER), toks, profile
    q = lambda real: to16(int(round(real * 256)))
    full = lambda: rnd.randint(-32768, 32767)

    def tensor(n, m, kind):
        if kind == "full":
            return [[full() for _ in range(m)] for _ in range(n)]
        sd = rnd.uniform(0.1, 0.5)
        return [[q(rnd.gauss(0, sd)) for _ in range(m)] for _ in range(n)]

    kinds = {"wq": "real", "wk": "real", "wv": "real", "wo": "real", "w1": "real", "w2": "real", "b1": "real"}
    if profile == "mixed":
        kinds.update(wq="full", wk="full", w1="full", b1="full")
    elif profile == "full":
        kinds = {k: "full" for k in kinds}
    Wq, Wk, Wv, Wo = (tensor(64, 64, kinds[k]) for k in ("wq", "wk", "wv", "wo"))
    W1, W2 = tensor(64, 256, kinds["w1"]), tensor(256, 64, kinds["w2"])
    b1 = tensor(1, 256, kinds["b1"])[0]
    b2 = tensor(1, 64, "real")[0]
    if profile == "full":
        g1 = [full() for _ in range(64)]; be1 = [full() for _ in range(64)]
        g2 = [full() for _ in range(64)]; be2 = [full() for _ in range(64)]
    else:
        g1 = [q(rnd.gauss(1.0, 0.2)) for _ in range(64)]; be1 = [q(rnd.gauss(0, 0.1)) for _ in range(64)]
        g2 = [q(rnd.gauss(1.0, 0.2)) for _ in range(64)]; be2 = [q(rnd.gauss(0, 0.1)) for _ in range(64)]
    layer = GoldenDecoderLayer(Wq, Wk, Wv, Wo, W1, W2, b1, b2, g1, be1, g2, be2)

    positions_list = list(range(positions))
    if seed >= 4:
        positions_list += [0, 1, 2]          # restart without reset: reads stale KV memory
    tokens = []
    for i, p in enumerate(positions_list):
        if profile == "full" and i % 3 == 2:
            emb = [full() for _ in range(64)]
        else:
            sd = rnd.uniform(0.3, 1.5)
            emb = [q(rnd.gauss(0, sd)) for _ in range(64)]
        tokens.append((p, emb))
    return layer, tokens, profile


def hx(v):
    return "%04x" % (v & 0xFFFF)


def parse_dump(path):
    toks, cur = [], None
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "TOKEN":
            if "TIMEOUT" in w:
                toks.append({"timeout": True})
                cur = None
                continue
            cur = {"pos": int(w[3]), "cycles": int(w[5])}
            toks.append(cur)
        elif cur is not None:
            cur[w[0]] = [None if ("x" in t or "z" in t) else to16(int(t, 16)) for t in w[1:]]
    return toks


def expected_fields(g):
    I = g.last
    f = {"token_emb": I["token_emb"], "ln1": I["ln1"], "q": I["q"], "k": I["k"], "v": I["v"],
         "head_out": [x for hh in I["head_out"] for x in hh], "attn_out": I["attn_out"],
         "residual1": I["residual1"], "ln2": I["ln2"], "ffn_hidden": I["ffn_hidden"], "ffn_out": I["ffn_out"],
         "final": I["final"]}
    for h in range(N_HEADS):
        f["scores%d" % h] = I["scores"][h]
        f["probs%d" % h] = I["probs"][h]
        f["probsfull%d" % h] = I["softmax"][h]["probs_full"]
    return f


def wait_for_load(limit=6.0, timeout=3600):
    t0 = time.time()
    while open("/proc/loadavg").read().split()[0] and float(open("/proc/loadavg").read().split()[0]) > limit:
        if time.time() - t0 > timeout:
            raise SystemExit("load stayed above %.1f" % limit)
        print("load %s > %.1f, waiting" % (open("/proc/loadavg").read().split()[0], limit), flush=True)
        time.sleep(60)


def build():
    os.makedirs(BUILD, exist_ok=True)
    exe = os.path.join(BUILD, "tb_golden_compare")
    cmd = ["iverilog", "-g2012", "-o", exe, os.path.join(ROOT, "spec", "layer_norm", "sim_models", "BUFGCE.v")] + [os.path.join(ROOT, "rtl", "decoder", m + ".sv") for m in RTL] + \
          [os.path.join(ROOT, "tb", "decoder", "tb_golden_compare.sv")]
    subprocess.run(cmd, check=True)
    return exe


def run_sim(exe, seed, layer, tokens, zerokv=1):
    d = os.path.join(BUILD, "seed%d" % seed)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "weights.hex"), "w") as f:
        f.write("\n".join(hx(v) for v in layer.to_image()) + "\n")
    with open(os.path.join(d, "tokens.hex"), "w") as f:
        for p, emb in tokens:
            f.write("%04x\n" % p + "\n".join(hx(v) for v in emb) + "\n")
    out = os.path.join(d, "rtl_dump.txt")
    cmd = ([] if NO_SCOPE else ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=2G", "nice", "-n", "10"]) + [
           "vvp", "-n", exe, "+WFILE=" + os.path.join(d, "weights.hex"), "+TFILE=" + os.path.join(d, "tokens.hex"),
           "+NTOK=%d" % len(tokens), "+OFILE=" + out, "+ZEROKV=%d" % zerokv]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(os.path.join(d, "sim.log"), "w").write(r.stdout + r.stderr)
    return out, time.time() - t0, r.returncode


def compare(seed, layer, tokens, dump):
    """Returns (n_tokens, mismatching_tokens, final_mismatching_tokens). Prints a line per token."""
    rtl = parse_dump(dump) if os.path.exists(dump) else []
    bad = bad_final = 0
    layer.clear_cache()
    pos0_checked = [0]
    sat = [0, 0]
    for i, (p, emb) in enumerate(tokens):
        layer.step(emb, p)
        exp = expected_fields(layer)
        sat[0] += layer.last["score_sat"]; sat[1] += layer.last["submax_sat"]
        got = rtl[i] if i < len(rtl) else None
        if got is None or got.get("timeout"):
            print("seed %d token %2d pos %3d: NO RTL OUTPUT (%s)" % (seed, i, p, "timeout" if got else "missing"))
            bad += 1; bad_final += 1
            continue
        diffs = []
        for name, e in exp.items():
            g = got.get(name)
            if g != e:
                n = sum(1 for a, b in zip(g or [], e) if a != b) + abs(len(e) - len(g or []))
                first = next((j for j, (a, b) in enumerate(zip(g or [], e)) if a != b), 0)
                diffs.append("%s[%d..] n=%d rtl=%s gold=%s" % (name, first, n, (g or [None])[first:first + 1], e[first:first + 1]))
        # Regression for D1 and D2 (asserted on the RTL dump itself): at seq_pos 0 every head's softmax output is
        # exactly [1.0, 0, 0, ...] and head_out equals that head's V for position 0.
        if p == 0:
            for h in range(N_HEADS):
                pf = got.get("probsfull%d" % h)
                if pf != [0x0100] + [0] * 127:
                    diffs.append("REGRESSION pos0 head %d softmax is not [1.0,0,...]: %s" % (h, (pf or [])[:3]))
                if got.get("head_out", [])[h * D_HEAD:(h + 1) * D_HEAD] != got["v"][h * D_HEAD:(h + 1) * D_HEAD]:
                    diffs.append("REGRESSION pos0 head %d head_out != V[0]" % h)
            pos0_checked[0] += 1
        fin = got.get("final") != exp["final"]
        if diffs:
            bad += 1
        if fin:
            bad_final += 1
        print("seed %d token %2d pos %3d: %s  cycles=%d%s" % (seed, i, p, "OK" if not diffs else "MISMATCH",
              got["cycles"], "" if not diffs else "\n    " + "\n    ".join(diffs[:6])))
    print("seed %d D9 coverage: %d saturated scores, %d saturated x-max" % (seed, sat[0], sat[1]))
    print("seed %d pos0 regression (softmax==[1.0,0..], head_out==V) checked on %d token(s)" % (seed, pos0_checked[0]))
    return len(tokens), bad, bad_final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--zerokv", type=int, default=1)
    ap.add_argument("--check-model-only", action="store_true")
    ap.add_argument("--ckpt", default=None, help="checkpoint for the trained profile (seed 0)")
    ap.add_argument("--layer", type=int, default=0, help="layer of --ckpt used by seed 0")
    ap.add_argument("--no-scope", action="store_true", help="run vvp without systemd-run (CI runners)")
    a = ap.parse_args()
    global NO_SCOPE, TRAINED_CKPT, TRAINED_LAYER
    NO_SCOPE = a.no_scope
    if a.ckpt:
        TRAINED_CKPT = os.path.abspath(a.ckpt)
    TRAINED_LAYER = a.layer
    seeds = [int(s) for s in a.seeds.split(",")]
    cases = {s: make_case(s, a.positions) for s in seeds}
    if a.check_model_only:
        for s, (layer, tokens, prof) in cases.items():
            for p, emb in tokens:
                layer.step(emb, p)
            print("seed %d (%s): %d tokens ran, last final[:4]=%s" % (s, prof, len(tokens), layer.last["final"][:4]))
        return 0
    exe = build()
    wait_for_load()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {s: ex.submit(run_sim, exe, s, cases[s][0], cases[s][1], a.zerokv) for s in seeds}
        results = {s: f.result() for s, f in futs.items()}
    total = bad = bad_final = 0
    for s in seeds:
        layer, tokens, prof = cases[s]
        dump, secs, rc = results[s]
        print("--- seed %d profile=%s tokens=%d sim %.0fs rc=%d" % (s, prof, len(tokens), secs, rc))
        n, b, bf = compare(s, layer, tokens, dump)
        total += n; bad += b; bad_final += bf
    print("final-output mismatches: %d" % bad_final)
    print("GOLDEN_VS_RTL tokens=%d mismatches=%d" % (total, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
