#!/usr/bin/env python3
"""Per-stage cycle probe of the token engine RTL (iverilog), the R2 data behind model/engine_cost_model.py.

    python3 scripts/inv01_probe.py [--out results/investigation/inv01_probe_stages.json]

Runs tb/decoder/tb_engine_stage_probe.sv, which attributes every cycle of every token (start accepted to valid, the
same count as scripts/engine_vs_rtl.py) to a stage. One long run covers positions 0..127 with a mix of full, prefill,
top-k and masked tokens; a second short run uses other random weights to show that the cycle counts do not depend on
the weights. Every token is tagged "fit" or "heldout": the cost model is fitted on the "fit" tokens only
(see FIT_POSITIONS and FIT_MASKS below) and checked on the rest.

Simulation only: the sim-only exemption applies (load under 6 and more than 12 GB available); the script waits for it.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import engine_vs_rtl as evr  # noqa: E402

BUILD = os.path.join(ROOT, "build", "inv01_probe")
STAGE_NAMES = ["start_done", "embedding", "final_ln", "lmhead_row", "lmhead_masked", "topk_softmax", "sample_tail"]
LAYER_STAGES = ["handoff", "ln1", "qkv", "kv_write", "score", "softmax", "wsum", "oproj", "res1", "ln2", "ffn", "res2",
                "other"]
ALL_STAGES = STAGE_NAMES + ["l%d_%s" % (l, s) for l in range(2) for s in LAYER_STAGES]

# The fit set: (position, kind). Everything else is held out. Kinds: G greedy, P prefill, T<k> top-k with k.
# Mask sizes used for the fit: all 512 allowed, 5 allowed, 264 allowed.
FIT_POSITIONS = {0: "G", 1: "P", 2: "T2", 3: "T8", 64: "G", 100: "P", 127: "G"}
FIT_MASK_N = (5, 264)


def available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def wait_for_room(timeout=6 * 3600):
    t0 = time.time()
    while True:
        load = float(open("/proc/loadavg").read().split()[0])
        if load < 6.0 and available_gb() > 12.0:
            return
        if time.time() - t0 > timeout:
            raise SystemExit("load/memory stayed out of range")
        print("load %.2f, %.1f GB available: waiting" % (load, available_gb()), flush=True)
        time.sleep(90)


def make_long_commands(seed=7):
    """One token per position 0..127. Returns (commands, meta) with meta[i] = dict(pos, split, kind, ...)."""
    r = random.Random(seed)
    cmds, meta = [("S", 12345)], []
    fit_mask_positions = {4: 5, 5: 0, 6: 264, 7: 0}       # position: mask size (0 = allow all), greedy token
    mask_n = 512
    for p in range(128):
        split = "heldout"
        kind = None
        if p in FIT_POSITIONS:
            split, kind = "fit", FIT_POSITIONS[p]
        elif p in fit_mask_positions:
            split = "fit"
            n = fit_mask_positions[p]
            if n:
                cmds += evr.mask_cmds(r.sample(range(512), n))
                mask_n = n
            else:
                cmds.append(("A",))
                mask_n = 512
            kind = "G"
        else:
            x = r.random()
            if x < 0.15:                                    # change the mask
                if r.random() < 0.25:
                    cmds.append(("A",)); mask_n = 512
                else:
                    mask_n = r.choice([1, 2, 3, 7, 9, 37, 100, 199, 266, 400, 511])
                    cmds += evr.mask_cmds(r.sample(range(512), mask_n))
            y = r.random()
            kind = "P" if y < 0.25 else "G" if y < 0.5 else "T%d" % r.randint(2, 8)
        tok = r.randrange(512)
        if kind == "P":
            cmds.append(("P", tok))
        elif kind == "G":
            cmds.append(("T", tok, 0, 1))
        else:
            cmds.append(("T", tok, 1, int(kind[1:])))
        meta.append({"pos": p, "split": split, "kind": kind, "mask_allowed": mask_n})
    return cmds, meta


def make_short_commands(seed=3):
    """Other weights: positions 0..11, same kinds, to show the cycle counts do not depend on the weights."""
    r = random.Random(seed)
    cmds, meta = [("S", 777)], []
    kinds = ["G", "P", "T2", "T5", "T8", "G", "P", "G", "T3", "T7", "P", "G"]
    for p, kind in enumerate(kinds):
        tok = r.randrange(512)
        if kind == "P":
            cmds.append(("P", tok))
        elif kind == "G":
            cmds.append(("T", tok, 0, 1))
        else:
            cmds.append(("T", tok, 1, int(kind[1:])))
        meta.append({"pos": p, "split": "other_weights", "kind": kind, "mask_allowed": 512})
    return cmds, meta


def build():
    os.makedirs(BUILD, exist_ok=True)
    exe = os.path.join(BUILD, "tb_engine_stage_probe")
    subprocess.run(["iverilog", "-g2012", "-o", exe] + [os.path.join(ROOT, "rtl", "decoder", m + ".sv")
                                                          for m in evr.RTL] +
                   [os.path.join(ROOT, "tb", "decoder", "tb_engine_stage_probe.sv")], check=True)
    return exe


def run_sim(exe, name, weight_seed, cmds):
    d = os.path.join(BUILD, name)
    os.makedirs(d, exist_ok=True)
    eng = evr.rand_engine(weight_seed)
    for fn, img in zip(("w0", "w1", "wg"), evr.images(eng)):
        open(os.path.join(d, fn + ".hex"), "w").write("\n".join("%04x" % (v & 0xFFFF) for v in img) + "\n")
    with open(os.path.join(d, "cmds.txt"), "w") as f:
        for c in cmds:
            f.write(c[0] if c[0] in ("R", "A") else ("S %08x" % c[1]) if c[0] == "S" else
                    ("M %d %08x" % c[1:]) if c[0] == "M" else ("P %d" % c[1]) if c[0] == "P" else
                    "T %d %d %d" % c[1:])
            f.write("\n")
    out = os.path.join(d, "stages.txt")
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "nice", "-n", "10", "vvp", "-n", exe,
           "+W0=" + os.path.join(d, "w0.hex"), "+W1=" + os.path.join(d, "w1.hex"), "+WG=" + os.path.join(d, "wg.hex"),
           "+CFILE=" + os.path.join(d, "cmds.txt"), "+OFILE=" + out]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(os.path.join(d, "sim.log"), "w").write(r.stdout + r.stderr)
    print("%s: simulated in %.0f s" % (name, time.time() - t0), flush=True)
    return out


def parse(path, meta):
    toks, cur = [], None
    for line in open(path):
        w = line.split()
        if w and w[0] == "TOKEN" and "TIMEOUT" in w:
            raise SystemExit("probe timed out: " + line)
        if w and w[0] == "TOKEN":
            cur = {"pos": int(w[3]), "cycles": int(w[5]), "out": int(w[7]), "kind_rtl": w[9], "topk": int(w[11]),
                   "k_eff": int(w[13]), "allowed": int(w[15])}
            toks.append(cur)
        elif w and w[0] == "STG":
            vals = [int(v) for v in w[1:]]
            assert len(vals) == len(ALL_STAGES), len(vals)
            cur["stages"] = dict(zip(ALL_STAGES, vals))
            assert sum(vals) == cur["cycles"], (cur, sum(vals))
    assert len(toks) == len(meta), (len(toks), len(meta))
    for t, m in zip(toks, meta):
        assert t["pos"] == m["pos"], (t, m)
        t.update(split=m["split"], kind=m["kind"])
        # the requested k for top-k tokens, for the record (k_eff is what the engine used)
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "investigation", "inv01_probe_stages.json"))
    a = ap.parse_args()
    exe = build()
    result = {"source": "simulation (iverilog 12), tb/decoder/tb_engine_stage_probe.sv, rtl/decoder at the commit "
                        "named in git", "stage_names": ALL_STAGES, "runs": {}}
    for name, wseed, (cmds, meta) in (("long_w1", 1, make_long_commands()), ("short_w2", 2, make_short_commands())):
        wait_for_room()
        out = run_sim(exe, name, wseed, cmds)
        result["runs"][name] = {"weight_seed": wseed, "tokens": parse(out, meta)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
