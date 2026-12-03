#!/usr/bin/env python3
"""Can the token engine be resized through transformer_pkg.sv alone? (INV-01, R2 size check, simulation only)

    python3 scripts/inv01_resize_probe.py [--out results/investigation/inv01_resize.json]

Copies transformer_pkg.sv to build/, changes the size localparams, compiles the unchanged rtl/decoder files against the
copy, loads random small weights over the weight bus and runs six tokens (greedy and prefill). Reports whether it
compiles and finishes, and compares the cycles per token with model/engine_cost_model.py for that configuration.
Only the cycle schedule can be checked: the address strides in token_engine.sv are hard-coded for d_model 64 (see the
README), so the outputs are not a model's outputs and are not compared with the golden model.
Sim-only exemption: waits for load under 6 and more than 12 GB available.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import engine_vs_rtl as evr  # noqa: E402
from inv01_probe import wait_for_room  # noqa: E402
from engine_cost_model import EngineModel, EngineConfig  # noqa: E402

BUILD = os.path.join(ROOT, "build", "inv01_resize")
CONFIGS = {
    "built":      dict(D_MODEL=64, N_HEADS=4, D_FF=256, MAX_SEQ_LEN=128),
    "ffn128":     dict(D_MODEL=64, N_HEADS=4, D_FF=128, MAX_SEQ_LEN=128),
    "d32_h2_ff128": dict(D_MODEL=32, N_HEADS=2, D_FF=128, MAX_SEQ_LEN=128),
}


def make_pkg(name, params):
    s = open(os.path.join(ROOT, "rtl", "decoder", "transformer_pkg.sv")).read()
    for k, v in params.items():
        s, n = re.subn(r"(localparam int %s\s*=\s*)\d+;" % k, r"\g<1>%d;" % v, s)
        assert n == 1, k
    d = os.path.join(BUILD, name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "transformer_pkg.sv"), "w").write(s)
    return d


def run(name, params):
    d = make_pkg(name, params)
    exe = os.path.join(d, "tb")
    srcs = [os.path.join(d, "transformer_pkg.sv")] + [os.path.join(ROOT, "rtl", "decoder", m + ".sv")
                                                       for m in evr.RTL if m != "transformer_pkg"] + \
           [os.path.join(ROOT, "tb", "decoder", "tb_engine_size_probe.sv")]
    r = subprocess.run(["iverilog", "-g2012", "-o", exe] + srcs, capture_output=True, text=True)
    res = {"params": params, "compiled": r.returncode == 0, "compile_messages": (r.stdout + r.stderr)[-600:]}
    if r.returncode:
        return res
    wait_for_room()
    t0 = time.time()
    r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "nice", "-n", "10", "vvp", "-n",
                        exe], capture_output=True, text=True)
    res["sim_seconds"] = round(time.time() - t0)
    toks = []
    for line in r.stdout.splitlines():
        w = line.split()
        if w and w[0] == "TOKEN" and "CYCLES" in w:
            toks.append({"pos": int(w[3]), "kind": w[5], "cycles": int(w[7])})
        elif "TIMEOUT" in line:
            res["timeout"] = True
    res["finished"] = "TB_DONE" in r.stdout
    res["tokens"] = toks
    cfg = EngineConfig(d_model=params["D_MODEL"], n_heads=params["N_HEADS"], d_ff=params["D_FF"],
                       context=params["MAX_SEQ_LEN"])
    m = EngineModel(cfg)
    for t in toks:
        t["model"] = m.token_cycles(t["pos"], "prefill" if t["kind"] == "P" else "full")
        t["err"] = t["model"] - t["cycles"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "investigation", "inv01_resize.json"))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    a = ap.parse_args()
    out = {}
    for name in a.configs.split(","):
        out[name] = run(name, CONFIGS[name])
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "compile_messages"})[:600], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
