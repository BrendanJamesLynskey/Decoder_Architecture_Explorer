#!/usr/bin/env python3
"""INV-26: print the key results of a GB10 run as plain text (a fallback to copying the zip back).

    python3 scripts/gpu_power/gb10_summary.py gb10_out            # a results directory (the stage folders inside) or a gb10_results_<date>.zip

One line per run: stage, configuration, concurrency, repeat, tokens/s per user, tokens/s total, task latency p50, GPU-domain J per task and mean GPU power.
Energy on the GB10 is the GPU domain only (nvidia-smi power.draw at 1 Hz, integrated): a lower bound on the box, not box energy.
"""
import glob
import json
import os
import sys
import zipfile


def runs_of(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in sorted(z.namelist()):
                if "/runs/" in "/" + n and n.endswith(".json") and not n.endswith("_outputs.json"):
                    yield n.split("/runs/")[0] if "/runs/" in n else "", json.loads(z.read(n))
    else:
        for n in sorted(glob.glob(os.path.join(path, "**", "runs", "*.json"), recursive=True)):
            if n.endswith("_outputs.json"):
                continue
            yield os.path.relpath(n, path).split(os.sep)[0], json.load(open(n))


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    print("stage | config | conc | rep | tok/s/user | tok/s total | task latency p50 s | GPU-domain J/task | mean GPU W | idle GPU W")
    for stage, r in runs_of(argv[1]):
        if r.get("schema") != "gpu_power_run_v1":
            continue
        lat, th, en = r.get("latency", {}), r.get("throughput", {}), r.get("energy", {})
        f = lambda v, d=1: "n/a" if v is None else f"{v:.{d}f}"          # noqa: E731
        print(" | ".join([stage, r["config"], str(r["concurrency"]), str(r["repeat"]), f(th.get("tokens_per_s_per_user")), f(th.get("tokens_per_s_per_gpu")),
                          f((lat.get("session_latency_s") or {}).get("p50")), f(en.get("j_per_task"), 0), f(en.get("mean_power_w")), f(r.get("idle", {}).get("power_w"))]))
    print("Energy is the GPU domain only (lower bound); box-level energy was not measured.")


if __name__ == "__main__":
    main(sys.argv)
