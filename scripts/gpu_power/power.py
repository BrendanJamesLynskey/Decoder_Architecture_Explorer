#!/usr/bin/env python3
"""NVML power logger and energy integration (INV-04).

PowerLogger samples one GPU at 10 to 20 Hz into a CSV: board power, the cumulative energy counter
(nvmlDeviceGetTotalEnergyConsumption, Volta and later), SM and memory clocks, utilisation, memory used, temperature.
window_energy() uses the energy counter where the GPU has one and trapezoid-integrated power otherwise, and says which.

NVML board power is the whole GPU board (die, HBM, VRM losses). It excludes the host CPU, DRAM, NICs and cooling.
"""
import csv
import threading
import time

COLUMNS = ["t_s", "power_w", "energy_mj", "sm_mhz", "mem_mhz", "util_gpu", "util_mem", "mem_used_mb", "temp_c"]


class NvmlSampler:
    """Reads one GPU through pynvml (package nvidia-ml-py). The import is lazy so tests need no GPU."""

    def __init__(self, index=0):
        import pynvml
        self.n = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.has_counter = True
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
        except pynvml.NVMLError:
            self.has_counter = False

    def info(self):
        n, h = self.n, self.h
        name = n.nvmlDeviceGetName(h)
        mem = n.nvmlDeviceGetMemoryInfo(h)
        cc = n.nvmlDeviceGetCudaComputeCapability(h)
        d = {"name": name.decode() if isinstance(name, bytes) else name, "memory_gb": round(mem.total / 2**30, 2),
             "compute_capability": cc[0] + cc[1] / 10, "energy_counter": self.has_counter,
             "driver": _s(n.nvmlSystemGetDriverVersion())}
        try:
            d["power_limit_w"] = n.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
        except n.NVMLError:
            d["power_limit_w"] = None
        try:
            d["mig_enabled"] = bool(n.nvmlDeviceGetMigMode(h)[0])
        except n.NVMLError:
            d["mig_enabled"] = False          # the GPU has no MIG mode at all
        try:
            d["cuda_driver_version"] = n.nvmlSystemGetCudaDriverVersion()
        except n.NVMLError:
            d["cuda_driver_version"] = None
        return d

    def __call__(self):
        n, h = self.n, self.h
        row = {"power_w": n.nvmlDeviceGetPowerUsage(h) / 1000.0}
        row["energy_mj"] = n.nvmlDeviceGetTotalEnergyConsumption(h) if self.has_counter else None
        row["sm_mhz"] = n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)
        row["mem_mhz"] = n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM)
        u = n.nvmlDeviceGetUtilizationRates(h)
        row["util_gpu"], row["util_mem"] = u.gpu, u.memory
        row["mem_used_mb"] = n.nvmlDeviceGetMemoryInfo(h).used / 2**20
        row["temp_c"] = n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)
        return row


SMI_FIELDS = "power.draw"        # GB10 (smoke check 5 Dec 2026): GPU-domain power only, updates about once a second; other fields are N/A or may be rejected


def parse_smi_line(line):
    """One CSV line of `nvidia-smi --query-gpu=power.draw,clocks.sm,clocks.mem,utilization.gpu,temperature.gpu --format=csv,noheader,nounits`
    as a dict of floats; a field that reads "[N/A]", "N/A" or "Not Supported" is None (the GB10 reports some fields that way)."""
    out = []
    for v in [x.strip() for x in line.strip().split(",")]:
        try:
            out.append(float(v))
        except ValueError:
            out.append(None)
    out += [None] * (5 - len(out))
    return {"power_w": out[0], "sm_mhz": out[1], "mem_mhz": out[2], "util_gpu": out[3], "temp_c": out[4]}


class SmiSampler:
    """INV-26: board power from `nvidia-smi` for a GPU that NVML's Python binding cannot read in full (the DGX Spark's GB10 has unified
    memory, so the memory-info calls are not supported there). One long-running `nvidia-smi -lms 100` process is read by a thread, and a
    call returns the latest reading (1 Hz on the GB10). No energy counter: the harness integrates power (trapezoid), and says so in every run record.
    Fails at construction with a clear message when `nvidia-smi` gives no power reading, so a run never starts without one.
    Memory used is the system's (MemTotal minus MemAvailable): on a unified-memory machine the GPU and the CPU share the pool."""

    unified = True
    has_counter = False

    def __init__(self, index=0, period_ms=1000, runner=None, popen=None):
        import subprocess
        self.index, self.period_ms = index, period_ms
        self._run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=30))
        self._popen = popen or (lambda cmd: subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True))
        self.last = None
        self._proc = None
        self._probe()
        self._start()

    def _q(self, fields):
        return ["nvidia-smi", "-i", str(self.index), "--query-gpu=" + fields, "--format=csv,noheader,nounits"]

    def _probe(self):
        try:
            r = self._run(self._q(SMI_FIELDS))
        except (OSError, Exception) as e:
            raise RuntimeError("no power reading: nvidia-smi could not be run (%s: %s)" % (type(e).__name__, e))
        if getattr(r, "returncode", 1) != 0 or not (r.stdout or "").strip():
            raise RuntimeError("no power reading: nvidia-smi failed (exit %s): %s" % (getattr(r, "returncode", "?"), (getattr(r, "stderr", "") or "").strip()[:200]))
        first = parse_smi_line(r.stdout.splitlines()[0])
        if first["power_w"] is None:
            raise RuntimeError("no power reading: nvidia-smi reports power.draw as unavailable on this machine (%r). The run needs board power "
                               "to measure energy; it will not start." % r.stdout.splitlines()[0])
        self.last = first

    def _start(self):
        import threading
        self._proc = self._popen(self._q(SMI_FIELDS) + ["-lms", str(self.period_ms)])

        def read():
            for line in self._proc.stdout:
                row = parse_smi_line(line)
                if row["power_w"] is not None:
                    self.last = row
        self._thread = threading.Thread(target=read, daemon=True)
        self._thread.start()

    def info(self):
        r = self._run(self._q("name,driver_version,compute_cap"))
        parts = [x.strip() for x in (r.stdout.splitlines() or [""])[0].split(",")]
        parts += [""] * (4 - len(parts))      # power.limit is N/A on the GB10: not asked for

        def num(v):
            try:
                return float(v)
            except ValueError:
                return None
        mem_kb = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal:")][0].split()[1])
        return {"name": parts[0], "memory_gb": round(mem_kb / 2**20, 2), "memory_note": "unified: system MemTotal shared with the CPU",
                "compute_capability": num(parts[2]) or 0.0, "energy_counter": False, "driver": parts[1], "power_limit_w": num(parts[3]),
                "mig_enabled": False, "cuda_driver_version": None, "sampler": "nvidia-smi -lms %d" % self.period_ms}

    def __call__(self):
        row = dict(self.last)
        row["energy_mj"] = None
        kv = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.split(":")[0] in ("MemTotal", "MemAvailable")}
        row["mem_used_mb"] = (kv["MemTotal"] - kv["MemAvailable"]) / 1024.0
        row["util_mem"] = None
        return row

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


class PowerLogger:
    """Background sampler. `sampler` is a callable returning a dict with the COLUMNS (minus t_s); NvmlSampler
    in real runs, a stand-in in tests. Time is time.monotonic() relative to start(); marks() uses the same clock."""

    def __init__(self, path, sampler, hz=20.0):
        self.path, self.sampler, self.period = path, sampler, 1.0 / hz
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.t0 = None
        self.rows = 0
        self.errors = 0

    def now(self):
        return time.monotonic() - self.t0

    def start(self):
        self.t0 = time.monotonic()
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(COLUMNS)
        self._thread.start()
        return self

    def _run(self):
        nxt = time.monotonic()
        while not self._stop.is_set():
            t = time.monotonic() - self.t0
            try:
                r = self.sampler()
                self._w.writerow([round(t, 4)] + ["" if r.get(c) is None else r[c] for c in COLUMNS[1:]])
                self.rows += 1
            except Exception:
                self.errors += 1
            nxt += self.period
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    def stop(self):
        self._stop.set()
        self._thread.join()
        self._f.close()


def read_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ("", None) else None) for k, v in r.items()})
    return rows


def _interp(t, t0, v0, t1, v1):
    return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def _at(rows, key, t):
    """Value of a column at time t, linear between the bracketing samples; None outside the sampled range."""
    if not rows or t < rows[0]["t_s"] or t > rows[-1]["t_s"]:
        return None
    lo = 0
    hi = len(rows) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rows[mid]["t_s"] <= t:
            lo = mid
        else:
            hi = mid
    a, b = rows[lo], rows[hi]
    if a[key] is None or b[key] is None:
        return None
    return _interp(t, a["t_s"], a[key], b["t_s"], b[key])


def _trapz(rows, t0, t1):
    pts = [(t0, _at(rows, "power_w", t0))] + [(r["t_s"], r["power_w"]) for r in rows if t0 < r["t_s"] < t1] \
        + [(t1, _at(rows, "power_w", t1))]
    if pts[0][1] is None or pts[-1][1] is None:
        return None
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))


def window_energy(rows, t0, t1):
    """Energy in joules between t0 and t1 (seconds on the logger clock).

    Returns {"joules", "method", "mean_w", "seconds", "samples", "counter_vs_integral"}. method is 'energy_counter'
    when the cumulative counter is present at both ends (the counter is read at the sample times and interpolated to
    t0 and t1), else 'integrated_power' (trapezoid rule). When both exist, counter_vs_integral is counter / integral
    as a cross-check of the sampling. NVML's power reading is itself an average over an interval of the order of
    100 ms to 1 s on most boards, so the integral is a smoothed estimate; the counter is not."""
    if rows:                    # a window edge up to 1 s outside the sampled range is clamped to the first or last sample
        if 0 < rows[0]["t_s"] - t0 < 1.0:
            t0 = rows[0]["t_s"]
        if 0 < t1 - rows[-1]["t_s"] < 1.0:
            t1 = rows[-1]["t_s"]
    if t1 <= t0:
        raise ValueError("empty window")
    integral = _trapz(rows, t0, t1)
    e0, e1 = _at(rows, "energy_mj", t0), _at(rows, "energy_mj", t1)
    n = sum(1 for r in rows if t0 <= r["t_s"] <= t1)
    if e0 is not None and e1 is not None and e1 >= e0:
        j = (e1 - e0) / 1000.0
        method = "energy_counter"
    elif integral is not None:
        j, method = integral, "integrated_power"
    else:
        raise ValueError("window outside the sampled range")
    return {"joules": j, "method": method, "mean_w": j / (t1 - t0), "seconds": t1 - t0, "samples": n,
            "counter_vs_integral": (j / integral if method == "energy_counter" and integral else None)}


def measure_idle(logger, seconds, sleep=time.sleep):
    """Sit still for `seconds` and return (t0, t1) on the logger clock; the caller turns it into watts."""
    t0 = logger.now()
    sleep(seconds)
    return t0, logger.now()
