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
