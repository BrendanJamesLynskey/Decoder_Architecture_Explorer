#!/usr/bin/env python3
"""INV-05 adapter: ASIC energy per token at node N from the published-figures table.

    python3 model/node_energy.py --node 7            # prints the 'sram-asic' coefficients and an example
    python3 model/node_energy.py --export results/investigation/inv05_sram_asic_preset.json

Reads results/investigation/inv05_node_energy.json (written by scripts/inv05_node_table.py). It does not import or change
model/engine_cost_model.py: a `node=` option there waits for INV-01 to hand back. Every number comes from the table; a
row with no figure at the node (null) raises NodeNotCovered rather than falling back to another node.

Energy per token (pJ) = macs * mac_pj + sram_small_bits * sram_small_read_bit + sram_large_bits * sram_large_read_bit
                        + dram_bits * dram_bit + wire_bit_mm * wire_pj + reg_bits * register_bit
with every term optional (zero count: no term). Which row stands for which operation is chosen by the caller:
`mac_kind` is mac_int8, mac_fp8 or mac_bf16; `dram` is hbm3_hbm3e_bit, lpddr5_bit or ddr5_bit.
The 'value' is the central estimate; `which="low"` and `which="high"` give the range from the table.
"""
import argparse
import json
import os
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TABLE = os.path.join(ROOT, "results", "investigation", "inv05_node_energy.json")

MAC_ROWS = ("mac_int8", "mac_fp8", "mac_bf16")
DRAM_ROWS = ("hbm3_hbm3e_bit", "lpddr5_bit", "ddr5_bit")


class NodeNotCovered(KeyError):
    """The table has no figure for this row at this node."""


def load(path=TABLE):
    with open(path) as f:
        return json.load(f)


class NodeTable:
    def __init__(self, path=TABLE):
        self.d = load(path)
        self.rows = {r["id"]: r for r in self.d["rows"]}

    def cell(self, row, node):
        c = self.rows[row]["cells"][str(node)]
        if c["value"] is None:
            raise NodeNotCovered("%s at %s nm: %s" % (row, node, c.get("reason", "no figure")))
        return c

    def pj(self, row, node, which="value"):
        c = self.cell(row, node)
        v = c[which if which in ("value", "low", "high") else "value"]
        return c["value"] if v is None else v

    def covered(self, row, node):
        return self.rows[row]["cells"][str(node)]["value"] is not None


@dataclass
class TokenCounts:
    """Per-token operation counts. All optional; supply what the engine or model knows."""
    macs: float = 0.0
    sram_small_read_bits: float = 0.0     # small macros (8 KB class)
    sram_large_read_bits: float = 0.0     # large macros (1 MB and up)
    dram_read_bits: float = 0.0
    wire_bit_mm: float = 0.0              # bit x mm moved on chip
    register_bits: float = 0.0


def energy_per_token_pj(counts, node, table=None, mac_kind="mac_int8", dram="hbm3_hbm3e_bit", which="value"):
    """ASIC energy per token in pJ at `node` (7, 5 or 3), split into logic and memory.

    Returns dict(total, logic, memory, terms). `logic` = MAC + register + wire; `memory` = SRAM + DRAM.
    """
    t = table or NodeTable()
    terms = {}
    if counts.macs:
        terms["mac"] = counts.macs * t.pj(mac_kind, node, which)
    if counts.register_bits:
        terms["register"] = counts.register_bits * t.pj("register_bit", node, which)
    if counts.wire_bit_mm:
        terms["wire"] = counts.wire_bit_mm * t.pj("wire_bit_mm", node, which)
    if counts.sram_small_read_bits:
        terms["sram_small"] = counts.sram_small_read_bits * t.pj("sram_small_read_bit", node, which)
    if counts.sram_large_read_bits:
        terms["sram_large"] = counts.sram_large_read_bits * t.pj("sram_large_read_bit", node, which)
    if counts.dram_read_bits:
        terms["dram"] = counts.dram_read_bits * t.pj(dram, node, which)
    logic = sum(terms.get(k, 0.0) for k in ("mac", "register", "wire"))
    mem = sum(terms.get(k, 0.0) for k in ("sram_small", "sram_large", "dram"))
    return {"total": logic + mem, "logic": logic, "memory": mem, "terms": terms}


def preset(table=None):
    """The JSON that INV-02's `sram-asic` preset reads: pJ coefficients per node, with range and coverage."""
    t = table or NodeTable()
    keys = list(MAC_ROWS) + ["add_int8", "add_int32", "register_bit", "sram_small_read_bit", "sram_small_write_bit",
                             "sram_large_read_bit", "sram_large_write_bit", "wire_bit_mm"] + list(DRAM_ROWS)
    out = {"schema_version": 1, "units": "pJ per row unit (see unit)", "source_file": "results/investigation/inv05_node_energy.json",
           "reading": "nodes[N][row] = {value, low, high} or null when the table has no figure at that node (never filled from another node)",
           "units_by_row": {k: t.rows[k]["unit"] for k in keys}, "nodes": {}}
    for n in (7, 5, 3):
        out["nodes"][str(n)] = {k: ({x: t.cell(k, n)[x] for x in ("value", "low", "high")} if t.covered(k, n) else None) for k in keys}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", type=int, default=7)
    ap.add_argument("--export")
    a = ap.parse_args()
    if a.export:
        with open(a.export, "w") as f:
            json.dump(preset(), f, indent=2)
            f.write("\n")
        print("wrote", a.export)
        return
    t = NodeTable()
    # Illustration only: the built engine reads each weight once per token (2 layers x (4x64x64 + 2x64x256) + 512x64 head weights),
    # all at 16 bit from large memories; counts below are those products, not a measurement.
    w = 2 * (4 * 64 * 64 + 2 * 64 * 256) + 512 * 64
    c = TokenCounts(macs=w, sram_large_read_bits=w * 16)
    try:
        r = energy_per_token_pj(c, a.node, t)
        print("illustration at %d nm: %.3g pJ per token (logic %.3g, memory %.3g)" % (a.node, r["total"], r["logic"], r["memory"]))
    except NodeNotCovered as e:
        print("not covered:", e)


if __name__ == "__main__":
    main()
