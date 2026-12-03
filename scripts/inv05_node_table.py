#!/usr/bin/env python3
"""INV-05 task 3: the published-figures table of energy per operation and per bit at 7, 5 and 3 nm.

    python3 scripts/inv05_node_table.py            # writes results/investigation/inv05_node_energy.{json,md}

Every cell carries a value, a range, a source and a method. Nothing here is measured by this repository: each figure is
copied from a cited source, or computed from one with the arithmetic written in `method`. A cell with no source is
left null with the reason.

Scaling method (DeepScaleTool, Sarangi and Baas, ISCAS 2021, doi 10.1109/ISCAS51556.2021.9401196). The tool is the
spreadsheet DeepScaleTool.xlsm (SourceForge, released 2021-03-03). Its macro `Energy()` holds one energy factor per node,
relative to 65 nm = 1: 130 nm 2.52, 90 nm 1.51, 65 nm 1, 45 nm 0.63, 40 nm 0.55, 32 nm 0.44, 28 nm 0.37, 22 nm 0.30,
14 nm 0.19, 10 nm 0.15, 7 nm 0.11. The tool equation is Value_target = Value_current / ScalingFactor, with
ScalingFactor = x(current) / y(target). The tool stops at 7 nm: there is no 5 nm or 3 nm factor, so no figure is
scaled to 5 or 3 nm here.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "results", "investigation")

DST = {130: 2.52, 90: 1.51, 65: 1.0, 45: 0.63, 40: 0.55, 32: 0.44, 28: 0.37, 22: 0.30, 14: 0.19, 10: 0.15, 7: 0.11}


def scale(value, frm, to=7):
    """DeepScaleTool energy scaling frm -> to (to must be in the tool's range)."""
    return value / (DST[frm] / DST[to])


F45_7 = DST[45] / DST[7]   # 5.727
F22_7 = DST[22] / DST[7]   # 2.727

SOURCES = {
    "horowitz2014": "M. Horowitz, 'Computing's energy problem (and what we can do about it)', ISSCC 2014, "
                    "doi 10.1109/ISSCC.2014.6757323. 45 nm. Table reproduced in Dally, Hot Chips 2023 keynote 'Hardware for Deep "
                    "Learning' (hc2023.hotchips.org, Keynote 2), 'Cost of Operations' slide.",
    "pedram2016": "A. Pedram, S. Richardson, S. Galal, S. Kvatinsky, M. Horowitz, 'Dark Memory and Accelerator-Rich System "
                  "Optimization in the Dark Silicon Era', IEEE Design & Test 2016, arXiv 1602.04183, Table I (45 nm).",
    "dally2023": "W. Dally, keynote slides, Stanford AHA retreat, Aug 2023 (aha.stanford.edu, 'en eff ai hw'): on-chip "
                 "communication ~100 fJ/bit-mm, small RAM ~50 fJ/bit, add ~1 fJ/bit, add ~ flip-flop; node not stated ('today', ~0.5 V).",
    "deepscale2021": "S. Sarangi, B. Baas, 'DeepScaleTool: A Tool for the Accurate Estimation of Technology Scaling in the "
                     "Deep-Submicron Era', ISCAS 2021, arXiv 2102.10195, sourceforge.net/projects/deepscaletool (DeepScaleTool.xlsm, "
                     "macro Energy()). Stated error for 10 nm to 7 nm: 5% in power against foundry data.",
    "cacti": "CACTI 7.0 (HP Labs), ~/.local/opt/cacti, RAM mode, 22 nm (the smallest node this build accepts; 16 nm is rejected "
             "as 'Invalid technology nodes'), itrs-hp cells, 32-bit access, one bank, 360 K, ECC off. Outputs in "
             "results/investigation/inv05_cacti_22nm.json.",
    "rapid_jssc2021": "S. K. Lee et al., 'A 7-nm Four-Core Mixed-Precision AI Chip With 26.2-TFLOPS Hybrid-FP8 Training, "
                      "104.9-TOPS INT4 Inference, and Workload-Aware Throttling', IEEE JSSC, Dec 2021, doi 10.1109/JSSC.2021.3120113 "
                      "(abstract: 3.58 TFLOPS/W peak HFP8 training, 16.9 TOPS/W peak INT4 inference; voltage and clock not given on the page read).",
    "llmet2026": "M.-Y. Lee et al., 'LLMET: Enabling Cross-Layer Evaluation of Emerging M3D Memories for Energy-Efficient LLM "
                 "Serving', arXiv 2607.26491, Table 2. 7 nm: benchmarked via ASAP7 per the paper; 3 nm: NeuroSim v1.4 projection aligned "
                 "with IRDS 2024; modelled, not silicon. HBM figures from Moon et al. 2023 (IO energy included).",
    "ssdoff2025": "'SSD Offloading for LLM Mixture-of-Experts Weights Considered Harmful in Energy Efficiency', arXiv 2508.06978 "
                  "(2025), Fig. 2 and Section III: HBM3 read/write 4.2 pJ/bit, DDR5-7200 read 9.2 pJ/bit; DRAM energy from Micron "
                  "datasheets (16Gb DDR5 addendum 2022, DDR4 power note 2017) plus I/O.",
    "memexplorer2026": "H. Wu et al., 'MemExplorer: Navigating the Heterogeneous Memory Design Space for Agentic Inference NPUs', "
                       "arXiv 2604.16007, Table II (values 'obtained by experiments': HBM3E read ~3 / write ~3.6 pJ/bit, LPDDR5X "
                       "read ~5 / write ~6.5 pJ/bit, on-chip SRAM ~0.1 pJ/bit at 256 MB; node not stated). Also cites D. Harris, NVIDIA "
                       "HPC User Forum, Sep 2023, slide 15: LPDDR5X 5 pJ/bit versus DDR5 35 pJ/bit.",
    "rpu2026": "M. J. Adiletta, G.-Y. Wei, D. Brooks, 'RPU - A Reasoning Processing Unit', arXiv 2602.18568 (2026): HBM3e "
               "3.44 pJ/bit (cites K.-I. Moon et al. 2023), modelled 2 nm SRAM read/write 0.2 / 0.22 pJ/bit, bus wires 0.1 pJ/bit/mm "
               "(N2 projection, modelled).",
    "oconnor2017": "M. O'Connor et al., 'Fine-Grained DRAM: Energy-Efficient DRAM for Extreme Bandwidth Systems', MICRO 2017, "
                   "Section 2: HBM2 access 3.97 pJ/bit (3.92 with ECC; activation 1.21, data movement, I/O 0.3 to 0.8).",
    "keller2023": "B. Keller et al., 'A 95.6-TOPS/W Deep Learning Inference Accelerator With Per-Vector Scaled 4-bit "
                  "Quantization in 5 nm', IEEE JSSC 2023 (VLSI 2022): 95.6 TOPS/W at 4 bit, 0.46 V (abstract); not an INT8 figure.",
    "tsmc_isscc2024": "A 3nm, 32.5TOPS/W, 55.0TOPS/mm2 and 3.78Mb/mm2 Fully-Digital Compute-in-Memory Macro Supporting INT12 x "
                      "INT12, ISSCC 2024 paper 34.4 (title read; the paper body was not read).",
}


def cell(value, low, high, source, method, basis, note=""):
    return {"value": value, "low": low, "high": high, "source": source, "method": method, "basis": basis, "note": note}


def blank(reason):
    return {"value": None, "low": None, "high": None, "source": [], "method": "none", "basis": None, "reason": reason}


NO_SCALE = "DeepScaleTool has no factor beyond 7 nm (supported: 130 to 7 nm); no 5 nm or 3 nm figure is scaled, and no published source was found for this row at this node."


def build():
    rows = []

    # --- MAC and add -------------------------------------------------------------------------------------
    v = scale(0.2 + 0.1, 45)
    rows.append({
        "id": "mac_int8", "label": "INT8 multiply-accumulate (8-bit multiply + 32-bit add)", "unit": "pJ per MAC",
        "node_independent": False,
        "cells": {
            "7": cell(round(v, 4), round(v * 0.95, 4), round(v * 1.05, 4), ["horowitz2014", "deepscale2021"],
                      "published at 45 nm: 8b mult 0.2 pJ + 32b int add 0.1 pJ = 0.3 pJ; scaled with DeepScaleTool from 45 nm "
                      "(0.3 / (0.63/0.11) = %.4f). Range is the tool's stated 5%% error for 10 to 7 nm; the 45 to 7 nm jump spans "
                      "eight nodes and its error is not quantified in the paper." % v,
                      "datapath only (no clock tree, operand fetch or control)",
                      "Whole-chip figures are far higher: see chip_level_anchors."),
            "5": blank(NO_SCALE),
            "3": blank(NO_SCALE),
        }})
    v = scale(0.03, 45)
    rows.append({
        "id": "add_int8", "label": "8-bit integer add", "unit": "pJ per add", "node_independent": False,
        "cells": {
            "7": cell(round(v, 5), round(v * 0.95, 5), round(v * 1.05, 5), ["horowitz2014", "deepscale2021"],
                      "published at 45 nm 0.03 pJ; scaled with DeepScaleTool from 45 nm (/5.727). Range as for mac_int8.",
                      "datapath only"),
            "5": blank(NO_SCALE), "3": blank(NO_SCALE)}})
    v = scale(0.1, 45)
    rows.append({
        "id": "add_int32", "label": "32-bit integer add (accumulator)", "unit": "pJ per add", "node_independent": False,
        "cells": {
            "7": cell(round(v, 5), round(v * 0.95, 5), round(v * 1.05, 5), ["horowitz2014", "deepscale2021"],
                      "published at 45 nm 0.1 pJ; scaled with DeepScaleTool from 45 nm (/5.727). Range as for mac_int8.",
                      "datapath only"),
            "5": blank(NO_SCALE), "3": blank(NO_SCALE)}})
    v = 0.559
    rows.append({
        "id": "mac_fp8", "label": "FP8 multiply-accumulate", "unit": "pJ per MAC", "node_independent": False,
        "cells": {
            "7": cell(round(2 / 3.58, 3), None, None, ["rapid_jssc2021"],
                      "published, derived: 3.58 TFLOPS/W peak HFP8 training = 0.279 pJ per FLOP; one MAC = 2 FLOP gives 0.559 pJ. "
                      "Hybrid-FP8 (1-4-3 forward, 1-5-2 backward).",
                      "whole-chip peak (four cores, on-chip memory and clocking included), training mode, at peak utilisation",
                      "No 45 nm FP8 source was found, so there is no datapath-only FP8 figure; this is a chip-level anchor and sits "
                      "about 10x above the scaled INT8 datapath figure."),
            "5": blank("No FP8 MAC energy found for 5 nm; " + NO_SCALE),
            "3": blank("No FP8 MAC energy found for 3 nm; " + NO_SCALE)}})
    v = scale(1.1 + 0.9, 45)
    rows.append({
        "id": "mac_bf16", "label": "BF16 multiply-accumulate (16-bit FP multiply + 32-bit FP add)", "unit": "pJ per MAC",
        "node_independent": False,
        "cells": {
            "7": cell(round(v, 3), round(v * 0.95, 3), round(v * 1.05, 3), ["horowitz2014", "deepscale2021"],
                      "published at 45 nm: 16b FP mult 1.1 pJ + 32b FP add 0.9 pJ = 2.0 pJ; scaled with DeepScaleTool from 45 nm "
                      "(/5.727). The 16b FP row is IEEE half (10-bit mantissa); a BF16 multiplier has an 8-bit mantissa and is smaller, "
                      "so this overstates the multiply. Range as for mac_int8.",
                      "datapath only, FP16 proxy for BF16"),
            "5": blank(NO_SCALE), "3": blank(NO_SCALE)}})

    # --- register ------------------------------------------------------------------------------------------
    rf = scale(0.12 / 16, 45)
    rows.append({
        "id": "register_bit", "label": "register / flip-flop, per bit moved", "unit": "pJ per bit", "node_independent": False,
        "cells": {
            "7": cell(0.001, round(min(0.001, rf), 5), round(max(0.001, rf), 5), ["dally2023", "pedram2016", "deepscale2021"],
                      "low/high from two sources: Dally 2023 'add ~ cost of a flip-flop ~ 1 fJ/bit' = 0.001 pJ (node not stated); "
                      "Pedram 2016 16-word register file 0.12 pJ per 16-bit access at 45 nm = 0.0075 pJ/bit, scaled from 45 nm "
                      "(/5.727) = %.5f pJ/bit." % rf,
                      "published figure plus scaled figure",
                      "Value is Dally's number as stated; it is not tied to 7 nm by the source."),
            "5": cell(0.001, 0.001, 0.001, ["dally2023"], "published, node not stated ('today'); copied, not scaled.",
                      "published, node unstated"),
            "3": cell(0.001, 0.001, 0.001, ["dally2023"], "published, node not stated ('today'); copied, not scaled.",
                      "published, node unstated")}})

    # --- SRAM ----------------------------------------------------------------------------------------------
    # CACTI 22 nm 32-bit accesses, pJ
    cacti = {8192: (1.32448, 0.98654), 32768: (2.9102, 1.71455), 1048576: (12.7012, 9.74129), 16777216: (46.4724, 40.6636)}
    sm_r_h = scale(5.0 / 32, 45)
    sm_r_c = scale(cacti[8192][0] / 32, 22)
    rows.append({
        "id": "sram_small_read_bit", "label": "SRAM read, small macro (8 KB), per bit", "unit": "pJ per bit",
        "node_independent": False,
        "cells": {
            "7": cell(round(sm_r_h, 4), round(sm_r_c, 4), 0.05, ["horowitz2014", "cacti", "dally2023", "deepscale2021"],
                      "three sources. (a) Horowitz 32-bit read of an 8 KB SRAM 5 pJ at 45 nm = 0.156 pJ/bit, scaled from 45 nm "
                      "(/5.727) = %.4f. (b) CACTI 22 nm 8 KB, 32-bit read 1.324 pJ = 0.0414 pJ/bit, scaled from 22 nm (/2.727) = %.4f. "
                      "(c) Dally 2023 'small RAM ~50 fJ/bit' = 0.05, node not stated. Value is (a); range is (b) to (c)." % (sm_r_h, sm_r_c),
                      "macro-level read (array, sense amps, decoder)",
                      "Scaling SRAM energy with the logic factor ignores that bit-cell supply voltage scales more slowly."),
            "5": cell(0.05, 0.05, 0.05, ["dally2023"], "published, node not stated; copied, not scaled.", "published, node unstated",
                      "Other sources need DeepScaleTool, which stops at 7 nm."),
            "3": cell(0.05, 0.05, 0.05, ["dally2023"], "published, node not stated; copied, not scaled.", "published, node unstated",
                      "Other sources need DeepScaleTool, which stops at 7 nm.")}})
    v = scale(cacti[8192][1] / 32, 22)
    rows.append({
        "id": "sram_small_write_bit", "label": "SRAM write, small macro (8 KB), per bit", "unit": "pJ per bit",
        "node_independent": False,
        "cells": {
            "7": cell(round(v, 4), round(v * 0.95, 4), round(v * 1.05, 4), ["cacti", "deepscale2021"],
                      "CACTI 22 nm 8 KB, 32-bit write 0.987 pJ = 0.0308 pJ/bit, scaled from 22 nm (/2.727). Only source for a write.",
                      "macro-level write", "Range is the tool's 10 to 7 nm error only."),
            "5": blank("No write-energy source other than CACTI; " + NO_SCALE),
            "3": blank("No write-energy source other than CACTI; " + NO_SCALE)}})
    lg_r_h = scale(50.0 / 32, 45)
    lg_r_c = scale(cacti[1048576][0] / 32, 22)
    rows.append({
        "id": "sram_large_read_bit", "label": "SRAM read, large macro (1 MB and up), per bit", "unit": "pJ per bit",
        "node_independent": False,
        "cells": {
            "7": cell(round(lg_r_h, 3), round(lg_r_c, 3), 0.495, ["horowitz2014", "cacti", "llmet2026", "deepscale2021"],
                      "(a) Dally Hot Chips 2023 'On-Chip SRAM, MB: 50 pJ/word', word taken as 32 bit = 1.56 pJ/bit at 45 nm (word width "
                      "is not stated on the slide: assumption), scaled from 45 nm (/5.727) = %.3f. (b) CACTI 22 nm 1 MB 32-bit read 12.70 pJ "
                      "= 0.397 pJ/bit, scaled (/2.727) = %.3f. (c) LLMET Table 2, 40 MB SRAM at 7 nm, 0.495 pJ/bit (modelled). "
                      "Value is (a); range is (b) to (c). CACTI 16 MB at 22 nm is 1.452 pJ/bit = 0.533 scaled." % (lg_r_h, lg_r_c),
                      "macro-level read, capacity 1 to 40 MB",
                      "Grows with capacity (wire length): LLMET 1 GB at 7 nm is 2.78 pJ/bit."),
            "5": blank("No large-SRAM figure found for 5 nm; " + NO_SCALE),
            "3": cell(0.917, 0.917, 2.42, ["llmet2026"],
                      "published (modelled): LLMET Table 2, 128 MB SRAM at 3 nm 0.917 pJ/bit; 1 GB at 3 nm 2.42 pJ/bit (high end). NeuroSim v1.4 "
                      "projection aligned with IRDS 2024.", "modelled projection, 128 MB to 1 GB",
                      "Capacity (128 MB) is larger than the 7 nm cell's (1 to 40 MB); not like for like.")}})
    v = scale(cacti[1048576][1] / 32, 22)
    rows.append({
        "id": "sram_large_write_bit", "label": "SRAM write, large macro (1 MB), per bit", "unit": "pJ per bit",
        "node_independent": False,
        "cells": {
            "7": cell(round(v, 3), round(v * 0.95, 3), round(v * 1.05, 3), ["cacti", "deepscale2021"],
                      "CACTI 22 nm 1 MB, 32-bit write 9.741 pJ = 0.304 pJ/bit, scaled from 22 nm (/2.727). Only source for a write.",
                      "macro-level write", "Range is the tool's 10 to 7 nm error only."),
            "5": blank("No write-energy source other than CACTI; " + NO_SCALE),
            "3": blank("No write-energy source other than CACTI; " + NO_SCALE)}})

    # --- DRAM, node independent ---------------------------------------------------------------------------
    def dram(row_id, label, value, low, high, srcs, method, basis, note=""):
        c = cell(value, low, high, srcs, method, basis, note)
        rows.append({"id": row_id, "label": label, "unit": "pJ per bit", "node_independent": True,
                     "cells": {"7": c, "5": c, "3": c},
                     "note": "Memory energy is set by the DRAM process and package, not by the logic node. The same cell is repeated in every column."})

    dram("hbm3_hbm3e_bit", "HBM3 / HBM3E access, per bit (DRAM read or write, with or without I/O as stated)", 4.2, 3.0, 5.74,
         ["ssdoff2025", "memexplorer2026", "llmet2026", "rpu2026", "oconnor2017"],
         "published, not scaled. Value: HBM3 4.2 pJ/bit (ssdoff2025, datasheets plus I/O). Low: 3.0 pJ/bit HBM3E read (memexplorer2026, "
         "'experiments'); a lower 3.44 pJ/bit HBM3e is quoted by rpu2026 and the 2023 reference it cites. High: 5.74 pJ/bit HBM3E (llmet2026, "
         "IO included; HBM2E 6.6). Older anchor: HBM2 3.97 pJ/bit (oconnor2017, activation 1.21 + data movement + I/O).",
         "published, mixed definitions (core only, or core plus I/O)",
         "Vendors give no absolute pJ/bit in datasheets (Micron, Samsung, SK hynix claim only relative gains, such as 10% for HBM3E over HBM3). "
         "These are third-party figures: 'obtained by experiments' in memexplorer2026 is not described further.")
    dram("lpddr5_bit", "LPDDR5 / LPDDR5X access, per bit", 5.0, 5.0, 6.6,
         ["memexplorer2026", "llmet2026"],
         "published, not scaled. Value: LPDDR5X 5 pJ/bit (Harris, NVIDIA 2023 slide, quoted in memexplorer2026; memexplorer2026 'experiments' "
         "read 5, write 6.5). High: 6.6 pJ/bit LPDDR5 (llmet2026, which sets it equal to HBM2E by assumption).",
         "published, third-party", "The LLMET figure is an assumption in that paper, not a measurement.")
    dram("ddr5_bit", "DDR5 access, per bit", 9.2, 9.2, 35.0,
         ["ssdoff2025", "memexplorer2026"],
         "published, not scaled. Low: 9.2 pJ/bit DDR5-7200 read (ssdoff2025: datasheet DRAM energy plus I/O). High: 35 pJ/bit "
         "(Harris, NVIDIA 2023 slide, quoted in memexplorer2026; the slide's scope, DRAM only or a DIMM system, was not checked).",
         "published, definitions differ", "The 4x spread is mostly a definition difference (device versus DIMM system), not a technology difference.")

    # --- wire ----------------------------------------------------------------------------------------------
    w = cell(0.1, 0.1, 0.1, ["dally2023", "rpu2026"],
             "published, not scaled: Dally 2023 'communication ~100 fJ/bit-mm on-chip' = 0.1 pJ/bit/mm (node not stated); rpu2026 uses "
             "0.1 pJ/bit/mm for bus wires on a modelled 2 nm projection and 0.2 pJ/bit/mm inside a DRAM die.",
             "published, node unstated", "Wire energy per mm falls slowly with node (wire capacitance per mm is near constant), which is why one "
             "figure is repeated.")
    rows.append({"id": "wire_bit_mm", "label": "on-chip wire, per bit per mm", "unit": "pJ per bit per mm", "node_independent": True,
                 "cells": {"7": w, "5": w, "3": w},
                 "note": "Same figure in every column: the sources give no node dependence."})

    anchors = [
        {"id": "rapid_hfp8_7nm", "node_nm": 7, "precision": "HFP8 (training)", "metric": "3.58 TFLOPS/W peak",
         "pj_per_mac_derived": round(2 / 3.58, 3), "source": "rapid_jssc2021", "method": "2 FLOP per MAC / (3.58e12 FLOP/J), in pJ"},
        {"id": "rapid_int4_7nm", "node_nm": 7, "precision": "INT4 (inference)", "metric": "16.9 TOPS/W peak",
         "pj_per_mac_derived": round(2 / 16.9, 3), "source": "rapid_jssc2021", "method": "2 op per MAC / (16.9e12 op/J), in pJ"},
        {"id": "nvidia_int4_5nm", "node_nm": 5, "precision": "INT4 (per-vector scaled)", "metric": "95.6 TOPS/W at 0.46 V",
         "pj_per_mac_derived": round(2 / 95.6, 4), "source": "keller2023", "method": "2 op per MAC / (95.6e12 op/J), in pJ; best-case voltage"},
        {"id": "tsmc_cim_3nm", "node_nm": 3, "precision": "INT12 x INT12 (compute-in-memory macro)", "metric": "32.5 TOPS/W",
         "pj_per_mac_derived": round(2 / 32.5, 4), "source": "tsmc_isscc2024",
         "method": "2 op per MAC / (32.5e12 op/J), in pJ; title figure only, definition of one op in that paper not checked"},
    ]
    return {
        "schema_version": 1,
        "title": "INV-05 energy per operation and per bit at 7, 5 and 3 nm (published figures, with scaling where stated)",
        "generated_by": "scripts/inv05_node_table.py",
        "units": "pJ (picojoules) per the row's unit",
        "nodes_nm": [7, 5, 3],
        "scaling_factors_deepscaletool_energy_vs_65nm": {str(k): x for k, x in sorted(DST.items(), reverse=True)},
        "scale_factors_used": {"45_to_7": round(F45_7, 4), "22_to_7": round(F22_7, 4)},
        "schema": {
            "rows[]": "id, label, unit, node_independent (true: same cell in every column), cells, optional note",
            "cells[node]": "value (central, pJ), low, high (range, pJ), source (keys into sources), method (how the number was obtained), "
                           "basis (what the number covers), note; or value null with 'reason' when no source exists",
            "reading": "Use value for a central estimate and low/high for sensitivity. For an ASIC at node N read rows[id].cells[str(N)]; if "
                       "value is null, the node is not covered and the reader must say so.",
        },
        "rows": rows,
        "chip_level_anchors": anchors,
        "sources": SOURCES,
    }


def fmt(c):
    if c["value"] is None:
        return "blank: " + c["reason"].split(";")[0].replace("DeepScaleTool has no factor beyond 7 nm (supported: 130 to 7 nm)", "no scaling beyond 7 nm")[:90]
    lo, hi = c["low"], c["high"]
    rng = "" if lo is None or hi is None else " (%g to %g)" % (lo, hi)
    return "%g%s" % (c["value"], rng)


def write():
    d = build()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "inv05_node_energy.json"), "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    filled = blank_n = 0
    for r in d["rows"]:
        for n in ("7", "5", "3"):
            if r["cells"][n]["value"] is None:
                blank_n += 1
            else:
                filled += 1
    lines = []
    lines.append("# INV-05 task 3: energy per operation and per bit at 7, 5 and 3 nm\n")
    lines.append("Published figures and scaled figures, each with its source and method. Nothing in this table was measured by this "
                 "repository. Machine-readable copy: `inv05_node_energy.json` (schema inside). Generated by "
                 "`scripts/inv05_node_table.py`.\n")
    lines.append("**Coverage: %d of %d cells filled (%d blank).** The scaling tool (DeepScaleTool) covers 130 nm down to 7 nm only, so "
                 "5 nm and 3 nm cells are filled only where a published figure exists; the others are blank on purpose.\n" % (filled, filled + blank_n, blank_n))
    lines.append("Units are pJ per operation or per bit as in the Unit column. Format: value (low to high).\n")
    lines.append("| Row | Unit | 7 nm | 5 nm | 3 nm | Basis |")
    lines.append("|---|---|---|---|---|---|")
    for r in d["rows"]:
        b = r["cells"]["7"]["basis"] or ""
        lines.append("| %s | %s | %s | %s | %s | %s |" % (r["label"], r["unit"], fmt(r["cells"]["7"]), fmt(r["cells"]["5"]), fmt(r["cells"]["3"]), b))
    lines.append("")
    lines.append("DRAM and wire rows repeat one cell in every column: the sources give no node dependence.\n")
    lines.append("## Chip-level published anchors (derived from TOPS/W, whole-chip peak)\n")
    lines.append("These are not datapath energies: they include the clock tree, on-chip memory and control, at peak utilisation and "
                 "often at the best voltage. They bound what a real chip delivers.\n")
    lines.append("| Node | Precision | Published | pJ per MAC (derived) | Method | Source |")
    lines.append("|---|---|---|---|---|---|")
    for a in d["chip_level_anchors"]:
        lines.append("| %d nm | %s | %s | %g | %s | %s |" % (a["node_nm"], a["precision"], a["metric"], a["pj_per_mac_derived"], a["method"], a["source"]))
    lines.append("")
    lines.append("## Cells in detail\n")
    for r in d["rows"]:
        lines.append("### %s\n" % r["label"])
        if r.get("note"):
            lines.append(r["note"] + "\n")
        for n in ("7", "5", "3"):
            c = r["cells"][n]
            if r["node_independent"] and n != "7":
                continue
            lab = "all nodes" if r["node_independent"] else "%s nm" % n
            if c["value"] is None:
                lines.append("- **%s**: blank. %s" % (lab, c["reason"]))
            else:
                lines.append("- **%s**: %s. Method: %s Basis: %s. Sources: %s.%s" % (
                    lab, fmt(c), c["method"], c["basis"], ", ".join(c["source"]), (" Note: " + c["note"]) if c["note"] else ""))
        lines.append("")
    lines.append("## Sources\n")
    for k, v in d["sources"].items():
        lines.append("- `%s`: %s" % (k, v))
    lines.append("")
    lines.append("## DeepScaleTool factors used\n")
    lines.append("Energy factors relative to 65 nm = 1, from the tool's `Energy()` macro: " +
                 ", ".join("%s nm %g" % (k, x) for k, x in sorted(DST.items(), reverse=True)) +
                 ". Value at the target = value at the source node / (factor(source) / factor(target)): 45 to 7 nm divides by %.3f, 22 to 7 nm by %.3f. "
                 "The tool's published accuracy (5%% in power for 10 to 7 nm) does not cover a 45 to 7 nm jump of eight nodes.\n" % (F45_7, F22_7))
    lines.append("## JSON schema (for the `sram-asic` preset and model/node_energy.py)\n")
    lines.append("`inv05_node_energy.json`: `rows[]` each with `id`, `label`, `unit`, `node_independent` and `cells`; `cells[\"7\"|\"5\"|\"3\"]` holds "
                 "`value` (central, pJ in the row's unit), `low` and `high` (range, pJ), `source` (keys into `sources`), `method`, `basis`, `note`; a cell with "
                 "`value: null` has a `reason` and must be reported as not covered, never filled from another node. `chip_level_anchors[]` are whole-chip "
                 "TOPS/W-derived figures kept apart from the datapath rows. `scale_factors_used` records the DeepScaleTool divisors. A flat per-node "
                 "extract for presets is `inv05_sram_asic_preset.json` (`python3 model/node_energy.py --export ...`); the adapter is `model/node_energy.py` "
                 "(no `node=` option was added to `engine_cost_model.py`, by planner instruction).\n")
    lines.append("## Limits\n")
    lines.append("- Horowitz's 45 nm numbers are 2014 datapath energies at 0.9 V; a 7 nm datapath today runs near 0.5 to 0.75 V, so scaling by the "
                 "tool's factor is a rough guide, not a prediction for any foundry's 7 nm.")
    lines.append("- CACTI is an analytical model; 22 nm is the smallest node this build accepts.")
    lines.append("- Several 'published' memory figures are third-party model inputs (arXiv 2025 to 2026), not vendor measurements; their definitions differ "
                 "(core only, with I/O, device or DIMM system) and the range in each cell is that spread.")
    lines.append("- INT8 and BF16 datapath figures are built by adding an 8-bit multiply and a 32-bit add (or the FP16 equivalents) from the 45 nm table; the "
                 "sum ignores pipeline registers and operand routing.")
    with open(os.path.join(OUT, "inv05_node_energy.md"), "w") as f:
        f.write("\n".join(lines))
    print("filled", filled, "blank", blank_n)


if __name__ == "__main__":
    write()
