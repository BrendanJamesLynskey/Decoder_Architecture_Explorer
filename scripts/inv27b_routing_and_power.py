#!/usr/bin/env python3
"""INV-27b: routing layer count for the memory ring, and core power delivery including load steps (refines INV-27).

A reasoned first estimate for the owner's board review, not a simulation. Reads INV-27's committed JSON (designs, package counts) and INV-26's chip
presets; every other figure is a constant below, numbered B1 onwards in `ASSUMPTIONS`. Writes `inv27b_routing_and_power.json`, `.md`,
`inv27b_escape_sketch.png` and `inv27b_stackups.png` into `results/investigation/`.

    python3 scripts/inv27b_routing_and_power.py
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
OUT_JSON = os.path.join(RES, "inv27b_routing_and_power.json")
OUT_MD = os.path.join(RES, "inv27b_routing_and_power.md")
OUT_ESC = os.path.join(RES, "inv27b_escape_sketch.png")
OUT_STK = os.path.join(RES, "inv27b_stackups.png")
MIL = 0.0254

# ---------------------------------------------------------------- sources (T = this study; S1 to S18 are INV-27's)
SOURCES = {
    "T1": "JEDEC JESD209-5 (LPDDR5 and LPDDR5X) and the Micron LPDDR5X datasheet (S1 in INV-27): per x16 channel DQ[15:0], DMI[1:0], WCK_t/c, RDQS_t/c, CK_t/c, CS, CA[6:0]; four channels in a x64 package. The datasheet fetch timed out in this session, so the per-channel pin names are from the standard as known to the author and the package total of 144 signal balls is INV-27's explorer figure (S17); check against the pin list",
    "T2": "JEDEC GDDR7 (JESD239), as reported: four independent 8-bit channels per x32 device, PAM3 signalling at 32 Gb/s on the data pins (https://anandtech.com/show/21287 and https://www.techspot.com/news/102150-jedec-finalizes-new-gddr7-graphics-memory-standard-promises.html). The pin-by-pin split of the 72 signal balls (A13) was not found in public text",
    "T3": "JEDEC DDR5 (JESD79-5), per 64-bit channel as two 32-bit sub-channels each with its own CA[13:0], CS and CK; x16 components have two DQS pairs (S3 is the Micron addenda for the component package)",
    "T4": "AI baseboard stack-up (NextPCB, general statement for HGX and OCP UBB baseboards): 24 to 30 layers, up to 40 for next-generation; thickness often 3.0 to 4.0 mm; back-drilling mandatory; HDI for connector escape; Df below 0.002: https://www.nextpcb.com/blog/ocp-oam-vs-nvidia-sxm-ai-gpu-pcb-design . The OCP OAM design specification v1.5 (module 102 x 165 mm) was located (https://opencompute.org/documents/ocp-accelerator-module-design-specification-v1p5-final-20220223-docx-1-pdf) but its stack-up text could not be read here, so no OAM module layer count or thickness is quoted",
    "T5": "PCI Express CEM card thickness: 1.57 mm (0.062 in) nominal board, taken as the brief's limit; no layer count is stated in the specification, the 12 to 16 layers are the brief's figure",
    "T6": "Vicor, 48 V factorized power for AI processors (S7 and https://vicorpower.com/documents/articles/PSD_Vicor_May_2024.pdf): idle-to-full-load steps up to about 2,000 A per microsecond; load transient response under 100 ns (vendor claim, not independent); 417 A at the load after the current multiplier; 200 micro-ohm path assumed, 35 W",
    "T7": "Intel voltage-regulator design guidance (VRD 11.0 power delivery guide, https://www.intel.com/content/dam/doc/design-guide/voltage-regulator-down-11-0-processor-power-delivery-guide.pdf): decoupling impedance kept below the load-line target up to a break frequency (2 MHz in that guide); load-line (adaptive voltage positioning) is the standard way to spend the tolerance band. The VR13 numbers were not found in public text",
    "T8": "TI application note on output-capacitance selection (https://ti.com/lit/SLVAF22) and Infineon load-line note (https://www.infineon.com/assets/row/public/documents/24/42/infineon-dcdc-fpga-load-line-applicationnotes-en.pdf): a load step slower than the inductor current slew leaves the output nearly undisturbed; the load-line reduces output deviation on a step",
}

# ---------------------------------------------------------------- assumptions (numbered for the owner)
ASSUMPTIONS = [
    ("B1", "BGA breakout under the SoC: 0.8 mm pitch, 0.4 mm via land with 0.2 mm drill, so a 0.4 mm channel between lands; 3/3 mil (0.076 mm) fits 2 traces per channel, 4/4 mil fits 1 (computed from the channel width)", "geometry, judgement", "At 4/4 mil the SoC breakout needs about twice the layers; with via-in-pad microvias about 4 traces per channel"),
    ("B2", "Stripline routing outside the BGA: 4 mil trace, 4 mil to the nearest plane (h); edge-to-edge spacing 2 x h for LPDDR5X (8.5 to 9.6 Gb/s) and DDR5 (6.4 Gb/s), 3 x h for GDDR7 (32 Gb/s PAM3); average pitch 0.305 mm and 0.406 mm", "judgement; vendor guides (S8) give numeric rules the owner will know better", "Tighter spacing (1.5 x h) cuts memory-side layers by a quarter; wider (3 x h) adds about one layer"),
    ("B3", "Each package or module is reached by the signal width of its footprint plus the 1 mm gap (15 mm for a 14 mm LPDDR5X package); all of its signals arrive from the SoC side", "geometry, judgement", "Signals entering from the package sides through the gaps would remove up to one layer"),
    ("B4", "Margin of 20% on every escape count for spare tracks, layer changes, vias and test points", "judgement", "Zero margin removes one layer at 55 and 70 mm"),
    ("B5", "Signals per x64 LPDDR5X package: 128 from the pin list (DQ 64, DMI 8, WCK 8, RDQS 8, CK 8, CA 28, CS 4) plus 16 control and spare balls = 144 (INV-27 explorer figure); GDDR7 72 per device with DQ 32; DDR5 120 per 64-bit channel (DQ 64, DQS 16, CA 28, CS 2, CK 4, control 6); LPCAMM2 256 per 128-bit module (8 channels of 32)", "T1, T2, T3, S17", "The control balls are 11% of the LPDDR5X count; the GDDR7 split is not verified"),
    ("B6", "Ground balls and vias 1 to 1 with memory signals (INV-27 A8); one ground stitching via within 1 mm of every 4 signal vias at layer changes", "A8, judgement", "Fewer ground balls make the SoC package smaller but raise crosstalk and via inductance"),
    ("B7", "Escape layers are shared by all four sides, so the layer count is the worst side's, not the sum", "geometry", "If two sides share a corner field the count rises by one"),
    ("B8", "Layer arrangement: signal layers in pairs between ground planes (orthogonal routing, GND-S-S-GND); ground planes = signal layers / 2 + 1 (rounded up); one split plane for the memory rails (VDD2H, VDD2L, VDDQ); other IO (host and scale-up links, about 1,000 balls) takes 4 signal layers kept separate from the memory layers", "judgement", "Sharing layers between memory and the 4 other-IO layers saves up to 4 signal and 2 ground layers"),
    ("B9", "Layer build-up (finished thickness): signal layer 0.5 oz copper plus 0.100 mm dielectric = 0.118 mm; ground plane 1 oz plus 0.100 mm = 0.135 mm; power plane 2 oz plus 0.100 mm = 0.170 mm; outer finish 0.05 mm", "judgement; the owner's fabricator will know the real numbers", "Thinner dielectrics (0.075 mm) cut the thickness by about 15% but the 4 mil stripline height in B2 would change"),
    ("B10", "Plated through-via drill 0.2 mm: standard fabrication up to 12:1 aspect ratio, advanced up to 16:1; above that, sequential lamination (sub-composites with blind and buried vias) is needed", "judgement", "A 0.25 mm drill buys 25% more thickness but removes a trace from each BGA channel"),
    ("B11", "Core-rail planes: 2 oz copper, 85 C resistivity 2.16e-8 Ω m (sheet resistance 0.31 mΩ per square per layer), 0.5 squares from the VRM to the package for a lateral design, 0.05 squares for vertical delivery; DC drop budget 10 mV (1.3% of 0.75 V) at the board limit", "physics; squares and budget judgement", "1 oz copper doubles the lateral layers; a VRM moved nearer the package (0.3 squares) cuts them by 40%"),
    ("B12", "Vertical 48 V delivery needs 2 core-rail layers (current multiplier under the package) and 1 layer for the 48 V feed", "S7, judgement", "A thick copper insert or busbar could replace layers"),
    ("B13", "Core rail 0.75 V +-3% at the die (INV-27 A9 value; tolerance band assumed, no source); of the 45 mV peak-to-peak window, 9 mV goes to DC accuracy, ripple and ageing, and the remaining 36 mV is split equally between the load-line and the dynamic excursion: 18 mV each", "T7, judgement", "A flat (no load-line) regulator has 13.5 mV each way: capacitance needs rise 1.3 times"),
    ("B14", "Peak core current is 1.3 x the board limit's core current for under 1 ms (a power-excursion allowance); a parked-KV tile state draws 5% of the limit current; clocked idle is INV-26's idle power over the rail voltage", "judgement", "Peak 1.5 x raises every current, phase and capacitance figure by 15%"),
    ("B15", "VRM classes: (A) 12 V multiphase buck, 150 nH per phase, 150 kHz loop crossover; (B) the same with a trans-inductor or coupled-inductor arrangement, 30 nH effective in a transient, 500 kHz crossover; (C) 48 V fixed-ratio current multiplier under the package, treated with the vendor's 100 ns response (T6) and a 1,000 A per microsecond slew; the regulating stage upstream is not modelled", "T6, T8, judgement; inductance and bandwidth are controller and layout choices", "The release figures scale with the inductance: halving it halves the staged-release time"),
    ("B16", "Load-step model: the load ramps linearly over a stated time; the regulator reacts after 1/(2 pi f_c) and then follows the inductor slew; the deficit charge is covered by decoupling at the allowed excursion; first-order, not a circuit simulation", "T8, judgement", "A time-domain simulation with real inductors and caps will move every capacitance figure by tens of percent"),
    ("B17", "On-die and package decoupling: 3 nF per mm2 of die (about 1 µF for 350 mm2) on die; 20 pH loop inductance from the ceramic bank to the die; ceramics 10 µF effective at 0.75 V per 0603 part with 0.5 nH mounted inductance; polymer 330 µF at 80% effective with 3 mΩ ESR", "judgement", "These set the part counts only; the capacitance needed comes from the step, not these"),
    ("B18", "Decoupling provided as the design allowance: 25 µF per ampere of limit current (10.7 mF at 426 A); the staged-ramp times in the gating section are computed against this allowance", "judgement", "More capacitance shortens the staged ramp in proportion"),
    ("B19", "Conversion efficiency at full load: 12 V multiphase 90% (INV-27 A10); 48 V to 12 V intermediate 97% then 12 V buck 90% = 87.3%; 48 V factorized single path 93%", "A10, T6, judgement", "Each percentage point is about 3 W at 300 W and 10 W at 1,000 W"),
    ("B20", "Sustained decode alternates compute-bound and memory-bound phases at layer granularity (32 layers for 8B, 80 for 70B, two phases a layer) and swings about 30% of the core current; lock-step tile operations of 1 to 10 microseconds are the finest granularity", "judgement", "The resonance question is raised only if the finest granularity falls between 100 kHz and 2 MHz"),
    ("B21", "Wake from a rail-off state is a regulator soft-start of 1 ms; wake from a parked tile state is limited by the staged ramp, not the regulator", "judgement", "A slow soft-start (5 ms) is still 0.2% of a 2 s first-token target"),
    ("B22", "CEM minimum build: other IO shares the memory layers (0 extra signal layers), thin dielectric 0.075 mm (signal layer 0.093 mm, ground 0.110 mm, power 0.145 mm), vertical 48 V delivery with 3 core layers and one split plane; fits if the thickness is 1.57 mm or less", "T5, judgement", "If the card may use heavy copper inserts or a thicker board by waiver the limit moves; this is the most favourable CEM case"),
]

# ---------------------------------------------------------------- constants
PIN_LIST = {
    "LPDDR5X x64 package": dict(DQ=64, DMI=8, WCK=8, RDQS=8, CK=8, CA=28, CS=4, control=16, pitch_mm=0.65, ball_note="441-ball 14 x 14 mm, 21 x 21 matrix: 0.65 mm pitch derived from the outline, not stated by the source"),
    "GDDR7 x32 device": dict(DQ=32, other=40, ball_note="266-ball; 4 channels of 8 DQ"),
    "DDR5 64-bit channel (4 x16 components)": dict(DQ=64, DQS=16, CA=28, CS=2, CK=4, control=6),
    "LPCAMM2 module (128-bit)": dict(total=256),
}
H = 4 * MIL          # stripline height to nearest plane, mm
W = 4 * MIL
CH_BGA = 0.8 - 0.4   # channel between lands, mm
MARGIN = 1.2
DRILL, AR_STD, AR_ADV = 0.2, 12.0, 16.0
T_SIG, T_GND, T_PWR, T_OUT = 0.118, 0.135, 0.170, 0.05
OTHER_SIG_LAYERS = 4
RHO_85 = 2.16e-8
T_CU2 = 70e-6
R_SQ = RHO_85 / T_CU2
DROP_V = 0.010
SQ_LAT, SQ_VERT = 0.5, 0.05
CEM_MM = 1.57
CORE_V, TOL = 0.75, 0.03
TOB = 2 * TOL * CORE_V                     # 45 mV peak to peak
DYN_V = (TOB - 0.009) / 2                  # 18 mV dynamic, 18 mV load-line
PEAK_X, PARK_FRAC = 1.3, 0.05
C_PER_A = 25e-6
VRM = {"A": dict(name="12 V multiphase buck", L=150e-9, fc=150e3, vin=12.0),
       "B": dict(name="12 V buck, trans-inductor (fast)", L=30e-9, fc=500e3, vin=12.0),
       "C": dict(name="48 V current multiplier, vertical", L=None, fc=1.6e6, vin=48.0, slew=1000e6)}
EFF = {"A": 0.90, "B": 0.90, "C": 0.93, "48to12": 0.97 * 0.90}
CAP_POLY = dict(c=330e-6 * 0.8, esr=3e-3)
CAP_MLCC = dict(c=10e-6, esl=0.5e-9)
DIE_NF_MM2 = 3.0
L_PKG = 20e-12


def trk(pitch_ch, w_mil, s_mil, pad=0.4):
    """Traces that fit between two lands on a given pitch."""
    ch = pitch_ch - pad
    return max(0, int((ch - s_mil * MIL) // ((w_mil + s_mil) * MIL)))


def t_bga(kind):
    return {"3/3": trk(0.8, 3, 3), "4/4": trk(0.8, 4, 4), "hdi": 4}[kind]


# ---------------------------------------------------------------- routing
def pitch(k):
    return W + k * H


# option: name, interface, soc mm, packages (n), sides used, per-side max, signals per unit, k spacing, unit edge mm
def options():
    LP, GD, DD, CM = 144, 72, 120, 256
    o = []

    def add(name, iface, soc, n, sides, per_side, sig, k, edge, note=""):
        o.append(dict(name=name, iface=iface, soc_mm=soc, units=n, sides=sides, per_side=per_side, sig=sig, k=k, edge_mm=edge, note=note))
    add("LPDDR5X, 5 packages at 45 mm", "LPDDR5X", 45, 5, 3, 2, LP, 2, 15.0)
    add("LPDDR5X, 9 packages at 55 mm", "LPDDR5X", 55, 9, 3, 3, LP, 2, 15.0)
    add("LPDDR5X, 12 packages at 70 mm", "LPDDR5X", 70, 12, 3, 4, LP, 2, 15.0)
    add("LPDDR5X, 16 packages at 70 mm", "LPDDR5X", 70, 16, 4, 4, LP, 2, 15.0)
    add("DDR5 memory-down, 12 channels at 70 mm", "DDR5", 70, 12, 4, 3, DD, 2, 20.0)
    add("GDDR7, 16 devices at 70 mm", "GDDR7", 70, 16, 4, 4, GD, 3, 13.0)
    add("LPCAMM2, 4 modules (any size, 70 mm shown)", "LPCAMM2", 70, 4, 4, 1, CM, 2, 78.0, "connector escape adds one layer (B8 note)")
    return o


def escape(opt, bga):
    side_sig = opt["per_side"] * opt["sig"]
    L = opt["soc_mm"] - 10.0
    chans = L / 0.8
    cap_bga = chans * t_bga(bga)
    soc_layers = side_sig * MARGIN / cap_bga
    per_layer_unit = opt["edge_mm"] / pitch(opt["k"])
    unit_layers = opt["sig"] * MARGIN / per_layer_unit
    # a module or package may be fed from the SoC side only: unit layers apply per unit
    n = math.ceil(round(max(soc_layers, unit_layers), 6))
    if opt["iface"] == "LPCAMM2":
        n += 1
    bind = "SoC breakout" if soc_layers >= unit_layers else "reach to the memory footprint"
    return dict(bga=bga, side_signals=side_sig, bga_traces_per_layer=round(cap_bga), soc_layers=round(soc_layers, 2), unit_traces_per_layer=round(per_layer_unit, 1),
                unit_layers=round(unit_layers, 2), memory_layers=n, binding=bind)


def power_layers(i_a, vertical):
    if vertical:
        return 3
    return math.ceil(round(i_a * R_SQ * SQ_LAT / DROP_V, 6))


def stackup(mem_layers, power_layers_n):
    sig = mem_layers + OTHER_SIG_LAYERS
    gnd = math.ceil(sig / 2) + 1
    pwr = power_layers_n + 1                        # core planes plus the split memory-rail plane
    total = sig + gnd + pwr
    mm = sig * T_SIG + gnd * T_GND + pwr * T_PWR + T_OUT
    ar = mm / DRILL
    fab = "standard through-via" if ar <= AR_STD else ("advanced through-via or back-drill" if ar <= AR_ADV else "sequential lamination (blind and buried vias) or sub-composites")
    return dict(signal=sig, ground=gnd, power=pwr, total=total, thickness_mm=round(mm, 2), aspect=round(ar, 1), fab=fab, cem_fits=mm <= CEM_MM)


def cem_minimum(mem_layers):
    sig, pwr = mem_layers, 4
    gnd = math.ceil(sig / 2) + 1
    mm = sig * 0.093 + gnd * 0.110 + pwr * 0.145 + T_OUT
    return dict(layers=sig + gnd + pwr, thickness_mm=round(mm, 2), fits=mm <= CEM_MM)


def routing_tables(designs):
    d = {x["key"]: x for x in designs}
    # core current used for the power layers: the lowest-power design that goes with the memory option
    core = {"LPDDR5X": d["lp8"]["core_current_a"], "DDR5": d["lp8"]["core_current_a"], "GDDR7": d["hbm-4"]["core_current_a"], "LPCAMM2": d["lp4"]["core_current_a"]}
    rows = []
    for opt in options():
        r = dict(opt)
        r["escape"] = {k: escape(opt, k) for k in ("4/4", "3/3", "hdi")}
        r["core_current_a"] = core[opt["iface"]]
        r["power_layers_lateral"] = power_layers(core[opt["iface"]], False)
        r["stack"] = {}
        for k in ("4/4", "3/3", "hdi"):
            r["stack"][k + " lateral 12 V"] = stackup(r["escape"][k]["memory_layers"], r["power_layers_lateral"])
            r["stack"][k + " vertical 48 V"] = stackup(r["escape"][k]["memory_layers"], power_layers(0, True))
        r["cem_minimum"] = {k: cem_minimum(r["escape"][k]["memory_layers"]) for k in ("3/3", "hdi")}
        tot = opt["units"] * opt["sig"]
        r["signals_total"] = tot
        r["ground_balls_total"] = tot
        rows.append(r)
    return rows


def ring2(gap_mm_list=(1.0, 3.0, 6.0, 10.0), n_ring1=4, sig=144, k=2, n_ring2=4):
    """Layers a second ring needs to cross the first ring's gaps on one side (B2, B4)."""
    out = []
    for g in gap_mm_list:
        per_layer = (n_ring1 + 1) * g / pitch(k)
        out.append(dict(gap_mm=g, traces_per_layer=round(per_layer, 1), layers=math.ceil(n_ring2 * sig * MARGIN / per_layer)))
    return out


# ---------------------------------------------------------------- power transients
def q_deficit(dI, t_r, t_d, s):
    """Deficit charge (C): load ramps dI over t_r; regulator reacts after t_d and then slews at s A/s (B16)."""
    r = dI / t_r
    if r <= s:
        return r * t_d * t_d                      # the regulator keeps up: a constant lag of t_d on the ramp
    return max(dI * (t_d - t_r / 2.0) + dI * dI / (2.0 * s), 0.0)   # the regulator is slew-limited


def staged_time(dI, t_d, s, c_have, dv=DYN_V):
    """Shortest ramp time (s) that keeps the excursion within dv with c_have farads."""
    lo, hi = 1e-9, 1.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if q_deficit(dI, mid, t_d, s) <= c_have * dv:
            hi = mid
        else:
            lo = mid
    return hi


def slews(cls, n):
    v = VRM[cls]
    if cls == "C":
        return v["slew"], v["slew"]
    return n * (v["vin"] - CORE_V) / v["L"], n * CORE_V / v["L"]


def power_rows(designs, chips):
    out = []
    names = {"hbm-4": "hbm-4", "lp4": "lp4", "lp8": "lp8"}
    for d in designs:
        if d["key"] == "h100":
            continue
        k = d["key"]
        i_lim = d["core_current_a"]
        i_pk = PEAK_X * i_lim
        i_park = PARK_FRAC * i_lim
        idle_w = chips[names[k]]["idle_w"] if k in names else (53.0 if k == "speed" else 0.15 * d["board_limit_w"])
        i_idle = idle_w / CORE_V
        avg = d["avg"].get("8b", {}).get("avg_w")
        i_avg = avg * (d["core_rail_w"] / d["board_limit_w"]) / CORE_V if avg else None
        n = d["vrm_phases"]
        dI_wake = i_pk - i_park
        dI_idle = i_pk - i_idle
        z = DYN_V / dI_wake
        c_have = C_PER_A * i_lim
        bus = "48 V" if i_lim > 600 else "12 V"
        row = dict(key=k, name=d["name"], board_limit_w=d["board_limit_w"], core_current_avg_a=None if i_avg is None else round(i_avg), core_current_limit_a=round(i_lim),
                   core_current_peak_a=round(i_pk), rail_v=CORE_V, tol_pct=TOL * 100, phases=n, vertical_pairs=math.ceil(i_pk / 650.0), input_bus_recommended=bus,
                   dI_wake_a=round(dI_wake), dI_from_clocked_idle_a=round(dI_idle), z_target_uohm=round(z * 1e6, 1), c_have_mf=round(c_have * 1e3, 1),
                   input_current_12v_a=round(d["board_limit_w"] / EFF["A"] / 12.0), input_current_48v_a=round(d["board_limit_w"] / EFF["C"] / 48.0),
                   loss_w={"12 V buck": round(d["core_rail_w"] * (1 / EFF["A"] - 1)), "48 V to 12 V to 0.75 V": round(d["core_rail_w"] * (1 / EFF["48to12"] - 1)),
                           "48 V factorized": round(d["core_rail_w"] * (1 / EFF["C"] - 1))},
                   scen={})
        for cls in ("A", "B", "C"):
            v = VRM[cls]
            t_d = 1 / (2 * math.pi * v["fc"])
            nn = n if cls != "C" else max(1, row["vertical_pairs"])
            s_up, s_dn = slews(cls, n) if cls != "C" else (v["slew"], v["slew"])
            c = {}
            for label, dI, t_r, s in (("wake 1 µs (parked to peak)", dI_wake, 1e-6, s_up), ("wake 10 µs", dI_wake, 10e-6, s_up),
                                      ("clock enable 0.1 µs (clocked idle to peak)", dI_idle, 0.1e-6, s_up), ("release 0.1 µs (peak to parked)", dI_wake, 0.1e-6, s_dn),
                                      ("release 1 µs", dI_wake, 1e-6, s_dn)):
                q = q_deficit(dI, t_r, t_d, s)
                c[label] = dict(dI_a=round(dI), t_ramp_us=t_r * 1e6, di_dt_a_us=round(dI / t_r / 1e6), q_mc=round(q * 1e3, 3), c_needed_mf=round(q / DYN_V * 1e3, 1),
                                droop_mv_at_allowance=round(q / c_have * 1e3, 1), meets_allowance=bool(q <= c_have * DYN_V))
            c["staged_wake_us"] = round(staged_time(dI_wake, t_d, s_up, c_have) * 1e6, 1)
            c["staged_release_us"] = round(staged_time(dI_wake, t_d, s_dn, c_have) * 1e6, 1)
            c["slew_up_a_us"] = round(s_up / 1e6)
            c["slew_down_a_us"] = round(s_dn / 1e6)
            c["t_d_us"] = round(t_d * 1e6, 2)
            row["scen"][cls] = c
        # decoupling part counts for the flat band (ESR and ESL against the target)
        row["n_poly"] = math.ceil(CAP_POLY["esr"] / z)
        row["c_poly_mf"] = round(row["n_poly"] * CAP_POLY["c"] * 1e3, 1)
        f_hi = 2e6
        row["n_mlcc_2mhz"] = math.ceil(CAP_MLCC["esl"] / (z / (2 * math.pi * f_hi)))
        row["die_decap_uf"] = round(d["die_mm2"] * DIE_NF_MM2 / 1000.0, 2)
        row["f_vrm_lc_khz"] = round(1 / (2 * math.pi * math.sqrt(VRM["A"]["L"] / n * c_have)) / 1e3, 1)
        row["f_bulk_ceramic_mhz"] = round(1 / (2 * math.pi * math.sqrt(L_PKG * 0.1 * c_have)) / 1e6, 2)
        a = row["scen"]["A"]
        # binding item
        if a["release 0.1 µs (peak to parked)"]["c_needed_mf"] > 10 * row["c_have_mf"]:
            bind = "release slew of the 12 V buck (staged release needed)"
        elif a["wake 1 µs (parked to peak)"]["c_needed_mf"] > row["c_have_mf"]:
            bind = "capacitance for the 1 µs wake"
        else:
            bind = "phase area"
        row["binding"] = bind
        # periodic loads
        row["periodic"] = {}
        for model, layers in (("8B", 32), ("70B", 80)):
            for tok_ms in (30.0,):
                f = 2 * layers / (tok_ms * 1e-3)
                row["periodic"][model] = dict(layer_phase_khz=round(f / 1e3, 2), swing_a=round(0.3 * dI_wake), z_at_f_note="inside the loop bandwidth of every class")
        out.append(row)
    return out


def gating_rows(prow):
    """Cost in latency of a staged wake and release against the 30 ms per-token and 2 s first-token targets (B21)."""
    out = []
    for r in prow:
        a = r["scen"]["A"]
        b = r["scen"]["B"]
        wake, rel = a["staged_wake_us"], a["staged_release_us"]
        wake_b, rel_b = b["staged_wake_us"], b["staged_release_us"]
        out.append(dict(key=r["key"], name=r["name"], dI_a=r["dI_wake_a"], staged_wake_us=wake, staged_release_us=rel, staged_wake_fast_us=wake_b, staged_release_fast_us=rel_b,
                        cost_pct_of_token=round(100 * (wake + rel) * 1e-6 / 30e-3, 3), cost_pct_of_first_token=round(100 * (wake + rel) * 1e-6 / 2.0, 5),
                        soft_start_ms=1.0, soft_start_pct_of_first_token=round(100 * 1e-3 / 2.0, 3)))
    return out


# ---------------------------------------------------------------- build
def build():
    p27 = json.load(open(os.path.join(RES, "inv27_physical_feasibility.json")))
    c26 = json.load(open(os.path.join(RES, "inv26_memory_without_hbm.json")))
    designs = p27["designs"]
    rt = routing_tables(designs)
    pw = power_rows(designs, c26["chips"])
    gt = gating_rows(pw)
    sens = []
    lp8 = [r for r in pw if r["key"] == "lp8"][0]
    for cpa in (10e-6, 25e-6, 50e-6):
        for cls in ("A", "B"):
            v = VRM[cls]
            t_d = 1 / (2 * math.pi * v["fc"])
            s_up, s_dn = slews(cls, lp8["phases"])
            ch = cpa * lp8["core_current_limit_a"]
            sens.append(dict(uf_per_a=cpa * 1e6, cls=cls, c_mf=round(ch * 1e3, 1), wake_us=round(staged_time(lp8["dI_wake_a"], t_d, s_up, ch) * 1e6, 2), release_us=round(staged_time(lp8["dI_wake_a"], t_d, s_dn, ch) * 1e6, 2)))
    return dict(schema="inv27b/1", rung="judgement on top of R4 inputs", title="INV-27b: routing layers and core power delivery", sources=SOURCES,
                assumptions=[dict(id=a, text=t, basis=b, if_wrong=w) for a, t, b, w in ASSUMPTIONS], pin_list=PIN_LIST,
                routing=rt, ring2=ring2(), power=pw, gating=gt, staged_sensitivity=sens, constants=dict(tob_mv=TOB * 1e3, dyn_mv=round(DYN_V * 1e3, 1), core_v=CORE_V, r_sq_mohm=round(R_SQ * 1e3, 3),
                                                                                  cem_mm=CEM_MM, peak_x=PEAK_X, park_frac=PARK_FRAC))


# ---------------------------------------------------------------- write-up
def x(v, d=1):
    return f"{v:,.{d}f}"


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def best(opt, key="3/3 lateral 12 V"):
    return opt["stack"][key]


def write(res):
    L = []
    a = L.append
    rt, pw, gt = res["routing"], res["power"], res["gating"]
    by = {r["name"]: r for r in rt}
    pk = {r["key"]: r for r in pw}
    a("# INV-27b: routing layers for the memory ring, and core power delivery with load steps (refines INV-27)\n")
    a("Generated by `scripts/inv27b_routing_and_power.py` into `inv27b_routing_and_power.json`, `inv27b_routing_and_power.md`, `inv27b_escape_sketch.png` and `inv27b_stackups.png`. "
      "**A reasoned first estimate for the owner's board review, not a measurement and not a simulation**: no simulator was run; board limits and package counts come from INV-27 and INV-26, "
      "pin counts and board statements are public values (T1 to T8, plus INV-27's S1 to S18), and everything else is an assumption numbered B1 to B21 at the end so the owner can reply by number. Rung: judgement on top of R4 inputs. "
      "Both estimates are first-order models: the routing model counts signals against trace capacity, the power model is a deficit-charge balance, and neither replaces a stack-up tool or a PDN simulation.\n")
    a("## Answers\n")
    lp16, lp12, lp9, lp5 = (by[f"LPDDR5X, {n}"] for n in ("16 packages at 70 mm", "12 packages at 70 mm", "9 packages at 55 mm", "5 packages at 45 mm"))
    gd, dd, cm = by["GDDR7, 16 devices at 70 mm"], by["DDR5 memory-down, 12 channels at 70 mm"], by["LPCAMM2, 4 modules (any size, 70 mm shown)"]

    def stk(o, k):
        s = o["stack"][k]
        return f"{s['total']} layers ({s['signal']} signal, {s['ground']} ground, {s['power']} power), {s['thickness_mm']} mm"
    r2 = res["ring2"]
    cem_lo = min(r["cem_minimum"]["3/3"]["thickness_mm"] for r in rt)
    cem_hi = max(r["cem_minimum"]["3/3"]["thickness_mm"] for r in rt)
    lay_lo = min(r["cem_minimum"]["3/3"]["layers"] for r in rt)
    lay_hi = max(r["cem_minimum"]["3/3"]["layers"] for r in rt)
    cem_txt = f"{lay_lo} to {lay_hi} layers and {cem_lo} to {cem_hi} mm for every option"
    a("### Can the routing be done in a sensible number of layers?\n")
    a(f"**Yes, outside the CEM card, for every option INV-27 found practical; layer count does not change the package counts there.** The memory-ring signals need {lp16['escape']['3/3']['memory_layers']} stripline layers for 16 LPDDR5X packages at 70 mm "
      f"({lp16['escape']['3/3']['side_signals']} signals on the busiest side, 3/3 mil breakout, B1), {lp9['escape']['3/3']['memory_layers']} for 9 at 55 mm and {lp5['escape']['3/3']['memory_layers']} for 5 at 45 mm; GDDR7 with 16 devices needs {gd['escape']['3/3']['memory_layers']}, "
      f"DDR5 memory-down with 12 channels {dd['escape']['3/3']['memory_layers']} and four LPCAMM2 modules {cm['escape']['3/3']['memory_layers']}. With the other IO, the ground planes and the core rail the whole board is "
      f"{stk(lp16, '3/3 lateral 12 V')} for the 16-package ring with 12 V lateral delivery, and {stk(lp16, '3/3 vertical 48 V')} with vertical 48 V delivery. "
      "The owner's point holds: the board is thick but not exotic. The limits that bind are the via aspect ratio (a 0.2 mm drill through more than about 3 mm needs sequential lamination, B10) and, for the CEM card, the 1.57 mm thickness (T5), "
      f"which the ordinary builds (B8, B9) exceed by 40% to 110%. The most favourable CEM build (B22: other IO sharing the memory layers, 0.075 mm dielectrics, vertical power) reaches {cem_txt}, so on paper layer count alone does not stop a CEM card carrying the memory ring, with no thickness margin and with the 12 to 16 layers the brief expects. The routing is limited by trace capacity at the memory footprint as much as by the SoC breakout: HDI shortens the breakout but changes the count by at most one layer, because the reach to each package (B2, B3) is what the layers carry. "
      f"A second ring of packages is the one thing that layers cannot buy: crossing the first ring's 1 mm gaps would take about {r2[0]['layers']} layers; {r2[2]['layers']} layers needs gaps of {r2[2]['gap_mm']:.0f} mm and {r2[3]['layers']} layers {r2[3]['gap_mm']:.0f} mm, which costs ring-1 packages (table below). Judgement.\n")
    a("### What is the hardest power-delivery problem?\n")
    h = pk["hbm-4"]
    l8 = pk["lp8"]
    a(f"**The release, not the wake.** A 12 V buck rises at N x (12 - 0.75) / L but falls at N x 0.75 / L, 15 times slower. For the 8-channel LPDDR5X chip ({l8['phases']} phases) the regulator rises at {l8['scen']['A']['slew_up_a_us']} A/µs and falls at {l8['scen']['A']['slew_down_a_us']} A/µs; "
      f"an unstaged release of {l8['dI_wake_a']} A in 0.1 µs would need {l8['scen']['A']['release 0.1 µs (peak to parked)']['c_needed_mf']:,.0f} mF of decoupling for an {res['constants']['dyn_mv']:.0f} mV overshoot, against about {l8['c_have_mf']} mF that a board of this class holds (B18). "
      f"The wake of the same step in 1 µs needs {l8['scen']['A']['wake 1 µs (parked to peak)']['c_needed_mf']:,.0f} mF. So an unstaged all-tiles-at-once start or stop cannot be met by capacitance on a 12 V buck: the power manager must ramp the load, "
      f"and the ramp is {l8['scen']['A']['staged_wake_us']:.1f} µs for the wake and {l8['scen']['A']['staged_release_us']:.1f} µs for the release at class A (B15), {l8['scen']['B']['staged_wake_us']:.1f} and {l8['scen']['B']['staged_release_us']:.1f} µs with a trans-inductor regulator. "
      "That costs microseconds against a 30 ms token and a 2 s first token (table in the gating section). Next hardest: the core-rail copper. A lateral 12 V design needs "
      f"{lp16['power_layers_lateral']} two-ounce layers at {lp16['core_current_a']:.0f} A (B11), and the B200 class about {math.ceil(pk['b200']['core_current_limit_a'] * R_SQ * SQ_LAT / DROP_V)}; vertical 48 V delivery replaces them with 3.\n")
    a("### Does it change INV-26 or INV-27 conclusions, or the proposals?\n")
    a("**No conclusion is reversed; three are refined.** (1) INV-27's package counts stand: the edge and the SoC balls bind, not the layer count, outside the CEM form factor. On a CEM card the layer count fits only in the most favourable build (below); the card's board area, 1.57 mm and cooling, not covered here, are what bind there. "
      "(2) INV-27's 'about 8 copper layers' for the core rail is confirmed for a lateral design and removed by vertical delivery, which also frees the memory ring. "
      "(3) The proposals' 'power states that keep weights and parked KV' are kept, with a requirement added: tile wake and release are staged by the power manager at a stated ramp rate (A per microsecond), "
      f"and a rail-off state is reserved for tool waits of seconds: its 1 ms soft-start (B21) is {100 * 1e-3 / 30e-3:.1f}% of a 30 ms token but {100 * 1e-3 / 2.0:.2f}% of a 2 s first token. "
      f"The staged wake and release together cost {gt[2]['cost_pct_of_token']}% of a 30 ms token and {gt[2]['cost_pct_of_first_token']}% of a 2 s first token, once per wake. Judgement, first estimate.\n")
    a("## Signal counts (task 1)\n")
    a("Counts per package from the pin list (T1 to T3, B5). Differential pairs count two balls. Return and reference: every signal layer sits between ground planes (B8), ground balls and vias are 1 to 1 with signals (B6, INV-27 A8), and LPDDR5X and DDR5 data and command signals are ground-referenced.\n")
    pl = res["pin_list"]
    lpd = pl["LPDDR5X x64 package"]
    a(md_table(["interface", "DQ", "strobes (WCK, RDQS or DQS)", "CA", "CS", "CK", "DMI or other", "control and spare", "total signals"], [
        ["LPDDR5X x64 package (4 x16 channels)", lpd["DQ"], lpd["WCK"] + lpd["RDQS"], lpd["CA"], lpd["CS"], lpd["CK"], lpd["DMI"], lpd["control"], 144],
        ["GDDR7 x32 device (4 channels of 8)", 32, "in the 40 not itemised", "in the 40", "in the 40", "in the 40", "-", "40 (CA, clocks, error and control; split not verified)", 72],
        ["DDR5 64-bit channel (4 x16 components, 2 sub-channels)", 64, 16, 28, 2, 4, "-", 6, 120],
        ["LPCAMM2 module (128-bit, 8 x 32)", "256 total", "included", "included", "included", "included", "-", "connector pin count not verified", 256]]) + "\n")
    rows = []
    for r in rt:
        rows.append([r["name"], r["units"], r["signals_total"], r["per_side"] * r["sig"], r["ground_balls_total"]])
    a(md_table(["option", "units", "signals in total", "signals on the busiest side", "ground balls with them (1 to 1)"], rows) + "\n")
    a("## Escape and reach layers (task 1)\n")
    a(f"SoC breakout: 0.8 mm BGA, 0.4 mm lands: {t_bga('4/4')} trace per channel at 4/4 mil, {t_bga('3/3')} at 3/3 mil, 4 with via-in-pad microvias (B1). Capacity per layer at the SoC edge is the usable edge (package side less 10 mm) over 0.8 mm channels times traces per channel. "
      "Reach: stripline pitch 0.305 mm (LPDDR5X, DDR5) and 0.406 mm (GDDR7) (B2) across the footprint width plus gap (B3). A 20% margin (B4). Layers are the larger of the two, rounded up. The memory package's own 0.65 mm breakout is inside the reach figure: its 0.35 mm channel takes 1 trace at either 3/3 or 4/4 mil, and any-layer microvias are assumed at the package.\n")
    rows = []
    for r in rt:
        e = r["escape"]
        rows.append([r["name"], r["per_side"] * r["sig"], e["4/4"]["memory_layers"], e["3/3"]["memory_layers"], e["hdi"]["memory_layers"], e["3/3"]["soc_layers"], e["3/3"]["unit_layers"], e["3/3"]["binding"]])
    a(md_table(["option", "signals, busiest side", "layers, 4/4 mil", "layers, 3/3 mil", "layers, HDI", "SoC breakout need at 3/3 (layers)", "reach need (layers)", "binds at 3/3"], rows) + "\n")
    a("Second ring: layers a ring of 4 packages (576 signals on a side) needs to cross a first ring of 4 with gaps of g mm (B2, B4).\n")
    a(md_table(["ring-1 gap mm", "traces per layer through the gaps", "layers"], [[g["gap_mm"], g["traces_per_layer"], g["layers"]] for g in res["ring2"]]) + "\n")
    a("## Stack-ups (task 1)\n")
    a("Signal layers are the memory layers plus 4 for the other IO (B8); ground planes follow B8; power layers are the core-rail planes (B11 lateral, B12 vertical) plus one split memory-rail plane. Thickness uses B9; aspect ratio is thickness over the 0.2 mm drill (B10).\n")
    rows = []
    for r in rt:
        for k in ("3/3 lateral 12 V", "3/3 vertical 48 V", "hdi vertical 48 V"):
            s = r["stack"][k]
            rows.append([r["name"], k, s["signal"], s["ground"], s["power"], s["total"], s["thickness_mm"], s["aspect"], s["fab"], "yes" if s["cem_fits"] else "no"])
    a(md_table(["option", "build", "signal", "ground", "power", "layers", "thickness mm", "aspect 0.2 mm drill", "fabrication", "fits 1.57 mm CEM"], rows) + "\n")
    a("Most favourable CEM build (B22): other IO shares the memory layers, 0.075 mm dielectrics, vertical delivery.\n")
    a(md_table(["option", "layers (3/3 mil)", "thickness mm", "fits 1.57 mm", "layers (HDI)", "thickness mm (HDI)", "fits (HDI)"], [[r["name"], r["cem_minimum"]["3/3"]["layers"], r["cem_minimum"]["3/3"]["thickness_mm"], "yes" if r["cem_minimum"]["3/3"]["fits"] else "no", r["cem_minimum"]["hdi"]["layers"], r["cem_minimum"]["hdi"]["thickness_mm"], "yes" if r["cem_minimum"]["hdi"]["fits"] else "no"] for r in rt]) + "\n")
    a("### Comparison with other board classes\n")
    a(f"- **PCIe CEM card**: 1.57 mm (T5), 12 to 16 layers by the brief; with B9 a 1.57 mm board holds about {int(CEM_MM / ((T_SIG + T_GND) / 2))} layers. The CEM build table above says which, if any, memory option fits it: judgement.")
    a("- **OAM-style module**: the OCP OAM design specification v1.5 gives a module 102 x 165 mm (T4); its stack-up text could not be read here, so no thickness is quoted. Memory on an OAM module sits on the module under the 4 mm-class constraint of its connector: not assessed.")
    a("- **Custom or OCP-style server board (baseboard class)**: 24 to 30 layers, up to 40, 3 to 4 mm and more, back-drilled, HDI for connectors (T4, a general statement for AI baseboards). The lateral and vertical builds above sit in that range.\n")
    a("HDI and back-drilling: back-drilling is expected above about 2.4 mm to remove stubs on 9 to 32 Gb/s signals (T4 calls it mandatory for baseboards); any-layer HDI is not needed for the memory ring; sequential lamination is needed where the aspect ratio exceeds 16:1 (B10), which the thickest builds do.\n")
    a("![escape sketch](inv27b_escape_sketch.png)\n")
    a("![stack-ups](inv27b_stackups.png)\n")
    a("## Core power delivery (task 2)\n")
    c = res["constants"]
    a(f"Rail {c['core_v']} V +-{TOL * 100:.0f}% (B13): window {c['tob_mv']:.0f} mV, {c['dyn_mv']:.0f} mV for the dynamic excursion and {c['dyn_mv']:.0f} mV for the load-line. Peak current is {PEAK_X} x the limit current for under 1 ms (B14). "
      "Steady current at the average is INV-26's average power at capacity (8B interactive) scaled by the core share. Phases are INV-27's (70 A stages derated to 49 A).\n")
    rows = []
    for r in pw:
        rows.append([r["name"], r["core_current_avg_a"] if r["core_current_avg_a"] is not None else "n/a", r["core_current_limit_a"], r["core_current_peak_a"], f"{r['rail_v']} V +-{r['tol_pct']:.0f}%",
                     r["phases"], f"{r['input_current_12v_a']} A at 12 V; {r['input_current_48v_a']} A at 48 V", r["input_bus_recommended"]])
    a(md_table(["design", "average A", "at the board limit A", "peak A", "rail", "phases (12 V)", "input current", "input bus preferred (above 600 A core: 48 V)"], rows) + "\n")
    a("Efficiency and heat at the board limit (B19):\n")
    rows = [[r["name"], r["core_current_limit_a"] and round(r["board_limit_w"]), r["loss_w"]["12 V buck"], r["loss_w"]["48 V to 12 V to 0.75 V"], r["loss_w"]["48 V factorized"]] for r in pw]
    a(md_table(["design", "board limit W", "VRM loss W, 12 V buck (90%)", "VRM loss W, 48 V to 12 V to rail (87.3%)", "VRM loss W, 48 V factorized (93%)"], rows) + "\n")
    a("### Load steps and releases\n")
    a(f"Step sizes: wake from a parked tile state (5% of the limit current, B14) to peak; clock enable from clocked idle to peak; release peak to parked. Each cell: the step, di/dt, the deficit charge, the capacitance needed for {c['dyn_mv']:.0f} mV, and the excursion with the design allowance of 25 µF per ampere (B18). Regulator class A (12 V buck, 150 kHz); classes B and C follow in the second table.\n")
    rows = []
    for r in pw:
        for lab, sc in r["scen"]["A"].items():
            if isinstance(sc, dict):
                rows.append([r["name"], lab, sc["dI_a"], sc["di_dt_a_us"], sc["c_needed_mf"], r["c_have_mf"], sc["droop_mv_at_allowance"], "yes" if sc["meets_allowance"] else "no"])
    a(md_table(["design", "event", "step A", "di/dt A/µs", "capacitance needed mF", "allowance mF", "excursion mV at the allowance", "met"], rows) + "\n")
    a("Per design summary (task 2 table):\n")
    rows = []
    for r in pw:
        A = r["scen"]["A"]
        rows.append([r["name"], r["core_current_peak_a"], f"{r['rail_v']} V +-3%", r["phases"], r["input_bus_recommended"], r["dI_wake_a"], f"{r['dI_wake_a']} A in 1 µs = {A['wake 1 µs (parked to peak)']['di_dt_a_us']} A/µs",
                     f"{c['dyn_mv']:.0f} mV", r["z_target_uohm"], f"{A['wake 1 µs (parked to peak)']['c_needed_mf']:,.0f} mF at 1 µs wake; {r['n_poly']} polymer + {r['n_mlcc_2mhz']} ceramic parts; die {r['die_decap_uf']} µF", r["binding"]])
    a(md_table(["design", "peak A", "rail", "phases", "bus", "step A", "di/dt", "droop budget", "target impedance µΩ", "decoupling", "binding item"], rows) + "\n")
    a("Regulator classes at the staged ramps (the shortest ramp that holds the excursion with the allowance), slew rates, and regulator delay:\n")
    rows = []
    for r in pw:
        for cls in ("A", "B", "C"):
            s = r["scen"][cls]
            rows.append([r["name"], VRM[cls]["name"], s["slew_up_a_us"], s["slew_down_a_us"], s["t_d_us"], s["staged_wake_us"], s["staged_release_us"],
                         s["release 0.1 µs (peak to parked)"]["c_needed_mf"]])
    a(md_table(["design", "regulator", "rise A/µs", "fall A/µs", "delay µs", "staged wake µs", "staged release µs", "capacitance for an unstaged 0.1 µs release mF"], rows) + "\n")
    a("Class C is the vendor's claim (T6) with the regulating stage not modelled: its rows say what the multiplier alone allows, not a verified result. Judgement.\n")
    a("The staged times do not depend on the chip: capacitance (B18), slew and phase count all scale with the current. They depend on the capacitance per ampere and the inductance (8-channel LPDDR5X chip):\n")
    a(md_table(["decoupling µF per A", "regulator class", "capacitance mF", "staged wake µs", "staged release µs"], [[s["uf_per_a"], s["cls"], s["c_mf"], s["wake_us"], s["release_us"]] for s in res["staged_sensitivity"]]) + "\n")
    a("### Repeated steps\n")
    a("Steps repeat at the token rate of 10 to 50 ms (INV-25), 20 to 100 Hz. Each edge is an isolated step response that has decayed long before the next (the PDN rings for microseconds), so the repetition rate alone does not hit a resonance. "
      "Two other effects: (1) layer-granular alternation of compute-bound and memory-bound phases (B20) runs at the rates below, inside the regulator's bandwidth, where the load-line makes the output impedance resistive, so it is a design item for the loop compensation, not a resonance; "
      "(2) 20 to 100 Hz steps of hundreds of amperes drive ceramic-capacitor and inductor acoustic noise in the audible band (judgement, not quantified). "
      "A resonance would need the finest-grain lock-step tile operations (1 to 10 µs, 100 kHz to 1 MHz) to alternate in phase across the whole array: the VRM output LC and the ceramic-to-die anti-resonance sit at the frequencies in the table (B17), so staggering tile phases or current-slew limiting in hardware is the mitigation.\n")
    rows = [[r["name"], r["periodic"]["8B"]["layer_phase_khz"], r["periodic"]["70B"]["layer_phase_khz"], r["periodic"]["8B"]["swing_a"], r["f_vrm_lc_khz"], r["f_bulk_ceramic_mhz"]] for r in pw]
    a(md_table(["design", "8B phase rate kHz (32 layers, 30 ms)", "70B phase rate kHz (80 layers)", "swing A (30% of the wake step)", "regulator output LC with the allowance kHz", "ceramic-to-die anti-resonance MHz"], rows) + "\n")
    a("## Interaction with power gating (task 2)\n")
    a("The proposals keep weights and parked KV in memory and gate the logic through tool waits (INV-24). That makes the wake the full parked-to-peak step. Staged wake and release (tiles ramped in turn by the power manager) is needed on a 12 V regulator; "
      "latency cost against the 30 ms per-token and 2 s first-token targets at class A and class B (B15, B18, B21):\n")
    rows = [[g["name"], g["dI_a"], g["staged_wake_us"], g["staged_release_us"], g["staged_wake_fast_us"], g["staged_release_fast_us"], g["cost_pct_of_token"], g["cost_pct_of_first_token"], g["soft_start_ms"], g["soft_start_pct_of_first_token"]] for g in gt]
    a(md_table(["design", "step A", "staged wake µs (A)", "staged release µs (A)", "staged wake µs (B)", "staged release µs (B)", "wake plus release, % of a 30 ms token (A)", "% of a 2 s first token (A)", "rail-off soft-start ms", "soft-start % of first token"], rows) + "\n")
    a("The staged wake is paid once per wake from a tool wait, not per token; if every token step were gated the cost would be the first column's percent of each token. A rail-off state is not needed for tool waits shorter than a few seconds; a parked tile state with the rail up costs the parked current (5% of the limit, B14) and wakes in tens of microseconds. Judgement.\n")
    a("## Assumptions for the owner to check\n")
    a("Reply by number. Each states the value used, its basis and what changes if it is wrong.\n")
    a(md_table(["#", "assumption", "basis", "if wrong"], [[i, t, b, w] for i, t, b, w in ASSUMPTIONS]) + "\n")
    a("## Sources\n")
    for k, v in res["sources"].items():
        a(f"- **{k}** {v}")
    a("- **S1 to S18** as listed in `inv27_physical_feasibility.md`.\n")
    a("## Known gaps\n")
    a("- The Micron datasheet fetch and the OCP OAM specification text could not be read in this session: pin names are from the standard as known to the author; the OAM and CEM layer counts and thickness are not sourced beyond T4 and T5.")
    a("- The routing model is capacity counting, not a routed layout; crossing the corners, power-via fields in the BGA, test points and the SoC's own power vias are inside the 20% margin (B4).")
    a("- The power model is first-order (B16): no circuit simulation, no impedance sweep, no on-die droop detection or clock stretching, which real chips use to shrink the capacitance needed.")
    a("- The VR13 and server-regulator numbers (load-line, slew limits, tolerance band) were not found in public text; the tolerance band and loop bandwidths are assumptions.")
    a("- The speed-first and B200 idle powers are assumed (the speed-first idle is its static 53 W; the B200 idle 15% of the limit).\n")
    open(OUT_MD, "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- figures
def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rt = res["routing"]
    fig, axs = plt.subplots(2, 4, figsize=(17, 9))
    axs = axs.ravel()
    for ax, r in zip(axs, rt):
        S = r["soc_mm"]
        ax.add_patch(Rectangle((-S / 2, -S / 2), S, S, fc="#cfd8dc", ec="k"))
        ax.add_patch(Rectangle((-(S - 10) / 2, -(S - 10) / 2), S - 10, S - 10, fc="#b0bec5", ec="none"))
        w = {"LPDDR5X": 14, "DDR5": 19, "GDDR7": 12, "LPCAMM2": 33}[r["iface"]]
        d = {"LPDDR5X": 14, "DDR5": 29, "GDDR7": 14, "LPCAMM2": 78}[r["iface"]]
        n = r["per_side"]
        off = S / 2 + 3
        count = 0
        for side in range(r["sides"]):
            for i in range(n):
                if count >= r["units"]:
                    break
                pos = -(n * (w + 1) - 1) / 2 + i * (w + 1) + w / 2
                c = [(pos, off + d / 2), (off + d / 2, pos), (pos, -off - d / 2), (-off - d / 2, pos)][side]
                ww, dd = (w, d) if side in (0, 2) else (d, w)
                ax.add_patch(Rectangle((c[0] - ww / 2, c[1] - dd / 2), ww, dd, fc="#ffcc80", ec="k"))
                # fan lines (one per ~10 signals) from the package edge to the SoC edge
                for j in range(5):
                    t = pos - w / 2 + (j + 0.5) * w / 5
                    p0 = (t, off) if side == 0 else (off, t) if side == 1 else (t, -off) if side == 2 else (-off, t)
                    p1 = (t, S / 2) if side == 0 else (S / 2, t) if side == 1 else (t, -S / 2) if side == 2 else (-S / 2, t)
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#1565c0", lw=0.8)
                count += 1
        e = r["escape"]["3/3"]
        lim = S / 2 + 3 + d + 3
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"{r['name']}\n{e['side_signals']} signals, busiest side; {e['memory_layers']} memory layers (3/3 mil)\nboard {r['stack']['3/3 lateral 12 V']['total']} layers lateral, {r['stack']['3/3 vertical 48 V']['total']} vertical", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axs[len(rt):]:
        ax.axis("off")
    axs[-1].text(0, 0.5, "Schematic, to scale for package and module outlines.\nBlue lines: five of the stripline lanes per footprint\n(one lane carries the escape traces of one layer's share).\nGrey inner square: usable BGA edge (package side less 10 mm).\nNot a routed layout.", fontsize=9, va="center")
    fig.tight_layout()
    fig.savefig(OUT_ESC, dpi=110)
    plt.close(fig)
    # stack-up bars
    fig, ax = plt.subplots(figsize=(13, 6))
    labels, rows = [], []
    for r in rt:
        for k, tag in (("3/3 lateral 12 V", "lateral 12 V"), ("3/3 vertical 48 V", "vertical 48 V")):
            s = r["stack"][k]
            labels.append(f"{r['name'].replace(' (any size, 70 mm shown)', '')}\n{tag}")
            rows.append(s)
    ys = range(len(rows))
    ax.barh(ys, [s["signal"] for s in rows], color="#1565c0", label="signal")
    ax.barh(ys, [s["ground"] for s in rows], left=[s["signal"] for s in rows], color="#78909c", label="ground")
    ax.barh(ys, [s["power"] for s in rows], left=[s["signal"] + s["ground"] for s in rows], color="#ef6c00", label="power")
    for y, s in zip(ys, rows):
        ax.text(s["total"] + 0.3, y, f"{s['total']} layers, {s['thickness_mm']} mm", va="center", fontsize=7)
    ax.axvline(16, color="r", ls="--", lw=1)
    ax.text(16.2, -0.9, "16 layers (top of the CEM range in the brief)", color="r", fontsize=7)
    ax.set_yticks(list(ys))
    ax.set_yticklabels(labels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("layers")
    ax.set_xlim(0, 48)
    ax.legend(fontsize=8)
    ax.set_title("Stack-up layers per memory option (3/3 mil breakout)")
    fig.tight_layout()
    fig.savefig(OUT_STK, dpi=110)
    plt.close(fig)


def main():
    res = build()
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    write(res)
    figures(res)


if __name__ == "__main__":
    main()
