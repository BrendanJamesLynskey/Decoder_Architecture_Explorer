#!/usr/bin/env python3
"""INV-27 (RQ-23 to RQ-25): physical feasibility of the INV-26 chips: memory packages around the SoC, power delivery, cooling, packaging.

A reasoned first estimate for the owner's board review, not a simulation. Reads INV-26's raw and summary files (power and cost figures come from
their JSON; nothing is re-run) and the Hardware System Design Explorer's catalogue values (copied as constants below, with the line they come
from). Writes `inv27_physical_feasibility.json`, `.md` and `inv27_floor_plan.png` into `results/investigation/`.

    python3 scripts/inv27_physical_feasibility.py

Every assumption is a numbered entry in `ASSUMPTIONS`; the write-up lists them so the owner can answer by number.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
OUT_JSON = os.path.join(RES, "inv27_physical_feasibility.json")
OUT_MD = os.path.join(RES, "inv27_physical_feasibility.md")
OUT_PNG = os.path.join(RES, "inv27_floor_plan.png")

# ---------------------------------------------------------------- sources
SOURCES = {
    "S1": "Micron LPDDR5X datasheet (MT62F2G64D8EK-023, 16 GB x64, 441-ball TFBGA 14.0 x 14.0 mm, 1.1 mm; 561-ball CZ package 8.0 x 12.4 mm): https://www.mouser.com/datasheet/2/671/Micron_05092023_441b_y42m_qdp_8dp_auto_lpddr5x-3175561.pdf",
    "S2": "Micron GDDR7 product brief (266-ball FBGA, 12.0 x 14.0 x 1.1 mm; GDDR6 180 balls): https://my.micron.com/content/dam/micron/global/public/products/product-flyer/gddr7-product-brief.pdf",
    "S3": "Micron DDR5 SDRAM 16Gb die-revision addenda (x16: 102-ball FBGA 9.0 x 14.0 mm, die rev A and G; 7.5 x 14 mm, rev D; x4/x8: 82-ball 9.0 x 11.0 mm): https://www.farnell.com/datasheets/3916625.pdf",
    "S4": "Innodisk CAMM2 / LPCAMM2 flyer (LPDDR5X, 128-bit, 8533 MT/s, 3.3 x 7.8 cm): https://www.innodisk.com/upload/file/innodisk_camm2_lpcamm2_flyer.pdf; Micron LPCAMM2 launch coverage (16 GB to 64 GB modules): https://www.servethehome.com/micron-lpcamm2-lpddr5x-replacing-sodimms-up-to-64gb/",
    "S5": "SOCAMM: Micron module 14 x 90 mm, up to 128 GB (secondary report, bus width and bandwidth not verified): https://www.eetasia.com/micron-bringing-lpddr5x-to-pcs-data-centers/ ; JEDEC SOCAMM2 standardisation report: https://www.tomshardware.com/pc-components/ram/nvidias-homegrown-memory-design-is-nearly-complete-and-standardized-jedec-says-socamm2-will-replace-the-bespoke-socamm1-standard-that-nvidia-created",
    "S6": "Infineon TDA21472 datasheet (70 A smart power stage, 5 x 6 mm PQFN): https://www.infineon.com/dgdl/Infineon-TDA21472-DataSheet-v01_00-EN.pdf",
    "S7": "Vicor, 48 V factorized power: current multiplier at 5 A/mm2, 417 A at the load, ChiP-set 650 A continuous (1,200 A peak): https://www.vicorpower.com/resource-library/articles/high-performance-computing/powering-ai-processors-using-a-48v-fpa and https://www.eenewseurope.com/en/current-multiplier-chipset-enables-48v-ai-accelerator-cards/",
    "S8": "AMD Versal PCB design guide UG863, LPDDR5/5x routing (2000 mil limit for CA/CK and data): https://docs.amd.com/r/en-US/ug863-versal-pcb-design/Physical-Design-Rules-for-LPDDR5/5x-Signals",
    "S9": "NVIDIA GB10 whitepaper (128 GB LPDDR5x external to the SoC): https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/nvidia-gb10-superchip-whitepaper.pdf ; The Register on GB10 (LPDDR5x 9400 MT/s on a 256-bit bus, 273 to 301 GB/s): https://www.theregister.com/2025/08/27/nvidia_blackwell_gb10/",
    "S10": "Apple Mac Studio technical specifications (M4 Max 546 GB/s up to 128 GB; M3 Ultra 819 GB/s up to 512 GB): https://www.apple.com/am/mac-studio/specs ; the bus widths (512 and 1,024 bit) are derived here as bandwidth over transfer rate, not stated by the source",
    "S11": "OCP white paper, Thermal Boundaries in AI Infrastructure, v0.98 public review, Oct 2026 (chassis airflow limit taken at 1,000 W per device; air rack ceiling 45 kW; announced liquid rack 250 kW; die-level flux 50 to 90 W/cm2 through 2024; Table 6: Hopper 700 W, 814 mm2, 86 W/cm2; Blackwell 1,000 W standalone, 1,600 mm2): https://www.opencompute.org/wp-content/uploads/2026/10/Thermal-Boundaries-in-AI-Infrastructure.pdf",
    "S12": "TrendForce, CoWoS wafer average selling price near 7 nm levels, about $10,000 per wafer (Apr 2026): https://www.trendforce.com/news/2026/04/28/news-tsmc-cowos-wafer-asp-reportedly-nears-7nm-levels-advanced-packaging-poised-to-become-a-key-profit-driver/ ; further 10% to 20% rise reported, unconfirmed: https://trendforce.com/news/2026/10/27/news-tsmc-reportedly-eyes-20-cowos-price-hike-skips-equipment-price-renegotiations-amid-ai-demand-surge",
    "S13": "CoWoS capacity and concentration (reported 106,000 wafers a month in 2026 on one bank's projection; four large buyers over 90% of CoWoS and HBM by value in 2025, via Epoch AI): https://xenospectrum.com/en/cowos-packaging-bottleneck-nvidia/",
    "S14": "HBM supply: SK hynix reported sold out for 2026 (https://www.notebookcheck.net/SK-hynix-sells-out-its-DRAM-NAND-and-HBM-chip-supply-to-Nvidia-through-2026-as-AI-demand-outpaces-Samsung-and-Microns-capacity.1151402.0.html); Micron priced most 2026 HBM3E (https://www.theregister.com/2025/09/24/micron_q4_2025/); spot about $2,100 against $300 to $400 long-term for a 36 GB HBM3E module (one secondary source, Sep 2026): https://intuitionlabs.ai/pdfs/hbm-dram-ai-memory-demand.pdf",
    "S15": "Data-centre construction cost: about $11.3 M per MW shell and core, above $20 M per MW for AI-optimised liquid-cooled (JLL, secondary summary); about $7.7 M to $10.7 M per MW (CBRE, secondary); liquid-cooling premium 7% to 10% (Turner & Townsend): https://www.turnerandtownsend.com/en-us/news/ai-data-center-rush-raises-alarm-over-construction-supply-chain/ and https://build.inc/insights/data-center-construction-costs-2025",
    "S16": "Graphics card with 16 GDDR7 devices on a 512-bit bus (32 GB, 1,792 GB/s at 28 Gb/s): https://rog.asus.com/graphics-cards/graphics-cards/rog-astral/rog-astral-rtx5090-32g-gaming/spec/",
    "S17": "Hardware System Design Explorer (author's tool, read-only): `DRAM_LINES` catalogue (shore mm and signal pins per unit, capacity, energy) and the pad model in `index.html` lines 1339 to 1341: shoreNeed = units x shore; pad-limited die = (shoreNeed / (4 x 0.8))^2; edge available = 4 x sqrt(die) x 0.8",
    "S18": "INV-26 (`inv26_memory_without_hbm.json`, `inv26_raw.json`): chip presets (board limit `tdp_w`, static power, area), cost per task, energy per task, devices, sessions in flight; INV-25 (`inv25_raw.json`): recorded B200 and H100 board power",
}

# ---------------------------------------------------------------- assumptions (numbered for the owner)
ASSUMPTIONS = [
    ("A1", "Memory packages are x64 LPDDR5X BGAs of 14.0 x 14.0 mm (441-ball, 16 GB, four x16 channels); the 8.0 x 12.4 mm 561-ball outline is used only for the on-package case", "S1", "If the real part is larger, ring-1 counts fall by one per side at 45 mm"),
    ("A2", "Board-level LPDDR5X runs at 8,533 MT/s (68.3 GB/s per package); INV-26 simulated 9,600 MT/s (76.8 GB/s) which is kept for on-package parts", "judgement", "If 9,600 is routable on the board, board bandwidth rises 12.5%"),
    ("A3", "LPDDR5X board route budget 40 mm from the SoC ball to the memory ball for 8,533 MT/s (one vendor LPDDR5 guide gives 2000 mil, about 50 mm, at lower rates; no published LPDDR5X-8533 limit found); 25 mm if 9,600 is wanted", "S8, judgement", "Decides whether a second ring is possible at all"),
    ("A4", "Ring 1 keep-out between the SoC package edge and a memory package: 3 mm (decoupling, via fields, rework clearance); gap between memory packages: 1 mm", "judgement", "Each extra mm of gap removes about one package per 55 mm side at 8 mm gap"),
    ("A5", "Escape and length-matching add 30% to the Manhattan route; 3 mm of the route lies inside the SoC's outer ball rows", "judgement", "Shifts ring 1 and ring 2 route estimates by a few mm"),
    ("A6", "Usable edge per side is the package side minus 10 mm (heat-sink retention hardware and corner routing)", "judgement", "At 45 mm this is the difference between 2 and 3 packages a side"),
    ("A7", "Routing density 0.2 mm pitch (4/4 mil) on every signal layer, 5 traces per mm per layer; ring-2 signals must cross the ring-1 gaps", "judgement", "Sets the layer count for ring 2"),
    ("A8", "SoC BGA ball pitch 0.8 mm, 85% of the area usable for balls; signal to ground and power balls 1 to 1 for memory signals (the explorer notes 'roughly double with power and ground'); 1,000 balls for the scale-up link, host link and control", "S17, judgement", "Decides the minimum package size for 16 LPDDR5X packages"),
    ("A9", "Core rail 0.75 V; core current is the board limit minus the memory interface power at full bandwidth (memory has its own rails); the B200 core share is taken as 85% of its 1,000 W", "judgement", "Current scales with 1 over the rail voltage"),
    ("A10", "VRM phase: 70 A power stage (5 x 6 mm) derated to 70% (49 A continuous) at board temperatures; phase footprint with inductor and capacitors 200 mm2 (power stage 30 mm2 plus 170 mm2); conversion efficiency 90% at full load from 12 V; 48 V vertical delivery counted from the 650 A continuous ChiP-set", "S6, S7, judgement", "The owner knows these figures better than any of the sources; phase area is the least certain"),
    ("A11", "Memory rails (about 3.5 W per LPDDR5X package: 76.8 GB/s x 5 pJ/bit plus background) need about 150 mm2 of converters in all and sit in ring 2; they do not compete for ring 1", "S17, judgement", "Negligible against the core rail"),
    ("A12", "DDR5 as memory-down: one 64-bit channel is four x16 components (9.0 x 14.0 mm, 102-ball) in a 2 x 2 block of 19 x 29 mm, 16 GB (32 Gb dies, one rank), 51.2 GB/s at 6,400 MT/s, 120 signal pins; route budget 60 mm", "S3, S17, judgement", "The explorer's 64 GB per channel assumes a DIMM; memory-down is 16 GB to 32 GB"),
    ("A13", "GDDR7 device 12 x 14 mm, 3 GB, 128 GB/s at 32 Gb/s, 72 signal pins, route budget 40 mm", "S2, S17, judgement", "A published card places 16 devices around one package"),
    ("A14", "LPCAMM2 module 33 x 78 mm, 128-bit LPDDR5X at 8,533 MT/s (136.5 GB/s), 64 GB; route from SoC to connector 20 mm plus in-module route 25 mm; one module per package side, because the 78 mm length exceeds the edge", "S4, judgement", "Module count follows the board outline, not the package"),
    ("A15", "SOCAMM taken as a 14 x 90 mm module of 128-bit LPDDR5X at 8,533 MT/s and 128 GB; the bus width and bandwidth are not verified in public sources found", "S5", "Marked 'not verified'; treat its bandwidth as unknown"),
    ("A16", "On-package case: memory packages sit on the substrate beside the die; the die edge available for memory is 0.8 x the perimeter less 15 mm for the scale-up and host links; one x64 package needs 4 mm of die edge (4 x16 channels at 1.0 mm); substrate routing under 20 mm", "S17, judgement", "Decides whether one die can carry 8 or 16 packages"),
    ("A17", "Cooling class thresholds: plain air heat sink up to about 350 W, high-end air (vapour chamber, heat pipes) up to the 1,000 W chassis airflow limit, a cold plate above that, and a cold plate or a vapour chamber with a held limit above 90 W/cm2 at the die (the top of the shipped band); air rack ceiling 45 kW, liquid rack 250 kW; host, network and fan overhead 1.3 over the package power", "S11, judgement", "Class boundaries are published as trends, not hard limits"),
    ("A18", "B200 die area taken as 1,600 mm2 (two reticle-limited dies) from the OCP table; H100 814 mm2; the INV-26 chip areas are the simulator's (350 mm2 logic allowance; 387.6 mm2 with the extra memory PHY; 813.9 mm2 with 1 GiB SRAM)", "S11, S18", "Heat flux is power over the area listed"),
    ("A19", "Facility capital $8,000, $11,300 and $20,000 per kW of provisioned IT power (low, middle, high); capital recovery over 15 years at 6% (0.103 a year), the facility 80% used; liquid adds 10% to the facility capital; the provisioned power per device is its board limit", "S15, S11", "Replace with the owner's real cost per kW"),
    ("A20", "CoWoS: $10,000 a wafer and about 50 sites of 1,000 mm2 per 300 mm wafer after edge loss gives about $200 a package for the interposer step; HBM3E at $300 to $400 (long-term, 36 GB) to $2,100 (spot) per 36 GB module, scaled by capacity to a 24 GB stack", "S12, S14", "One secondary source for HBM prices; a small-volume buyer gets neither the long-term price nor the slots by default"),
    ("A21", "A small-volume programme reaches an HBM design only through a packaging partner or a buyer that holds the allocation; public statements say supply is committed to large buyers (judgement from S13 and S14)", "S13, S14, judgement", "No source says a small buyer cannot buy; none says it can"),
    ("A22", "Average power at capacity is the INV-26 energy per task over the cluster time per task from the same row; it overstates INV-25's recorded B200 board power by about 29% for the one cell where both exist, so averages are quoted as a range with the board limit as the design point", "S18", "Heat and rack figures use the board limit, so this only affects the average"),
]

# ---------------------------------------------------------------- catalogue values (explorer DRAM_LINES, copied)
LP = dict(w=14.0, d=14.0, gb=16.0, bw_8533=68.264, bw_9600=76.8, sig=144, pj=5.0, rate=8533)
GD = dict(w=12.0, d=14.0, gb=3.0, bw=128.0, sig=72)
DD = dict(w=19.0, d=29.0, gb=16.0, bw=51.2, sig=120)
CAMM2 = dict(w=33.0, d=78.0, gb=64.0, bw=136.5)
SOCAMM = dict(w=14.0, d=90.0, gb=128.0, bw=136.5)
SOC_SIDES = (45, 55, 70)
GAP, KEEP, END, BALL_PITCH, BALL_USE = 1.0, 3.0, 10.0, 0.8, 0.85
SIGNAL_TO_GROUND = 2.0       # balls per memory signal (signal plus ground)
OTHER_BALLS = 1000
CORE_V, STAGE_A, DERATE, PHASE_MM2, VRM_EFF = 0.75, 70.0, 0.7, 200.0, 0.90
VICOR_A = 650.0
FAC_KW = {"low": 8000.0, "mid": 11300.0, "high": 20000.0}
CRF, FAC_USE, LIQ_PREMIUM = 0.1030, 0.80, 0.10
RACK_AIR_KW, RACK_LIQ_KW, OVERHEAD = 45.0, 250.0, 1.3


def per_side(side, w):
    usable = side - END
    return max(0, int((usable + GAP) // (w + GAP)))


def route_mm(ring, d):
    """Manhattan estimate from an SoC ball to the centre of a memory ball, ring 1 or 2 (A4, A5)."""
    return round((3.0 + KEEP + d / 2 + (ring - 1) * (d + GAP)) * 1.3, 1) if ring == 1 else round((3.0 + KEEP + d + GAP + d / 2) * 1.3, 1)


def ball_cap(side, sig):
    """Memory units whose signals plus grounds fit the SoC package's balls after the other IO (A8)."""
    have = int((side / BALL_PITCH) ** 2 * BALL_USE)
    return max(0, int((have - OTHER_BALLS) // (sig * SIGNAL_TO_GROUND)))


def package_rows():
    rows = []

    def add(s, route, iface, variant, slots, unit, ring, rmm, cap_unit_gb, bw_unit, binding_extra=""):
        cap = ball_cap(s, unit["sig"]) if unit.get("sig") else None
        n = slots if cap is None else min(slots, cap)
        why = []
        if cap is not None:
            why.append(f"SoC balls allow {cap} ({int((s / BALL_PITCH) ** 2 * BALL_USE):,} balls at {BALL_PITCH} mm pitch)" if cap < slots else f"SoC balls allow {cap}")
            why.append(f"edge slots {slots}")
        rows.append(dict(soc_mm=s, route=route, iface=iface, variant=variant, slots=slots, ball_cap=cap, packages=n, ring=ring, route_mm=rmm,
                         bw_gbs=None if bw_unit is None else round(n * bw_unit, 0), cap_gb=None if cap_unit_gb is None else n * cap_unit_gb,
                         signal_pins=None if not unit.get("sig") else n * unit["sig"], balls_needed=None if not unit.get("sig") else int(n * unit["sig"] * SIGNAL_TO_GROUND),
                         binding=("binds: " + ("balls" if cap is not None and cap < slots else "edge slots") + "; " if cap is not None else "") + "; ".join(why) + binding_extra))

    for s in SOC_SIDES:
        n_lp, n_gd, n_dd, n_sc = per_side(s, LP["w"]), per_side(s, GD["w"]), per_side(s, DD["w"]), per_side(s, SOCAMM["w"])
        r1, r2 = route_mm(1, LP["d"]), route_mm(2, LP["d"])
        add(s, "board", "LPDDR5X x64 packages", "power stages share one side of ring 1, memory on 3 sides", n_lp * 3, LP, 1, r1, LP["gb"], LP["bw_8533"])
        add(s, "board", "LPDDR5X x64 packages", "vertical power on the back, memory on 4 sides", n_lp * 4, LP, 1, r1, LP["gb"], LP["bw_8533"])
        add(s, "board", "LPDDR5X x64 packages", "memory on both faces of the board, 4 sides", n_lp * 8, LP, 1, r1, LP["gb"], LP["bw_8533"], "; two faces double the escape layers")
        rows.append(dict(soc_mm=s, route="board", iface="LPDDR5X x64 packages, second ring", variant="ring 2 of the 4-side layout", slots=n_lp * 4, ball_cap=ball_cap(s, LP["sig"]), packages=0, ring=2, route_mm=r2,
                         bw_gbs=None, cap_gb=None, signal_pins=None, balls_needed=None,
                         binding=f"route {r2} mm: {'passes' if r2 <= 40 else 'fails'} a 40 mm budget, {'passes' if r2 <= 25 else 'fails'} a 25 mm budget; {LP['sig']} signals per package through a {GAP + 2:.0f} mm gap need about {math.ceil(LP['sig'] / (5 * (GAP + 2)))} layers"))
        add(s, "board", "GDDR7 x32 devices", "memory on 3 sides", n_gd * 3, GD, 1, route_mm(1, GD["d"]), GD["gb"], GD["bw"], "; a published card places 16 round one package (S16)")
        add(s, "board", "GDDR7 x32 devices", "memory on 4 sides", n_gd * 4, GD, 1, route_mm(1, GD["d"]), GD["gb"], GD["bw"], "; a published card places 16 round one package (S16)")
        add(s, "board", "DDR5 64-bit channels, memory-down", "4 sides, 2 x 2 component block (19 x 29 mm) per channel", n_dd * 4, DD, 1, route_mm(1, DD["d"]), DD["gb"], DD["bw"])
        add(s, "module", "LPCAMM2 modules, 128-bit", "one per side (78 mm length exceeds the edge)", 4, dict(sig=0), 0, 45.0, CAMM2["gb"], CAMM2["bw"], "8,533 MT/s is the listed top rate")
        add(s, "module", "SOCAMM modules (bandwidth not verified)", "3 sides, 14 mm wide, 90 mm deep", n_sc * 3, dict(sig=0), 1, None, SOCAMM["gb"], None, "bandwidth not verified in public sources")
    return rows


def on_package_rows(areas):
    out = []
    for name, area in areas.items():
        side = math.sqrt(area)
        edge = 0.8 * 4 * side - 15.0
        per_pkg = 4.0
        by_edge = int(edge // per_pkg)
        # physical adjacency: 8.0 mm wide packages, two per die side with a 1 mm gap, plus none at corners
        adj = 4 * int((side + GAP) // (8.0 + GAP))
        out.append(dict(design=name, die_mm2=round(area, 1), die_side_mm=round(side, 1), edge_for_memory_mm=round(edge, 1), packages_by_edge=by_edge,
                        packages_adjacent=adj, packages_one_die=min(by_edge, adj)))
    return out


# ---------------------------------------------------------------- power delivery
def design_table(chips, rows_by):
    """Per design: board limit, core rail, VRM phases, area; derived average at capacity from INV-26's rows."""
    def avg_w(row, price_h):
        c = row["cost"]
        ts = c["usd_capital"] * 3600.0 / (c.get("price_per_hour", price_h) * c["devices"])        # cluster seconds per task
        return c["energy_kj"] * 1000.0 / ts / c["devices"], c["devices"] * ts / 3600.0   # W per device, device-hours per task
    spec = {
        "hbm-4": dict(name="HBM capacity-first (4 HBM3e stacks)", chip="hbm-4", mem_full_w=chips["hbm-4"]["bw_tb_s"] * 1e12 * chips["hbm-4"]["pj_per_byte"] * 1e-12),
        "lp4": dict(name="LPDDR5X, 4 channels (32 x16 units)", chip="lp4", mem_full_w=chips["lp4"]["bw_tb_s"] * 1e12 * 40e-12),
        "lp8": dict(name="LPDDR5X, 8 channels (64 x16 units)", chip="lp8", mem_full_w=chips["lp8"]["bw_tb_s"] * 1e12 * 40e-12),
        "speed": dict(name="speed-first (1 GiB SRAM + 1 HBM3e stack)", chip=None),
        "b200": dict(name="B200 (reference GPU)", chip=None),
        "h100": dict(name="H100 (reference GPU)", chip=None),
    }
    # speed-first chip: INV-08's rule (static 20 + 25 per GiB SRAM + 8 per HBM stack; 300 W compute; HBM at full bandwidth; SRAM term as in the lp4-sram preset)
    sram_term = chips["lp4-sram"]["tdp_w"] - chips["lp4-sram"]["idle_w"] - 300.0 - chips["lp4"]["bw_tb_s"] * 1e12 * 40e-12
    hbm1_bw_w = (chips["hbm-4"]["bw_tb_s"] / 4) * 1e12 * chips["hbm-4"]["pj_per_byte"] * 1e-12
    speed_static = 20.0 + 25.0 + 8.0
    spec["speed"].update(tdp=speed_static + 300.0 + hbm1_bw_w + sram_term, area=813.856467968, mem_full_w=hbm1_bw_w, price_h=1.568965706119776,
                         note=f"board limit by INV-08's rule: static {speed_static:.0f} W + 300 W + HBM at full bandwidth {hbm1_bw_w:.0f} W + SRAM term {sram_term:.0f} W (the lp4-sram preset's)")
    spec["b200"].update(tdp=1000.0, area=1600.0, mem_full_w=150.0, price_h=5.0, note="board limit 1,000 W and 1,600 mm2 from the OCP table; HBM share taken as 150 W (A9)")
    spec["h100"].update(tdp=700.0, area=814.0, mem_full_w=105.0, price_h=3.0, note="700 W, 814 mm2 (OCP table)")
    for k in ("hbm-4", "lp4", "lp8"):
        c = chips[k]
        spec[k].update(tdp=c["tdp_w"], area=c["area_mm2"], price_h=c["usd_per_hour"], note="INV-26 preset board limit")
    out = []
    for k, s in spec.items():
        tdp, area = s["tdp"], s["area"]
        core_w = tdp - s["mem_full_w"]
        i_core = core_w / CORE_V
        phases = math.ceil(i_core / (STAGE_A * DERATE))
        vicor = math.ceil(i_core / VICOR_A)
        flux = tdp / (area / 100.0)
        avgs = {}
        for size in ("8b", "70b"):
            r = rows_by.get((size, "interactive", AVG_ROW.get((size, k), k)))
            if r and r.get("cost") and r["cost"].get("usd_per_task") is not None and r["cost"].get("energy_kj"):
                w, dh = avg_w(r, s['price_h'])
                avgs[size] = dict(avg_w=round(w, 0), device_hours_per_task=dh, sessions_per_device=r["cost"]["sessions_in_progress"] / r["cost"]["devices"],
                                  usd_per_task=r["cost"]["usd_per_task"], usd_capital=r["cost"]["usd_capital"], usd_energy=r["cost"]["usd_energy"])
        cls = cooling_class(tdp, flux)
        dev_air = int(RACK_AIR_KW // (tdp * OVERHEAD / 1000.0))
        dev_liq = int(RACK_LIQ_KW // (tdp * OVERHEAD / 1000.0))
        out.append(dict(key=k, name=s["name"], board_limit_w=round(tdp, 0), die_mm2=round(area, 1), flux_w_cm2=round(flux, 0), core_rail_w=round(core_w, 0),
                        core_current_a=round(i_core, 0), vrm_phases=phases, vrm_area_mm2=phases * PHASE_MM2,
                        vrm_slot_equivalents=round(phases * PHASE_MM2 / ((LP["w"] + GAP) * (LP["d"] + GAP)), 1), vrm_loss_w=round(core_w * (1 / VRM_EFF - 1), 0),
                        vicor_pairs=vicor, cooling=cls, devices_per_air_rack=dev_air, devices_per_liquid_rack=dev_liq,
                        rack_kw_air=round(dev_air * tdp * OVERHEAD / 1000.0, 1), rack_kw_liquid=round(dev_liq * tdp * OVERHEAD / 1000.0, 1),
                        price_per_hour=s["price_h"], avg=avgs, note=s.get("note", ""),
                        flux_avg_w_cm2={sz: round(v["avg_w"] / (area / 100.0), 0) for sz, v in avgs.items()}))
    return out


AVG_ROW = {("8b", "lp8"): "lp8-tp4", ("8b", "lp4"): "lp4-tp8"}      # the INV-26 row with the lowest cost per task for the variant at 8B interactive


def cooling_class(tdp, flux):
    if tdp > 1000.0:
        return "direct liquid (cold plate)"
    if flux > 90.0:
        return "above the shipped air band at the limit: cold plate, or a vapour chamber if the limit is not held"
    if tdp > 350.0:
        return "air, high-end heat sink with vapour chamber or heat pipes"
    return "air heat sink"


# ---------------------------------------------------------------- cost sensitivity
def fac_per_kwh(case, liquid):
    capex = FAC_KW[case] * (1 + (LIQ_PREMIUM if liquid else 0.0))
    return capex * CRF / (8760.0 * FAC_USE)


def build():
    chips_doc = json.load(open(os.path.join(RES, "inv26_memory_without_hbm.json")))
    chips = chips_doc["chips"]
    rows_by = {(r["size"], r["workload"], r["design"]): r for r in chips_doc["rows"]}
    dt = design_table(chips, rows_by)
    pk = package_rows()
    op = on_package_rows({"350 mm2 logic die (4-channel LPDDR5X chip)": 350.0, "387.6 mm2 (INV-26 8-channel chip)": 387.6, "610 mm2 (pad-limited: 16 packages and the links, assumption)": 610.0})
    # INV-26 8B interactive and public cost cells, with the facility term added
    cells = []
    for size in ("8b", "70b"):
        for wl in ("interactive", "public"):
            cells.append((size, wl))
    sens = []
    for size, wl in (("8b", "interactive"), ("8b", "public")):
        def get(d):
            r = rows_by.get((size, wl, d))
            return r["cost"] if r and r.get("cost") and r["cost"].get("usd_per_task") is not None else None
        entries = {"hbm": ("hbm-4", 0.481), "speed": ("speed", None), "b200": ("b200", 1.0), "h100": ("h100", 0.7)}
        base = {k: get(d) for k, (d, _) in entries.items()}
        # best no-HBM (INV-26 verdict): LPDDR5X 8 channels, 4 chips per instance; and its 4-channel best
        base["lp8"] = get("lp8-tp4")
        lp4 = [(get(d), d) for d in ("lp4-tp2", "lp4-tp4", "lp4-tp8", "lp4") if get(d)]
        base["lp4"], lp4_name = min(lp4, key=lambda x: x[0]["usd_per_task"]) if lp4 else (None, None)
        kw = {"hbm": by_key(dt, "hbm-4")["board_limit_w"], "speed": by_key(dt, "speed")["board_limit_w"], "b200": 1000.0, "h100": 700.0,
              "lp8": by_key(dt, "lp8")["board_limit_w"], "lp4": by_key(dt, "lp4")["board_limit_w"]}
        ph = {k: v for k, v in kw.items()}
        for case in ("none", "low", "mid", "high", "mid+liquid-for-b200"):
            tot = {}
            for k, c in base.items():
                if not c:
                    tot[k] = None
                    continue
                dh = c["usd_capital"] / c["price_per_hour"]
                if case == "none":
                    f = 0.0
                else:
                    cs = "mid" if case == "mid+liquid-for-b200" else case
                    liquid = case == "mid+liquid-for-b200" and k == "b200"
                    f = dh * ph[k] / 1000.0 * fac_per_kwh(cs, liquid)
                tot[k] = c["usd_per_task"] + f
            sens.append(dict(size=size, workload=wl, case=case, usd=tot,
                             lp8_over_hbm=tot["lp8"] / tot["hbm"] if tot["lp8"] and tot["hbm"] else None,
                             lp8_over_gpu=tot["lp8"] / min(x for x in (tot["b200"], tot["h100"]) if x) if tot["lp8"] else None,
                             lp4_over_gpu=tot["lp4"] / min(x for x in (tot["b200"], tot["h100"]) if x) if tot["lp4"] else None,
                             speed_over_hbm=tot["speed"] / tot["hbm"] if tot["speed"] and tot["hbm"] else None,
                             hbm_over_gpu=tot["hbm"] / min(x for x in (tot["b200"], tot["h100"]) if x) if tot["hbm"] else None,
                             facility_share_hbm=(tot["hbm"] - base["hbm"]["usd_per_task"]) / tot["hbm"] if tot["hbm"] else None))
        sens.append(dict(size=size, workload=wl, case="lp4 best variant", name=lp4_name, usd=base["lp4"]["usd_per_task"] if base["lp4"] else None))
    # four-channel against eight-channel chips (INV-26 costs, no re-run)
    four_vs_eight = []
    for size in ("8b",):
        for wl in ("interactive", "public"):
            for tp in (2, 4, 8):
                a, b = rows_by.get((size, wl, f"lp4-tp{tp}")), rows_by.get((size, wl, f"lp8-tp{tp}"))
                ca = a["cost"].get("usd_per_task") if a and a.get("cost") else None
                cb = b["cost"].get("usd_per_task") if b and b.get("cost") else None
                four_vs_eight.append(dict(size=size, workload=wl, chips_per_instance=tp, lp4=ca, lp8=cb, ratio=(ca / cb if ca and cb else None)))
    return dict(chips=chips, rows_by=None, designs=dt, packages=pk, on_package=op, sensitivity=sens, four_vs_eight=four_vs_eight)


def by_key(dt, k):
    return [d for d in dt if d["key"] == k][0]


# ---------------------------------------------------------------- figure
def figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.2))
    # (a) board level, 70 mm package, 12 LPDDR5X packages in ring 1, VRM phases in ring 2 (lateral), memory rails ring 2
    ax = axs[0]
    S = 70.0
    ax.add_patch(Rectangle((-S / 2, -S / 2), S, S, fc="#cfd8dc", ec="k", lw=1.2))
    ax.add_patch(Rectangle((-10, -10), 20, 20, fc="#90a4ae", ec="k"))
    ax.text(0, 0, "SoC die\n(350 to 390 mm2)", ha="center", va="center", fontsize=8)
    n = per_side(S, LP["w"])
    off = S / 2 + KEEP
    for side in range(4):
        for i in range(n):
            pos = -((n * (LP["w"] + GAP) - GAP) / 2) + i * (LP["w"] + GAP) + LP["w"] / 2
            c = [(pos, off + LP["d"] / 2), (off + LP["d"] / 2, pos), (pos, -off - LP["d"] / 2), (-off - LP["d"] / 2, pos)][side]
            ax.add_patch(Rectangle((c[0] - LP["w"] / 2, c[1] - LP["d"] / 2), LP["w"], LP["d"], fc="#ffcc80", ec="k"))
    # ring 2: VRM phases (14 x 14 each), 13 phases along the bottom and right
    ring2 = S / 2 + KEEP + LP["d"] + GAP + 2
    for i in range(5):
        ax.add_patch(Rectangle((-38 + i * 15, -ring2 - 14), 14, 14, fc="#a5d6a7", ec="k"))
    for i in range(4):
        ax.add_patch(Rectangle((ring2, -23 + i * 15), 14, 14, fc="#a5d6a7", ec="k"))
    for (x, y) in ((-S / 2 - 6, S / 2 + 6), (S / 2 + 6, S / 2 + 6), (-S / 2 - 6, -S / 2 - 6), (S / 2 + 6, -S / 2 - 6)):
        ax.add_patch(Circle((x, y), 3.2, fc="white", ec="r"))
    ax.set_xlim(-72, 72)
    ax.set_ylim(-72, 72)
    ax.set_aspect("equal")
    ax.set_title("(a) Board level, 70 x 70 mm package: 16 LPDDR5X x64 packages in ring 1,\n9 VRM phases (14 x 14 mm each) in ring 2, heat-sink holes at the corners", fontsize=9)
    ax.set_xlabel("mm")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc="#ffcc80", ec="k"), Rectangle((0, 0), 1, 1, fc="#a5d6a7", ec="k"), Circle((0, 0), 1, fc="white", ec="r")],
              labels=["LPDDR5X package 14 x 14 mm", "VRM phase 200 mm2", "mounting hole"], loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=7)
    # (b) on package: 8 packages around one die on a substrate
    ax = axs[1]
    side = math.sqrt(387.6)
    sub = 58.0
    ax.add_patch(Rectangle((-sub / 2, -sub / 2), sub, sub, fc="#cfd8dc", ec="k", lw=1.2))
    ax.add_patch(Rectangle((-side / 2, -side / 2), side, side, fc="#90a4ae", ec="k"))
    ax.text(0, 0, "die\n387.6 mm2", ha="center", va="center", fontsize=8)
    w, d = 8.0, 12.4
    k = 2
    for i in range(k):
        pos = (-(k * (w + GAP) - GAP) / 2) + i * (w + GAP) + w / 2
        for c in ((pos, side / 2 + 1 + d / 2), (pos, -side / 2 - 1 - d / 2)):
            ax.add_patch(Rectangle((c[0] - w / 2, c[1] - d / 2), w, d, fc="#ffcc80", ec="k"))
        for c in ((side / 2 + 1 + d / 2, pos), (-side / 2 - 1 - d / 2, pos)):
            ax.add_patch(Rectangle((c[0] - d / 2, c[1] - w / 2), d, w, fc="#ffcc80", ec="k"))
    ax.set_xlim(-34, 34)
    ax.set_ylim(-34, 34)
    ax.set_aspect("equal")
    ax.set_title("(b) On package: 8 x64 packages (8.0 x 12.4 mm outline) round one die, 512 bit,\n128 GB: the 4-channel chip; 16 packages need a second die or a second ring", fontsize=9)
    ax.set_xlabel("mm")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- write-up
def x(v, d=2):
    return "n/a" if v is None else f"{v:.{d}f}x"


def usd(v):
    return "n/a" if v is None else f"${v:.4f}"


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write(res):
    dt = res["designs"]
    pk = res["packages"]
    op = res["on_package"]
    sens = res["sensitivity"]
    fe = res["four_vs_eight"]
    d = {k["key"]: k for k in dt}
    L = []
    a = L.append
    a("# INV-27: physical feasibility of the INV-26 chips (RQ-23 to RQ-25)\n")
    a("Generated by `scripts/inv27_physical_feasibility.py` into `inv27_physical_feasibility.json`, `inv27_physical_feasibility.md` and `inv27_floor_plan.png`. "
      "**A reasoned first estimate for the owner's board review, not a measurement and not a simulation**: no simulator was run, the power, area and cost figures are read from INV-26 and INV-25, the memory package and power-stage figures are public datasheet values (S1 to S18 below), and everything else is an assumption numbered A1 to A22 at the end so the owner can reply by number. Rung: judgement on top of R4 inputs.\n")
    a("Framing: what would make a chip optimal for agentic workloads. INV-26's best no-HBM design was the 8-channel LPDDR5X chip (64 x16 units, 256 GB, 1.23 TB/s) and noted about 64 mm of die edge with feasibility not assessed. This study asks whether it can be built.\n")
    a("**Refinement:** INV-27b (`inv27b_routing_and_power.md`) replaces assumption A7 (a routing density without a layer count) with a signal-count and layer-count estimate per memory option, and adds load steps and releases to the power section; the package counts above stand (routing does not bind them outside a CEM card).\n")

    # answers
    def pkn(soc, iface, var):
        return [r for r in pk if r["soc_mm"] == soc and r["iface"] == iface and var in r["variant"]][0]
    LPI = "LPDDR5X x64 packages"
    l3 = {s_: pkn(s_, LPI, "one side") for s_ in SOC_SIDES}
    l4s = {s_: pkn(s_, LPI, "vertical") for s_ in SOC_SIDES}
    l8f = {s_: pkn(s_, LPI, "both faces") for s_ in SOC_SIDES}
    h, sp, b2, l8, l4, h1 = d["hbm-4"], d["speed"], d["b200"], d["lp8"], d["lp4"], d["h100"]
    four = [r for r in op if r["design"].startswith("350")][0]
    eight = [r for r in op if r["design"].startswith("387")][0]
    big = [r for r in op if r["design"].startswith("610")][0]
    gd70 = pkn(70, "GDDR7 x32 devices", "4 sides")
    cm = pkn(55, "LPCAMM2 modules, 128-bit", "one per side")
    balls16 = int(16 * LP["sig"] * SIGNAL_TO_GROUND) + OTHER_BALLS
    min_side = math.sqrt(balls16 / BALL_USE) * BALL_PITCH
    a("## Answers\n")
    a("### RQ-23: how many DRAM packages fit around a large SoC\n")
    a(f"**Held in part.** The expectation was about 8 x64 LPDDR5X packages around a large SoC on a board. With one ring of packages (ring 1, 3 mm from the package edge) and the power stages sharing one side, "
      f"the practical count is {l3[45]['packages']} at a 45 mm package, {l3[55]['packages']} at 55 mm and {l3[70]['packages']} at 70 mm; with vertical power delivery on the back and memory on four sides it is {l4s[45]['packages']}, {l4s[55]['packages']} and {l4s[70]['packages']}. "
      f"On four sides the SoC's own balls bind at 45 mm ({ball_cap(45, LP['sig'])} packages' signals fit at {BALL_PITCH} mm pitch) and at 55 mm ({ball_cap(55, LP['sig'])}); the edge binds at 70 mm. Eight holds at 55 mm; 16 needs a 70 mm package with every side used, and putting memory on both faces gives {l8f[70]['packages']} at most at 70 mm because the balls run out. "
      f"A second ring has a route of about {route_mm(2, LP['d'])} mm: inside a 40 mm budget, outside a 25 mm one, and each package needs about {math.ceil(LP['sig'] / (5 * (GAP + 2)))} escape layers through a {GAP + 2:.0f} mm gap, so it is not practical. "
      f"For other interfaces on the same edges: GDDR7 {gd70['packages']} devices at 70 mm (a published card has 16, S16), DDR5 memory-down {pkn(70, 'DDR5 64-bit channels, memory-down', '4 sides')['packages']} channels ({pkn(70, 'DDR5 64-bit channels, memory-down', '4 sides')['cap_gb']:.0f} GB at {pkn(70, 'DDR5 64-bit channels, memory-down', '4 sides')['bw_gbs'] / 1000:.2f} TB/s), LPCAMM2 4 modules at any size. "
      f"No published board with more than 16 LPDDR5X packages round one SoC was found, so the contradiction condition is not shown (absence of a find, not a proof). Judgement, to be checked by the owner.\n")
    a("### RQ-24: cooling\n")
    a(f"**Held in part.** In power the expectation holds: both LPDDR5X chips are below 400 W (board limit {l8['board_limit_w']:.0f} W at 8 channels, {l4['board_limit_w']:.0f} W at 4), and at the simulated capacity they average far less ({l8['avg'].get('8b', {}).get('avg_w', 0):.0f} W and {l4['avg'].get('8b', {}).get('avg_w', 0):.0f} W per device, 8B interactive, A22). "
      f"In heat flux they sit at the edge: {l8['flux_w_cm2']:.0f} and {l4['flux_w_cm2']:.0f} W/cm2 at the limit on {l8['die_mm2']:.0f} and {l4['die_mm2']:.0f} mm2, just above the 50 to 90 W/cm2 of shipped accelerators (S11), against {l8['flux_avg_w_cm2'].get('8b', 0):.0f} and {l4['flux_avg_w_cm2'].get('8b', 0):.0f} W/cm2 at the average power. "
      f"The four-stack HBM chip is at {h['flux_w_cm2']:.0f} W/cm2 at its limit on 350 mm2 ({h['flux_avg_w_cm2'].get('8b', 0):.0f} average), because the 300 W compute budget sits on a small die; the speed-first chip's 814 mm2 die gives {sp['flux_w_cm2']:.0f}. "
      "So the die area allowed for the compute, more than the memory type, sets the class: air with a vapour chamber if the limit is not held for long, a cold plate if it is (judgement). "
      f"The second half (HBM designs at B200 power need liquid) is contradicted for the simulated chips, whose limits ({h['board_limit_w']:.0f} W and {sp['board_limit_w']:.0f} W) are below the 1,000 W chassis airflow limit; the B200 class itself ({b2['board_limit_w']:.0f} W, {b2['flux_w_cm2']:.0f} W/cm2) is at that limit. "
      f"Per rack, 45 kW of air holds {h['devices_per_air_rack']} four-stack chips or {l8['devices_per_air_rack']} 8-channel LPDDR5X chips at 1.3 times the board limit, and a 250 kW liquid rack {h['devices_per_liquid_rack']} and {l8['devices_per_liquid_rack']}. "
      "Facility cost per kW moves the cost ratios by a few percent (table below). Judgement from published thresholds.\n")
    a("### RQ-25: packaging\n")
    a("**Held in part.** Organic substrate with the memory on the package, or on the board, is within reach of a small-volume design; what a small-volume design cannot show it can buy is a 2.5D interposer slot and HBM allocation. "
      "Public statements (S13, S14) say interposer capacity and HBM supply are committed to a few large buyers and the largest memory maker reports its supply sold out; no source states that a small buyer is refused and none that it is served, so the contradiction condition (open availability at small volume) is not shown. "
      f"The speed-first chip adds a risk of its own: its {sp['die_mm2']:.0f} mm2 die is close to the 830 mm2 reticle limit used by the explorer (S17), a yield and cost risk on any package.\n")
    a("### Is the INV-26 8-channel LPDDR5X chip buildable, and in which form?\n")
    a(f"Not as one die with 16 packages round it, and not on a board at the 64 x16 count unless the SoC package is about {min_side:.0f} mm or more. "
      f"By the explorer's pad model the 64 x16 units need 64 mm of die edge and the 387.6 mm2 die offers {0.8 * 4 * math.sqrt(387.6):.0f} mm before the scale-up and host links (A16); on the substrate {eight['packages_one_die']} packages touch its four sides, the 512-bit arrangement of the M4 Max (S10), which equals INV-26's **4-channel** chip (128 GB, 0.61 TB/s). "
      f"The 8-channel chip is buildable in these forms, each a different chip from the one simulated: (1) two dies on one package, 8 packages each (the 1,024-bit M3 Ultra arrangement; the width is derived from its bandwidth, S10); (2) one pad-limited die of about {big['die_mm2']:.0f} mm2 with a second ring of 8 packages on the substrate (judgement; no public example found); "
      f"(3) on the board, a {l4s[70]['soc_mm']} mm package with 16 packages in ring 1, vertical power and {l4s[70]['balls_needed'] + OTHER_BALLS:,} of {int((70 / BALL_PITCH) ** 2 * BALL_USE):,} balls used for memory and links, at 8,533 MT/s, {l4s[70]['bw_gbs'] / 1000:.2f} TB/s against the 1.23 TB/s simulated at 9,600; "
      f"(4) modules do not reach 8 channels: {cm['packages']} LPCAMM2 modules give {cm['cap_gb']:.0f} GB at {cm['bw_gbs'] / 1000:.2f} TB/s, the 4-channel chip's bandwidth. "
      "If only the 4-channel form is built, INV-26's own runs give its cost against the 8-channel chip (8B, same chips per instance, no re-run): " + "; ".join(
          f"{r['workload']} at {r['chips_per_instance']} chips {x(r['ratio'])}" for r in fe if r["ratio"]) + ". Memory bandwidth is the binding limit in INV-26's doubling tests, so the gap against the best GPU widens in the same proportion.\n")

    a("## Memory packages around the SoC (RQ-23)\n")
    a("Model: a square SoC package of side S; memory packages in one ring 3 mm outside the package edge (A4), usable edge S minus 10 mm per side (A6), 1 mm between packages. "
      "Counts are the practical ring-1 slots; bandwidth and capacity are counts times the per-package figures; balls needed is the memory signals times two (signal plus ground, A8).\n")
    head = ["SoC package", "route", "interface", "variant", "packages", "route to the memory ball", "bandwidth GB/s", "capacity GB", "balls for memory", "binding constraint"]
    rows = []
    for r in pk:
        rows.append([f"{r['soc_mm']} mm", r["route"], r["iface"], r["variant"], r["packages"], "n/a" if r["route_mm"] is None else f"{r['route_mm']} mm",
                     "n/a" if r["bw_gbs"] is None else f"{r['bw_gbs']:.0f}", "n/a" if r["cap_gb"] is None else f"{r['cap_gb']:.0f}",
                     "n/a" if r["balls_needed"] is None else f"{r['balls_needed']:,}", r["binding"]])
    a(md_table(head, rows) + "\n")
    a("\nOn-package (the memory on the substrate beside the die, Apple- and GB10-style: the GB10's 128 GB LPDDR5x is external to the SoC die on a 256-bit bus, S9):\n")
    a(md_table(["design", "die mm2", "die side mm", "die edge left for memory mm", "packages by edge", "packages touching the die", "packages round one die"],
               [[r["design"], r["die_mm2"], r["die_side_mm"], r["edge_for_memory_mm"], r["packages_by_edge"], r["packages_adjacent"], r["packages_one_die"]] for r in op]) + "\n")
    a("\nThree routes to the same target (8 channels: 1.23 TB/s, 256 GB, 16 packages; INV-26):\n")
    a(md_table(["route", "what is needed", "reaches", "binding constraint"], [
        ["on the board", "16 LPDDR5X packages, 2,304 signals, about 4,600 balls with ground", f"{l4s[55]['packages']} at 55 mm ({l4s[55]['bw_gbs'] / 1000:.2f} TB/s, {l4s[55]['cap_gb']:.0f} GB at 8,533 MT/s); {l4s[70]['packages']} at 70 mm ({l4s[70]['bw_gbs'] / 1000:.2f} TB/s, {l4s[70]['cap_gb']:.0f} GB)", "ring-1 slots and the SoC package's balls (A8)"],
        ["on the package", "16 packages on the substrate", f"{eight['packages_one_die']} round one 387.6 mm2 die (0.61 TB/s at 9,600 MT/s, 128 GB); 16 with two dies, or one pad-limited die of about {big['die_mm2']:.0f} mm2 with a second ring", "die edge: 64 mm of PHY plus links against 63 mm available"],
        ["in modules", "8 LPDDR5X modules of 128 bit", f"{cm['packages']} LPCAMM2 ({cm['bw_gbs'] / 1000:.2f} TB/s, {cm['cap_gb']:.0f} GB); SOCAMM bandwidth unverified", "module length 78 mm against the package edge; route 45 mm at 8,533 MT/s"]]) + "\n")
    a("\nFloor plan (inv27_floor_plan.png): (a) a 70 mm package with 16 packages in ring 1 and the 9 VRM phases of the four-stack chip in ring 2; (b) 8 packages round one die on a substrate.\n")
    a("\n![floor plan](inv27_floor_plan.png)\n")

    a("## Power delivery\n")
    a("Core rail at 0.75 V (A9); phases are 70 A power stages derated to 49 A (A10); VRM area is 200 mm2 a phase, which is one ring-1 slot's footprint (225 mm2 with the gap), so a phase and a memory package compete one for one. Board limits come from the INV-26 presets (rule: static power + 300 W compute budget + memory at full bandwidth); the average at capacity is INV-26's energy per task over its cluster time per task, 8B interactive (A22).\n")
    rows = []
    for k in dt:
        av = k["avg"].get("8b")
        rows.append([k["name"], f"{k['board_limit_w']:.0f}", f"{k['core_rail_w']:.0f}", f"{k['core_current_a']:.0f}", k["vrm_phases"], f"{k['vrm_area_mm2']:,.0f}", k["vrm_slot_equivalents"], f"{k['vrm_loss_w']:.0f}",
                     k["vicor_pairs"], "n/a" if not av else f"{av['avg_w']:.0f}"])
    a(md_table(["design", "board limit W", "core rail W", "core current A", "phases", "VRM area mm2", "memory-slot equivalents", "VRM loss W at the limit (90%)", "48 V vertical pairs (650 A)", "average W at capacity (8B interactive)"], rows) + "\n")
    a(f"\nWhere VRM area competes with memory: at the board limit the four-stack chip needs {h['vrm_phases']} phases, {h['vrm_slot_equivalents']} ring-1 slots' worth of area, and the B200 class {b2['vrm_phases']} phases ({b2['vrm_slot_equivalents']} slots). "
      "Placing the phases in ring 1 for low impedance would take every slot a 55 mm package has (12), so the phases belong in ring 2 or on the back, with the 600 A or more carried across the memory ring on thick planes (judgement: about 8 copper layers; the owner's check). "
      "The 8-channel LPDDR5X chip needs fewer phases than the HBM chip but twice the memory slots, so for that chip the competition is for the back of the board and the layer count, not for ring 1. A 48 V vertical stage (S7) under the package removes the competition and costs the backside decoupling area. Heat from the VRM at the board limit is shown in the table (conversion loss).\n")

    a("## Cooling (RQ-24)\n")
    rows = []
    for k in dt:
        rows.append([k["name"], f"{k['board_limit_w']:.0f}", f"{k['die_mm2']:.0f}", f"{k['flux_w_cm2']:.0f}", k["cooling"], k["devices_per_air_rack"], f"{k['rack_kw_air']:.1f}", k["devices_per_liquid_rack"], f"{k['rack_kw_liquid']:.0f}"])
    a(md_table(["design", "package limit W", "die mm2", "heat flux W/cm2 at the limit", "cooling class", "devices per 45 kW air rack", "kW", "devices per 250 kW liquid rack", "kW"], rows) + "\n")
    a("\nThresholds used (S11, A17): the shipped accelerators ran 50 to 90 W/cm2 through 2024 (H100 86); the chassis airflow limit is taken at 1,000 W per device; an air rack is 45 kW, an announced liquid rack 250 kW; rack figures count 1.3 times the board limit for host, network and fans. "
      "The class column is a judgement at those thresholds, not a vendor rule. The 350 mm2 logic allowance puts the HBM chip at a flux above the shipped band; the LPDDR5X chips at 8 or 4 channels are lower in power but not in flux per mm2.\n")
    a("\nSessions in flight per rack at the simulated capacity (INV-26, 8B interactive and 70B interactive; sessions per device times devices per air rack):\n")
    rows = []
    for k in dt:
        for size in ("8b", "70b"):
            av = k["avg"].get(size)
            if av:
                rows.append([k["name"], size, f"{av['sessions_per_device']:.1f}", f"{av['sessions_per_device'] * k['devices_per_air_rack']:.0f}", f"{av['sessions_per_device'] * k['devices_per_liquid_rack']:.0f}", f"{av['avg_w'] * k['devices_per_air_rack'] / 1000:.1f}"])
    a(md_table(["design", "model", "sessions per device", "sessions per air rack", "sessions per liquid rack", "average kW of devices in an air rack"], rows) + "\n")

    a("\n### Facility cost sensitivity\n")
    a("Facility capital per kW of provisioned power is added to INV-26's cost per task (device-hours per task times the board limit times the capital charge per kWh: $8,000, $11,300 or $20,000 per kW, 15 years at 6%, 80% used, A19; the B200 case adds a 10% liquid premium). INV-26's price rule and electricity (with PUE 1.3) stay as they were, so this is an addition, not a replacement. 8B, the author's interactive workload and the public trajectories.\n")
    rows = []
    for s in sens:
        if s.get("case") == "lp4 best variant":
            continue
        rows.append([f"{s['size']} {s['workload']}", s["case"], usd(s["usd"]["hbm"]), usd(s["usd"]["speed"]), usd(s["usd"]["b200"]), usd(s["usd"]["lp8"]), usd(s["usd"]["lp4"]),
                     x(s["lp8_over_hbm"]), x(s["lp8_over_gpu"]), x(s["lp4_over_gpu"]), x(s["hbm_over_gpu"]), x(s["speed_over_hbm"]), "n/a" if s["facility_share_hbm"] is None else f"{100 * s['facility_share_hbm']:.1f}%"])
    a(md_table(["cell", "facility cost", "HBM chip", "speed-first", "B200", "LPDDR5X 8 ch (4 chips)", "LPDDR5X 4 ch (best)", "8 ch over HBM", "8 ch over best GPU", "4 ch over best GPU", "HBM over best GPU", "speed-first over HBM", "facility share of the HBM chip's cost"], rows) + "\n")
    base = [s for s in sens if s.get("case") == "none"]
    high = [s for s in sens if s.get("case") == "high"]
    rng = lambda key: f"{min(s[key] for s in base + high):.2f}x to {max(s[key] for s in base + high):.2f}x"   # noqa: E731
    a(f"\nReading: with the facility term the 8-channel LPDDR5X over best GPU ratio moves within {rng('lp8_over_gpu')} across no facility cost and the high case, and the speed-first over HBM ratio within {rng('speed_over_hbm')}. "
      "Facility cost per kW of provisioned power is small against the device-hour price rule, so the INV-20, INV-24 and INV-26 orderings do not change on this assumption alone; chips with the lower board limit gain a little. Judgement on the facility figures (secondary sources).\n")

    a("## Packaging (RQ-25)\n")
    a(md_table(["design", "packaging required", "relative cost and public figures", "access at small volume (public statements only)", "risks"], [
        ["HBM capacity-first (350 mm2 logic + 4 HBM3e stacks)", "2.5D: silicon interposer or bridge (CoWoS- or EMIB-class), organic substrate under it",
         f"CoWoS wafer about $10,000 (S12), about $200 an interposer package at 50 sites of 1,000 mm2 (A20); 4 stacks of 24 GB at $300 to $400 per 36 GB long-term to $2,100 spot: about $0.8k to $5.6k; INV-26 prices the HBM stacks at 12 of 16.5 cost units",
         "Interposer slots and HBM supply committed to a few large buyers (S13, S14); SK hynix reported sold out for 2026; no small-buyer statement either way", "slot and HBM allocation; 2.5D yield; further CoWoS rise of 10% to 20% reported, unconfirmed (S12)"],
        ["Speed-first (813.9 mm2 + 1 HBM3e stack)", "2.5D as above, one stack; die at the reticle limit", "as above with one stack ($0.2k to $1.4k) but an 814 mm2 die (cost units 12.1)", "as above", "reticle-limit die; 280 chips per instance at 70B (INV-20) puts the cost in the scale-up fabric, not the package"],
        ["LPDDR5X 4 channels (8 packages on package)", "organic flip-chip BGA, memory beside the die on the substrate (the 441-ball package becomes a bare stack or 561-ball outline)", "no public per-unit substrate price found; INV-26 cost units 8.5 (DRAM 4.0)", "no interposer; memory from the ordinary LPDDR5X supply chain; first-time assembly with memory known-good-die handling is a partner question", "memory-on-package assembly yield; thermal coupling of memory to a 480 W die"],
        ["LPDDR5X 8 channels (16 packages)", "two-die organic package, or a larger substrate with a second ring, or LPCAMM2 modules", "no public price; cost units 12.9", "as above", "die-to-die link (not simulated), substrate size and warpage; the INV-26 chip as simulated does not exist in any of these forms unchanged"],
        ["Board-level LPDDR5X or GDDR7 (12 to 16 packages round a 70 mm FCBGA)", "large FCBGA (70 mm) on a 12 to 20 layer board", "no public price found", "standard board and FCBGA supply; no allocation question", "4,600 memory balls on the package, 8,533 MT/s routing, layer count"],
        ["B200 reference", "2.5D, two reticle-limited dies, 8 HBM3e stacks", "n/a", "n/a", "n/a"]]) + "\n")

    a("## Assumptions for the owner to check\n")
    a("Reply by number. Each states the value used, its basis and what changes if it is wrong.\n")
    a(md_table(["#", "assumption", "basis", "if wrong"], [[n, t, b, e] for n, t, b, e in ASSUMPTIONS]) + "\n")
    a("\n## Sources\n")
    for k, v in SOURCES.items():
        a(f"- **{k}** {v}")
    a("\n## Known gaps\n")
    a("- The simulator was not re-run: INV-26's 8-channel chip was not re-simulated as a two-die part, and the 4-channel chip's figures are INV-26's own.\n"
      "- No source found for LPDDR5X-8533 or -9600 board trace limits, memory-on-package route lengths, organic substrate prices, large-FCBGA size limits or a small buyer's access to HBM and CoWoS.\n"
      "- The average-power derivation (A22) overstates the one directly recorded B200 figure by about 29%; heat and rack figures use the board limit.\n"
      "- Floor plan is a sketch to scale for the package and memory sizes, not a routed layout.\n")
    open(OUT_MD, "w").write("\n".join(L) + "\n")


def main():
    res = build()
    figure(OUT_PNG)
    out = dict(schema="inv27/1", rung="judgement on R4 inputs (no simulation run)", title="INV-27 physical feasibility", sources=SOURCES,
               assumptions=[dict(id=a_[0], text=a_[1], basis=a_[2], if_wrong=a_[3]) for a_ in ASSUMPTIONS], constants=dict(
                   lpddr5x=LP, gddr7=GD, ddr5=DD, lpcamm2=CAMM2, socamm=SOCAMM, soc_sides=SOC_SIDES, gap=GAP, keep=KEEP, end_mm=END, ball_pitch=BALL_PITCH,
                   core_v=CORE_V, stage_a=STAGE_A, derate=DERATE, phase_mm2=PHASE_MM2, vrm_eff=VRM_EFF, rack_air_kw=RACK_AIR_KW, rack_liquid_kw=RACK_LIQ_KW,
                   overhead=OVERHEAD, facility_usd_per_kw=FAC_KW, crf=CRF, facility_use=FAC_USE, liquid_premium=LIQ_PREMIUM),
               designs=res["designs"], packages=res["packages"], on_package=res["on_package"], sensitivity=res["sensitivity"], four_vs_eight=res["four_vs_eight"])
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    write(res)


if __name__ == "__main__":
    main()
