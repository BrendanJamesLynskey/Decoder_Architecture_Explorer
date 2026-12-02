#!/usr/bin/env python3
"""Generate LayerNorm v2 test vectors: directed edge cases + random, outputs taken from the hand-written RTL
(rtl/decoder/layer_norm.sv, the fallback block, iverilog), then checked against ref_model.py (v2, exact variance).
Writes vectors.hex (x gamma beta y, 4*64 hex words per line).
Usage: python3 gen_vectors.py [n_random] [seed]"""
import random, subprocess, sys, os, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import ref_model as rm
N = rm.N
n_rand = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
ONE = 256

def clip(v): return max(-32768, min(32767, int(v)))
cases = []
ident_g, zero_b = [ONE] * N, [0] * N
cases += [([0] * N, ident_g, zero_b), ([ONE] * N, ident_g, zero_b), ([-ONE * 3] * N, ident_g, zero_b),
          ([32767] * N, ident_g, zero_b), ([-32768] * N, ident_g, zero_b),
          ([(ONE if i % 2 else -ONE) for i in range(N)], ident_g, zero_b),
          ([0] * (N - 1) + [ONE * 8], ident_g, zero_b),
          ([32767 if i % 2 else -32768 for i in range(N)], ident_g, zero_b),
          ([i * 64 - 2048 for i in range(N)], ident_g, zero_b),
          ([1 if i == 0 else 0 for i in range(N)], ident_g, zero_b),
          # v2 additions: D11 (spread far below 1 LSB of variance in v1), D7 (|x - mean| > 11.3 wrapped in v1),
          # a spread of one LSB, and the largest possible V
          ([clip(rng.gauss(0, 5)) for _ in range(N)], ident_g, zero_b),
          ([clip(rng.gauss(0, 15 * ONE)) for _ in range(N)], ident_g, zero_b),
          ([i % 2 for i in range(N)], ident_g, zero_b),
          ([-32768] * 32 + [32767] * 32, ident_g, zero_b),
          ([-32768] * 32 + [32767] * 32, [32767] * N, [32767] * N),
          ([-32768] * 32 + [32767] * 32, [-32768] * N, [-32768] * N)]
for _ in range(10):  # gamma/beta extremes
    x = [clip(rng.gauss(0, 512)) for _ in range(N)]
    cases.append((x, [rng.choice([32767, -32768, 0, ONE]) for _ in range(N)], [rng.choice([32767, -32768, 0]) for _ in range(N)]))
for k in range(n_rand):
    sd = rng.choice([4, 32, 128, 256, 1024, 4096, 16384])   # activation scale in LSBs
    mu = rng.choice([0, 0, rng.randint(-4096, 4096)])
    x = [clip(rng.gauss(mu, sd)) for _ in range(N)]
    g = [clip(rng.gauss(ONE, 64)) for _ in range(N)]
    b = [clip(rng.gauss(0, 64)) for _ in range(N)]
    cases.append((x, g, b))

build = ROOT / "build" / "ln_vec"; build.mkdir(parents=True, exist_ok=True)
with open(build / "in.hex", "w") as f:
    for x, g, b in cases:
        f.write(" ".join(f"{v & 0xFFFF:04x}" for v in x + g + b) + "\n")
tb = f"""`timescale 1ns/1ps
module tb_ln_vec; import transformer_pkg::*;
  localparam int NV = {len(cases)};
  logic clk = 0, rst_n = 0, start = 0; always #5 clk = ~clk;
  logic signed [{N}-1:0][15:0] x, g, b, y; logic valid;
  logic [15:0] mem [NV*3*{N}];
  layer_norm dut(.clk(clk), .rst_n(rst_n), .start(start), .x_in(x), .gamma(g), .beta(b), .y_out(y), .valid(valid));
  integer v, i, fo, cyc0, maxlat = 0;
  initial begin
    $readmemh("{build}/in.hex", mem);
    fo = $fopen("{build}/out.hex", "w");
    repeat (3) @(posedge clk); rst_n = 1; @(posedge clk);
    for (v = 0; v < NV; v++) begin
      for (i = 0; i < {N}; i++) begin x[i] = mem[v*3*{N}+i]; g[i] = mem[v*3*{N}+{N}+i]; b[i] = mem[v*3*{N}+2*{N}+i]; end
      @(posedge clk); start = 1; cyc0 = $time; @(posedge clk); start = 0;
      wait (valid); if (($time - cyc0)/10 > maxlat) maxlat = ($time - cyc0)/10;
      for (i = 0; i < {N}; i++) $fwrite(fo, "%04x ", y[i]); $fwrite(fo, "\\n");
      @(posedge clk); @(posedge clk);
    end
    $fclose(fo); $display("LATENCY_MAX_CYCLES %0d", maxlat); $finish;
  end
endmodule
"""
(build / "tb_ln_vec.sv").write_text(tb)
r = ROOT / "rtl" / "decoder"
subprocess.run(["iverilog", "-g2012", "-o", str(build / "sim"), str(r / "transformer_pkg.sv"), str(r / "layer_norm.sv"), str(build / "tb_ln_vec.sv")], check=True)
out = subprocess.run(["vvp", "-n", str(build / "sim")], check=True, capture_output=True, text=True).stdout
print([l for l in out.splitlines() if "LATENCY" in l][0])
ys = [[rm.to16(int(t, 16)) for t in l.split()] for l in open(build / "out.hex") if l.strip()]
assert len(ys) == len(cases)
bad = 0
with open(HERE / "vectors.hex", "w") as f:
    for (x, g, b), y in zip(cases, ys):
        f.write(" ".join(f"{v & 0xFFFF:04x}" for v in x + g + b + y) + "\n")
        if rm.layer_norm(x, g, b)[0] != y:
            bad += 1
print(f"{len(cases)} vectors from the RTL; reference-model mismatches: {bad}")
sys.exit(1 if bad else 0)
