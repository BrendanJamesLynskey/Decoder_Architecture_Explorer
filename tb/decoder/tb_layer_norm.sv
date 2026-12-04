// tb_layer_norm.sv - unit bench for layer_norm.sv (D7/D11 version) against model/golden.py layer_norm_v2.
// Vector file (+VFILE): one vector per line, 4*64 hex words: x[0..63] gamma[0..63] beta[0..63] y_expected[0..63].
// Prints LN_UNIT vectors=<n> mismatches=<m> cycles=<per vector>. Run by scripts/ln_unit.py.
// Race-free: reset, inputs and start change on the falling edge and outputs are read on the falling edge; the first start
// comes 10 clocks after reset release. cycles follows the spec's latency definition: clocks from the rising edge that
// samples start = 1 to the rising edge after which valid = 1.
`timescale 1ns/1ps
module tb_layer_norm;
  import transformer_pkg::*;
  localparam int N = 64;
  logic clk = 0, rst_n = 0, start = 0;
  logic signed [N-1:0][15:0] x, g, b;
  logic signed [N-1:0][15:0] y;
  logic valid;
`ifndef EPS_SHIFT
`define EPS_SHIFT 26
`endif
`ifdef CANDIDATE   // a candidate block (scripts/ln_unit.py --rtl): the spec's port list, no parameter (VEC_LEN is fixed at 64)
  layer_norm dut (.clk(clk), .rst_n(rst_n), .start(start), .x_in(x), .gamma(g), .beta(b), .y_out(y), .valid(valid));
`elsif CANDIDATE_V21   // a v2.1 candidate: VEC_LEN and EPS_SHIFT parameters
  layer_norm #(.VEC_LEN(N), .EPS_SHIFT(`EPS_SHIFT)) dut (.clk(clk), .rst_n(rst_n), .start(start), .x_in(x), .gamma(g), .beta(b),
                                 .y_out(y), .valid(valid));
`else
  layer_norm #(.VEC_LEN(N), .EPS_SHIFT(`EPS_SHIFT)) dut (.clk(clk), .rst_n(rst_n), .start(start), .x_in(x), .gamma(g), .beta(b),
                                 .y_out(y), .valid(valid));
`endif
  always #5 clk = ~clk;

  reg [15:0] mem [0:4*N*10000-1];   // up to 10,000 vectors
  integer nvec, v, i, bad, fails, cyc, total_cyc;
  string vfile;
  initial begin
    if (!$value$plusargs("VFILE=%s", vfile)) $fatal(1, "+VFILE missing");
    if (!$value$plusargs("NVEC=%d", nvec)) $fatal(1, "+NVEC missing");
    $readmemh(vfile, mem);
    repeat (3) @(negedge clk);
    rst_n = 1;
    repeat (10) @(negedge clk);
    fails = 0;
    total_cyc = 0;
    for (v = 0; v < nvec; v = v + 1) begin
      for (i = 0; i < N; i = i + 1) begin
        x[i] = mem[v*4*N + i];
        g[i] = mem[v*4*N + N + i];
        b[i] = mem[v*4*N + 2*N + i];
      end
      start = 1;                       // at a falling edge; sampled by the next rising edge
      @(negedge clk); start = 0;
      cyc = 0;                         // this falling edge follows the sampling edge: valid seen here is latency 0
      while (!valid) begin @(negedge clk); cyc = cyc + 1; if (cyc > 2000) $fatal(1, "timeout"); end
      total_cyc = cyc;
      bad = 0;
      for (i = 0; i < N; i = i + 1)
        if (y[i] !== mem[v*4*N + 3*N + i]) bad = bad + 1;
      if (bad) begin
        fails = fails + 1;
        if (fails <= 5) $display("vector %0d: %0d mismatches (y[0] rtl %h exp %h)", v, bad, y[0], mem[v*4*N + 3*N]);
      end
      @(negedge clk);
      if (valid) begin                 // valid is a single-clock pulse (spec: valid width 1)
        fails = fails + 1;
        if (fails <= 5) $display("vector %0d: valid wider than one clock", v);
      end
    end
    $display("LN_UNIT vectors=%0d mismatches=%0d cycles=%0d", nvec, fails, total_cyc);
    $finish;
  end
endmodule
