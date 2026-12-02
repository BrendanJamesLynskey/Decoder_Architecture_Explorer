// tb_layer_norm.sv - unit bench for layer_norm.sv (D7/D11 version) against model/golden.py layer_norm_v2.
// Vector file (+VFILE): one vector per line, 4*64 hex words: x[0..63] gamma[0..63] beta[0..63] y_expected[0..63].
// Prints LN_UNIT vectors=<n> mismatches=<m> cycles=<per vector>. Run by scripts/ln_unit.py.
`timescale 1ns/1ps
module tb_layer_norm;
  import transformer_pkg::*;
  localparam int N = 64;
  logic clk = 0, rst_n = 0, start = 0;
  logic signed [N-1:0][15:0] x, g, b;
  logic signed [N-1:0][15:0] y;
  logic valid;
  layer_norm #(.VEC_LEN(N)) dut (.clk(clk), .rst_n(rst_n), .start(start), .x_in(x), .gamma(g), .beta(b),
                                 .y_out(y), .valid(valid));
  always #5 clk = ~clk;

  reg [15:0] mem [0:4*N*10000-1];   // up to 10,000 vectors
  integer nvec, v, i, bad, fails, cyc, total_cyc;
  string vfile;
  initial begin
    if (!$value$plusargs("VFILE=%s", vfile)) $fatal(1, "+VFILE missing");
    if (!$value$plusargs("NVEC=%d", nvec)) $fatal(1, "+NVEC missing");
    $readmemh(vfile, mem);
    repeat (3) @(posedge clk);
    rst_n = 1;
    fails = 0;
    total_cyc = 0;
    for (v = 0; v < nvec; v = v + 1) begin
      for (i = 0; i < N; i = i + 1) begin
        x[i] = mem[v*4*N + i];
        g[i] = mem[v*4*N + N + i];
        b[i] = mem[v*4*N + 2*N + i];
      end
      @(posedge clk); start = 1;
      @(posedge clk); start = 0;
      cyc = 1;
      while (!valid) begin @(posedge clk); cyc = cyc + 1; if (cyc > 2000) $fatal(1, "timeout"); end
      total_cyc = cyc;
      bad = 0;
      for (i = 0; i < N; i = i + 1)
        if (y[i] !== mem[v*4*N + 3*N + i]) bad = bad + 1;
      if (bad) begin
        fails = fails + 1;
        if (fails <= 5) $display("vector %0d: %0d mismatches (y[0] rtl %h exp %h)", v, bad, y[0], mem[v*4*N + 3*N]);
      end
      @(posedge clk);
    end
    $display("LN_UNIT vectors=%0d mismatches=%0d cycles=%0d", nvec, fails, total_cyc);
    $finish;
  end
endmodule
