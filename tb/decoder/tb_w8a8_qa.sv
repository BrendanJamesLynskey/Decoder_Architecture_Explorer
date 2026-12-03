// tb_w8a8_qa.sv - unit bench for w8a8_qa.sv against model/golden_w8a8.py Qa.
// Vector file (+VFILE), decimal tokens, per vector: x[0..N-1] a_expected[0..N-1] A_expected. N is the module parameter.
// Prints W8A8_QA n=<N> vectors=<v> mismatches=<m> cycles=<A != 0 call> cycles_zero=<A == 0 call>. Run by scripts/w8a8_units.py.
`timescale 1ns/1ps
module tb_w8a8_qa;
  parameter int N = 64;
  logic clk = 0, rst_n = 0, in_valid = 0;
  logic signed [15:0] x_in = 0;
  logic in_ready, out_valid;
  logic signed [N-1:0][7:0] a_out;
  logic [15:0] A_out;
  w8a8_qa #(.N(N)) dut (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .x_in(x_in), .in_ready(in_ready),
                        .a_out(a_out), .A_out(A_out), .out_valid(out_valid));
  always #5 clk = ~clk;

  integer fd, nvec, v, i, bad, fails, cyc, cyc_nz, cyc_z, tmp, gap, nzero_seen;
  integer xs [0:N-1];
  integer ea [0:N-1];
  integer eA;
  string vfile;
  initial begin
    if (!$value$plusargs("VFILE=%s", vfile)) $fatal(1, "+VFILE missing");
    if (!$value$plusargs("NVEC=%d", nvec)) $fatal(1, "+NVEC missing");
    fd = $fopen(vfile, "r");
    if (fd == 0) $fatal(1, "cannot open vector file");
    repeat (3) @(posedge clk);
    rst_n = 1;
    fails = 0; cyc_nz = 0; cyc_z = 0;
    for (v = 0; v < nvec; v = v + 1) begin
      for (i = 0; i < N; i = i + 1) tmp = $fscanf(fd, "%d", xs[i]);
      for (i = 0; i < N; i = i + 1) tmp = $fscanf(fd, "%d", ea[i]);
      tmp = $fscanf(fd, "%d", eA);
      // idle gap (0..3 clocks) between vectors, in_valid bubbles inside the load
      gap = $urandom % 4;
      repeat (gap) @(posedge clk);
      cyc = 0;
      for (i = 0; i < N; i = i + 1) begin
        #1 in_valid = 1; x_in = xs[i];
        @(posedge clk); cyc = cyc + 1;
        if (v % 3 == 2 && i % 5 == 0) begin     // a bubble on every third vector
          #1 in_valid = 0;
          @(posedge clk); cyc = cyc + 1;
        end
      end
      #1 in_valid = 0;
      #1;
      while (!out_valid) begin @(posedge clk); #1 cyc = cyc + 1; if (cyc > 4000) $fatal(1, "timeout"); end
      if (v % 3 != 2) begin
        if (eA == 0) cyc_z = cyc; else cyc_nz = cyc;
      end
      bad = 0;
      for (i = 0; i < N; i = i + 1) if (a_out[i] !== ea[i]) bad = bad + 1;
      if (A_out !== eA) bad = bad + 1;
      if (bad) begin
        fails = fails + 1;
        if (fails <= 5) $display("vector %0d: %0d mismatches (A rtl %0d exp %0d)", v, bad, A_out, eA);
      end
      @(posedge clk);
    end
    $display("W8A8_QA n=%0d vectors=%0d mismatches=%0d cycles=%0d cycles_zero=%0d", N, nvec, fails, cyc_nz, cyc_z);
    $finish;
  end
endmodule
