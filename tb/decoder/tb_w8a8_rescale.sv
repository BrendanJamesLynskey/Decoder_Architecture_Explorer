// tb_w8a8_rescale.sv - unit bench for w8a8_rescale.sv, w8a8_wide_rescale.sv (MODE 0 and 1) against model/golden_w8a8.py.
// Select the unit with -DUNIT_RESCALE, -DUNIT_SCORE or -DUNIT_PV. Vector file (+VFILE), decimal tokens, per vector:
//   UNIT_RESCALE: acc A C S y_expected      UNIT_SCORE: acc A_q A_k y_expected      UNIT_PV: acc A_p y_expected
// Inputs go in back to back with random bubbles; outputs are compared in order. Prints
// W8A8_<unit> vectors=<n> mismatches=<m> latency=<clocks>. Run by scripts/w8a8_units.py.
`timescale 1ns/1ps
module tb_w8a8_rescale;
`ifdef UNIT_RESCALE
  localparam string NAME = "RESCALE";
  localparam int AW = 23;
`elsif UNIT_SCORE
  localparam string NAME = "SCORE";
  localparam int AW = 38;
`else
  localparam string NAME = "PV";
  localparam int AW = 38;
`endif
  logic clk = 0, rst_n = 0, in_valid = 0;
  logic signed [AW-1:0] acc = 0;
  logic [15:0] a1 = 0, a2 = 0;
  logic [17:0] C = 0;
  logic [5:0] S = 0;
  logic signed [15:0] y;
  logic valid;
`ifdef UNIT_RESCALE
  w8a8_rescale dut (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .acc(acc), .A(a1), .C(C), .S(S), .y(y), .valid(valid));
`elsif UNIT_SCORE
  w8a8_wide_rescale #(.MODE(0), .ACCW(AW)) dut (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .acc(acc), .a1(a1), .a2(a2), .y(y), .valid(valid));
`else
  w8a8_wide_rescale #(.MODE(1), .ACCW(AW)) dut (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .acc(acc), .a1(a1), .a2(a2), .y(y), .valid(valid));
`endif
  always #5 clk = ~clk;

  localparam int MAXV = 40000;
  longint m_acc [0:MAXV-1];
  integer m_a1 [0:MAXV-1], m_a2 [0:MAXV-1], m_C [0:MAXV-1], m_S [0:MAXV-1], m_y [0:MAXV-1];
  integer fd, nvec, v, tmp, got, fails, lat;
  longint lacc;
  integer la1, la2, lC, lS, ly;
  string vfile;

  always @(posedge clk) if (valid) begin
    if (got < nvec) begin
      if (y !== m_y[got]) begin
        fails = fails + 1;
        if (fails <= 5) $display("vector %0d: rtl %0d exp %0d", got, y, m_y[got]);
      end
    end
    got = got + 1;
  end

  initial begin
    if (!$value$plusargs("VFILE=%s", vfile)) $fatal(1, "+VFILE missing");
    if (!$value$plusargs("NVEC=%d", nvec)) $fatal(1, "+NVEC missing");
    if (nvec > MAXV) $fatal(1, "NVEC too large");
    fd = $fopen(vfile, "r");
    if (fd == 0) $fatal(1, "cannot open vector file");
    for (v = 0; v < nvec; v = v + 1) begin
`ifdef UNIT_RESCALE
      tmp = $fscanf(fd, "%d %d %d %d %d", lacc, la1, lC, lS, ly);
`elsif UNIT_SCORE
      tmp = $fscanf(fd, "%d %d %d %d", lacc, la1, la2, ly);
`else
      tmp = $fscanf(fd, "%d %d %d", lacc, la1, ly);
`endif
      m_acc[v] = lacc; m_a1[v] = la1; m_a2[v] = la2; m_C[v] = lC; m_S[v] = lS; m_y[v] = ly;
    end
    got = 0; fails = 0;
    repeat (3) @(posedge clk);
    rst_n = 1;
    // latency probe: one vector alone
    @(posedge clk); #1 in_valid = 1; acc = m_acc[0]; a1 = m_a1[0]; a2 = m_a2[0]; C = m_C[0]; S = m_S[0];
    @(posedge clk); #1 in_valid = 0; lat = 1;
    while (!valid) begin @(posedge clk); #1 lat = lat + 1; if (lat > 100) $fatal(1, "timeout"); end
    repeat (3) @(posedge clk);
    got = 0;   // the probe result was checked by the monitor as vector 0; drop it and run the full stream
    fails = 0;
    for (v = 0; v < nvec; v = v + 1) begin
      if ($urandom % 8 == 0) begin
        #1 in_valid = 0;
        @(posedge clk);
      end
      #1 in_valid = 1; acc = m_acc[v]; a1 = m_a1[v]; a2 = m_a2[v]; C = m_C[v]; S = m_S[v];
      @(posedge clk);
    end
    #1 in_valid = 0;
    repeat (10) @(posedge clk);
    if (got != nvec) fails = fails + 1000000;
    $display("W8A8_%s vectors=%0d mismatches=%0d latency=%0d", NAME, nvec, fails, lat);
    $finish;
  end
endmodule
