// Activity bench for the LayerNorm power measurement (spec/layer_norm v2 power targets).
// +MODE=active: one vector every 20,000 clocks (the engine's duty cycle), 5 vectors from spec/layer_norm/vectors.hex.
// +MODE=idle:   10,000 clocks with no start.  Clock 50 MHz. Inputs held from start to valid, as the spec requires.
`timescale 1ns / 1ps
module tb_ln_power;
  import transformer_pkg::*;
  logic clk = 0, rst_n = 0, start = 0;
  always #10 clk = ~clk;
  logic signed [63:0][15:0] x, g, b;
  wire  signed [63:0][15:0] y;
  wire valid;
`ifdef NETLIST
  // routed netlist (write_verilog -mode funcsim): every array element is its own port; connections generated
  layer_norm dut (.clk(clk), .rst_n(rst_n), .start(start), .valid(valid),
`include "ln_net_conn.svh"
  );
`else
  layer_norm dut (.clk(clk), .rst_n(rst_n), .start(start), .x_in(x), .gamma(g), .beta(b), .y_out(y), .valid(valid));
`endif
  reg [15:0] mem [0:2026*256-1];
  reg [8*16-1:0] mode;
  integer v, i;
  initial begin
    if (!$value$plusargs("MODE=%s", mode)) mode = "active";
    $readmemh("../../spec/layer_norm/vectors.hex", mem);
    x = '0; g = '0; b = '0;
    repeat (4) @(negedge clk); rst_n = 1;
    repeat (4) @(negedge clk);
    $display("ACTIVITY_START");
    if (mode == "idle") repeat (10000) @(negedge clk);
    else for (v = 0; v < 5; v++) begin
      for (i = 0; i < 64; i++) begin
        x[i] = mem[(100 + v) * 256 + i]; g[i] = mem[(100 + v) * 256 + 64 + i]; b[i] = mem[(100 + v) * 256 + 128 + i];
      end
      @(negedge clk); start = 1; @(negedge clk); start = 0;
      repeat (19998) @(negedge clk);
    end
    $display("ACTIVITY_END");
    $finish;
  end
endmodule
