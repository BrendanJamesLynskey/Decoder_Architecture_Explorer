// =============================================================================
// tb_engine_size_probe.sv - cycles per token of a resized engine (simulation-only probe, no RTL change)
// =============================================================================
// Used by scripts/inv01_resize_probe.py with a copy of transformer_pkg.sv whose size localparams are changed. Fills
// every weight region with small random words over the weight bus (the data are not a model: the check is on the
// cycle schedule only, because the address strides of token_engine.sv are hard-coded for d_model 64), then runs a
// fixed list of tokens and prints "TOKEN <i> POS <p> KIND <G|P> CYCLES <c>".
// =============================================================================
`timescale 1ns / 1ps

module tb_engine_size_probe;
  import transformer_pkg::*;

  logic clk = 0, rst_n = 0;
  logic wl_en = 0;
  logic [17:0] wl_addr = 0;
  logic signed [15:0] wl_data = 0;
  logic seq_reset = 0, seed_wr = 0, topk_mode = 0, start = 0;
  logic [31:0] seed_data = 0;
  logic [3:0] k = 1;
  logic [8:0] token_in = 0;
  logic prefill = 0, mask_wr = 0, mask_all = 0;
  logic [3:0] mask_addr = 0;
  logic [31:0] mask_data = 0;
  wire  [8:0] token_out;
  wire  valid, refused, busy, context_full;
  wire  [7:0] pos;

  token_engine dut (
    .clk(clk), .rst_n(rst_n), .wl_en(wl_en), .wl_addr(wl_addr), .wl_data(wl_data),
    .seq_reset(seq_reset), .seed_wr(seed_wr), .seed_data(seed_data), .topk_mode(topk_mode), .k(k),
    .start(start), .token_in(token_in), .prefill(prefill),
    .mask_wr(mask_wr), .mask_addr(mask_addr), .mask_data(mask_data), .mask_all(mask_all), .token_out(token_out),
    .valid(valid), .refused(refused), .busy(busy), .context_full(context_full), .pos(pos));

  always #5 clk = ~clk;

  integer i, cyc, ok, tk, p_before;
  reg [31:0] lfsr;
  reg [3:0] kinds [0:5];

  task automatic wr(input [17:0] addr, input [15:0] data);
    @(posedge clk); wl_en <= 1; wl_addr <= addr; wl_data <= data;
    @(posedge clk); wl_en <= 0;
  endtask

  initial begin
    lfsr = 32'h1234567;
    kinds[0] = 0; kinds[1] = 0; kinds[2] = 1; kinds[3] = 0; kinds[4] = 1; kinds[5] = 0;
    repeat (5) @(posedge clk);
    rst_n = 1;
    repeat (3) @(posedge clk);
    for (i = 0; i < 3 * 65536; i++) begin
      lfsr = lfsr ^ (lfsr << 13); lfsr = lfsr ^ (lfsr >> 17); lfsr = lfsr ^ (lfsr << 5);
      wr({i[17:16] == 2'd3 ? 2'd2 : i[17:16], i[15:0]}, {{9{lfsr[7]}}, lfsr[6:0]} >>> 2);
    end
    repeat (5) @(posedge clk);
    for (tk = 0; tk < 6; tk++) begin
      @(posedge clk);
      p_before = pos;
      token_in <= 9'd17 + tk; topk_mode <= 0; k <= 1; prefill <= (kinds[tk] == 1); start <= 1;
      @(posedge clk); start <= 0; prefill <= 0;
      cyc = 1; ok = 1;
      while (!valid && !refused && ok) begin
        @(posedge clk); cyc = cyc + 1;
        if (cyc > 1000000) ok = 0;
      end
      if (!ok) begin $display("TOKEN %0d TIMEOUT", tk); $finish; end
      $display("TOKEN %0d POS %0d KIND %s CYCLES %0d", tk, p_before, kinds[tk] ? "P" : "G", cyc);
      repeat (2) @(posedge clk);
    end
    $display("TB_DONE");
    $finish;
  end
endmodule
