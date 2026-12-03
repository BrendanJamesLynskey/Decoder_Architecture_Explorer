// =============================================================================
// tb_engine_stage_probe.sv - cycles per stage for every token (simulation-only probe, no RTL change)
// =============================================================================
// Driven by scripts/inv01_probe.py. Same stimulus as tb_engine_compare.sv (weight images, command file), but instead
// of dumping intermediates it attributes every counted clock cycle (start accepted to valid, as in
// scripts/engine_vs_rtl.py) to a stage, read from the engine and decoder state registers through the hierarchy.
//
// Stages (index: name), repeated per layer for 2..:
//   0 start_done  engine idle on the start edge and the S_DONE return
//   1 embedding
//   2 sample_lnf  final LayerNorm
//   3 lmhead_row  LM-head row with the 65-cycle read-and-accumulate loop
//   4 lmhead_masked  masked row skipped in one cycle
//   5 topk_softmax  S_SM, S_SMW
//   6 sample_tail   S_CUM, S_DRAW, S_PICK
//   7.. per layer (13 each): handoff, ln1, qkv, kv_write, score, softmax, wsum, oproj, res1, ln2, ffn, res2, other
//
// Plusargs as tb_engine_compare.sv. Dump line per token:
//   TOKEN <i> POS <p> CYCLES <c> OUT <o> KIND <P|T> TOPK <0|1> K <k> ALLOWED <n>
//   STG <40 counts>
// =============================================================================
`timescale 1ns / 1ps

module tb_engine_stage_probe;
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

  localparam NSTG = 7 + 13 * 2;
  integer stg [0:NSTG-1];

  reg [15:0] w0 [0:49727];
  reg [15:0] w1 [0:49727];
  reg [15:0] wg [0:41087];
  reg [8*256-1:0] f0, f1, fg, cfile, ofile;
  integer fd, cf, i, n, tk, cyc, ok, r, p_before, n_allowed;
  reg [8*4-1:0] op;
  integer a1, a2, a3;

  // Stage of the cycle that is ending now (state registers read before the clock edge's updates)
  function automatic integer stage_now();
    integer layer, base, ds, ms;
    ds = dut.u_core.u_decoder.state;
    ms = dut.u_core.u_decoder.u_mha.state;
    case (dut.state)
      0, 13: stage_now = 0;
      1: stage_now = 1;
      6, 7: stage_now = 2;
      8: begin
        if (dut.j_cnt == 0 && !dut.allow[dut.v_cnt]) stage_now = 4; else stage_now = 3;
      end
      9, 10: stage_now = 5;
      11, 12, 15: stage_now = 6;
      default: begin   // 2 S_L0, 3 S_L0W, 4 S_L1, 5 S_L1W, 14 S_L1D
        layer = (dut.state == 2 || dut.state == 3) ? 0 : 1;
        base = 7 + 13 * layer;
        case (ds)
          1, 2: stage_now = base + 1;
          3, 4: begin
            if (ds == 3) stage_now = base + 2;
            else case (ms)
              1, 2, 3: stage_now = base + 2;
              4, 19: stage_now = base + 3;
              5, 6, 7: stage_now = base + 4;
              8, 9, 10: stage_now = base + 5;
              11, 12, 13: stage_now = base + 6;
              14, 15, 16, 17, 18: stage_now = base + 7;
              default: stage_now = base + 12;   // mha idle on the start edge
            endcase
          end
          5: stage_now = base + 8;
          6, 7: stage_now = base + 9;
          8, 9: stage_now = base + 10;
          10: stage_now = base + 11;
          default: stage_now = base + 0;        // decoder idle/done: hand-off between engine and core
        endcase
      end
    endcase
  endfunction

  task automatic count_cycle();
    integer s;
    s = stage_now();
    stg[s] = stg[s] + 1;
    cyc = cyc + 1;
  endtask

  task automatic wr(input [17:0] addr, input [15:0] data);
    @(posedge clk); wl_en <= 1; wl_addr <= addr; wl_data <= data;
    @(posedge clk); wl_en <= 0;
  endtask

  initial begin
    if (!$value$plusargs("W0=%s", f0)) $fatal(1, "+W0");
    if (!$value$plusargs("W1=%s", f1)) $fatal(1, "+W1");
    if (!$value$plusargs("WG=%s", fg)) $fatal(1, "+WG");
    if (!$value$plusargs("CFILE=%s", cfile)) $fatal(1, "+CFILE");
    if (!$value$plusargs("OFILE=%s", ofile)) $fatal(1, "+OFILE");
    $readmemh(f0, w0); $readmemh(f1, w1); $readmemh(fg, wg);
    fd = $fopen(ofile, "w");
    cf = $fopen(cfile, "r");
    repeat (5) @(posedge clk);
    rst_n = 1;
    repeat (3) @(posedge clk);
    for (i = 0; i < 49728; i++) wr({2'd0, i[15:0]}, w0[i]);
    for (i = 0; i < 49728; i++) wr({2'd1, i[15:0]}, w1[i]);
    for (i = 0; i < 41088; i++) wr({2'd2, i[15:0]}, wg[i]);
    repeat (5) @(posedge clk);

    tk = 0;
    n = 1;
    while (n == 1) begin
      n = $fscanf(cf, "%s", op);
      if (n != 1) begin
      end else if (op == "R") begin
        @(posedge clk); seq_reset <= 1; @(posedge clk); seq_reset <= 0;
      end else if (op == "S") begin
        r = $fscanf(cf, "%h", a1);
        @(posedge clk); seed_wr <= 1; seed_data <= a1; @(posedge clk); seed_wr <= 0;
      end else if (op == "M") begin
        r = $fscanf(cf, "%d %h", a1, a2);
        @(posedge clk); mask_wr <= 1; mask_addr <= a1; mask_data <= a2; @(posedge clk); mask_wr <= 0;
      end else if (op == "A") begin
        @(posedge clk); mask_all <= 1; @(posedge clk); mask_all <= 0;
      end else if (op == "T" || op == "P") begin
        if (op == "T") r = $fscanf(cf, "%d %d %d", a1, a2, a3);
        else begin r = $fscanf(cf, "%d", a1); a2 = 0; a3 = 1; end
        @(posedge clk);
        p_before = pos;
        n_allowed = 0;
        for (i = 0; i < 512; i++) if (dut.allow[i]) n_allowed = n_allowed + 1;
        for (i = 0; i < NSTG; i++) stg[i] = 0;
        token_in <= a1; topk_mode <= a2; k <= a3; prefill <= (op == "P"); start <= 1;
        @(posedge clk); start <= 0; prefill <= 0;
        cyc = 0; count_cycle(); ok = 1;
        while (!valid && !refused && ok) begin
          @(posedge clk); count_cycle();
          if (cyc > 1000000) ok = 0;
        end
        if (!ok) begin
          $fwrite(fd, "TOKEN %0d TIMEOUT\n", tk); $display("TOKEN %0d TIMEOUT", tk); $fclose(fd); $finish;
        end
        if (refused) begin
          $fwrite(fd, "TOKEN %0d REFUSED POS %0d\n", tk, p_before);
        end else begin
          $fwrite(fd, "TOKEN %0d POS %0d CYCLES %0d OUT %0d KIND %s TOPK %0d K %0d ALLOWED %0d\n", tk, p_before, cyc,
                  token_out, (op == "P") ? "P" : "T", dut.topk_r, dut.k_r, n_allowed);
          $fwrite(fd, "STG"); for (i = 0; i < NSTG; i++) $fwrite(fd, " %0d", stg[i]); $fwrite(fd, "\n");
        end
        $display("TOKEN %0d POS %0d CYCLES %0d", tk, p_before, cyc);
        tk = tk + 1;
        repeat (2) @(posedge clk);
      end
    end
    $fclose(fd);
    $display("TB_DONE");
    $finish;
  end
endmodule
