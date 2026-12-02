// =============================================================================
// tb_engine_compare.sv - token_engine vs model/golden_engine.py (stimulus + dump)
// =============================================================================
// Driven by scripts/engine_vs_rtl.py. Loads three weight images over the engine's weight bus (2 cycles per write),
// then runs a command file and dumps, per token, the output and every intermediate the script compares.
//
// Plusargs:
//   +W0=<hex> +W1=<hex>   layer images, 0xC240 words each (layer address map)
//   +WG=<hex>             global image, 0xA080 words: tok 0x0000.., pos 0x8000.., lnf gamma 0xA000.., beta 0xA040..
//   +CFILE=<txt>          commands, one per line: "R" (sequence reset) | "S <seed hex>" | "T <token> <mode> <k>"
//                         | "P <token>" (prefill, REQ-FUN-6) | "M <word> <hex>" (token-mask word, REQ-FUN-5)
//                         | "A" (allow all tokens)
//   +OFILE=<path>         dump
// =============================================================================
`timescale 1ns / 1ps

module tb_engine_compare;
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
    .mask_wr(mask_wr), .mask_addr(mask_addr), .mask_data(mask_data), .mask_all(mask_all), .token_out(token_out), .valid(valid), .refused(refused), .busy(busy),
    .context_full(context_full), .pos(pos));

  always #5 clk = ~clk;

  // Logits as the LM head produces them (row finished: state S_LMH, j_cnt == 64)
  reg signed [15:0] logits [0:511];
  always @(posedge clk)
    if (dut.state == 4'd8 && dut.j_cnt == 7'd64) logits[dut.v_cnt] <= dut.lm_logit_fin;

  reg [15:0] w0 [0:49727];
  reg [15:0] w1 [0:49727];
  reg [15:0] wg [0:41087];
  reg [8*256-1:0] f0, f1, fg, cfile, ofile;
  integer fd, cf, i, n, tk, cyc, ok, r, p_before;
  reg [8*4-1:0] op;
  integer a1, a2, a3;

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
        $fwrite(fd, "RESET\n");
      end else if (op == "S") begin
        r = $fscanf(cf, "%h", a1);
        @(posedge clk); seed_wr <= 1; seed_data <= a1; @(posedge clk); seed_wr <= 0;
        $fwrite(fd, "SEED %h\n", a1);
      end else if (op == "M") begin
        r = $fscanf(cf, "%d %h", a1, a2);
        @(posedge clk); mask_wr <= 1; mask_addr <= a1; mask_data <= a2; @(posedge clk); mask_wr <= 0;
        $fwrite(fd, "MASK %0d %h\n", a1, a2);
      end else if (op == "A") begin
        @(posedge clk); mask_all <= 1; @(posedge clk); mask_all <= 0;
        $fwrite(fd, "MASK ALL\n");
      end else if (op == "T" || op == "P") begin
        if (op == "T") r = $fscanf(cf, "%d %d %d", a1, a2, a3);
        else begin r = $fscanf(cf, "%d", a1); a2 = 0; a3 = 1; end
        @(posedge clk);
        p_before = pos;   // sampled at a clock edge after any reset (reading it in the reset's own time step races the RTL)
        token_in <= a1; topk_mode <= a2; k <= a3; prefill <= (op == "P"); start <= 1;
        @(posedge clk); start <= 0; prefill <= 0;
        cyc = 1; ok = 1;
        while (!valid && !refused && ok) begin
          @(posedge clk); cyc = cyc + 1;
          if (cyc > 1000000) ok = 0;
        end
        if (!ok) begin
          $fwrite(fd, "TOKEN %0d TIMEOUT\n", tk); $display("TOKEN %0d TIMEOUT", tk); $fclose(fd); $finish;
        end
        if (refused) begin
          $fwrite(fd, "TOKEN %0d REFUSED POS %0d FULL %0d\n", tk, p_before, context_full);
        end else begin
          $fwrite(fd, "TOKEN %0d POS %0d CYCLES %0d OUT %0d FULL %0d%s\n", tk, p_before, cyc, token_out, context_full,
                  dut.prefill_r ? " PREFILL" : "");
          $fwrite(fd, "embedding"); for (i = 0; i < D_MODEL; i++) $fwrite(fd, " %h", dut.emb[i]); $fwrite(fd, "\n");
          $fwrite(fd, "layer0"); for (i = 0; i < D_MODEL; i++) $fwrite(fd, " %h", dut.l0_out[i]); $fwrite(fd, "\n");
          $fwrite(fd, "layer1"); for (i = 0; i < D_MODEL; i++) $fwrite(fd, " %h", dut.l1_out[i]); $fwrite(fd, "\n");
          if (!dut.prefill_r) begin
          $fwrite(fd, "lnf"); for (i = 0; i < D_MODEL; i++) $fwrite(fd, " %h", dut.lnf_out[i]); $fwrite(fd, "\n");
          $fwrite(fd, "logits"); for (i = 0; i < 512; i++) $fwrite(fd, " %h", logits[i]); $fwrite(fd, "\n");
          if (dut.topk_r) begin
            $fwrite(fd, "topk_id"); for (i = 0; i < dut.k_r; i++) $fwrite(fd, " %h", dut.tk_id[i]); $fwrite(fd, "\n");
            $fwrite(fd, "topk_probs"); for (i = 0; i < dut.k_r; i++) $fwrite(fd, " %h", dut.pr[i]); $fwrite(fd, "\n");
            $fwrite(fd, "draw %h %h\n", dut.r_draw, dut.total);
          end
          end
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
