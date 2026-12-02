// =============================================================================
// tb_golden_compare.sv - Streaming Decoder vs Python Golden Model (stimulus + dump)
// =============================================================================
// Driven by scripts/golden_vs_rtl.py. Loads a weight image over the weight-loading bus (same address map and
// 2-cycle write pattern as tb_transformer_decoder_stream.sv), runs a list of tokens through
// transformer_decoder_top_stream and dumps the output and the internal intermediates of every token, so the
// script can compare them bit for bit with model/golden.py.
//
// Plusargs:
//   +WFILE=<hex>   weight image, 0xC240 lines of 4 hex digits, one per bus address
//   +TFILE=<hex>   token file: per token 65 lines = seq_pos, then 64 embedding words
//   +NTOK=<n>      number of tokens in TFILE
//   +OFILE=<path>  output dump
//   +ZEROKV=0      leave the KV BRAMs uninitialised (X) instead of zeroing them (default: zero)
// =============================================================================
`timescale 1ns / 1ps

module tb_golden_compare;
  import transformer_pkg::*;

  logic     clk, rst_n, start, valid;
  logic signed [D_MODEL-1:0][DATA_WIDTH-1:0] token_emb;
  logic signed [D_MODEL-1:0][DATA_WIDTH-1:0] out_emb;
  reg [6:0] seq_pos;

  logic     wl_en;
  logic [15:0] wl_addr;
  reg signed [15:0]    wl_data;

  transformer_decoder_top_stream dut (
    .layer(1'b0), .wl_layer(1'b0),
    .clk(clk), .rst_n(rst_n),
    .wl_en(wl_en), .wl_addr(wl_addr), .wl_data(wl_data),
    .start(start), .token_emb(token_emb), .seq_pos(seq_pos),
    .out_emb(out_emb), .valid(valid)
  );

  initial clk = 0;
  always #5 clk = ~clk;

  reg [15:0] wimg [0:49727];       // 0xC240 words
  reg [15:0] tbuf [0:65*1024-1];   // up to 1024 tokens
  integer ntok, zerokv, fd, tk, i, h, t, p, cyc, ok;
  reg [8*256-1:0] wfile, tfile, ofile;


  initial begin
    if (!$value$plusargs("WFILE=%s", wfile)) begin $display("missing +WFILE"); $finish; end
    if (!$value$plusargs("TFILE=%s", tfile)) begin $display("missing +TFILE"); $finish; end
    if (!$value$plusargs("OFILE=%s", ofile)) begin $display("missing +OFILE"); $finish; end
    if (!$value$plusargs("NTOK=%d", ntok)) begin $display("missing +NTOK"); $finish; end
    if (!$value$plusargs("ZEROKV=%d", zerokv)) zerokv = 1;
    $readmemh(wfile, wimg);
    $readmemh(tfile, tbuf);
    fd = $fopen(ofile, "w");

    rst_n = 0; start = 0; seq_pos = 0; wl_en = 0; wl_addr = 0; wl_data = 0;
    for (i = 0; i < D_MODEL; i = i + 1) token_emb[i] = 0;

    // The KV-cache BRAMs have no reset and no init file: without this they hold X until first written.
    if (zerokv != 0)
      for (i = 0; i < MAX_SEQ_LEN * D_MODEL; i = i + 1) begin
        dut.u_k_cache.u_bram.mem[i] = 16'h0000;
        dut.u_v_cache.u_bram.mem[i] = 16'h0000;
      end

    repeat (5) @(posedge clk);
    rst_n = 1;
    repeat (3) @(posedge clk);

    // Weight load: one bus write every second cycle, addresses 0 .. 0xC23F
    for (i = 0; i < 49728; i = i + 1) begin
      @(posedge clk);
      wl_en   <= 1'b1;
      wl_addr <= i[15:0];
      wl_data <= wimg[i];
      @(posedge clk);
      wl_en <= 1'b0;
    end
    repeat (5) @(posedge clk);

    for (tk = 0; tk < ntok; tk = tk + 1) begin
      seq_pos = tbuf[tk*65][6:0];
      for (i = 0; i < D_MODEL; i = i + 1) token_emb[i] = tbuf[tk*65 + 1 + i];
      repeat (3) @(posedge clk);
      start = 1;
      @(posedge clk);
      start = 0;
      cyc = 0; ok = 1;
      while (!valid && ok) begin
        @(posedge clk);
        cyc = cyc + 1;
        if (cyc > 400000) ok = 0;
      end
      if (!ok) begin
        $display("TOKEN %0d TIMEOUT", tk);
        $fwrite(fd, "TOKEN %0d TIMEOUT\n", tk);
        $fclose(fd);
        $finish;
      end
      @(posedge clk);
      p = seq_pos;
      $fwrite(fd, "TOKEN %0d POS %0d CYCLES %0d\n", tk, p, cyc);
      $fwrite(fd, "token_emb"); for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", token_emb[i]); $fwrite(fd, "\n");
      $fwrite(fd, "ln1");       for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.ln1_out[i]); $fwrite(fd, "\n");
      $fwrite(fd, "q");         for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.u_mha.q_vec[i]); $fwrite(fd, "\n");
      $fwrite(fd, "k");         for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.u_mha.k_vec[i]); $fwrite(fd, "\n");
      $fwrite(fd, "v");         for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.u_mha.v_vec[i]); $fwrite(fd, "\n");
      for (h = 0; h < N_HEADS; h = h + 1) begin
        $fwrite(fd, "scores%0d", h); for (t = 0; t <= p; t = t + 1) $fwrite(fd, " %h", dut.u_decoder.u_mha.head_scores[h][t]); $fwrite(fd, "\n");
      end
      for (h = 0; h < N_HEADS; h = h + 1) begin
        $fwrite(fd, "probs%0d", h); for (t = 0; t <= p; t = t + 1) $fwrite(fd, " %h", dut.u_decoder.u_mha.head_probs[h][t]); $fwrite(fd, "\n");
      end
      for (h = 0; h < N_HEADS; h = h + 1) begin
        $fwrite(fd, "probsfull%0d", h); for (t = 0; t < MAX_SEQ_LEN; t = t + 1) $fwrite(fd, " %h", dut.u_decoder.u_mha.head_probs[h][t]); $fwrite(fd, "\n");
      end
      $fwrite(fd, "head_out");  for (h = 0; h < N_HEADS; h = h + 1) for (i = 0; i < D_HEAD; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.u_mha.head_out[h][i]); $fwrite(fd, "\n");
      $fwrite(fd, "attn_out");  for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.attn_out[i]); $fwrite(fd, "\n");
      $fwrite(fd, "residual1"); for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.residual1[i]); $fwrite(fd, "\n");
      $fwrite(fd, "ln2");       for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.ln2_out[i]); $fwrite(fd, "\n");
      $fwrite(fd, "ffn_hidden"); for (i = 0; i < D_FF; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.u_ffn.hidden[i]); $fwrite(fd, "\n");
      $fwrite(fd, "ffn_out");   for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", dut.u_decoder.ffn_out[i]); $fwrite(fd, "\n");
      $fwrite(fd, "final");     for (i = 0; i < D_MODEL; i = i + 1) $fwrite(fd, " %h", out_emb[i]); $fwrite(fd, "\n");
      $display("TOKEN %0d POS %0d CYCLES %0d", tk, p, cyc);
      repeat (4) @(posedge clk);
    end
    $fclose(fd);
    $display("TB_DONE");
    $finish;
  end
endmodule
