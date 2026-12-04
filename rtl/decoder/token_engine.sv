// =============================================================================
// token_engine.sv - token in, next token out (REQ-FUN-1..4)
// =============================================================================
// The whole model in the fabric: embedding -> layer 0 -> layer 1 -> final LayerNorm -> tied LM head -> sampler.
// Specification: model/golden_engine.py (bit-exact), arithmetic choices in model/ENGINE_NOTES.md.
//
//   embedding  e[d] = sat(tok[id][d] + pos[p][d])
//   layers     one transformer_decoder_top_stream core run twice (N_LAYERS = 2: weights and KV cache banked by layer)
//   final LN   layer_norm (D7/D11 exact-variance version)
//   LM head    logit[v] = sat16((sum_j f[j] * tok[v][j]) >>> 8), 40-bit accumulator; tok BRAM shared with the
//              embedding (tied weights). One MAC per cycle in this first version (512 x 64 cycles).
//   greedy     argmax, ties to the lowest ID (strict >, scanned from ID 0)
//   top-k      k = 2..8: sorted insertion register (ties to the lower ID) filled while the logits stream out;
//              probabilities from softmax_unit over the k logits; xorshift32 draw; first running sum > r
//
// Weight-loading bus (wl_addr[17:16] selects the region; 2 cycles per write as in the layer benches):
//   0: layer 0 image (layer address map 0x0000..0xC23F)    1: layer 1 image
//   2: tok 0x0000..0x7FFF (id*64 + d), pos 0x8000..0x9FFF (p*64 + d), lnf gamma 0xA000..0xA03F, lnf beta 0xA040..0xA07F
//
// Control: seq_reset (pulse) returns to position 0 and clears context_full (REQ-FUN-4; old KV entries are never read
// because attention only covers positions 0..p and position p is written before it is read). seed_wr loads the
// xorshift32 state (0 becomes 0x2545F491). start with token_in runs one token at position pos; after position 127,
// context_full is set and a further start is refused (refused pulse, no state change; REQ-FUN-3).
//
// Agent-oriented features (2 Dec 2026):
//   Token mask (REQ-FUN-5, constrained decoding). A 512-bit allow register, all ones after reset. mask_wr writes
//   word mask_addr (bit b of word w = token 32w + b); mask_all sets every bit. Only allowed tokens can come out of
//   greedy or top-k; with fewer than k allowed, top-k samples among those there are. Masked rows of the LM head are
//   skipped (1 cycle instead of 65), so a tight mask also makes the token faster. A non-prefill start with an empty
//   mask is refused. A sequence reset leaves the mask alone.
//   Prefill mode (REQ-FUN-6). start with prefill = 1 runs embedding and both layers (filling the KV caches) and
//   skips the final LayerNorm, LM head and sampler: valid pulses, token_out keeps its old value, the random state is
//   untouched. For prompt tokens whose prediction is thrown away anyway.
// =============================================================================

module token_engine
  import transformer_pkg::*;
#(
  parameter int VOCAB = 512,
  parameter int TOPK_MAX = 8
)(
  input  logic        clk,
  input  logic        rst_n,

  input  logic        wl_en,
  input  logic [17:0] wl_addr,
  input  logic signed [15:0] wl_data,

  input  logic        seq_reset,
  input  logic        seed_wr,
  input  logic [31:0] seed_data,
  input  logic        topk_mode,        // 0 = greedy, 1 = top-k
  input  logic [3:0]  k,                // 1..8 (k = 1 is greedy and does not draw)

  input  logic        start,
  input  logic [8:0]  token_in,
  input  logic        prefill,          // REQ-FUN-6: layers only, no prediction

  input  logic        mask_wr,          // REQ-FUN-5: write one 32-bit word of the token mask
  input  logic [3:0]  mask_addr,
  input  logic [31:0] mask_data,
  input  logic        mask_all,         // allow every token

  output reg   [8:0]  token_out,
  output reg          valid,            // one-cycle pulse with token_out
  output reg          refused,          // one-cycle pulse: start while context_full
  output wire         busy,
  output reg          context_full,
  output reg   [7:0]  pos               // next position to be processed (0..128)
);

  localparam int D = D_MODEL;
  localparam [31:0] SEED_ZERO_SUBST = 32'h2545F491;

  // ---------------------------------------------------------------------------------------------------------------
  // Weight loading: region decode
  // ---------------------------------------------------------------------------------------------------------------
  wire wl_l0  = wl_en && (wl_addr[17:16] == 2'd0);
  wire wl_l1  = wl_en && (wl_addr[17:16] == 2'd1);
  wire wl_g   = wl_en && (wl_addr[17:16] == 2'd2);
  wire we_tok = wl_g && (wl_addr[15] == 1'b0);
  wire we_pos = wl_g && (wl_addr[15:13] == 3'b100);
  wire we_lfg = wl_g && (wl_addr[15:6] == 10'b1010000000);   // 0xA000..0xA03F
  wire we_lfb = wl_g && (wl_addr[15:6] == 10'b1010000001);   // 0xA040..0xA07F

  logic signed [D-1:0][DATA_WIDTH-1:0] lnf_gamma, lnf_beta;
  always @(posedge clk) begin
    if (we_lfg) lnf_gamma[wl_addr[5:0]] <= wl_data;
    if (we_lfb) lnf_beta [wl_addr[5:0]] <= wl_data;
  end

  // ---------------------------------------------------------------------------------------------------------------
  // Token mask (REQ-FUN-5)
  // ---------------------------------------------------------------------------------------------------------------
  reg [VOCAB-1:0] allow;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n)        allow <= '1;
    else if (mask_all) allow <= '1;
    else if (mask_wr)  allow[mask_addr * 32 +: 32] <= mask_data;
  end
  wire mask_empty = ~|allow;

  // ---------------------------------------------------------------------------------------------------------------
  // tok (512 x 64) and pos (128 x 64) memories, single port, address muxed between loading and inference
  // ---------------------------------------------------------------------------------------------------------------
  logic [14:0] tok_raddr;
  logic [12:0] pos_raddr;
  wire  [15:0] tok_rdata, pos_rdata;
  bram_sp #(.DATA_WIDTH(16), .DEPTH(VOCAB * D)) u_tok (
    .clk(clk), .we(we_tok), .addr(we_tok ? wl_addr[14:0] : tok_raddr), .wdata(wl_data), .rdata(tok_rdata));
  bram_sp #(.DATA_WIDTH(16), .DEPTH(MAX_SEQ_LEN * D)) u_pos (
    .clk(clk), .we(we_pos), .addr(we_pos ? wl_addr[12:0] : pos_raddr), .wdata(wl_data), .rdata(pos_rdata));

  // ---------------------------------------------------------------------------------------------------------------
  // Layers and final LayerNorm
  // ---------------------------------------------------------------------------------------------------------------
  logic signed [D-1:0][DATA_WIDTH-1:0] emb, l0_out, lnf_out;
  wire  signed [D-1:0][DATA_WIDTH-1:0] core_out, l1_out;
  logic core_start, cur_layer, lnf_start;
  wire  lnf_valid;
  wire  core_valid;

  // One decoder core time-shared by the two layers (they run one after the other anyway): weights, LN parameters
  // and KV cache are banked by layer inside transformer_decoder_top_stream (N_LAYERS = 2).
  transformer_decoder_top_stream #(.N_LAYERS(2)) u_core (
    .clk(clk), .rst_n(rst_n), .layer(cur_layer), .wl_layer(wl_addr[16]),
    .wl_en(wl_l0 | wl_l1), .wl_addr(wl_addr[15:0]), .wl_data(wl_data),
    .start(core_start), .token_emb(cur_layer ? l0_out : emb), .seq_pos(pos[6:0]),
    .out_emb(core_out), .valid(core_valid));
  assign l1_out = core_out;     // valid after layer 1, held until the next token
  layer_norm #(.VEC_LEN(D)) u_lnf (
    .clk(clk), .rst_n(rst_n), .start(lnf_start), .x_in(l1_out), .gamma(lnf_gamma), .beta(lnf_beta),
    .y_out(lnf_out), .valid(lnf_valid));

  // ---------------------------------------------------------------------------------------------------------------
  // Top-k register and the k-way softmax
  // ---------------------------------------------------------------------------------------------------------------
  reg   [8:0]  tk_id  [TOPK_MAX];
  reg   signed [15:0] tk_val [TOPK_MAX];
  reg   [3:0]  tk_n;                       // entries filled (0..k)
  logic signed [TOPK_MAX-1:0][DATA_WIDTH-1:0] sm_in;
  wire  signed [TOPK_MAX-1:0][DATA_WIDTH-1:0] sm_probs;
  logic sm_start;
  wire  sm_valid;
  always @(*) for (int t = 0; t < TOPK_MAX; t++) sm_in[t] = tk_val[t];
  softmax_unit #(.VEC_LEN(TOPK_MAX)) u_sm (
    .clk(clk), .rst_n(rst_n), .start(sm_start), .valid_len({4'b0, k_r}), .scores(sm_in),
    .probs(sm_probs), .valid(sm_valid));

  // ---------------------------------------------------------------------------------------------------------------
  // Sequencer
  // ---------------------------------------------------------------------------------------------------------------
  localparam [3:0] S_IDLE = 0, S_EMB = 1, S_L0 = 2, S_L0W = 3, S_L1 = 4, S_L1W = 5, S_LNF = 6, S_LNFW = 7,
                   S_LMH = 8, S_SM = 9, S_SMW = 10, S_DRAW = 11, S_PICK = 12, S_DONE = 13, S_L1D = 14, S_CUM = 15;
  reg [3:0]  state;
  reg [8:0]  tok_id_r;
  reg [3:0]  k_r;
  reg        topk_r;
  reg        prefill_r;
  reg        have_best;                    // a (masked-in) logit has been seen this token
  reg [6:0]  d_cnt;                        // element counter, 0..64 (+1 for the read latency)
  reg [8:0]  v_cnt;                        // LM-head row
  reg [6:0]  j_cnt;                        // LM-head column, 0..64
  reg signed [39:0] lm_acc;
  // Top-k timing (LN-272): the logit that finishes a row is registered (fin_val_r, fin_id_r, fin_pend) and inserted
  // into the top-k list in the following cycle, which is the next row's first cycle (or later), so no cycle is lost
  // inside the LM head. S_SM waits one extra cycle (sm_settle) so the last row's insertion has landed: +1 cycle for
  // every top-k token, whatever the mask.
  reg signed [15:0] fin_val_r;
  reg [8:0]  fin_id_r;
  reg        fin_pend;
  reg        sm_settle;
  reg signed [15:0] logit;                 // last completed logit (debug/compare)
  reg [8:0]  best_id;
  reg signed [15:0] best_val;
  reg [31:0] rng;
  reg [15:0] r_draw;
  reg [11:0] total;

  assign busy = (state != S_IDLE);

  // xorshift32 step
  function automatic [31:0] xs32(input [31:0] x);
    reg [31:0] y;
    y = x ^ (x << 13);
    y = y ^ (y >> 17);
    y = y ^ (y << 5);
    return y;
  endfunction

  // Probabilities as an unpacked array (iverilog cannot part-select a variable element of a packed 2-D vector)
  wire [15:0] pr [TOPK_MAX];
  genvar gp;
  generate for (gp = 0; gp < TOPK_MAX; gp++) begin : g_pr
    assign pr[gp] = sm_probs[gp];
  end endgenerate

  // Draw pick: first candidate whose running probability sum exceeds r.
  // REQ-PERF-1: the running sums are registered in S_CUM (cum_r), the pick in S_PICK (pick_r).
  reg   [11:0] cum_r [TOPK_MAX];
  reg   [3:0]  pick_r;
  logic [11:0] cum_c [TOPK_MAX];
  always @(*) begin
    for (int t = 0; t < TOPK_MAX; t++)
      cum_c[t] = ((t == 0) ? 12'd0 : cum_c[t - 1]) + ((t < k_r) ? pr[t][11:0] : 12'd0);
  end
  logic [3:0] pick;
  logic       found;
  always @(*) begin
    found = 0; pick = k_r - 1;
    for (int t = 0; t < TOPK_MAX; t++)
      if (t < k_r && !found && cum_r[t] > {8'b0, r_draw}) begin pick = t[3:0]; found = 1; end
  end

  integer t2;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; valid <= 0; refused <= 0; context_full <= 0; pos <= 0; token_out <= 0;
      core_start <= 0; cur_layer <= 0; lnf_start <= 0; sm_start <= 0;
      d_cnt <= 0; v_cnt <= 0; j_cnt <= 0; lm_acc <= 0; logit <= 0; best_id <= 0; best_val <= 0;
      rng <= SEED_ZERO_SUBST; r_draw <= 0; total <= 0; pick_r <= 0; tk_n <= 0; k_r <= 1; topk_r <= 0; tok_id_r <= 0;
      prefill_r <= 0; have_best <= 0; fin_val_r <= 0; fin_id_r <= 0; fin_pend <= 0; sm_settle <= 0;
      tok_raddr <= 0; pos_raddr <= 0;
      for (t2 = 0; t2 < TOPK_MAX; t2++) begin tk_id[t2] <= 0; tk_val[t2] <= 0; end
      for (t2 = 0; t2 < D; t2++) begin emb[t2] <= 0; l0_out[t2] <= 0; end
    end else begin
      valid <= 0; refused <= 0; core_start <= 0; lnf_start <= 0; sm_start <= 0;
      if (seed_wr) rng <= (seed_data == 0) ? SEED_ZERO_SUBST : seed_data;

      // Insertion of the registered row logit into the top-k list (the case below can set fin_pend again only
      // 65 cycles later, so the two never overlap)
      fin_pend <= 0;
      if (fin_pend && ins_pos_fin < k_r) begin
        for (t2 = TOPK_MAX - 1; t2 > 0; t2--)
          if (t2 > ins_pos_fin) begin tk_id[t2] <= tk_id[t2 - 1]; tk_val[t2] <= tk_val[t2 - 1]; end
        tk_id[ins_pos_fin]  <= fin_id_r;
        tk_val[ins_pos_fin] <= fin_val_r;
        if (tk_n < k_r) tk_n <= tk_n + 1;
      end

      case (state)
        S_IDLE: begin
          if (seq_reset) begin
            pos <= 0;
            context_full <= 0;
          end else if (start) begin
            if (context_full || (!prefill && mask_empty)) refused <= 1;
            else begin
              tok_id_r  <= token_in;
              prefill_r <= prefill;
              topk_r    <= topk_mode && (k > 1);
              k_r       <= (k == 0) ? 4'd1 : (k > TOPK_MAX) ? TOPK_MAX[3:0] : k;
              d_cnt     <= 0;
              tok_raddr <= {token_in, 6'd0};
              pos_raddr <= {pos[6:0], 6'd0};
              state     <= S_EMB;
            end
          end
        end

        // Embedding: read 64 words of tok[id] and pos[p] (1-cycle read latency), saturating add
        S_EMB: begin
          if (d_cnt != 0) emb[d_cnt - 1] <= fp_sat_add(tok_rdata, pos_rdata);
          if (d_cnt == D) state <= S_L0;
          else begin
            tok_raddr <= {tok_id_r, d_cnt[5:0] + 6'd1};
            pos_raddr <= {pos[6:0], d_cnt[5:0] + 6'd1};
          end
          d_cnt <= d_cnt + 1;
        end

        S_L0:  begin cur_layer <= 0; core_start <= 1; state <= S_L0W; end
        S_L0W: if (core_valid && !core_start) begin l0_out <= core_out; cur_layer <= 1; state <= S_L1; end
        S_L1:  begin core_start <= 1; state <= S_L1W; end
        S_L1W: if (core_valid && !core_start) state <= S_L1D;
        S_L1D: if (!core_valid) state <= prefill_r ? S_DONE : S_LNF;   // let the core's valid drop first
        S_LNF: begin lnf_start <= 1; state <= S_LNFW; end
        S_LNFW: if (lnf_valid && !lnf_start) begin
          state     <= S_LMH;
          v_cnt     <= 0;
          j_cnt     <= 0;
          lm_acc    <= 0;
          tk_n      <= 0;
          have_best <= 0;
          tok_raddr <= 0;                    // tok[0][0]
        end

        // LM head: row v, column j; the BRAM word for (v, j) arrives one cycle after its address
        S_LMH: begin
          if (j_cnt == 0 && !allow[v_cnt]) begin   // masked row (REQ-FUN-5): skip it in one cycle
            if (v_cnt == VOCAB - 1) state <= topk_r ? S_SM : S_DONE;
            else begin
              v_cnt     <= v_cnt + 1;
              tok_raddr <= {v_cnt + 9'd1, 6'd0};
            end
          end else if (j_cnt == 0) begin     // first cycle of a row: data for column 0 is not here yet
            tok_raddr <= {v_cnt, 6'd1};
            j_cnt     <= 1;
          end else begin
            // tok_rdata holds tok[v][j_cnt - 1] (address register + BRAM register = 2 cycles)
            if (j_cnt < D) begin
              lm_acc    <= lm_acc + {{8{lm_p_prev[31]}}, lm_p_prev};
              tok_raddr <= {v_cnt, j_cnt[5:0] + 6'd1};
              j_cnt     <= j_cnt + 1;
            end else begin                   // j_cnt == 64: last product, finish the row
              logit <= lm_logit_fin;
              if (!have_best || lm_logit_fin > best_val) begin
                best_id   <= v_cnt;
                best_val  <= lm_logit_fin;
                have_best <= 1;
              end
              fin_val_r <= lm_logit_fin;
              fin_id_r  <= v_cnt;
              fin_pend  <= 1;
              lm_acc <= 0;
              j_cnt  <= 0;
              if (v_cnt == VOCAB - 1) state <= topk_r ? S_SM : S_DONE;
              else begin
                v_cnt     <= v_cnt + 1;
                tok_raddr <= {v_cnt + 9'd1, 6'd0};
              end
            end
          end
        end

        S_SM:   begin                        // fewer than k candidates when the mask allows fewer than k tokens
          if (!sm_settle) sm_settle <= 1;    // the last row's insertion lands at the end of this cycle
          else begin
            sm_settle <= 0;
            k_r       <= tk_n;
            sm_start  <= 1;
            state     <= S_SMW;
          end
        end
        S_SMW:  if (sm_valid && !sm_start) begin
          rng   <= xs32(rng);
          state <= S_CUM;
        end
        S_CUM: begin                         // running sums and total of the k probabilities
          for (t2 = 0; t2 < TOPK_MAX; t2++) cum_r[t2] <= cum_c[t2];
          total <= cum_c[TOPK_MAX - 1];
          state <= S_DRAW;
        end
        S_DRAW: begin                        // r = ((state >> 16) * total) >> 16
          r_draw <= ({16'b0, rng[31:16]} * {20'b0, total}) >> 16;
          state  <= S_PICK;
        end
        S_PICK: begin
          pick_r <= pick;
          state  <= S_DONE;
        end

        S_DONE: begin
          if (!prefill_r) token_out <= topk_r ? tk_id[pick_r] : best_id;
          valid     <= 1;
          pos       <= pos + 1;
          if (pos == MAX_SEQ_LEN - 1) context_full <= 1;
          state     <= S_IDLE;
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  // LM-head datapath for the column whose data is on tok_rdata now (column j_cnt - 1)
  wire signed [15:0] f_prev     = lnf_out[j_cnt[5:0] - 6'd1];
  wire signed [31:0] lm_p_prev  = f_prev * $signed(tok_rdata);
  wire signed [39:0] lm_fin2    = lm_acc + {{8{lm_p_prev[31]}}, lm_p_prev};
  wire signed [39:0] lm_sh2     = lm_fin2 >>> 8;
  wire signed [15:0] lm_logit_fin = (lm_sh2 > 40'sd32767) ? 16'sh7FFF :
                                    (lm_sh2 < -40'sd32768) ? 16'sh8000 : lm_sh2[15:0];
  logic [3:0] ins_pos_fin;
  always @(*) begin
    ins_pos_fin = 0;
    for (int t = 0; t < TOPK_MAX; t++)
      if (t < tk_n && tk_val[t] >= fin_val_r) ins_pos_fin = t[3:0] + 1;
  end

endmodule
