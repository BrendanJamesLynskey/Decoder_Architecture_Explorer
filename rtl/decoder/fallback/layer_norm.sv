// =============================================================================
// layer_norm.sv - Layer Normalization Unit
// =============================================================================
// Implements LayerNorm(x) = gamma * (x - mean) / sqrt(variance + eps) + beta
//
// Sequence (after the D7/D11 fix, 2 Dec 2026; see the comment block below and model/golden.py layer_norm_v2):
//   1. S = sum(x_i)
//   2. c'_i = 64*x_i - S (exact centring), V = sum c'_i^2 at full precision
//   3. r = floor(sqrt(V + 2^26)) bit-serially, inv = floor(2^33 / r) by restoring division
//   4. Normalize: y_i = gamma * z_i + beta, z_i = c'_i * inv rounded to Q8.8
//
// VEC_LEN must be 64 (the exact centring uses 64*x - S). The v1 reciprocal square root (32-entry LUT plus one
// Newton-Raphson step) is gone: step 3 is exact integer arithmetic. Inputs are read element by element across the
// run, so x_in, gamma and beta must be held from start until valid. Latency 262 clocks from the edge that samples start to
// the edge that raises valid; valid is a one-clock pulse.
// =============================================================================

module layer_norm
  import transformer_pkg::*;
#(
  parameter int VEC_LEN = D_MODEL,
  parameter int EPS_SHIFT = 26     // epsilon 2^EPS_SHIFT in the 2^34 variance scale: 26 (1/256) for the Q8.8 engine,
                                   // 30 for the INT8 engine (DEC-10, residual stream 4x); spec/layer_norm v2.1
)(
  input  logic   clk,
  input  logic   rst_n,
  input  logic   start,

  input  logic signed [VEC_LEN-1:0][DATA_WIDTH-1:0] x_in,   // Input vector
  input  logic signed [VEC_LEN-1:0][DATA_WIDTH-1:0] gamma,  // Scale parameters
  input  logic signed [VEC_LEN-1:0][DATA_WIDTH-1:0] beta,   // Bias parameters

  output reg signed [VEC_LEN-1:0][DATA_WIDTH-1:0] y_out,  // Normalized output
  output reg   valid
);

  // Compile-time check: mean/variance computation uses arithmetic right-shift
  // (>>> $clog2(VEC_LEN)) which is only correct for power-of-2 lengths.
  initial begin
    if (VEC_LEN & (VEC_LEN - 1))
      $fatal(1, "layer_norm: VEC_LEN=%0d is not a power of 2; right-shift division is incorrect for non-power-of-2 lengths", VEC_LEN);
  end

  integer i;
  // D7/D11 (2 Dec 2026): exact-variance LayerNorm. Mirrors model/golden.py layer_norm_v2:
  //   S = sum x;  c'_i = 64*x_i - S (= 2^14 * (x_i - mean), exact, 24-bit);  V = sum c'_i^2 (53-bit) = 2^34 * var
  //   r = floor(sqrt(V + 2^26))  (bit-serial, 27 steps);  inv = floor(2^33 / r) (restoring divide, 34 steps)
  //   z_i = sat16((c'_i * inv + 2^21) >>> 22);  y_i = sat_add(sat16((gamma_i * z_i + 128) >>> 8), beta_i)
  // The old Q8.8 variance (fp_mul(c, c) per element, LUT inverse square root) underflowed for small spreads (D11)
  // and wrapped for |c| > 11.3 (D7).
  localparam [2:0] S_IDLE = 0;
  localparam [2:0] S_MEAN = 1;
  localparam [2:0] S_VARIANCE = 2;
  localparam [2:0] S_SQRT = 3;
  localparam [2:0] S_DIV = 4;
  localparam [2:0] S_NORMALIZE = 5;
  localparam [2:0] S_DONE = 6;
  localparam int LOG2N = $clog2(VEC_LEN);

  reg [2:0] state, state_next;

  reg signed [31:0] sum_acc;            // S (22 bits used)
  reg        [53:0] var_acc;            // V + 2^26 (unsigned)
  reg        [53:0] sq_rem;             // bit-serial square root: remainder
  reg        [26:0] sq_root;            // root under construction
  reg        [53:0] sq_rad;             // radicand, shifted out 2 bits per step
  reg        [5:0]  step;
  reg        [33:0] dv_rem;             // restoring divide 2^33 / r
  reg        [33:0] dv_q;
  reg        [20:0] inv_q;              // floor(2^33 / r), <= 2^20
  logic [$clog2(VEC_LEN):0] idx;

  reg signed [23:0] centered [VEC_LEN]; // c'_i

  function automatic signed [15:0] sat16w(input signed [47:0] v);
    if (v > 48'sd32767)       sat16w = 16'sh7FFF;
    else if (v < -48'sd32768) sat16w = 16'sh8000;
    else                      sat16w = v[15:0];
  endfunction

  // Pipelines (REQ-PERF-1, 2 Dec 2026): the 64:1 element reads and each multiply get their own register stage.
  // Values are unchanged (same arithmetic as layer_norm_v2); only the latency grows by 6 cycles per LayerNorm.
  // Variance: V1 read x_i | V2 c'_i = 64*x_i - S | V3 c'_i^2, store c'_i | V4 accumulate
  reg               vs1, vs2, vs3;
  reg signed [15:0] x_r;
  reg signed [23:0] c_r;
  reg        [5:0]  i1, i2;
  reg        [47:0] sq_r;
  wire signed [23:0] x_ext = x_r;                 // sign-extended
  // Normalise: N1 read c'_i, gamma_i, beta_i | N2 z_i | N3 gamma_i * z_i | N4 round, saturate, add beta, write y_i
  reg               nv1, nv2, nv3;
  reg signed [23:0] c1;
  reg signed [15:0] g1, b1, g2, b2, b3, z2;
  reg signed [31:0] gz3;
  reg        [5:0]  j1, j2, j3;
  wire signed [46:0] zprod = c1 * $signed({1'b0, inv_q});
  wire signed [15:0] z_cur = sat16w((zprod + 47'sd2097152) >>> 22);
  wire signed [15:0] gz16  = sat16w(($signed({{16{gz3[31]}}, gz3}) + 48'sd128) >>> 8);
  wire vs_busy = vs1 | vs2 | vs3;
  wire nv_busy = nv1 | nv2 | nv3;

  // Bit-serial square root step (radix 4): trial = (root << 2) | 1 against (rem << 2) | next two radicand bits
  wire [55:0] sq_rem_n = {sq_rem, sq_rad[53:52]};
  wire [55:0] sq_trial = {27'b0, sq_root, 2'b01};
  wire [33:0] dv_shift = {dv_rem[32:0], dv_q[33]};

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state   <= S_IDLE;
      sum_acc <= 0;
      var_acc <= 0;
      sq_rem  <= 0;
      sq_root <= 0;
      sq_rad  <= 0;
      step    <= 0;
      dv_rem  <= 0;
      dv_q    <= 0;
      inv_q   <= 0;
      idx     <= 0;
      valid   <= 1'b0;
      vs1 <= 0; vs2 <= 0; vs3 <= 0; nv1 <= 0; nv2 <= 0; nv3 <= 0;
      for (i = 0; i < VEC_LEN; i = i + 1) begin
        y_out[i]    <= 0;
        centered[i] <= 0;
      end
    end else begin
      state <= state_next;

      case (state)
        S_IDLE: begin
          valid <= 1'b0;
          if (start) begin
            sum_acc <= 0;
            var_acc <= 54'd1 << EPS_SHIFT;   // eps = 2^EPS_SHIFT in the 2^34 scale (26: 1/256)
            idx     <= 0;
          end
        end

        S_MEAN: begin
          if (idx < VEC_LEN) begin
            sum_acc <= sum_acc + to_acc(x_in[idx]);
            idx <= idx + 1;
          end else begin
            idx <= 0;
          end
        end

        S_VARIANCE: begin
          vs1 <= (idx < VEC_LEN);
          if (idx < VEC_LEN) begin
            x_r <= x_in[idx];
            i1  <= idx[5:0];
            idx <= idx + 1;
          end
          vs2 <= vs1;
          if (vs1) begin
            c_r <= (x_ext <<< LOG2N) - $signed(sum_acc[23:0]);
            i2  <= i1;
          end
          vs3 <= vs2;
          if (vs2) begin
            centered[i2] <= c_r;
            sq_r <= c_r * c_r;                     // c'^2 >= 0, at most 2^44
          end
          if (vs3) var_acc <= var_acc + {6'b0, sq_r};
          if (idx >= VEC_LEN && !vs_busy) begin   // drained: var_acc is final
            idx     <= 0;
            sq_rad  <= var_acc;
            sq_rem  <= 0;
            sq_root <= 0;
            step    <= 0;
          end
        end

        S_SQRT: begin                        // 27 steps, 2 radicand bits each
          if (sq_rem_n >= sq_trial) begin
            sq_rem  <= sq_rem_n - sq_trial;
            sq_root <= {sq_root[25:0], 1'b1};
          end else begin
            sq_rem  <= sq_rem_n[53:0];
            sq_root <= {sq_root[25:0], 1'b0};
          end
          sq_rad <= {sq_rad[51:0], 2'b00};
          step   <= (step == 6'd26) ? 6'd0 : step + 1;
          if (step == 6'd26) begin
            dv_rem <= 0;
            dv_q   <= 34'd1 << 33;           // dividend 2^33, shifted in MSB first
          end
        end

        S_DIV: begin                         // restoring divide, 34 steps; dv_q collects the quotient
          begin
            if (dv_shift >= {7'b0, sq_root}) begin
              dv_rem <= dv_shift - {7'b0, sq_root};
              dv_q   <= {dv_q[32:0], 1'b1};
            end else begin
              dv_rem <= dv_shift;
              dv_q   <= {dv_q[32:0], 1'b0};
            end
            step <= step + 1;
            if (step == 6'd33) begin
              inv_q <= {dv_q[19:0], (dv_shift >= {7'b0, sq_root})};
              idx   <= 0;
            end
          end
        end

        S_NORMALIZE: begin
          nv1 <= (idx < VEC_LEN);
          if (idx < VEC_LEN) begin
            c1  <= centered[idx];
            g1  <= gamma[idx];
            b1  <= beta[idx];
            j1  <= idx[5:0];
            idx <= idx + 1;
          end
          nv2 <= nv1;
          if (nv1) begin z2 <= z_cur; g2 <= g1; b2 <= b1; j2 <= j1; end
          nv3 <= nv2;
          if (nv2) begin gz3 <= g2 * z2; b3 <= b2; j3 <= j2; end
          if (nv3) y_out[j3] <= fp_sat_add(gz16, b3);
          if (idx >= VEC_LEN && !nv_busy) valid <= 1'b1;
        end

        S_DONE: valid <= 1'b0;             // one-clock pulse (D12: it was two clocks wide)

        default: ;
      endcase
    end
  end

  // =========================================================================
  // Next-State Logic
  // =========================================================================
  always @(*) begin
    state_next = state;
    case (state)
      S_IDLE:      if (start) state_next = S_MEAN;
      S_MEAN:      if (idx >= VEC_LEN) state_next = S_VARIANCE;
      S_VARIANCE:  if (idx >= VEC_LEN && !vs_busy) state_next = S_SQRT;
      S_SQRT:      if (step == 6'd26) state_next = S_DIV;
      S_DIV:       if (step == 6'd33) state_next = S_NORMALIZE;
      S_NORMALIZE: if (idx >= VEC_LEN && !nv_busy) state_next = S_DONE;
      S_DONE:      state_next = S_IDLE;
      default:     state_next = S_IDLE;
    endcase
  end

endmodule
