// =============================================================================
// w8a8_qa.sv - INT8 (W8A8) activation quantiser Qa (docs/w8a8_arithmetic.md section 1)
// =============================================================================
// Mirrors model/golden_w8a8.py Qa:
//   A = max |x_j|;  R = floor(127 * 2^16 / A) (A = 0: R = 0, all outputs 0, A = 0);
//   a_j = sat8(rnd(x_j * R, 16)) = clamp((x_j * R + 2^15) >>> 16, -127, 127).
//
// Interface: one Q8.8 value per clock while in_ready is high (in_valid qualifies it); the n-th accepted value ends the
// load pass. Then: a restoring divider, one quotient bit per clock (23 clocks, only when A != 0), then a quantise pass
// of one value per clock from the internal buffer, then a one-clock out_valid pulse. a_out and A_out hold until the
// first value of the next vector is accepted. in_ready is low from the n-th value until out_valid has been seen.
//
// Latency from the clock edge that samples the first value of a vector to the clock after which out_valid is high:
//   A != 0: N (load) + 23 (divide) + N (quantise) + 1 (done) = 2N + 24 clocks (N = 16: 56, N = 64: 152)
//   A == 0: 2N + 1 (the divider is skipped)
// (The bench prints the measured counts.) The input buffer is a register array of N 16-bit words.
// =============================================================================

module w8a8_qa
#(
  parameter int N = 64
)(
  input  logic        clk,
  input  logic        rst_n,

  input  logic        in_valid,
  input  logic signed [15:0] x_in,
  output logic        in_ready,

  output logic signed [N-1:0][7:0] a_out,   // quantised values, -127..127
  output logic [15:0] A_out,                // max |x|, 0..32768
  output logic        out_valid
);

  localparam int CW = $clog2(N) + 1;

  localparam [1:0] S_LOAD = 2'd0;
  localparam [1:0] S_DIV  = 2'd1;
  localparam [1:0] S_QUANT = 2'd2;
  localparam [1:0] S_DONE = 2'd3;

  reg [1:0] state;
  reg [CW-1:0] cnt;
  reg signed [15:0] buf_x [0:N-1];
  reg [15:0] amax;                 // 0..32768
  reg [22:0] quot;                 // numerator shifts out of the top, quotient bits shift in at the bottom
  reg [15:0] rem;                  // remainder, always < amax <= 32768
  reg [4:0]  dcnt;
  reg [22:0] R;

  wire [15:0] abs_in = x_in[15] ? (~x_in + 16'd1) : x_in;   // -32768 -> 32768 (still correct as unsigned)
  wire [15:0] amax_base = (cnt == 0) ? 16'd0 : amax;
  wire [15:0] amax_nxt = (abs_in > amax_base) ? abs_in : amax_base;

  // restoring step
  wire [16:0] trial = {rem, quot[22]};
  wire        ge = (trial >= {1'b0, amax});
  wire [16:0] trial_sub = trial - {1'b0, amax};

  // quantise one value: x (16 signed) * R (23 unsigned) -> 40 signed, + 2^15, >>> 16, symmetric sat to +-127
  wire signed [39:0] prod = buf_x[cnt] * $signed({1'b0, R});
  wire signed [39:0] rnd16 = (prod + 40'sd32768) >>> 16;
  wire signed [7:0]  sat8 = (rnd16 > 40'sd127) ? 8'sd127 : (rnd16 < -40'sd127) ? -8'sd127 : rnd16[7:0];

  assign in_ready = (state == S_LOAD);

  integer i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_LOAD;
      cnt <= '0;
      amax <= 16'd0;
      quot <= 23'd0;
      rem <= 16'd0;
      dcnt <= 5'd0;
      R <= 23'd0;
      out_valid <= 1'b0;
      for (i = 0; i < N; i = i + 1) a_out[i] <= 8'sd0;
    end else begin
      out_valid <= 1'b0;
      case (state)
        S_LOAD: if (in_valid) begin
          buf_x[cnt] <= x_in;
          amax <= amax_nxt;
          if (cnt == N - 1) begin
            cnt <= '0;
            if (amax_nxt == 0) begin
              R <= 23'd0;
              state <= S_QUANT;
            end else begin
              quot <= 23'd127 << 16;
              rem <= 16'd0;
              dcnt <= 5'd0;
              state <= S_DIV;
            end
          end else begin
            cnt <= cnt + 1'b1;
          end
        end
        S_DIV: begin
          if (ge) begin
            rem <= trial_sub[15:0];
            quot <= {quot[21:0], 1'b1};
          end else begin
            rem <= trial[15:0];
            quot <= {quot[21:0], 1'b0};
          end
          dcnt <= dcnt + 1'b1;
          if (dcnt == 5'd22) begin               // last (23rd) step: the quotient is complete, latch it as R
            R <= ge ? {quot[21:0], 1'b1} : {quot[21:0], 1'b0};
            state <= S_QUANT;
          end
        end
        S_QUANT: begin
          a_out[cnt] <= sat8;
          if (cnt == N - 1) begin
            cnt <= '0;
            state <= S_DONE;
          end else begin
            cnt <= cnt + 1'b1;
          end
        end
        S_DONE: begin
          out_valid <= 1'b1;
          state <= S_LOAD;
        end
      endcase
    end
  end

  assign A_out = amax;

endmodule
