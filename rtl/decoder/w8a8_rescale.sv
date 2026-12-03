// =============================================================================
// w8a8_rescale.sv - INT8 (W8A8) linear-layer rescale (docs/w8a8_arithmetic.md sections 3 and 5)
// =============================================================================
// y = sat16(rnd(acc * A * C, S)) = clamp((acc*A*C + 2^(S-1)) >>> S, -32768, 32767)
//   acc: signed 23 bits (|acc| < 2^22), A: unsigned 16 bits (0..32768), C: unsigned 18 bits (< 2^18),
//   S: unsigned 6 bits, run time, per input. S = 0 is defined here as "no shift, no rounding" (the golden model uses
//   S >= 1 only; the RTL gives the natural value for 0).
// Used for the linear layers (QKV, Wo, W1, W2 with C and S) and the LM head (L and S_l).
//
// Pipeline (fully pipelined, one result per clock, in_valid qualifies each input, valid travels with the data):
//   stage 1: p1 = acc * A                 23s x 17s -> 40s       (one DSP48E1: 25x18)
//   stage 2: p1 split in 17-bit pieces lo = p1[16:0], mid = p1[33:17] (unsigned) and hi = p1[39:34] (signed);
//            m0 = lo*C, m1 = mid*C, m2 = hi*C   each (<= 18s) x (19s) (three DSP48E1, C on the 25-bit port)
//   stage 3: sum = m0 + (m1 << 17) + (m2 << 34)   (exact, 64 bits; the true product is below 2^55)
//   stage 4: y = sat16((sum + 2^(S-1)) >>> S), registered
// Latency: 4 clocks from the clock edge that samples in_valid to the clock after which valid and y are high.
// Exactness: |acc| * A * C < 2^22 * 2^15 * 2^18 = 2^55, so the 64-bit sum never overflows; every partial product is
// computed at full width.
// =============================================================================

module w8a8_rescale (
  input  logic        clk,
  input  logic        rst_n,

  input  logic        in_valid,
  input  logic signed [22:0] acc,
  input  logic [15:0] A,
  input  logic [17:0] C,
  input  logic [5:0]  S,

  output reg signed [15:0] y,
  output reg          valid
);

  // stage 1
  reg signed [39:0] p1;
  reg [17:0] c1;             // C is applied in stage 2, so it is registered with the data
  reg [5:0] s1;
  reg v1;
  // stage 2
  reg [34:0] m0, m1;
  reg signed [24:0] m2;      // hi (6s) * C (19s) = 25 bits
  reg [5:0] s2;
  reg v2;
  // stage 3
  reg signed [63:0] sum;
  reg [5:0] s3;
  reg v3;

  wire [16:0] lo  = p1[16:0];
  wire [16:0] mid = p1[33:17];
  wire signed [5:0] hi = p1[39:34];

  wire signed [63:0] sum_w = $signed({29'd0, m0}) + ($signed({29'd0, m1}) <<< 17) + ($signed({{39{m2[24]}}, m2}) <<< 34);

  wire signed [63:0] rbias = (s3 == 6'd0) ? 64'sd0 : (64'sd1 <<< (s3 - 6'd1));
  wire signed [63:0] shifted = (sum + rbias) >>> s3;
  wire signed [15:0] sat = (shifted > 64'sd32767) ? 16'sd32767 : (shifted < -64'sd32768) ? -16'sd32768 : shifted[15:0];

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      p1 <= 40'sd0; c1 <= 18'd0; s1 <= 6'd0; v1 <= 1'b0;
      m0 <= 35'd0; m1 <= 35'd0; m2 <= 25'sd0; s2 <= 6'd0; v2 <= 1'b0;
      sum <= 64'sd0; s3 <= 6'd0; v3 <= 1'b0;
      y <= 16'sd0; valid <= 1'b0;
    end else begin
      p1 <= acc * $signed({1'b0, A});
      c1 <= C;
      s1 <= S;
      v1 <= in_valid;

      m0 <= lo * c1;
      m1 <= mid * c1;
      m2 <= hi * $signed({1'b0, c1});
      s2 <= s1;
      v2 <= v1;

      sum <= sum_w;
      s3 <= s2;
      v3 <= v2;

      y <= sat;
      valid <= v3;
    end
  end

endmodule
