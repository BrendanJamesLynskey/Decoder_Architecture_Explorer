// =============================================================================
// w8a8_wide_rescale.sv - INT8 (W8A8) attention rescales (docs/w8a8_arithmetic.md section 6)
// =============================================================================
// MODE 0 (scores):  y = sat16(rnd(acc * a1 * a2 * G, 40)),  G = 66572
// MODE 1 (p . V):   y = sat16(rnd(acc * a1 * H, 38)),       H = 66572   (a2 is ignored)
// with rnd(v, S) = (v + 2^(S-1)) >>> S and sat16 = clamp to -32768..32767.
//   acc: signed ACCW bits (default 38). True bounds: MODE 0 |acc| <= 16*127^2 < 2^19; MODE 1 |acc| < 2^36.
//        Exactness limit of this RTL: MODE 0 |acc| < 2^24, MODE 1 |acc| < 2^37 (see below).
//   a1, a2: unsigned 16 bits (0..32768).
//
// Width: the internal path is W = 72 bits signed. Bounds on |acc * a1 * a2 * G| (MODE 0) and |acc * a1 * H| (MODE 1),
// with G, H < 2^17 and a <= 2^15:
//   MODE 0: 2^18.1 * 2^15 * 2^15 * 2^16.02 < 2^65     (golden notes "about 2^64")
//   MODE 1: 2^36   * 2^15 * 2^16.02        < 2^68     (golden notes "about 2^67")
//   Exactness limits: MODE 0 with |acc| < 2^24 gives < 2^24 * 2^15 * 2^15 * 2^17 = 2^71; MODE 1 with |acc| < 2^37 gives
//   < 2^69. The rounding bias adds at most 2^39, so 72 signed bits (range +-2^71) hold every intermediate exactly; no
//   intermediate is truncated. Inputs beyond those limits are outside the spec and give undefined results.
//
// Pipeline (one result per clock, in_valid qualifies each input):
//   stage 1: t1 = acc * a1          ACCW-bit s x 17 s -> 56 bits   (split over DSP48E1 25x18 pieces in synthesis)
//   stage 2: t2 = t1 * a2 (MODE 0) or t1 (MODE 1)                  (72 bits)
//   stage 3: t3 = t2 * K, K = G or H (17 bits, constant)           (72 bits)
//   stage 4: y = sat16((t3 + 2^(SH-1)) >>> SH), SH = 40 or 38, registered
// Latency: 4 clocks from the clock edge that samples in_valid to the clock after which valid and y are high.
// Each multiply is a plain signed product here; mapping to DSP48E1 needs the usual cascade of <= 25x18 partial
// products. Post-route OOC on xc7a100t at 20 ns (scripts/synth_w8a8_units.tcl): MODE 0 uses 5 DSP48E1 and 309 LUTs,
// MODE 1 uses 2 DSP48E1 and 298 LUTs (results/ooc_w8a8_20.0ns_summary.txt).
// =============================================================================

module w8a8_wide_rescale
#(
  parameter int MODE = 0,          // 0: scores, 1: p . V
  parameter int ACCW = 38
)(
  input  logic        clk,
  input  logic        rst_n,

  input  logic        in_valid,
  input  logic signed [ACCW-1:0] acc,
  input  logic [15:0] a1,          // A_q (scores) or A_p (p . V)
  input  logic [15:0] a2,          // A_k (scores); unused for p . V

  output reg signed [15:0] y,
  output reg          valid
);

  localparam int W = 72;
  localparam int SH = (MODE == 0) ? 40 : 38;
  localparam logic signed [W-1:0] K = 72'sd66572;      // G = H = 66572
  localparam logic signed [W-1:0] RB = 72'sd1 <<< (SH - 1);

  reg signed [W-1:0] t1, t2, t3;
  reg [15:0] a2_d;                // a2 is applied in stage 2, so it is registered with the data
  reg v1, v2, v3;

  wire signed [W-1:0] acc_w = acc;                       // sign extension
  wire signed [W-1:0] a1_w = $signed({{(W-16){1'b0}}, a1});

  wire signed [W-1:0] shifted = (t3 + RB) >>> SH;
  wire signed [15:0] sat = (shifted > 72'sd32767) ? 16'sd32767 : (shifted < -72'sd32768) ? -16'sd32768 : shifted[15:0];

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      a2_d <= 16'd0; t1 <= '0; t2 <= '0; t3 <= '0;
      v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0;
      y <= 16'sd0; valid <= 1'b0;
    end else begin
      t1 <= acc_w * a1_w;
      a2_d <= a2;
      v1 <= in_valid;
      t2 <= (MODE == 0) ? (t1 * $signed({{(W-16){1'b0}}, a2_d})) : t1;
      v2 <= v1;
      t3 <= t2 * K;
      v3 <= v2;
      y <= sat;
      valid <= v3;
    end
  end

endmodule
