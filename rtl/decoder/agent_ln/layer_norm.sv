// LayerNorm block, 64 x Q8.8, exact integer. One BUFGCE on clk gates the datapath clock.
module layer_norm #(
    parameter int VEC_LEN   = 64,  // only 64 is legal
    parameter int EPS_SHIFT = 26   // r = floor(sqrt(V + 2^EPS_SHIFT)); 26 or 30
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          start,
    input  wire [1023:0] x_in,
    input  wire [1023:0] gamma,
    input  wire [1023:0] beta,
    output wire [1023:0] y_out,
    output wire          valid
);
  wire rst;
  wire ce;
  wire crst;
  wire done;
  wire gclk;

  rst_sync u_rst_sync (
      .clk  (clk),
      .rst_n(rst_n),
      .rst  (rst)
  );

  clk_gate u_clk_gate (
      .clk  (clk),
      .rst  (rst),
      .start(start),
      .done (done),
      .valid(valid),
      .ce   (ce),
      .crst (crst)
  );

  BUFGCE u_bufgce (.O(gclk), .CE(ce), .I(clk));  // std-waive: STD-CLK-01 spec clock_gating requires one BUFGCE on clk (power goal, REQ-12, REQ-17)

  ln_core #(
      .VEC_LEN  (VEC_LEN),
      .EPS_SHIFT(EPS_SHIFT)
  ) u_core (  // std-waive: STD-CLK-01 gclk is the BUFGCE output required by the spec (REQ-12, REQ-24)
      .gclk (gclk),
      .crst (crst),
      .x_in (x_in),
      .gamma(gamma),
      .beta (beta),
      .y_out(y_out),
      .done (done)
  );
endmodule
