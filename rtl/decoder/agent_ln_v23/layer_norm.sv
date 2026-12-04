// LayerNorm block, 64 x Q8.8, exact integer. v2.3: one free-running clk drives every flip-flop; power is
// saved with the clock enable ce only (no clock primitive, no gated clock).
// y_out and valid are flip-flops on clk, wired straight to the ports.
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
    output reg  [1023:0] y_out,
    output wire          valid
);
  wire rst;
  wire ce;
  wire crst;
  wire done;
  wire load;
  wire [1023:0] y_next;
  reg  rst_q = 1'b1;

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
      .load (load),
      .crst (crst)
  );

  ln_core #(
      .VEC_LEN  (VEC_LEN),
      .EPS_SHIFT(EPS_SHIFT)
  ) u_core (
      .clk   (clk),
      .en    (ce),
      .crst  (crst),
      .x_in  (x_in),
      .gamma (gamma),
      .beta  (beta),
      .y_next(y_next),
      .done  (done)
  );

  // y_out: clk flops, loaded once on the edge that raises valid. Cleared by the registered reset
  // rst_q (one clk after the synchroniser output, so a reset does not change y_out in the clock right after valid).
  always_ff @(posedge clk) begin
    rst_q <= rst;
    if (rst_q) y_out <= 1024'd0;
    else if (load) y_out <= y_next;
  end
endmodule
