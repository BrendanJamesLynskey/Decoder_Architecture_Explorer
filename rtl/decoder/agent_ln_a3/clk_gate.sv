// Free-running clk control: start capture, busy, BUFGCE enable, valid pulse.
// Reading chosen (spec ambiguity): a start sampled on the edge right after the edge that produced valid
// (busy already 0) is ACCEPTED, as in model.py; a start sampled on or before the edge producing valid is ignored.
module clk_gate (
    input  wire clk,
    input  wire rst,       // active-high synchronous reset (from rst_sync)
    input  wire start,
    input  wire done,      // core: last compute edge is the next edge
    output reg  valid,
    output reg  ce,        // BUFGCE enable
    output wire crst       // reset for the gated-clock datapath (held over the extra gated edge)
);
  reg busy = 1'b0;
  reg rstd = 1'b1;

  always_ff @(posedge clk) begin
    rstd <= rst;
    if (rst) begin
      busy  <= 1'b0;
      valid <= 1'b0;
      ce    <= 1'b1;  // gated clock runs during reset so the datapath is cleared
    end else begin
      valid <= 1'b0;
      ce    <= 1'b0;
      if (busy) begin
        if (done) begin
          valid <= 1'b1;
          busy  <= 1'b0;
        end else begin
          ce <= 1'b1;
        end
      end else if (start) begin
        busy <= 1'b1;
        ce   <= 1'b1;
      end
    end
  end

  assign crst = rst | rstd;
endmodule
