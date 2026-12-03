// Reset synchroniser: asynchronous assert, synchronous release. rst_n active low in, rst active high out.
module rst_sync (
    input  wire clk,
    input  wire rst_n,
    output wire rst
);
  (* ASYNC_REG = "TRUE" *) reg [1:0] q = 2'b11;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) q <= 2'b11;
    else q <= {q[0], 1'b0};
  end
  assign rst = q[1];
endmodule
