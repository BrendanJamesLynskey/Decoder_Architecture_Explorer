// Black boxes for the leaf memories (INV-05): same ports as rtl/decoder/bram_sp.sv and bram_dp.sv.
(* blackbox *)
module bram_sp #(parameter int DATA_WIDTH = 16, parameter int DEPTH = 1024, parameter INIT_FILE = "")(
  input  logic clk, input logic we, input logic [$clog2(DEPTH)-1:0] addr,
  input  logic [DATA_WIDTH-1:0] wdata, output logic [DATA_WIDTH-1:0] rdata);
endmodule
(* blackbox *)
module bram_dp #(parameter int DATA_WIDTH = 16, parameter int DEPTH = 1024, parameter INIT_FILE = "")(
  input  logic clk,
  input  logic a_we, input logic [$clog2(DEPTH)-1:0] a_addr, input logic [DATA_WIDTH-1:0] a_wdata, output logic [DATA_WIDTH-1:0] a_rdata,
  input  logic b_we, input logic [$clog2(DEPTH)-1:0] b_addr, input logic [DATA_WIDTH-1:0] b_wdata, output logic [DATA_WIDTH-1:0] b_rdata);
endmodule
