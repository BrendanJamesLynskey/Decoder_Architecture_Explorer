// Behavioural model of the 7-series BUFGCE (global clock buffer with clock enable) for iverilog benches in this
// repository; xsim and Vivado use the UNISIM primitive. CE is latched while I is low, so O never glitches:
// O = I & ce_latched. Ports as UNISIM (I, CE, O); parameters not modelled.
`timescale 1ns / 1ps
module BUFGCE (output wire O, input wire CE, input wire I);
  reg ce_l = 1'b0;
  always @(I or CE) if (!I) ce_l = CE;
  assign O = I & ce_l;
endmodule
