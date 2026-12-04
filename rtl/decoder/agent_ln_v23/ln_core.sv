// LayerNorm datapath on the free-running clk with a clock enable (v2.3: no gated clock). One fixed schedule on
// the step counter t (edge numbers, t = 0 on the first enabled edge after start). x_in/gamma/beta are held
// stable by the caller from start until valid.
//   t   0..63   xr <= x[t]                         (xi = element index)
//   t   1..64   S  += xr                           S final after t = 64
//   t  65..128  c  <= 64*xr - S                    (xr = x[t-65])
//   t  66..129  pm <= c*c ;  t 67..130  V += pm    V final after t = 130
//   t 131       M <= V + 2^EPS_SHIFT ; t 132..158  27 bit-serial isqrt steps -> root = r (>= 2^13 by construction)
//   t 159..179  21 bit-serial divide steps: inv = floor(2^33 / r)
//   t 178+j     xr <= x[j]; 179+j c; 180+j zm=c*inv; 181+j z, gr; 182+j gm=gr*z, br; 183+j y -> stage
//   t 246       y_next = {y63, stage} is complete; the top loads y_out on clk at this edge; t returns to 0.
/* verilator lint_off UNUSEDSIGNAL */  // deliberate: sign/guard bits of wide intermediates and the shifted-out stage bits
module ln_core #(
    parameter int VEC_LEN   = 64,  // only 64 is legal
    parameter int EPS_SHIFT = 26   // 26 (Q8.8 engine) or 30 (INT8 engine)
) (
    input  wire          clk,
    input  wire          en,     // clock enable: datapath holds when low
    input  wire          crst,
    input  wire [1023:0] x_in,
    input  wire [1023:0] gamma,
    input  wire [1023:0] beta,
    output wire [1023:0] y_next,
    output reg           done
);
  if (VEC_LEN != 64) begin : g_bad_len
    $error("VEC_LEN must be 64");
  end
  if (EPS_SHIFT != 26 && EPS_SHIFT != 30) begin : g_bad_eps
    $error("EPS_SHIFT must be 26 or 30");
  end

  localparam logic [7:0] T_LAST = 8'd246;
  localparam logic [53:0] EPS_VAL = 54'd1 << EPS_SHIFT;

  reg  [  7:0] t;
  reg  [  5:0] xi;

  // ---- sum / centre / square / accumulate
  reg  signed [15:0] xr;
  reg  signed [21:0] s_sum;
  reg  signed [23:0] c;
  reg  signed [47:0] pm;
  reg         [52:0] v_acc;

  // ---- sqrt / divide
  reg         [53:0] mreg;
  reg         [29:0] rem;
  reg         [26:0] root;
  reg         [26:0] dr;
  reg         [20:0] q;

  // ---- normalise
  reg  signed [45:0] zm;
  reg  signed [15:0] z;
  reg  signed [15:0] gr;
  reg  signed [15:0] br;
  reg  signed [31:0] gm;
  reg  [1023:0] stage;

  wire [5:0] gi = xi - 6'd3;
  wire [5:0] bi = xi - 6'd4;

  // ---- control
  always_ff @(posedge clk) begin
    if (en) begin
      if (crst) begin
        t    <= 8'd0;
        xi   <= 6'd0;
        done <= 1'b0;
      end else begin
        done <= (t == (T_LAST - 8'd1));
        if (t == T_LAST) begin
          t  <= 8'd0;
          xi <= 6'd0;
        end else begin
          t  <= t + 8'd1;
          xi <= (t == 8'd177) ? 6'd0 : (xi + 6'd1);
        end
      end
    end
  end

  // ---- input selection and pipeline (no reset: datapath)
  wire signed [15:0] xsel = x_in[{xi, 4'b0000}+:16];
  wire signed [15:0] gsel = gamma[{gi, 4'b0000}+:16];
  wire signed [15:0] bsel = beta[{bi, 4'b0000}+:16];

  wire signed [23:0] xr24 = {{8{xr[15]}}, xr};
  wire signed [23:0] s24 = {{2{s_sum[21]}}, s_sum};
  wire signed [21:0] xr22 = {{6{xr[15]}}, xr};

  always_ff @(posedge clk) begin
    if (en) begin
      xr <= xsel;
      c  <= (xr24 <<< 6) - s24;
      pm <= c * c;
      if (t == 8'd1) s_sum <= xr22;
      else if (t >= 8'd2 && t <= 8'd64) s_sum <= s_sum + xr22;
      if (t == 8'd67) v_acc <= {5'b0, pm};
      else if (t >= 8'd68 && t <= 8'd130) v_acc <= v_acc + {5'b0, pm};
    end
  end

  // ---- integer square root (restoring, one result bit per edge)
  wire [29:0] rem_sh = {rem[27:0], mreg[53:52]};
  wire [29:0] trial = {1'b0, root, 2'b01};
  wire        sq_ge = (rem_sh >= trial);

  // ---- divide (restoring): dividend 2^33; the first 13 steps leave remainder 2^12 (r >= 2^13), so start there
  wire [27:0] dsh = {dr, 1'b0};
  wire [27:0] dsub = dsh - {1'b0, root};
  wire        dv_ge = (dsh >= {1'b0, root});

  always_ff @(posedge clk) begin
    if (en) begin
      if (t == 8'd131) begin
        mreg <= {1'b0, v_acc} + EPS_VAL;
        rem  <= 30'd0;
        root <= 27'd0;
        dr   <= 27'd4096;
      end else if (t >= 8'd132 && t <= 8'd158) begin
        mreg <= {mreg[51:0], 2'b00};
        rem  <= sq_ge ? (rem_sh - trial) : rem_sh;
        root <= {root[25:0], sq_ge};
      end else if (t >= 8'd159 && t <= 8'd179) begin
        dr <= dv_ge ? dsub[26:0] : dsh[26:0];
        q  <= {q[19:0], dv_ge};
      end
    end
  end

  // ---- z = sat16((c*inv + 2^21) >>> 22)
  wire signed [21:0] inv_s = {1'b0, q};
  wire signed [45:0] zsum = zm + 46'sd2097152;
  wire signed [23:0] zq = zsum[45:22];
  wire signed [15:0] zsat = (zq > 24'sd32767) ? 16'sh7FFF : (zq < -24'sd32768) ? 16'sh8000 : zq[15:0];

  // ---- t = sat16((gamma*z + 128) >>> 8) ; y = sat16(t + beta)
  wire signed [32:0] gsum = {gm[31], gm} + 33'sd128;
  wire signed [24:0] gq = gsum[32:8];
  wire signed [15:0] tsat = (gq > 25'sd32767) ? 16'sh7FFF : (gq < -25'sd32768) ? 16'sh8000 : gq[15:0];
  wire signed [16:0] ysum = {tsat[15], tsat} + {br[15], br};
  wire signed [15:0] ysat = (ysum[16] == ysum[15]) ? ysum[15:0] : (ysum[16] ? 16'sh8000 : 16'sh7FFF);

  always_ff @(posedge clk) begin
    if (en) begin
      zm <= c * inv_s;
      z  <= zsat;
      gr <= gsel;
      br <= bsel;
      gm <= gr * z;
    end
  end

  wire [1023:0] stage_next = {ysat, stage[1023:16]};

  always_ff @(posedge clk) begin
    if (en && t >= 8'd183 && t <= 8'd245) stage <= stage_next;
  end

  // result handed to the top, which registers it on clk
  assign y_next = stage_next;
endmodule
