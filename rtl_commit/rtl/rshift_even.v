// =============================================================================
// rshift_even.v : Combinational Round-Half-to-Even arithmetic right shift
//                 (or left shift when sh < 0), saturated to signed 32-bit.
// Latency       : 0 clock cycles (combinational)
// =============================================================================
module rshift_even (
    input  wire signed [47:0] v,
    input  wire signed [5:0]  sh,
    output reg  signed [31:0] y
);
    wire        sh_neg = sh[5];
    wire        sh_gt0 = (!sh_neg) && (sh[4:0] != 5'd0);
    wire [5:0]  neg_sh = (~sh) + 6'd1; // valid 1..32 when sh_neg

    // Shared 48-bit arithmetic right-shifter amount:
    //   sh > 0 : sh - 1 (gives guard bit [0] and q in [47:1])
    //   sh == 0: 31     (checks v[47:31] all equal sign for s32 saturation)
    //   sh < 0 : 31 - neg_sh (checks v[47 : 31-neg_sh] all equal sign)
    wire [4:0] r_amt = sh_gt0        ? (sh[4:0] - 5'd1) :
                       (!sh_neg)     ? 5'd31 :
                       (neg_sh[5])   ? 5'd0 :
                                       (5'd31 - neg_sh[4:0]);

    wire signed [47:0] r_shifted = v >>> r_amt;

    // Thermometer sticky bit for lower (sh - 1) bits when sh > 0
    wire [4:0]  s_m1 = sh[4:0] - 5'd1; // 0..30 when sh > 0
    reg  [29:0] sticky_vec;
    integer     k;
    always @(*) begin
        for (k = 0; k < 30; k = k + 1)
            sticky_vec[k] = v[k] & (s_m1 > k[4:0]);
    end
    wire sticky   = |sticky_vec;
    wire guard    = r_shifted[0];
    wire signed [47:0] q_pos    = $signed({r_shifted[47], r_shifted[47:1]});
    wire               round_up = guard & (sticky | q_pos[0]);
    wire signed [47:0] pos_sum  = q_pos + (round_up ? 48'sd1 : 48'sd0);

    wire pos_ovf = (pos_sum[47:31] != {17{pos_sum[47]}});
    wire neg_ovf = (neg_sh[5]) ? (v != 48'sd0) :
                   ((r_shifted != 48'sd0) && (r_shifted != -48'sd1));
    wire signed [31:0] left_32 = $signed(v[31:0]) <<< neg_sh[4:0];

    always @(*) begin
        if (sh_gt0) begin
            if (pos_ovf)
                y = pos_sum[47] ? -32'sd2147483648 : 32'sd2147483647;
            else
                y = pos_sum[31:0];
        end else if (!sh_neg) begin
            // sh == 0
            if (neg_ovf)
                y = v[47] ? -32'sd2147483648 : 32'sd2147483647;
            else
                y = $signed(v[31:0]);
        end else begin
            // sh < 0
            if (neg_ovf)
                y = v[47] ? -32'sd2147483648 : 32'sd2147483647;
            else
                y = left_32;
        end
    end
endmodule
