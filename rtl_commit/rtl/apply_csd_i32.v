// =============================================================================
// apply_csd_i32.v : Sequential multiplierless CSD constant scaling (<= 6 terms)
//   csd_word[63:56] = sh (u8)
//   csd_word[55:48] = n_terms (u8, 0..6)
//   csd_word[8*t +: 8] = {3'b0, sgn_neg, p[3:0]} for t = 0..5
// Latency (from start=1 with csd_word valid to done=1):
//   - Early exit (val == 0 or n_terms == 0): 1 cycle
//   - Active (1..6 terms): n_terms + 2 cycles (1 pre-shift + n_terms acc + 1 out)
// =============================================================================
module apply_csd_i32 #(
    parameter USE_EXT_RSH = 0
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire signed [31:0] val,
    input  wire        [63:0] csd_word,
    // Optional shared external rshift_even port (used when USE_EXT_RSH != 0)
    output wire signed [47:0] ext_rsh_v,
    output wire signed [5:0]  ext_rsh_sh,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire signed [31:0] ext_rsh_y,
    /* verilator lint_on UNUSEDSIGNAL */
    output reg                done,
    output reg  signed [31:0] y
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_ACC  = 2'd1,
                     S_OUT  = 2'd2;

    reg  [1:0]        state;
    reg  [63:0]       csd_reg;
    reg  [2:0]        n_terms_reg;
    reg  [2:0]        term_idx;
    reg  signed [31:0] v_reg;
    reg  signed [5:0]  rem_sh_reg;
    reg  signed [33:0] acc_reg;

    // Combinational pre-shift calculation on start
    wire [4:0] csd_sh_w  = csd_word[60:56];
    wire [2:0] n_terms_w = csd_word[50:48];
    wire [31:0] abs_val_w = val[31] ? (~val + 32'd1) : val;

    reg [3:0] max_p_w;
    reg [5:0] bl_w;
    integer   k;
    always @(*) begin
        max_p_w = 4'd0;
        for (k = 0; k < 6; k = k + 1) begin
            if (k < n_terms_w) begin
                if (csd_word[8*k +: 4] > max_p_w)
                    max_p_w = csd_word[8*k +: 4];
            end
        end
        bl_w = 6'd0;
        for (k = 0; k < 32; k = k + 1) begin
            if (abs_val_w[k])
                bl_w = k[5:0] + 6'd1;
        end
    end

    wire signed [6:0] pre_raw_w = $signed({1'b0, bl_w}) + $signed({3'b0, max_p_w}) - 7'sd30;
    wire        [4:0] pre_w     = (pre_raw_w > 7'sd0) ? pre_raw_w[4:0] : 5'd0;

    // Shared single rshift_even datapath (time-shared between S_IDLE pre-shift and S_OUT post-shift)
    wire signed [31:0] acc_clamped_w;
    clamp_i32 u_acc_clamp (
        .x ($signed({{14{acc_reg[33]}}, acc_reg})),
        .y (acc_clamped_w)
    );

    wire signed [47:0] rsh_v_w  = (state == S_IDLE) ? $signed({{16{val[31]}}, val})
                                                    : $signed({{16{acc_clamped_w[31]}}, acc_clamped_w});
    wire signed [5:0]  rsh_sh_w = (state == S_IDLE) ? $signed({1'b0, pre_w})
                                                    : rem_sh_reg;
    wire signed [31:0] rsh_y_w;

    generate
        if (USE_EXT_RSH != 0) begin : g_ext_rsh
            assign ext_rsh_v  = rsh_v_w;
            assign ext_rsh_sh = rsh_sh_w;
            assign rsh_y_w    = ext_rsh_y;
        end else begin : g_int_rsh
            assign ext_rsh_v  = 48'sd0;
            assign ext_rsh_sh = 6'sd0;
            rshift_even u_rshift (
                .v (rsh_v_w),
                .sh (rsh_sh_w),
                .y (rsh_y_w)
            );
        end
    endgenerate

    // Current term decode during S_ACC
    wire [4:0]  cur_tb      = csd_reg[8*term_idx +: 5];
    wire        cur_sgn_neg = cur_tb[4];
    wire [3:0]  cur_p       = cur_tb[3:0];
    wire signed [31:0] cur_term_w = v_reg <<< cur_p;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            done        <= 1'b0;
            y           <= 32'sd0;
            csd_reg     <= 64'd0;
            n_terms_reg <= 3'd0;
            term_idx    <= 3'd0;
            v_reg       <= 32'sd0;
            rem_sh_reg  <= 6'sd0;
            acc_reg     <= 34'sd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        if (val == 32'sd0 || n_terms_w == 3'd0) begin
                            y    <= 32'sd0;
                            done <= 1'b1;
                        end else begin
                            csd_reg     <= csd_word;
                            n_terms_reg <= n_terms_w;
                            term_idx    <= 3'd0;
                            v_reg       <= (pre_w > 5'd0) ? rsh_y_w : val;
                            rem_sh_reg  <= $signed({1'b0, csd_sh_w}) - $signed({1'b0, pre_w});
                            acc_reg     <= 34'sd0;
                            state       <= S_ACC;
                        end
                    end
                end

                S_ACC: begin
                    if (cur_sgn_neg)
                        acc_reg <= acc_reg - $signed({{2{cur_term_w[31]}}, cur_term_w});
                    else
                        acc_reg <= acc_reg + $signed({{2{cur_term_w[31]}}, cur_term_w});

                    if (term_idx + 3'd1 >= n_terms_reg)
                        state <= S_OUT;
                    else
                        term_idx <= term_idx + 3'd1;
                end

                S_OUT: begin
                    y     <= rsh_y_w;
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
