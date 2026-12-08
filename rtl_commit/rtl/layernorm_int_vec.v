// =============================================================================
// layernorm_int_vec.v : Pure-integer LayerNorm (no division, no float sqrt)
//   Uses 1-cycle synchronous read RAMs/ROMs for x, gamma, beta, rsqrt_lut.
//   Internal scratch RAM u_dx_ram[0:63] (s17) in sync_dp_ram (BSRAM).
//   2-stage pipelined variance normalization (S_VAR_CALC -> S_VAR_CALC2).
// Latency (from posedge sampling start=1 to posedge asserting done=1): 3*d + 10 cycles
//   - d=32: 106 cycles
//   - d=64: 202 cycles
// =============================================================================
module layernorm_int_vec (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [6:0]  d,       // 32 or 64
    input  wire        [2:0]  sh_d,    // 5 (d=32) or 6 (d=64)
    // 1-cycle sync read port to input x_q11 RAM
    output reg         [6:0]  x_addr,
    input  wire signed [15:0] x_rdata,
    // 1-cycle sync read port to gamma_q13 and beta_q11 ROMs
    output reg         [6:0]  gb_addr,
    input  wire signed [15:0] gamma_rdata,
    input  wire signed [15:0] beta_rdata,
    // 1-cycle sync read port to rsqrt_lut_q13 ROM
    output reg         [5:0]  rsqrt_addr,
    output wire               rsqrt_req,
    input  wire signed [15:0] rsqrt_rdata,
    // Write port to output RAM (s16 Q4.11)
    output reg                y_we,
    output reg         [6:0]  y_addr,
    output reg  signed [15:0] y_wdata,
    output reg                done
);
    localparam [3:0] S_IDLE      = 4'd0,
                     S_MEAN      = 4'd1,
                     S_MEAN_DONE = 4'd2,
                     S_VAR       = 4'd3,
                     S_VAR_CALC  = 4'd4,
                     S_VAR_CALC2 = 4'd5,
                     S_LUT_WAIT  = 4'd6,
                     S_LUT_LATCH = 4'd7,
                     S_NORM      = 4'd8,
                     S_DONE      = 4'd9;

    reg [3:0]         state;
    reg               pipe_valid;
    reg [6:0]         d_reg;
    reg [2:0]         sh_d_reg;
    reg [6:0]         issue_idx;
    reg [6:0]         recv_idx;

    reg signed [22:0] sx_reg;
    reg signed [15:0] mean_reg;
    reg        [31:0] sq_sum_reg;
    reg        [27:0] vc_reg;
    reg signed [5:0]  two_k_reg;
    reg signed [4:0]  k_reg;
    reg        [21:0] inv_std_reg;

    assign rsqrt_req = (state == S_LUT_WAIT);

    // Internal scratch memory for dx_q11[0:63] (s17) in synchronous BSRAM
    wire signed [16:0] dv_w = $signed({x_rdata[15], x_rdata}) - $signed({mean_reg[15], mean_reg});
    wire               dx_we = (state == S_VAR) && pipe_valid;
    reg         [5:0]  dx_addr;
    wire        [16:0] dx_rdata_u17;
    wire signed [16:0] dx_rdata = $signed(dx_rdata_u17);

    sync_dp_ram #(
        .WIDTH      (17),
        .DEPTH      (64),
        .ADDR_W     (6),
        .FORCE_BRAM (1)
    ) u_dx_ram (
        .clk     (clk),
        .we_a    (dx_we),
        .addr_a  (recv_idx[5:0]),
        .wdata_a (dv_w[16:0]),
        .addr_b  (dx_addr),
        .rdata_b (dx_rdata_u17)
    );

    // 1) Mean shift: sx_reg >>> sh_d_reg (sh_d_reg is 5 for d=32 or 6 for d=64)
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [17:0] mean_q5_w = $signed(sx_reg[22:5]);
    wire               mean_r5_w = sx_reg[4] & ((|sx_reg[3:0]) | mean_q5_w[0]);
    wire signed [17:0] mean_y5_w = mean_q5_w + (mean_r5_w ? 18'sd1 : 18'sd0);

    wire signed [16:0] mean_q6_w = $signed(sx_reg[22:6]);
    wire               mean_r6_w = sx_reg[5] & ((|sx_reg[4:0]) | mean_q6_w[0]);
    wire signed [16:0] mean_y6_w = mean_q6_w + (mean_r6_w ? 17'sd1 : 17'sd0);
    /* verilator lint_on UNUSEDSIGNAL */

    wire signed [15:0] mean_shifted_s16_w = (sh_d_reg == 3'd5) ? mean_y5_w[15:0] : mean_y6_w[15:0];

    // 2) Var step: dv -> dv10 -> dv10^2 -> sq_sh (sh_d_reg is 5 or 6)
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [31:0] dv10_w;
    /* verilator lint_on UNUSEDSIGNAL */
    rshift_even u_dv10_rshift (
        .v  ($signed({{31{dv_w[16]}}, dv_w})),
        .sh (6'sd1),
        .y  (dv10_w)
    );
    wire signed [33:0] dv_sq_w = $signed(dv10_w[16:0]) * $signed(dv10_w[16:0]);

    wire signed [28:0] sq_q5_w = $signed(dv_sq_w[33:5]);
    wire               sq_r5_w = dv_sq_w[4] & ((|dv_sq_w[3:0]) | sq_q5_w[0]);
    wire signed [28:0] sq_y5_w = sq_q5_w + (sq_r5_w ? 29'sd1 : 29'sd0);

    wire signed [27:0] sq_q6_w = $signed(dv_sq_w[33:6]);
    wire               sq_r6_w = dv_sq_w[5] & ((|dv_sq_w[4:0]) | sq_q6_w[0]);
    wire signed [27:0] sq_y6_w = sq_q6_w + (sq_r6_w ? 28'sd1 : 28'sd0);

    wire        [31:0] sq_sh_u32_w = (sh_d_reg == 3'd5) ? {{3{sq_y5_w[28]}}, sq_y5_w}
                                                        : {{4{sq_y6_w[27]}}, sq_y6_w};

    // 3) Var finalize (Stage 1: S_VAR_CALC -> vc_reg, two_k_reg, k_reg)
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [31:0] var_rsh_w;
    /* verilator lint_on UNUSEDSIGNAL */
    rshift_even u_var_rshift (
        .v  ($signed({16'd0, sq_sum_reg})),
        .sh (6'sd4),
        .y  (var_rsh_w)
    );
    wire [27:0] var_q16_w = var_rsh_w[27:0] + 28'd1;
    wire [27:0] vc_w      = (var_q16_w >= 28'd4) ? var_q16_w : 28'd4;

    reg [4:0] msb_pos_w;
    integer   bi;
    always @(*) begin
        msb_pos_w = 5'd0;
        for (bi = 0; bi < 28; bi = bi + 1) begin
            if (vc_w[bi])
                msb_pos_w = bi[4:0];
        end
    end

    wire signed [5:0] b_w     = $signed({1'b0, msb_pos_w}) - 6'sd16;
    wire signed [5:0] two_k_w = b_w & 6'sh3E; // ~1
    wire signed [4:0] k_w     = $signed(two_k_w[5:1]);

    // 3b) Var finalize (Stage 2: S_VAR_CALC2 -> idx_w)
    wire        [4:0] neg_twok_w = -two_k_reg[4:0];
    /* verilator lint_off UNUSEDSIGNAL */
    wire       [27:0] m_full_w   = (two_k_reg < 6'sd0) ? (vc_reg << neg_twok_w) : (vc_reg >> two_k_reg[4:0]);
    wire       [17:0] m_q16_w    = m_full_w[17:0];
    wire       [17:0] diff_w     = (m_q16_w >= 18'd65536) ? (m_q16_w - 18'd65536) : 18'd0;
    wire       [17:0] q_div3_w   = (diff_w >> 2) + (diff_w >> 4) + (diff_w >> 6) +
                                   (diff_w >> 8) + (diff_w >> 10) + (diff_w >> 12);
    /* verilator lint_on UNUSEDSIGNAL */
    wire        [7:0] idx_raw_w  = q_div3_w[17:10];
    wire        [5:0] idx_w      = (idx_raw_w > 8'd63) ? 6'd63 : idx_raw_w[5:0];

    // 4) Rescale rsqrt_rdata by k_reg
    wire        [4:0]  neg_k_w   = -k_reg;
    wire signed [21:0] r_ext_w   = $signed({{6{rsqrt_rdata[15]}}, rsqrt_rdata});
    wire signed [21:0] inv_std_w = (k_reg < 5'sd0) ? (r_ext_w <<< neg_k_w) : (r_ext_w >>> k_reg[4:0]);

    // 5) Normalize + Affine gamma/beta
    wire signed [39:0] prod1_w = $signed(dx_rdata) * $signed({1'b0, inv_std_reg});
    wire signed [31:0] norm_q12_w;
    rshift_even u_norm_rshift (
        .v  ($signed({{8{prod1_w[39]}}, prod1_w})),
        .sh (6'sd12),
        .y  (norm_q12_w)
    );
    wire signed [47:0] prod2_w = $signed(norm_q12_w) * $signed(gamma_rdata);
    wire signed [31:0] scaled_w;
    rshift_even u_gamma_rshift (
        .v  (prod2_w),
        .sh (6'sd14),
        .y  (scaled_w)
    );
    wire signed [32:0] sum_b_w = $signed({scaled_w[31], scaled_w}) + $signed({{17{beta_rdata[15]}}, beta_rdata});
    wire signed [15:0] y_clamped_w;
    clamp_i16 u_y_clamp (
        .x (sum_b_w),
        .y (y_clamped_w)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            pipe_valid  <= 1'b0;
            d_reg       <= 7'd0;
            sh_d_reg    <= 3'd0;
            issue_idx   <= 7'd0;
            recv_idx    <= 7'd0;
            x_addr      <= 7'd0;
            gb_addr     <= 7'd0;
            dx_addr     <= 6'd0;
            rsqrt_addr  <= 6'd0;
            sx_reg      <= 23'sd0;
            mean_reg    <= 16'sd0;
            sq_sum_reg  <= 32'd0;
            vc_reg      <= 28'd0;
            two_k_reg   <= 6'sd0;
            k_reg       <= 5'sd0;
            inv_std_reg <= 22'd0;
            y_we        <= 1'b0;
            y_addr      <= 7'd0;
            y_wdata     <= 16'sd0;
            done        <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        d_reg      <= d;
                        sh_d_reg   <= sh_d;
                        sx_reg     <= 23'sd0;
                        x_addr     <= 7'd0;
                        issue_idx  <= 7'd1;
                        recv_idx   <= 7'd0;
                        pipe_valid <= 1'b0;
                        state      <= S_MEAN;
                    end
                end

                S_MEAN: begin
                    if (issue_idx < d_reg) begin
                        x_addr    <= issue_idx;
                        issue_idx <= issue_idx + 7'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        sx_reg <= sx_reg + $signed({{7{x_rdata[15]}}, x_rdata});
                        if (recv_idx + 7'd1 >= d_reg) begin
                            pipe_valid <= 1'b0;
                            state      <= S_MEAN_DONE;
                        end else begin
                            recv_idx <= recv_idx + 7'd1;
                        end
                    end
                end

                S_MEAN_DONE: begin
                    mean_reg   <= mean_shifted_s16_w;
                    sq_sum_reg <= 32'd0;
                    x_addr     <= 7'd0;
                    issue_idx  <= 7'd1;
                    recv_idx   <= 7'd0;
                    pipe_valid <= 1'b0;
                    state      <= S_VAR;
                end

                S_VAR: begin
                    if (issue_idx < d_reg) begin
                        x_addr    <= issue_idx;
                        issue_idx <= issue_idx + 7'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        sq_sum_reg <= sq_sum_reg + sq_sh_u32_w;
                        if (recv_idx + 7'd1 >= d_reg) begin
                            pipe_valid <= 1'b0;
                            state      <= S_VAR_CALC;
                        end else begin
                            recv_idx <= recv_idx + 7'd1;
                        end
                    end
                end

                S_VAR_CALC: begin
                    vc_reg    <= vc_w;
                    two_k_reg <= two_k_w;
                    k_reg     <= k_w;
                    state     <= S_VAR_CALC2;
                end

                S_VAR_CALC2: begin
                    rsqrt_addr <= idx_w;
                    state      <= S_LUT_WAIT;
                end

                S_LUT_WAIT: begin
                    // Wait 1 cycle for synchronous rsqrt ROM read
                    state <= S_LUT_LATCH;
                end

                S_LUT_LATCH: begin
                    inv_std_reg <= inv_std_w[21:0];
                    gb_addr     <= 7'd0;
                    dx_addr     <= 6'd0;
                    issue_idx   <= 7'd1;
                    recv_idx    <= 7'd0;
                    pipe_valid  <= 1'b0;
                    state       <= S_NORM;
                end

                S_NORM: begin
                    if (issue_idx < d_reg) begin
                        gb_addr   <= issue_idx;
                        dx_addr   <= issue_idx[5:0];
                        issue_idx <= issue_idx + 7'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        y_we    <= 1'b1;
                        y_addr  <= recv_idx;
                        y_wdata <= y_clamped_w;
                        if (recv_idx + 7'd1 >= d_reg) begin
                            pipe_valid <= 1'b0;
                            state      <= S_DONE;
                        end else begin
                            recv_idx <= recv_idx + 7'd1;
                        end
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
