// =============================================================================
// s15_mingru_state_update.v : MinGRU state decay and convex blend over 64 channels
//   hd     = reset ? 0 : rshift_even(g[c] * h_prev[c], 8)
//   h_next = clamp_i16(rshift_even((256 - z[c]) * hd + z[c] * hc[c], 8))
//   Uses 1-cycle sync RAM reads, registered 2-stage arithmetic per channel.
// Latency: 64*3 + 2 = 194 cycles
// =============================================================================
module s15_mingru_state_update (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               reset_flag,
    output reg         [5:0]  raddr,
    input  wire signed [15:0] h_prev_rdata,
    input  wire        [7:0]  z_rdata,
    input  wire        [15:0] g_rdata,
    input  wire signed [15:0] hc_rdata,
    output reg                y_we,
    output reg         [5:0]  y_addr,
    output reg  signed [15:0] h_dec_wdata,
    output reg  signed [15:0] h_next_wdata,
    output reg                done
);
    localparam [2:0] S_IDLE   = 3'd0,
                     S_RD     = 3'd1,
                     S_STAGE1 = 3'd2,
                     S_STAGE2 = 3'd3,
                     S_DONE   = 3'd4;

    reg [2:0]         state;
    reg               rst_reg;
    reg [5:0]         c_idx;
    reg [7:0]         z_reg;
    reg signed [15:0] hc_reg;
    reg signed [15:0] hd_reg;

    // Stage 1: prod_g = g * h_prev -> rshift_even(..., 8) -> hd_reg
    wire        [8:0]  g_u9_w   = g_rdata[8:0];
    wire signed [25:0] prod_g_w = $signed({1'b0, g_u9_w}) * $signed(h_prev_rdata);
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [31:0] hd_rsh_w;
    /* verilator lint_on UNUSEDSIGNAL */
    rshift_even u_hd_rshift (
        .v  ($signed({{22{prod_g_w[25]}}, prod_g_w})),
        .sh (6'sd8),
        .y  (hd_rsh_w)
    );

    // Stage 2: blend = (256 - z)*hd + z*hc -> rshift_even(..., 8) -> clamp_i16
    wire        [8:0]  one_m_z_w = 9'd256 - {1'b0, z_reg};
    wire signed [25:0] term1_w   = $signed({1'b0, one_m_z_w}) * $signed(hd_reg);
    wire signed [25:0] term2_w   = $signed({1'b0, z_reg}) * $signed(hc_reg);
    wire signed [26:0] blend_w   = $signed({term1_w[25], term1_w}) + $signed({term2_w[25], term2_w});
    wire signed [31:0] next_rsh_w;
    rshift_even u_next_rshift (
        .v  ($signed({{21{blend_w[26]}}, blend_w})),
        .sh (6'sd8),
        .y  (next_rsh_w)
    );
    wire signed [15:0] next_clamped_w;
    clamp_i16 u_next_clamp (
        .x ($signed({next_rsh_w[31], next_rsh_w})),
        .y (next_clamped_w)
    );

    /* verilator lint_off UNUSEDSIGNAL */
    wire [6:0] unused_g_hi = g_rdata[15:9];
    /* verilator lint_on UNUSEDSIGNAL */

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            rst_reg      <= 1'b0;
            c_idx        <= 6'd0;
            raddr        <= 6'd0;
            z_reg        <= 8'd0;
            hc_reg       <= 16'sd0;
            hd_reg       <= 16'sd0;
            y_we         <= 1'b0;
            y_addr       <= 6'd0;
            h_dec_wdata  <= 16'sd0;
            h_next_wdata <= 16'sd0;
            done         <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        rst_reg <= reset_flag;
                        c_idx   <= 6'd0;
                        raddr   <= 6'd0;
                        state   <= S_RD;
                    end
                end

                S_RD: begin
                    state <= S_STAGE1;
                end

                S_STAGE1: begin
                    z_reg  <= z_rdata;
                    hc_reg <= hc_rdata;
                    hd_reg <= rst_reg ? 16'sd0 : hd_rsh_w[15:0];
                    state  <= S_STAGE2;
                end

                S_STAGE2: begin
                    y_we         <= 1'b1;
                    y_addr       <= c_idx;
                    h_dec_wdata  <= hd_reg;
                    h_next_wdata <= next_clamped_w;
                    if (c_idx == 6'd63) begin
                        state <= S_DONE;
                    end else begin
                        c_idx <= c_idx + 6'd1;
                        raddr <= c_idx + 6'd1;
                        state <= S_RD;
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
