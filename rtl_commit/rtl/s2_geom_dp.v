// =============================================================================
// s2_geom_dp.v : dp[d] = reset ? 0 : clamp((tdoa[d] - prev_tdoa[d]) << 3, -8192, 8192)
// Latency: 1 cycle (reset=1), 4 cycles (reset=0)
// =============================================================================
module s2_geom_dp (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               reset_flag,
    input  wire signed [31:0] tdoa_0,
    input  wire signed [31:0] tdoa_1,
    input  wire signed [31:0] tdoa_2,
    input  wire signed [31:0] prev_0,
    input  wire signed [31:0] prev_1,
    input  wire signed [31:0] prev_2,
    output reg  signed [15:0] dp_0,
    output reg  signed [15:0] dp_1,
    output reg  signed [15:0] dp_2,
    output reg                done
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg [1:0]         state;
    reg [1:0]         d_idx;
    reg signed [31:0] t_reg [0:2];
    reg signed [31:0] p_reg [0:2];

    wire signed [32:0] diff_w = $signed({t_reg[d_idx][31], t_reg[d_idx]}) - $signed({p_reg[d_idx][31], p_reg[d_idx]});
    wire signed [35:0] dv_w   = $signed({{3{diff_w[32]}}, diff_w}) <<< 3;
    wire signed [15:0] dp_clamped_w = (dv_w < -36'sd8192) ? -16'sd8192 :
                                      ((dv_w > 36'sd8192) ? 16'sd8192 : dv_w[15:0]);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            d_idx <= 2'd0;
            dp_0  <= 16'sd0;
            dp_1  <= 16'sd0;
            dp_2  <= 16'sd0;
            t_reg[0] <= 32'sd0; t_reg[1] <= 32'sd0; t_reg[2] <= 32'sd0;
            p_reg[0] <= 32'sd0; p_reg[1] <= 32'sd0; p_reg[2] <= 32'sd0;
            done  <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        if (reset_flag) begin
                            dp_0 <= 16'sd0;
                            dp_1 <= 16'sd0;
                            dp_2 <= 16'sd0;
                            done <= 1'b1;
                        end else begin
                            t_reg[0] <= tdoa_0; t_reg[1] <= tdoa_1; t_reg[2] <= tdoa_2;
                            p_reg[0] <= prev_0; p_reg[1] <= prev_1; p_reg[2] <= prev_2;
                            d_idx    <= 2'd0;
                            state    <= S_RUN;
                        end
                    end
                end

                S_RUN: begin
                    if (d_idx == 2'd0) dp_0 <= dp_clamped_w;
                    else if (d_idx == 2'd1) dp_1 <= dp_clamped_w;
                    else dp_2 <= dp_clamped_w;

                    if (d_idx == 2'd2)
                        state <= S_DONE;
                    else
                        d_idx <= d_idx + 2'd1;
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
