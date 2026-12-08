// =============================================================================
// s23_final_mu_add.v : mu[d] = clamp_i32(tdoa[d] + delta[d]), d=0..2
// Latency: 4 cycles
// =============================================================================
module s23_final_mu_add (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire signed [31:0] tdoa_0,
    input  wire signed [31:0] tdoa_1,
    input  wire signed [31:0] tdoa_2,
    input  wire signed [15:0] delta_0,
    input  wire signed [15:0] delta_1,
    input  wire signed [15:0] delta_2,
    output reg  signed [31:0] mu_0,
    output reg  signed [31:0] mu_1,
    output reg  signed [31:0] mu_2,
    output reg                done
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg [1:0]         state;
    reg [1:0]         d_idx;
    reg signed [31:0] t_reg [0:2];
    reg signed [15:0] d_reg [0:2];

    wire signed [32:0] sum_w = $signed({t_reg[d_idx][31], t_reg[d_idx]}) +
                               $signed({{17{d_reg[d_idx][15]}}, d_reg[d_idx]});
    wire signed [31:0] clamped_w;
    clamp_i32 u_clamp (
        .x ($signed({{15{sum_w[32]}}, sum_w})),
        .y (clamped_w)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            d_idx <= 2'd0;
            mu_0  <= 32'sd0; mu_1 <= 32'sd0; mu_2 <= 32'sd0;
            t_reg[0] <= 32'sd0; t_reg[1] <= 32'sd0; t_reg[2] <= 32'sd0;
            d_reg[0] <= 16'sd0; d_reg[1] <= 16'sd0; d_reg[2] <= 16'sd0;
            done  <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        t_reg[0] <= tdoa_0; t_reg[1] <= tdoa_1; t_reg[2] <= tdoa_2;
                        d_reg[0] <= delta_0; d_reg[1] <= delta_1; d_reg[2] <= delta_2;
                        d_idx <= 2'd0;
                        state <= S_RUN;
                    end
                end

                S_RUN: begin
                    if (d_idx == 2'd0) mu_0 <= clamped_w;
                    else if (d_idx == 2'd1) mu_1 <= clamped_w;
                    else mu_2 <= clamped_w;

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
