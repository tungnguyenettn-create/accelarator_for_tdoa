// =============================================================================
// e7_deepsets_pool_step.v : Accumulate h_max (s16) and h_sum (s32) across 64 ch
//   Simultaneously reads old h_max[c]/h_sum[c] (when is_first=0) and writes
//   updated values on the next cycle via dual-port sync RAMs.
// Latency: 67 cycles
// =============================================================================
module e7_deepsets_pool_step (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               is_first,
    output reg         [5:0]  phi_addr,
    input  wire signed [15:0] phi_rdata,
    // Dual-port h_max_ram
    output reg         [5:0]  hmax_raddr,
    input  wire signed [15:0] hmax_rdata,
    output reg                hmax_we,
    output reg         [5:0]  hmax_waddr,
    output reg  signed [15:0] hmax_wdata,
    // Dual-port h_sum_ram
    output reg         [5:0]  hsum_raddr,
    input  wire signed [31:0] hsum_rdata,
    output reg                hsum_we,
    output reg         [5:0]  hsum_waddr,
    output reg  signed [31:0] hsum_wdata,
    output reg                done
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg [1:0] state;
    reg       pipe_valid;
    reg       first_reg;
    reg [6:0] issue_idx;
    reg [5:0] recv_idx;

    wire signed [15:0] next_max_w = (first_reg || (phi_rdata > hmax_rdata)) ? phi_rdata : hmax_rdata;
    wire signed [31:0] base_sum_w = first_reg ? 32'sd0 : hsum_rdata;
    wire signed [32:0] next_sum_raw = $signed({base_sum_w[31], base_sum_w}) + $signed({{17{phi_rdata[15]}}, phi_rdata});
    wire signed [31:0] next_sum_w;
    clamp_i32 u_sum_clamp (
        .x ($signed({{15{next_sum_raw[32]}}, next_sum_raw})),
        .y (next_sum_w)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            pipe_valid <= 1'b0;
            first_reg  <= 1'b0;
            issue_idx  <= 7'd0;
            recv_idx   <= 6'd0;
            phi_addr   <= 6'd0;
            hmax_raddr <= 6'd0;
            hsum_raddr <= 6'd0;
            hmax_we    <= 1'b0;
            hmax_waddr <= 6'd0;
            hmax_wdata <= 16'sd0;
            hsum_we    <= 1'b0;
            hsum_waddr <= 6'd0;
            hsum_wdata <= 32'sd0;
            done       <= 1'b0;
        end else begin
            hmax_we <= 1'b0;
            hsum_we <= 1'b0;
            done    <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        first_reg  <= is_first;
                        phi_addr   <= 6'd0;
                        hmax_raddr <= 6'd0;
                        hsum_raddr <= 6'd0;
                        issue_idx  <= 7'd1;
                        recv_idx   <= 6'd0;
                        pipe_valid <= 1'b0;
                        state      <= S_RUN;
                    end
                end

                S_RUN: begin
                    if (issue_idx < 7'd64) begin
                        phi_addr   <= issue_idx[5:0];
                        hmax_raddr <= issue_idx[5:0];
                        hsum_raddr <= issue_idx[5:0];
                        issue_idx  <= issue_idx + 7'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        hmax_we    <= 1'b1;
                        hmax_waddr <= recv_idx;
                        hmax_wdata <= next_max_w;
                        hsum_we    <= 1'b1;
                        hsum_waddr <= recv_idx;
                        hsum_wdata <= next_sum_w;
                        if (recv_idx == 6'd63) begin
                            pipe_valid <= 1'b0;
                            state      <= S_DONE;
                        end else begin
                            recv_idx <= recv_idx + 6'd1;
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
