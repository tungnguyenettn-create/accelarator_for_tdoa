// =============================================================================
// s7_fuse_sum.v : x_sum[c] = clamp_i16(s[c] + pos[c] + dt[c]), c=0..63
// Latency: 67 cycles
// =============================================================================
module s7_fuse_sum (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg         [5:0]  raddr,
    input  wire signed [15:0] s_rdata,
    input  wire signed [15:0] pos_rdata,
    input  wire signed [15:0] dt_rdata,
    output reg                y_we,
    output reg         [5:0]  y_addr,
    output reg  signed [15:0] y_wdata,
    output reg                done
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg [1:0] state;
    reg       pipe_valid;
    reg [6:0] issue_idx;
    reg [5:0] recv_idx;

    wire signed [32:0] sum_w = $signed({{17{s_rdata[15]}}, s_rdata}) +
                               $signed({{17{pos_rdata[15]}}, pos_rdata}) +
                               $signed({{17{dt_rdata[15]}}, dt_rdata});
    wire signed [15:0] clamped_w;
    clamp_i16 u_clamp (
        .x (sum_w),
        .y (clamped_w)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            pipe_valid <= 1'b0;
            issue_idx  <= 7'd0;
            recv_idx   <= 6'd0;
            raddr      <= 6'd0;
            y_we       <= 1'b0;
            y_addr     <= 6'd0;
            y_wdata    <= 16'sd0;
            done       <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        raddr      <= 6'd0;
                        issue_idx  <= 7'd1;
                        recv_idx   <= 6'd0;
                        pipe_valid <= 1'b0;
                        state      <= S_RUN;
                    end
                end

                S_RUN: begin
                    if (issue_idx < 7'd64) begin
                        raddr     <= issue_idx[5:0];
                        issue_idx <= issue_idx + 7'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        y_we    <= 1'b1;
                        y_addr  <= recv_idx;
                        y_wdata <= clamped_w;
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
