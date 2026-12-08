// =============================================================================
// s3_s4_dt_lut.v : dt_q16 -> dt_bucket (u4, 0..15) -> dt_feat_q13 (s16 Q2.13)
//   Uses 1-cycle sync ROM reads on dt_thr_rom [0:13] and log1p_rom [0:15].
// =============================================================================
module s3_s4_dt_lut (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               reset_flag,
    input  wire signed [31:0] dt_q16,
    // 1-cycle sync ROM: dt_thr_q16.mem [0:13]
    output reg         [3:0]  thr_addr,
    input  wire signed [31:0] thr_rdata,
    // 1-cycle sync ROM: log1p_q13.mem [0:15]
    output reg         [3:0]  log_addr,
    input  wire signed [15:0] log_rdata,
    output reg         [3:0]  dt_bucket,
    output reg  signed [15:0] dt_feat_q13,
    output reg                done
);
    localparam [2:0] S_IDLE     = 3'd0,
                     S_THR_RUN  = 3'd1,
                     S_LOG_WAIT = 3'd2,
                     S_LOG_LATCH= 3'd3,
                     S_DONE     = 3'd4;

    reg [2:0]         state;
    reg               pipe_valid;
    reg [3:0]         issue_idx;
    reg [3:0]         recv_idx;
    reg signed [31:0] dt_reg;
    reg [3:0]         k_acc;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            pipe_valid  <= 1'b0;
            issue_idx   <= 4'd0;
            recv_idx    <= 4'd0;
            dt_reg      <= 32'sd0;
            k_acc       <= 4'd0;
            thr_addr    <= 4'd0;
            log_addr    <= 4'd0;
            dt_bucket   <= 4'd0;
            dt_feat_q13 <= 16'sd0;
            done        <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        dt_reg <= dt_q16;
                        if (reset_flag || (dt_q16 <= 32'sd0)) begin
                            k_acc     <= 4'd0;
                            dt_bucket <= 4'd0;
                            log_addr  <= 4'd0;
                            state     <= S_LOG_WAIT;
                        end else begin
                            k_acc      <= 4'd1;
                            thr_addr   <= 4'd0;
                            issue_idx  <= 4'd1;
                            recv_idx   <= 4'd0;
                            pipe_valid <= 1'b0;
                            state      <= S_THR_RUN;
                        end
                    end
                end

                S_THR_RUN: begin
                    if (issue_idx < 4'd14) begin
                        thr_addr  <= issue_idx;
                        issue_idx <= issue_idx + 4'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        if (dt_reg >= thr_rdata) begin
                            if (recv_idx == 4'd13) begin
                                dt_bucket  <= 4'd15;
                                log_addr   <= 4'd15;
                                pipe_valid <= 1'b0;
                                state      <= S_LOG_WAIT;
                            end else begin
                                k_acc    <= k_acc + 4'd1;
                                recv_idx <= recv_idx + 4'd1;
                            end
                        end else begin
                            dt_bucket  <= k_acc;
                            log_addr   <= k_acc;
                            pipe_valid <= 1'b0;
                            state      <= S_LOG_WAIT;
                        end
                    end
                end

                S_LOG_WAIT: begin
                    state <= S_LOG_LATCH;
                end

                S_LOG_LATCH: begin
                    dt_feat_q13 <= log_rdata;
                    state       <= S_DONE;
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
