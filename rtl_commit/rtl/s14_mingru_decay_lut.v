// =============================================================================
// s14_mingru_decay_lut.v : Read 64 decay values from decay_q8[dt_bucket*64 + c]
// Latency: 67 cycles
// =============================================================================
module s14_mingru_decay_lut (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [3:0]  dt_bucket,
    output reg  [9:0]  dec_addr,
    input  wire [15:0] dec_rdata,
    output reg         y_we,
    output reg  [5:0]  y_addr,
    output reg  [15:0] y_wdata,
    output reg         done
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg [1:0] state;
    reg       pipe_valid;
    reg [3:0] bkt_reg;
    reg [6:0] issue_idx;
    reg [5:0] recv_idx;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            pipe_valid <= 1'b0;
            bkt_reg    <= 4'd0;
            issue_idx  <= 7'd0;
            recv_idx   <= 6'd0;
            dec_addr   <= 10'd0;
            y_we       <= 1'b0;
            y_addr     <= 6'd0;
            y_wdata    <= 16'd0;
            done       <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        bkt_reg    <= dt_bucket;
                        dec_addr   <= {dt_bucket, 6'd0};
                        issue_idx  <= 7'd1;
                        recv_idx   <= 6'd0;
                        pipe_valid <= 1'b0;
                        state      <= S_RUN;
                    end
                end

                S_RUN: begin
                    if (issue_idx < 7'd64) begin
                        dec_addr  <= {bkt_reg, issue_idx[5:0]};
                        issue_idx <= issue_idx + 7'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        y_we    <= 1'b1;
                        y_addr  <= recv_idx;
                        y_wdata <= dec_rdata;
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
