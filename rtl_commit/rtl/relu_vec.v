// =============================================================================
// relu_vec.v : Elementwise ReLU (sign-bit MUX) over n elements of s16
//   Assumes 1-cycle sync RAM read on x_ram (x_addr -> x_rdata).
// Latency (from start=1 to done=1): n + 3 cycles
// =============================================================================
module relu_vec (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [7:0]  n,
    output reg         [7:0]  x_addr,
    input  wire signed [15:0] x_rdata,
    output reg                y_we,
    output reg         [7:0]  y_addr,
    output reg  signed [15:0] y_wdata,
    output reg                done
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg [1:0] state;
    reg       pipe_valid;
    reg [7:0] issue_idx;
    reg [7:0] recv_idx;
    reg [7:0] n_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            pipe_valid <= 1'b0;
            y_we       <= 1'b0;
            y_addr     <= 8'd0;
            y_wdata    <= 16'sd0;
            x_addr     <= 8'd0;
            issue_idx  <= 8'd0;
            recv_idx   <= 8'd0;
            n_reg      <= 8'd0;
            done       <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        if (n == 8'd0) begin
                            done <= 1'b1;
                        end else begin
                            n_reg      <= n;
                            x_addr     <= 8'd0;
                            issue_idx  <= 8'd1;
                            recv_idx   <= 8'd0;
                            pipe_valid <= 1'b0;
                            state      <= S_RUN;
                        end
                    end
                end

                S_RUN: begin
                    if (issue_idx < n_reg) begin
                        x_addr    <= issue_idx;
                        issue_idx <= issue_idx + 8'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        y_we    <= 1'b1;
                        y_addr  <= recv_idx;
                        y_wdata <= x_rdata[15] ? 16'sd0 : x_rdata;
                        if (recv_idx + 8'd1 >= n_reg) begin
                            pipe_valid <= 1'b0;
                            state      <= S_DONE;
                        end else begin
                            recv_idx <= recv_idx + 8'd1;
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
