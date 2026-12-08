// =============================================================================
// e3_add_spatial_emb.v : tok_64_q11[c] + spatial_q11[anc_idx*64 + c] -> clamp_i16
//   Uses 1-cycle sync read on x_ram & spatial_rom.
// Latency: 67 cycles (64 + 3)
// =============================================================================
module e3_add_spatial_emb (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [3:0]  anc_idx,
    output reg         [5:0]  x_addr,
    input  wire signed [15:0] x_rdata,
    output reg         [9:0]  sp_addr,
    input  wire signed [15:0] sp_rdata,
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
    reg [3:0] anc_reg;
    reg [6:0] issue_idx;
    reg [5:0] recv_idx;

    wire signed [32:0] sum_w = $signed({{17{x_rdata[15]}}, x_rdata}) + $signed({{17{sp_rdata[15]}}, sp_rdata});
    wire signed [15:0] clamped_w;
    clamp_i16 u_clamp (
        .x (sum_w),
        .y (clamped_w)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            pipe_valid <= 1'b0;
            anc_reg    <= 4'd0;
            issue_idx  <= 7'd0;
            recv_idx   <= 6'd0;
            x_addr     <= 6'd0;
            sp_addr    <= 10'd0;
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
                        anc_reg    <= anc_idx;
                        x_addr     <= 6'd0;
                        sp_addr    <= {anc_idx, 6'd0};
                        issue_idx  <= 7'd1;
                        recv_idx   <= 6'd0;
                        pipe_valid <= 1'b0;
                        state      <= S_RUN;
                    end
                end

                S_RUN: begin
                    if (issue_idx < 7'd64) begin
                        x_addr    <= issue_idx[5:0];
                        sp_addr   <= {anc_reg, issue_idx[5:0]};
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
