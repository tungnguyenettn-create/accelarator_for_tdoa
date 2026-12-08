// =============================================================================
// quant_lsq8_vec.v : Quantize Q4.11 s16 vector -> 8-bit LSQ code (s8 or u8)
//   Assumes 1-cycle sync RAM read on x_ram (x_addr -> x_rdata).
// Latency (from start=1 to done=1): n_in + 3 cycles
// =============================================================================
module quant_lsq8_vec #(
    parameter USE_EXT_RSH = 0
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [7:0]  n_in,
    input  wire signed [4:0]  aq_exp,
    input  wire               aq_signed,
    // 1-cycle sync read port from Q4.11 s16 RAM
    output reg         [7:0]  x_addr,
    input  wire signed [15:0] x_rdata,
    // Write port to 8-bit output RAM (stored in s9: [-128..255])
    output reg                y_we,
    output reg         [7:0]  y_addr,
    output reg  signed [8:0]  y_wdata,
    // Optional shared external rshift_even port (used when USE_EXT_RSH != 0)
    output wire signed [47:0] ext_rsh_v,
    output wire signed [5:0]  ext_rsh_sh,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire signed [31:0] ext_rsh_y,
    /* verilator lint_on UNUSEDSIGNAL */
    output reg                done
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg [1:0] state;
    reg       pipe_valid;
    reg [7:0] issue_idx;
    reg [7:0] recv_idx;
    reg [7:0] n_in_reg;
    reg signed [5:0] sh_reg;
    reg       signed_reg;

    wire signed [47:0] rsh_v_w = $signed({{32{x_rdata[15]}}, x_rdata});
    wire signed [31:0] shifted_w;
    generate
        if (USE_EXT_RSH != 0) begin : g_ext_rsh
            assign ext_rsh_v  = rsh_v_w;
            assign ext_rsh_sh = sh_reg;
            assign shifted_w  = ext_rsh_y;
        end else begin : g_int_rsh
            assign ext_rsh_v  = 48'sd0;
            assign ext_rsh_sh = 6'sd0;
            rshift_even u_rshift (
                .v  (rsh_v_w),
                .sh (sh_reg),
                .y  (shifted_w)
            );
        end
    endgenerate

    reg signed [8:0] q_clamped_w;
    always @(*) begin
        if (signed_reg) begin
            if (shifted_w < -32'sd128)
                q_clamped_w = -9'sd128;
            else if (shifted_w > 32'sd127)
                q_clamped_w = 9'sd127;
            else
                q_clamped_w = shifted_w[8:0];
        end else begin
            if (shifted_w < 32'sd0)
                q_clamped_w = 9'sd0;
            else if (shifted_w > 32'sd255)
                q_clamped_w = 9'sd255;
            else
                q_clamped_w = shifted_w[8:0];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            pipe_valid <= 1'b0;
            y_we       <= 1'b0;
            y_addr     <= 8'd0;
            y_wdata    <= 9'sd0;
            x_addr     <= 8'd0;
            issue_idx  <= 8'd0;
            recv_idx   <= 8'd0;
            n_in_reg   <= 8'd0;
            sh_reg     <= 6'sd0;
            signed_reg <= 1'b0;
            done       <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        if (n_in == 8'd0) begin
                            done <= 1'b1;
                        end else begin
                            n_in_reg   <= n_in;
                            sh_reg     <= 6'sd11 + $signed({aq_exp[4], aq_exp});
                            signed_reg <= aq_signed;
                            x_addr     <= 8'd0;
                            issue_idx  <= 8'd1;
                            recv_idx   <= 8'd0;
                            pipe_valid <= 1'b0;
                            state      <= S_RUN;
                        end
                    end
                end

                S_RUN: begin
                    if (issue_idx < n_in_reg) begin
                        x_addr    <= issue_idx;
                        issue_idx <= issue_idx + 8'd1;
                    end
                    pipe_valid <= 1'b1;
                    if (pipe_valid) begin
                        y_we    <= 1'b1;
                        y_addr  <= recv_idx;
                        y_wdata <= q_clamped_w;
                        if (recv_idx + 8'd1 >= n_in_reg) begin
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
