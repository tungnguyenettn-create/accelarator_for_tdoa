// =============================================================================
// linear_apot_with_tail_vec.v : Dual-precision APoT Linear layer (main + tail)
//   acc = clamp_i32((dot(x_main, w_main) << tail_shift) + dot(x_tail, w_tail))
//   y[c] = clamp_i16(apply_csd(acc, csd[c]) + bias[c])
// =============================================================================
module linear_apot_with_tail_vec #(
    parameter USE_EXT_RSH = 0
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [7:0]  main_f,
    input  wire        [7:0]  tail_f,
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire        [4:0]  tail_shift,
    /* verilator lint_on UNUSEDSIGNAL */
    input  wire        [7:0]  out_f,
    input  wire        [3:0]  w_bits,
    // Main input RAM & Weight ROM (8-bit lossless APoT)
    output wire        [7:0]  xm_addr,
    input  wire signed [16:0] xm_rdata,
    output wire        [15:0] wm_addr,
    input  wire        [7:0]  wm_rdata,
    // Tail input RAM & Weight ROM (8-bit lossless APoT)
    output wire        [7:0]  xt_addr,
    input  wire signed [16:0] xt_rdata,
    output wire        [15:0] wt_addr,
    input  wire        [7:0]  wt_rdata,
    // CSD & Bias ROMs (indexed by c)
    output reg         [7:0]  c_addr,
    input  wire        [63:0] csd_rdata,
    input  wire signed [31:0] bias_rdata,
    // Output vector RAM
    output reg                y_we,
    output reg         [7:0]  y_addr,
    output reg  signed [15:0] y_wdata,
    // Optional shared external rshift_even port (forwarded to u_csd)
    output wire signed [47:0] ext_rsh_v,
    output wire signed [5:0]  ext_rsh_sh,
    input  wire signed [31:0] ext_rsh_y,
    output reg                done
);
    localparam [2:0] S_IDLE       = 3'd0,
                     S_START_MAIN = 3'd1,
                     S_WAIT_MAIN  = 3'd2,
                     S_WAIT_TAIL  = 3'd3,
                     S_WAIT_CSD   = 3'd4,
                     S_WRITE_Y    = 3'd5,
                     S_DONE       = 3'd6;

    reg  [2:0]        state;
    reg  [7:0]        c_idx;
    reg  [7:0]        main_f_reg, tail_f_reg, out_f_reg;
    reg               tail_sh8_reg;
    reg  [3:0]        max_bits_reg;
    reg  [15:0]       wm_off_reg, wt_off_reg;
    reg  [63:0]       csd_latched;
    reg  signed [31:0] bias_latched;
    reg  signed [31:0] acc_m_reg;
    reg  signed [31:0] acc_comb_reg;

    reg               in_tail;
    reg               dot_start;
    wire              dot_done;
    wire signed [31:0] dot_acc;

    wire [7:0]         dot_x_addr;
    wire [15:0]        dot_w_addr;
    wire [15:0]        dot_row_off = in_tail ? wt_off_reg : wm_off_reg;
    wire [7:0]         dot_n_in    = in_tail ? tail_f_reg : main_f_reg;
    wire signed [16:0] dot_x_rdata = in_tail ? xt_rdata   : xm_rdata;
    wire        [7:0]  dot_w_rdata = in_tail ? wt_rdata   : wm_rdata;

    assign xm_addr = dot_x_addr;
    assign xt_addr = dot_x_addr;
    assign wm_addr = dot_w_addr;
    assign wt_addr = dot_w_addr;

    dot_apot_row u_dot (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (dot_start),
        .row_offset (dot_row_off),
        .n_in       (dot_n_in),
        .max_bits   (max_bits_reg),
        .x_addr     (dot_x_addr),
        .x_rdata    (dot_x_rdata),
        .w_addr     (dot_w_addr),
        .w_rdata    (dot_w_rdata),
        .done       (dot_done),
        .acc_out    (dot_acc)
    );

    wire signed [47:0] acc_m_sh_w = tail_sh8_reg ? $signed({{8{acc_m_reg[31]}}, acc_m_reg, 8'd0})
                                                 : $signed({{16{acc_m_reg[31]}}, acc_m_reg});
    wire signed [47:0] acc_sum_w  = acc_m_sh_w + $signed({{16{dot_acc[31]}}, dot_acc});
    wire signed [31:0] acc_comb_w;
    clamp_i32 u_comb_clamp (
        .x (acc_sum_w),
        .y (acc_comb_w)
    );

    reg               csd_start;
    wire              csd_done;
    wire signed [31:0] csd_y;

    apply_csd_i32 #(.USE_EXT_RSH(USE_EXT_RSH)) u_csd (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (csd_start),
        .val        (acc_comb_reg),
        .csd_word   (csd_latched),
        .ext_rsh_v  (ext_rsh_v),
        .ext_rsh_sh (ext_rsh_sh),
        .ext_rsh_y  (ext_rsh_y),
        .done       (csd_done),
        .y          (csd_y)
    );

    wire signed [32:0] sum_b_w = $signed({csd_y[31], csd_y}) + $signed({bias_latched[31], bias_latched});
    wire signed [15:0] y_clamped_w;
    clamp_i16 u_y_clamp (
        .x (sum_b_w),
        .y (y_clamped_w)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= S_IDLE;
            c_idx          <= 8'd0;
            main_f_reg     <= 8'd0;
            tail_f_reg     <= 8'd0;
            tail_sh8_reg   <= 1'b0;
            out_f_reg      <= 8'd0;
            max_bits_reg   <= 4'd0;
            wm_off_reg     <= 16'd0;
            wt_off_reg     <= 16'd0;
            c_addr         <= 8'd0;
            csd_latched    <= 64'd0;
            bias_latched   <= 32'sd0;
            acc_m_reg      <= 32'sd0;
            acc_comb_reg   <= 32'sd0;
            in_tail        <= 1'b0;
            dot_start      <= 1'b0;
            csd_start      <= 1'b0;
            y_we           <= 1'b0;
            y_addr         <= 8'd0;
            y_wdata        <= 16'sd0;
            done           <= 1'b0;
        end else begin
            dot_start <= 1'b0;
            csd_start <= 1'b0;
            y_we        <= 1'b0;
            done        <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        if (out_f == 8'd0) begin
                            done <= 1'b1;
                        end else begin
                            main_f_reg     <= main_f;
                            tail_f_reg     <= tail_f;
                            tail_sh8_reg   <= tail_shift[3];
                            out_f_reg      <= out_f;
                            max_bits_reg   <= (w_bits <= 4'd4) ? 4'd5 : 4'd9;
                            c_idx          <= 8'd0;
                            wm_off_reg     <= 16'd0;
                            wt_off_reg     <= 16'd0;
                            c_addr         <= 8'd0;
                            state          <= S_START_MAIN;
                        end
                    end
                end

                S_START_MAIN: begin
                    in_tail   <= 1'b0;
                    dot_start <= 1'b1;
                    state     <= S_WAIT_MAIN;
                end

                S_WAIT_MAIN: begin
                    if (dot_done) begin
                        if (tail_f_reg == 8'd0) begin
                            acc_comb_reg <= dot_acc;
                            csd_latched  <= csd_rdata;
                            bias_latched <= bias_rdata;
                            csd_start    <= 1'b1;
                            state        <= S_WAIT_CSD;
                        end else begin
                            acc_m_reg <= dot_acc;
                            in_tail   <= 1'b1;
                            dot_start <= 1'b1;
                            state     <= S_WAIT_TAIL;
                        end
                    end
                end

                S_WAIT_TAIL: begin
                    if (dot_done) begin
                        acc_comb_reg <= acc_comb_w;
                        in_tail      <= 1'b0;
                        csd_latched  <= csd_rdata;
                        bias_latched <= bias_rdata;
                        csd_start    <= 1'b1;
                        state        <= S_WAIT_CSD;
                    end
                end

                S_WAIT_CSD: begin
                    if (csd_done) begin
                        state <= S_WRITE_Y;
                    end
                end

                S_WRITE_Y: begin
                    y_we    <= 1'b1;
                    y_addr  <= c_idx;
                    y_wdata <= y_clamped_w;
                    if (c_idx + 8'd1 >= out_f_reg) begin
                        state <= S_DONE;
                    end else begin
                        c_idx      <= c_idx + 8'd1;
                        c_addr     <= c_idx + 8'd1;
                        wm_off_reg <= wm_off_reg + {8'd0, main_f_reg};
                        wt_off_reg <= wt_off_reg + {8'd0, tail_f_reg};
                        state      <= S_START_MAIN;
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
