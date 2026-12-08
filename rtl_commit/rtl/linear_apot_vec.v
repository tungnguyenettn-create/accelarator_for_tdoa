// =============================================================================
// linear_apot_vec.v : Dense APoT Linear layer (dot_apot_row + apply_csd_i32 + bias + clamp_i16)
//   Reads x_ram (s17), w_rom (u16 APoT 2-term), csd_rom (u64), bias_rom (s32).
//   Writes y_ram (s16 Q4.11).
//   All memories assumed 1-cycle synchronous read.
// Latency per output neuron c: (in_f + 2) [dot] + (csd_cycles) + 2 [bias/write]
// =============================================================================
module linear_apot_vec (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [7:0]  in_f,
    input  wire        [7:0]  out_f,
    input  wire        [3:0]  w_bits,
    // Input vector RAM
    output wire        [7:0]  x_addr,
    input  wire signed [16:0] x_rdata,
    // Weight ROM (8-bit lossless compressed APoT)
    output wire        [15:0] w_addr,
    input  wire        [7:0]  w_rdata,
    // CSD & Bias ROMs (indexed by c)
    output reg         [7:0]  c_addr,
    input  wire        [63:0] csd_rdata,
    input  wire signed [31:0] bias_rdata,
    // Output vector RAM
    output reg                y_we,
    output reg         [7:0]  y_addr,
    output reg  signed [15:0] y_wdata,
    output reg                done
);
    localparam [2:0] S_IDLE      = 3'd0,
                     S_START_DOT = 3'd1,
                     S_WAIT_DOT  = 3'd2,
                     S_WAIT_CSD  = 3'd3,
                     S_WRITE_Y   = 3'd4,
                     S_DONE      = 3'd5;

    reg  [2:0]        state;
    reg  [7:0]        c_idx;
    reg  [7:0]        in_f_reg;
    reg  [7:0]        out_f_reg;
    reg  [3:0]        max_bits_reg;
    reg  [15:0]       row_offset_reg;
    reg  [63:0]       csd_latched;
    reg  signed [31:0] bias_latched;

    reg               dot_start;
    wire              dot_done;
    wire signed [31:0] dot_acc;

    dot_apot_row u_dot (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (dot_start),
        .row_offset (row_offset_reg),
        .n_in       (in_f_reg),
        .max_bits   (max_bits_reg),
        .x_addr     (x_addr),
        .x_rdata    (x_rdata),
        .w_addr     (w_addr),
        .w_rdata    (w_rdata),
        .done       (dot_done),
        .acc_out    (dot_acc)
    );

    reg               csd_start;
    wire              csd_done;
    wire signed [31:0] csd_y;

    /* verilator lint_off PINCONNECTEMPTY */
    apply_csd_i32 u_csd (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (csd_start),
        .val        (dot_acc),
        .csd_word   (csd_latched),
        .ext_rsh_v  (),
        .ext_rsh_sh (),
        .ext_rsh_y  (32'sd0),
        .done       (csd_done),
        .y          (csd_y)
    );
    /* verilator lint_on PINCONNECTEMPTY */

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
            in_f_reg       <= 8'd0;
            out_f_reg      <= 8'd0;
            max_bits_reg   <= 4'd0;
            row_offset_reg <= 16'd0;
            c_addr         <= 8'd0;
            csd_latched    <= 64'd0;
            bias_latched   <= 32'sd0;
            dot_start      <= 1'b0;
            csd_start      <= 1'b0;
            y_we           <= 1'b0;
            y_addr         <= 8'd0;
            y_wdata        <= 16'sd0;
            done           <= 1'b0;
        end else begin
            dot_start <= 1'b0;
            csd_start <= 1'b0;
            y_we      <= 1'b0;
            done      <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        if (out_f == 8'd0) begin
                            done <= 1'b1;
                        end else begin
                            in_f_reg       <= in_f;
                            out_f_reg      <= out_f;
                            max_bits_reg   <= (w_bits <= 4'd4) ? 4'd5 : 4'd9;
                            c_idx          <= 8'd0;
                            row_offset_reg <= 16'd0;
                            c_addr         <= 8'd0;
                            state          <= S_START_DOT;
                        end
                    end
                end

                S_START_DOT: begin
                    dot_start <= 1'b1;
                    state     <= S_WAIT_DOT;
                end

                S_WAIT_DOT: begin
                    if (dot_done) begin
                        // csd_rdata and bias_rdata for c_idx are already valid (>2 cycles since c_addr set)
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
                        c_idx          <= c_idx + 8'd1;
                        c_addr         <= c_idx + 8'd1;
                        row_offset_reg <= row_offset_reg + {8'd0, in_f_reg};
                        state          <= S_START_DOT;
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
