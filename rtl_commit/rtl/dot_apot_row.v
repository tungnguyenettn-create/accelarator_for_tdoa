// =============================================================================
// dot_apot_row.v : Multiplierless APoT dot-product using EXACTLY 2 shifters + 2 adders
//   Weight word (u8 lossless compressed) format:
//     [7]   sign (0=+, 1=-)
//     [6:3] t0   (4'd15 -> en0=0; 0..8 -> en0=1, p0=t0)
//     [2:0] t1   (3'd0 -> en1=0; 3'd1 -> p1=8; 3'd3..7 -> p1=t1)
//   Assumes 1-cycle synchronous read latency on x_ram (x_addr -> x_rdata)
//   and w_rom (w_addr -> w_rdata).
// Latency (from posedge sampling start=1 to posedge asserting done=1): n_in + 3 cycles
// =============================================================================
module dot_apot_row (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [15:0] row_offset,
    input  wire        [7:0]  n_in,
    input  wire        [3:0]  max_bits,
    // 1-cycle sync read port to input activation vector RAM (s17 holds s8/u8/s16/u16)
    output reg         [7:0]  x_addr,
    input  wire signed [16:0] x_rdata,
    // 1-cycle sync read port to 8-bit lossless compressed APoT weight ROM
    output reg         [15:0] w_addr,
    input  wire        [7:0]  w_rdata,
    // Output
    output reg                done,
    output reg  signed [31:0] acc_out
);
    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_DONE = 2'd2;

    reg  [1:0]         state;
    reg                pipe_valid;
    reg  [7:0]         issue_idx;
    reg  [7:0]         recv_idx;
    reg  [7:0]         n_in_reg;
    reg  [3:0]         max_bits_reg;
    reg  [15:0]        row_off_reg;
    reg  signed [33:0] acc_reg;

    // Decode 8-bit lossless compressed 2-term APoT word
    wire [3:0]  w8_t0  = w_rdata[6:3];
    wire [2:0]  w8_t1  = w_rdata[2:0];
    wire        w_sign = w_rdata[7];
    wire        w_en0  = ~(w8_t0[3] & w8_t0[2]);
    wire [3:0]  w_p0   = w8_t0;
    wire        w_en1  = |w8_t1;
    wire [3:0]  w_p1   = { (w8_t1 == 3'd1), w8_t1[2], w8_t1[1], (w8_t1[0] & (w8_t1[2] | w8_t1[1])) };

    // Sign inversion (1 shared negator) -> s18
    wire signed [17:0] x_ext = $signed({x_rdata[16], x_rdata});
    wire signed [17:0] xj    = w_sign ? (-x_ext) : x_ext;

    // 2 Barrel Shifters
    wire signed [26:0] t0 = (w_en0 && (w_p0 < max_bits_reg)) ? ($signed({{9{xj[17]}}, xj}) <<< w_p0) : 27'sd0;
    wire signed [26:0] t1 = (w_en1 && (w_p1 < max_bits_reg)) ? ($signed({{9{xj[17]}}, xj}) <<< w_p1) : 27'sd0;

    // 2 Adders: Adder 1 (pair_sum), Adder 2 (acc_next)
    wire signed [27:0] pair_sum = $signed({t0[26], t0}) + $signed({t1[26], t1});
    wire signed [33:0] acc_next = acc_reg + $signed({{6{pair_sum[27]}}, pair_sum});

    wire signed [31:0] acc_clamped;
    clamp_i32 u_acc_clamp (
        .x ($signed({{14{acc_reg[33]}}, acc_reg})),
        .y (acc_clamped)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            pipe_valid   <= 1'b0;
            done         <= 1'b0;
            acc_out      <= 32'sd0;
            x_addr       <= 8'd0;
            w_addr       <= 16'd0;
            issue_idx    <= 8'd0;
            recv_idx     <= 8'd0;
            n_in_reg     <= 8'd0;
            max_bits_reg <= 4'd0;
            row_off_reg  <= 16'd0;
            acc_reg      <= 34'sd0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    pipe_valid <= 1'b0;
                    if (start) begin
                        if (n_in == 8'd0) begin
                            acc_out <= 32'sd0;
                            done    <= 1'b1;
                        end else begin
                            n_in_reg     <= n_in;
                            max_bits_reg <= max_bits;
                            row_off_reg  <= row_offset;
                            acc_reg      <= 34'sd0;
                            x_addr       <= 8'd0;
                            w_addr       <= row_offset;
                            issue_idx    <= 8'd1;
                            recv_idx     <= 8'd0;
                            pipe_valid   <= 1'b0;
                            state        <= S_RUN;
                        end
                    end
                end

                S_RUN: begin
                    // Issue next address if remaining
                    if (issue_idx < n_in_reg) begin
                        x_addr    <= issue_idx;
                        w_addr    <= row_off_reg + {8'd0, issue_idx};
                        issue_idx <= issue_idx + 8'd1;
                    end
                    // BRAM returns data 1 cycle after addr was registered
                    pipe_valid <= 1'b1;

                    if (pipe_valid) begin
                        acc_reg <= acc_next;
                        if (recv_idx + 8'd1 >= n_in_reg) begin
                            pipe_valid <= 1'b0;
                            state      <= S_DONE;
                        end else begin
                            recv_idx <= recv_idx + 8'd1;
                        end
                    end
                end

                S_DONE: begin
                    acc_out <= acc_clamped;
                    done    <= 1'b1;
                    state   <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
