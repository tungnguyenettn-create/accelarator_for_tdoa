// =============================================================================
// e8_deepsets_mean.v : h_mean[c] = clamp_i16(apply_csd(h_sum[c], inv_n_lut[n_eff]))
//   Reads inv_n_lut ROM (1 cycle) once, then iterates c=0..63 using apply_csd_i32.
// =============================================================================
module e8_deepsets_mean #(
    parameter USE_EXT_RSH = 0
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire        [3:0]  n_anc,
    // 1-cycle sync ROM port to inv_n_lut [0:15]
    output reg         [3:0]  lut_addr,
    input  wire        [63:0] lut_rdata,
    // 1-cycle sync RAM port to h_sum_ram [0:63]
    output reg         [5:0]  hsum_addr,
    input  wire signed [31:0] hsum_rdata,
    // Write port to h_mean_ram [0:63]
    output reg                y_we,
    output reg         [5:0]  y_addr,
    output reg  signed [15:0] y_wdata,
    // Optional shared external rshift_even port (forwarded to u_csd)
    output wire signed [47:0] ext_rsh_v,
    output wire signed [5:0]  ext_rsh_sh,
    input  wire signed [31:0] ext_rsh_y,
    output reg                done
);
    localparam [2:0] S_IDLE      = 3'd0,
                     S_LUT_WAIT  = 3'd1,
                     S_RD_WAIT   = 3'd2,
                     S_NEXT_WAIT = 3'd3,
                     S_START_CSD = 3'd4,
                     S_WAIT_CSD  = 3'd5,
                     S_DONE      = 3'd6;

    reg [2:0]  state;
    reg [5:0]  c_idx;
    reg [63:0] csd_word_reg;
    reg signed [31:0] val_reg;

    reg               csd_start;
    wire              csd_done;
    wire signed [31:0] csd_y;

    apply_csd_i32 #(.USE_EXT_RSH(USE_EXT_RSH)) u_csd (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (csd_start),
        .val        (val_reg),
        .csd_word   (csd_word_reg),
        .ext_rsh_v  (ext_rsh_v),
        .ext_rsh_sh (ext_rsh_sh),
        .ext_rsh_y  (ext_rsh_y),
        .done       (csd_done),
        .y          (csd_y)
    );

    wire signed [15:0] y_clamped_w;
    clamp_i16 u_clamp (
        .x ($signed({csd_y[31], csd_y})),
        .y (y_clamped_w)
    );

    wire [3:0] n_eff_w = (n_anc == 4'd0) ? 4'd1 : n_anc;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            c_idx        <= 6'd0;
            lut_addr     <= 4'd0;
            hsum_addr    <= 6'd0;
            csd_word_reg <= 64'd0;
            val_reg      <= 32'sd0;
            csd_start    <= 1'b0;
            y_we         <= 1'b0;
            y_addr       <= 6'd0;
            y_wdata      <= 16'sd0;
            done         <= 1'b0;
        end else begin
            csd_start <= 1'b0;
            y_we      <= 1'b0;
            done      <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        lut_addr  <= n_eff_w;
                        hsum_addr <= 6'd0;
                        c_idx     <= 6'd0;
                        state     <= S_LUT_WAIT;
                    end
                end

                S_LUT_WAIT: begin
                    // ROM latches lut_addr, RAM latches hsum_addr=0
                    state <= S_RD_WAIT;
                end

                S_RD_WAIT: begin
                    csd_word_reg <= lut_rdata;
                    val_reg      <= hsum_rdata;
                    csd_start    <= 1'b1;
                    state        <= S_WAIT_CSD;
                end

                S_NEXT_WAIT: begin
                    state <= S_START_CSD;
                end

                S_START_CSD: begin
                    // hsum_rdata is now valid for c_idx
                    val_reg   <= hsum_rdata;
                    csd_start <= 1'b1;
                    state     <= S_WAIT_CSD;
                end

                S_WAIT_CSD: begin
                    if (csd_done) begin
                        y_we    <= 1'b1;
                        y_addr  <= c_idx;
                        y_wdata <= y_clamped_w;
                        if (c_idx == 6'd63) begin
                            state <= S_DONE;
                        end else begin
                            c_idx     <= c_idx + 6'd1;
                            hsum_addr <= c_idx + 6'd1;
                            state     <= S_NEXT_WAIT;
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
