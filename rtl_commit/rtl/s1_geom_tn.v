// =============================================================================
// s1_geom_tn.v : tn[d] = clamp_i16(apply_csd(tdoa[d], inv_scale_csd[d])), d=0..2
// =============================================================================
module s1_geom_tn #(
    parameter USE_EXT_RSH = 0
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire signed [31:0] tdoa_0,
    input  wire signed [31:0] tdoa_1,
    input  wire signed [31:0] tdoa_2,
    output reg         [1:0]  csd_addr,
    input  wire        [63:0] csd_rdata,
    output reg  signed [15:0] tn_0,
    output reg  signed [15:0] tn_1,
    output reg  signed [15:0] tn_2,
    output wire signed [47:0] ext_rsh_v,
    output wire signed [5:0]  ext_rsh_sh,
    input  wire signed [31:0] ext_rsh_y,
    output reg                done
);
    localparam [2:0] S_IDLE      = 3'd0,
                     S_ROM_WAIT  = 3'd1,
                     S_ROM_LATCH = 3'd2,
                     S_WAIT_CSD  = 3'd3,
                     S_DONE      = 3'd4;

    reg [2:0]         state;
    reg [1:0]         d_idx;
    reg signed [31:0] t_reg [0:2];
    reg [63:0]        csd_word_reg;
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

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            d_idx        <= 2'd0;
            csd_addr     <= 2'd0;
            csd_word_reg <= 64'd0;
            val_reg      <= 32'sd0;
            csd_start    <= 1'b0;
            tn_0         <= 16'sd0;
            tn_1         <= 16'sd0;
            tn_2         <= 16'sd0;
            t_reg[0]     <= 32'sd0;
            t_reg[1]     <= 32'sd0;
            t_reg[2]     <= 32'sd0;
            done         <= 1'b0;
        end else begin
            csd_start <= 1'b0;
            done      <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        t_reg[0] <= tdoa_0;
                        t_reg[1] <= tdoa_1;
                        t_reg[2] <= tdoa_2;
                        d_idx    <= 2'd0;
                        csd_addr <= 2'd0;
                        state    <= S_ROM_WAIT;
                    end
                end

                S_ROM_WAIT: begin
                    state <= S_ROM_LATCH;
                end

                S_ROM_LATCH: begin
                    csd_word_reg <= csd_rdata;
                    val_reg      <= t_reg[d_idx];
                    csd_start    <= 1'b1;
                    state        <= S_WAIT_CSD;
                end

                S_WAIT_CSD: begin
                    if (csd_done) begin
                        if (d_idx == 2'd0) tn_0 <= y_clamped_w;
                        else if (d_idx == 2'd1) tn_1 <= y_clamped_w;
                        else tn_2 <= y_clamped_w;

                        if (d_idx == 2'd2) begin
                            state <= S_DONE;
                        end else begin
                            d_idx    <= d_idx + 2'd1;
                            csd_addr <= d_idx + 2'd1;
                            state    <= S_ROM_WAIT;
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
