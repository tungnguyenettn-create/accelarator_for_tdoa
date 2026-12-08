// =============================================================================
// s13_mingru_sigmoid_lut.v : z_logits[c] (s16 Q4.11) -> shift-add /384 -> sig_rom[s_idx]
//   Reads z_logits RAM (1 cycle) -> computes s_idx -> reads sig_rom (1 cycle) -> writes z_ram
// Latency: 64*4 + 2 = 258 cycles (simple per-channel 4-step handshake, zero hazard)
// =============================================================================
module s13_mingru_sigmoid_lut (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg         [5:0]  x_addr,
    input  wire signed [15:0] x_rdata,
    output reg         [5:0]  sig_addr,
    input  wire        [7:0]  sig_rdata,
    output reg                y_we,
    output reg         [5:0]  y_addr,
    output reg         [7:0]  y_wdata,
    output reg                done
);
    localparam [2:0] S_IDLE     = 3'd0,
                     S_RD_X     = 3'd1,
                     S_ADDR_LUT = 3'd2,
                     S_RD_LUT   = 3'd3,
                     S_WRITE    = 3'd4,
                     S_DONE     = 3'd5;

    reg [2:0] state;
    reg [5:0] c_idx;

    wire signed [16:0] d_sig_w = $signed({x_rdata[15], x_rdata}) + 17'sd12288;
    wire        [15:0] du_w    = d_sig_w[15:0];
    /* verilator lint_off UNUSEDSIGNAL */
    wire        [15:0] q3_w    = (du_w >> 2) + (du_w >> 4) + (du_w >> 6) +
                                 (du_w >> 8) + (du_w >> 10) + (du_w >> 12);
    /* verilator lint_on UNUSEDSIGNAL */
    wire        [8:0]  idx_raw = q3_w[15:7];
    wire        [5:0]  s_idx_w = (d_sig_w < 17'sd0) ? 6'd0 :
                                 ((idx_raw > 9'd63) ? 6'd63 : idx_raw[5:0]);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            c_idx    <= 6'd0;
            x_addr   <= 6'd0;
            sig_addr <= 6'd0;
            y_we     <= 1'b0;
            y_addr   <= 6'd0;
            y_wdata  <= 8'd0;
            done     <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        c_idx  <= 6'd0;
                        x_addr <= 6'd0;
                        state  <= S_RD_X;
                    end
                end

                S_RD_X: begin
                    state <= S_ADDR_LUT;
                end

                S_ADDR_LUT: begin
                    sig_addr <= s_idx_w;
                    state    <= S_RD_LUT;
                end

                S_RD_LUT: begin
                    state <= S_WRITE;
                end

                S_WRITE: begin
                    y_we    <= 1'b1;
                    y_addr  <= c_idx;
                    y_wdata <= sig_rdata;
                    if (c_idx == 6'd63) begin
                        state <= S_DONE;
                    end else begin
                        c_idx  <= c_idx + 6'd1;
                        x_addr <= c_idx + 6'd1;
                        state  <= S_RD_X;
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
