// =============================================================================
// g3lite_tn20k_wrap.v : 26-pin 8-bit auto-incrementing bus wrapper for Tang Nano 20K
//   Fits cleanly on GW2AR-LV18QN88C8/I7 QFN88 package with real user GPIO pins.
// =============================================================================
module g3lite_tn20k_wrap (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       wr_en,
    input  wire [1:0] wr_mode,   // 0: addr_lo, 1: addr_hi, 2: data_lo, 3: data_hi+commit
    input  wire [7:0] wr_data,
    input  wire [3:0] rd_sel,
    output reg  [7:0] rd_byte,
    output wire       done
);
    reg [12:0] addr_ptr;
    reg [7:0]  data_lo_reg;

    reg        cir_we, anc_we, h_prev_we, start_pulse, reset_reg;
    reg [11:0] cir_waddr;
    reg [15:0] cir_wdata;
    reg [3:0]  anc_waddr, anc_wdata, n_anc_reg;
    reg [5:0]  h_prev_waddr, rd_addr_reg;
    reg signed [15:0] h_prev_wdata;
    reg signed [31:0] dt_q16, tdoa_0, tdoa_1, tdoa_2, prev_0, prev_1, prev_2;

    wire [15:0] word16 = {wr_data, data_lo_reg};

    wire signed [15:0] h_rd_data, delta_0, delta_1, delta_2;
    wire signed [31:0] mu_0, mu_1, mu_2;
    wire [31:0] total_cycles;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            addr_ptr <= 13'd0; data_lo_reg <= 8'd0;
            cir_we <= 1'b0; anc_we <= 1'b0; h_prev_we <= 1'b0; start_pulse <= 1'b0;
            cir_waddr <= 12'd0; cir_wdata <= 16'd0;
            anc_waddr <= 4'd0; anc_wdata <= 4'd0;
            h_prev_waddr <= 6'd0; h_prev_wdata <= 16'sd0; rd_addr_reg <= 6'd0;
            reset_reg <= 1'b0; n_anc_reg <= 4'd0;
            dt_q16 <= 32'sd0;
            tdoa_0 <= 32'sd0; tdoa_1 <= 32'sd0; tdoa_2 <= 32'sd0;
            prev_0 <= 32'sd0; prev_1 <= 32'sd0; prev_2 <= 32'sd0;
        end else begin
            cir_we <= 1'b0; anc_we <= 1'b0; h_prev_we <= 1'b0; start_pulse <= 1'b0;
            if (wr_en) begin
                case (wr_mode)
                    2'd0: addr_ptr[7:0]  <= wr_data;
                    2'd1: addr_ptr[12:8] <= wr_data[4:0];
                    2'd2: data_lo_reg    <= wr_data;
                    2'd3: begin
                        addr_ptr <= addr_ptr + 13'd1;
                        if (addr_ptr < 13'd2250) begin
                            cir_we    <= 1'b1;
                            cir_waddr <= addr_ptr[11:0];
                            cir_wdata <= word16;
                        end else if (addr_ptr[12:4] == 9'h100) begin
                            anc_we    <= 1'b1;
                            anc_waddr <= addr_ptr[3:0];
                            anc_wdata <= word16[3:0];
                        end else if (addr_ptr[12:6] == 7'h42) begin
                            h_prev_we    <= 1'b1;
                            h_prev_waddr <= addr_ptr[5:0];
                            h_prev_wdata <= $signed(word16);
                        end else begin
                            case (addr_ptr[4:0])
                                5'd0:  begin reset_reg <= word16[0]; n_anc_reg <= word16[4:1]; start_pulse <= word16[15]; end
                                5'd1:  dt_q16[15:0]  <= word16;
                                5'd2:  dt_q16[31:16] <= word16;
                                5'd3:  tdoa_0[15:0]  <= word16;
                                5'd4:  tdoa_0[31:16] <= word16;
                                5'd5:  tdoa_1[15:0]  <= word16;
                                5'd6:  tdoa_1[31:16] <= word16;
                                5'd7:  tdoa_2[15:0]  <= word16;
                                5'd8:  tdoa_2[31:16] <= word16;
                                5'd9:  prev_0[15:0]  <= word16;
                                5'd10: prev_0[31:16] <= word16;
                                5'd11: prev_1[15:0]  <= word16;
                                5'd12: prev_1[31:16] <= word16;
                                5'd13: prev_2[15:0]  <= word16;
                                5'd14: prev_2[31:16] <= word16;
                                5'd15: rd_addr_reg   <= word16[5:0];
                                default: ;
                            endcase
                        end
                    end
                endcase
            end
        end
    end

    g3lite_top u_dut (
        .clk(clk), .rst_n(rst_n),
        .cir_we(cir_we), .cir_waddr(cir_waddr), .cir_wdata(cir_wdata),
        .anc_we(anc_we), .anc_waddr(anc_waddr), .anc_wdata(anc_wdata),
        .h_prev_we(h_prev_we), .h_prev_waddr(h_prev_waddr), .h_prev_wdata(h_prev_wdata),
        .start(start_pulse), .reset_flag(reset_reg), .n_anc(n_anc_reg), .dt_q16(dt_q16),
        .tdoa_0(tdoa_0), .tdoa_1(tdoa_1), .tdoa_2(tdoa_2),
        .prev_tdoa_0(prev_0), .prev_tdoa_1(prev_1), .prev_tdoa_2(prev_2),
        .h_rd_addr(rd_addr_reg), .h_rd_data(h_rd_data),
        .done(done),
        .delta_0(delta_0), .delta_1(delta_1), .delta_2(delta_2),
        .mu_0(mu_0), .mu_1(mu_1), .mu_2(mu_2),
        .total_cycles(total_cycles)
    );

    always @(posedge clk) begin
        case (rd_sel)
            4'd0:  rd_byte <= mu_0[7:0];
            4'd1:  rd_byte <= mu_0[15:8];
            4'd2:  rd_byte <= mu_0[23:16];
            4'd3:  rd_byte <= mu_0[31:24];
            4'd4:  rd_byte <= mu_1[7:0];
            4'd5:  rd_byte <= mu_1[15:8];
            4'd6:  rd_byte <= mu_1[23:16];
            4'd7:  rd_byte <= mu_1[31:24];
            4'd8:  rd_byte <= mu_2[7:0];
            4'd9:  rd_byte <= mu_2[15:8];
            4'd10: rd_byte <= mu_2[23:16];
            4'd11: rd_byte <= mu_2[31:24];
            4'd12: rd_byte <= delta_0[7:0] ^ delta_1[7:0] ^ delta_2[7:0];
            4'd13: rd_byte <= delta_0[15:8] ^ delta_1[15:8] ^ delta_2[15:8];
            4'd14: rd_byte <= h_rd_data[7:0] ^ h_rd_data[15:8];
            4'd15: rd_byte <= total_cycles[7:0] ^ total_cycles[15:8] ^ total_cycles[23:16] ^ total_cycles[31:24];
        endcase
    end
endmodule
