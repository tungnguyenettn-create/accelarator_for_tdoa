// =============================================================================
// e1_avgpool1d_2.v : AvgPool1d(k=2, s=2) over 150 u16 Q2.13 -> 75 u16 Q2.13
//   Uses 1-cycle sync read RAM for cir_ram (single read port).
//   Reads sample 2*j then 2*j+1, computes round-half-to-even >> 1, writes y_ram.
// Latency: 75*3 + 2 = 227 cycles (actually 1 cycle addr0, 1 cycle addr1+latch0, 1 cycle write+next_addr0 -> 227 cycles)
// =============================================================================
module e1_avgpool1d_2 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    output reg  [7:0]  cir_addr,
    input  wire [15:0] cir_rdata,
    output reg         y_we,
    output reg  [6:0]  y_addr,
    output reg  [15:0] y_wdata,
    output reg         done
);
    localparam [2:0] S_IDLE  = 3'd0,
                     S_RD0   = 3'd1,
                     S_RD1   = 3'd2,
                     S_WRITE = 3'd3,
                     S_DONE  = 3'd4;

    reg [2:0]  state;
    reg [6:0]  j_idx;
    reg [15:0] a0_reg;

    wire [16:0] sum_w = {1'b0, a0_reg} + {1'b0, cir_rdata};
    wire [15:0] q_w   = sum_w[16:1];
    wire [15:0] rnd_w = (sum_w[0] && q_w[0]) ? (q_w + 16'd1) : q_w;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            cir_addr <= 8'd0;
            j_idx    <= 7'd0;
            a0_reg   <= 16'd0;
            y_we     <= 1'b0;
            y_addr   <= 7'd0;
            y_wdata  <= 16'd0;
            done     <= 1'b0;
        end else begin
            y_we <= 1'b0;
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        j_idx    <= 7'd0;
                        cir_addr <= 8'd0;
                        state    <= S_RD0;
                    end
                end

                S_RD0: begin
                    // RAM latches cir_addr = 2*j_idx; issue 2*j_idx + 1 now
                    cir_addr <= {j_idx, 1'b1};
                    state    <= S_RD1;
                end

                S_RD1: begin
                    // cir_rdata now holds sample 2*j_idx; RAM latches 2*j_idx + 1
                    a0_reg <= cir_rdata;
                    state  <= S_WRITE;
                end

                S_WRITE: begin
                    // cir_rdata now holds sample 2*j_idx + 1
                    y_we    <= 1'b1;
                    y_addr  <= j_idx;
                    y_wdata <= rnd_w;
                    if (j_idx == 7'd74) begin
                        state <= S_DONE;
                    end else begin
                        j_idx    <= j_idx + 7'd1;
                        cir_addr <= {j_idx + 7'd1, 1'b0};
                        state    <= S_RD0;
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
