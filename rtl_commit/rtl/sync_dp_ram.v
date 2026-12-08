// =============================================================================
// sync_dp_ram.v : Simple Dual-Port Synchronous RAM (simultaneous Read + Write)
//   - Port A: synchronous write on posedge clk (1-cycle write commit)
//   - Port B: synchronous read  on posedge clk (1-cycle read latency)
//   - FORCE_BRAM=1 forces block RAM (BSRAM) mapping in Yosys synth_gowin
// =============================================================================
module sync_dp_ram #(
    parameter WIDTH      = 16,
    parameter DEPTH      = 64,
    parameter ADDR_W     = 6,
    parameter FORCE_BRAM = 0
) (
    input  wire              clk,
    // Port A (Write)
    input  wire              we_a,
    input  wire [ADDR_W-1:0] addr_a,
    input  wire [WIDTH-1:0]  wdata_a,
    // Port B (Read)
    input  wire [ADDR_W-1:0] addr_b,
    output reg  [WIDTH-1:0]  rdata_b
);
    generate
        if (FORCE_BRAM != 0) begin : g_bram
            (* ram_style = "block" *) reg [WIDTH-1:0] mem [0:DEPTH-1];
            always @(posedge clk) begin
                if (we_a)
                    mem[addr_a] <= wdata_a;
                rdata_b <= mem[addr_b];
            end
        end else begin : g_auto
            reg [WIDTH-1:0] mem [0:DEPTH-1];
            always @(posedge clk) begin
                if (we_a)
                    mem[addr_a] <= wdata_a;
                rdata_b <= mem[addr_b];
            end
        end
    endgenerate
endmodule
