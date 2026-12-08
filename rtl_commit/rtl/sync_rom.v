// =============================================================================
// sync_rom.v : Synchronous 1-cycle read-latency ROM initialized via $readmemh
//   - FORCE_BRAM=1 forces block RAM (BSRAM) mapping in Yosys synth_gowin
// =============================================================================
module sync_rom #(
    parameter WIDTH      = 16,
    parameter DEPTH      = 64,
    parameter ADDR_W     = 6,
    parameter MEM_FILE   = "",
    parameter FORCE_BRAM = 0
) (
    input  wire              clk,
    input  wire [ADDR_W-1:0] addr,
    output reg  [WIDTH-1:0]  rdata
);
    generate
        if (FORCE_BRAM != 0) begin : g_bram
            (* ram_style = "block" *) reg [WIDTH-1:0] mem [0:DEPTH-1];
            initial begin
                if (MEM_FILE != "")
                    $readmemh(MEM_FILE, mem);
            end
            always @(posedge clk) begin
                rdata <= mem[addr];
            end
        end else begin : g_auto
            reg [WIDTH-1:0] mem [0:DEPTH-1];
            initial begin
                if (MEM_FILE != "")
                    $readmemh(MEM_FILE, mem);
            end
            always @(posedge clk) begin
                rdata <= mem[addr];
            end
        end
    endgenerate
endmodule
