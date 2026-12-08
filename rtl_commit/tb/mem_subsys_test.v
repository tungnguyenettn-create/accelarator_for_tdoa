// =============================================================================
// mem_subsys_test.v : Standalone test wrapper for sync_dp_ram + all Model ROMs
// =============================================================================
module mem_subsys_test (
    input  wire        clk,
    // Dual-port scratchpad RAM test ports
    input  wire        ram_we_a,
    input  wire [6:0]  ram_addr_a,
    input  wire [16:0] ram_wdata_a,
    input  wire [6:0]  ram_addr_b,
    output wire [16:0] ram_rdata_b,
    // Model ROM verification address + select
    input  wire [5:0]  rom_sel,
    input  wire [15:0] rom_addr,
    output reg  [63:0] rom_rdata
);
    sync_dp_ram #(.WIDTH(17), .DEPTH(128), .ADDR_W(7)) u_dp_ram (
        .clk     (clk),
        .we_a    (ram_we_a),
        .addr_a  (ram_addr_a),
        .wdata_a (ram_wdata_a),
        .addr_b  (ram_addr_b),
        .rdata_b (ram_rdata_b)
    );

    // Instantiate all global LUTs & key weight/bias/CSD/LN ROMs via $readmemh
    wire [31:0] q_dt_thr;
    wire [63:0] q_inv_scale;
    wire [15:0] q_spatial;
    wire [63:0] q_inv_n;
    wire [15:0] q_log1p;
    wire [7:0]  q_sig;
    wire [15:0] q_decay;
    wire [15:0] q_rsqrt;
    wire [7:0]  q_tok_w;
    wire [31:0] q_tok_b;
    wire [63:0] q_tok_c;
    wire [7:0]  q_rho_w;
    wire [7:0]  q_h0_wm;
    wire [7:0]  q_h0_wt;
    wire [15:0] q_lns_g;
    wire [15:0] q_lns_b;

    /* verilator lint_off WIDTHTRUNC */
    sync_rom #(.WIDTH(32), .DEPTH(14),   .ADDR_W(4),  .MEM_FILE("mem/model_full_tokw4/dt_thr_q16.mem"))      r0  (.clk(clk), .addr(rom_addr[3:0]),  .rdata(q_dt_thr));
    sync_rom #(.WIDTH(64), .DEPTH(3),    .ADDR_W(2),  .MEM_FILE("mem/model_full_tokw4/inv_scale_csd.mem"))   r1  (.clk(clk), .addr(rom_addr[1:0]),  .rdata(q_inv_scale));
    sync_rom #(.WIDTH(16), .DEPTH(960),  .ADDR_W(10), .MEM_FILE("mem/model_full_tokw4/spatial_q11.mem"))     r2  (.clk(clk), .addr(rom_addr[9:0]),  .rdata(q_spatial));
    sync_rom #(.WIDTH(64), .DEPTH(16),   .ADDR_W(4),  .MEM_FILE("mem/model_full_tokw4/inv_n_lut.mem"))       r3  (.clk(clk), .addr(rom_addr[3:0]),  .rdata(q_inv_n));
    sync_rom #(.WIDTH(16), .DEPTH(16),   .ADDR_W(4),  .MEM_FILE("mem/model_full_tokw4/log1p_q13.mem"))       r4  (.clk(clk), .addr(rom_addr[3:0]),  .rdata(q_log1p));
    sync_rom #(.WIDTH(8),  .DEPTH(64),   .ADDR_W(6),  .MEM_FILE("mem/model_full_tokw4/sig_q8.mem"))          r5  (.clk(clk), .addr(rom_addr[5:0]),  .rdata(q_sig));
    sync_rom #(.WIDTH(16), .DEPTH(1024), .ADDR_W(10), .MEM_FILE("mem/model_full_tokw4/decay_q8.mem"))        r6  (.clk(clk), .addr(rom_addr[9:0]),  .rdata(q_decay));
    sync_rom #(.WIDTH(16), .DEPTH(64),   .ADDR_W(6),  .MEM_FILE("mem/model_full_tokw4/rsqrt_q13.mem"))       r7  (.clk(clk), .addr(rom_addr[5:0]),  .rdata(q_rsqrt));
    sync_rom #(.WIDTH(8),  .DEPTH(4800), .ADDR_W(13), .MEM_FILE("mem/model_full_tokw4/tok_w_main_8b.mem"))      r8  (.clk(clk), .addr(rom_addr[12:0]), .rdata(q_tok_w));
    sync_rom #(.WIDTH(32), .DEPTH(64),   .ADDR_W(6),  .MEM_FILE("mem/model_full_tokw4/tok_bias_q11.mem"))       r9  (.clk(clk), .addr(rom_addr[5:0]),  .rdata(q_tok_b));
    sync_rom #(.WIDTH(64), .DEPTH(64),   .ADDR_W(6),  .MEM_FILE("mem/model_full_tokw4/tok_csd.mem"))            r10 (.clk(clk), .addr(rom_addr[5:0]),  .rdata(q_tok_c));
    sync_rom #(.WIDTH(8),  .DEPTH(8192), .ADDR_W(13), .MEM_FILE("mem/model_full_tokw4/mix_rho_w_main_8b.mem"))  r11 (.clk(clk), .addr(rom_addr[12:0]), .rdata(q_rho_w));
    sync_rom #(.WIDTH(8),  .DEPTH(2048), .ADDR_W(11), .MEM_FILE("mem/model_full_tokw4/head_0_w_main_8b.mem"))   r12 (.clk(clk), .addr(rom_addr[10:0]), .rdata(q_h0_wm));
    sync_rom #(.WIDTH(8),  .DEPTH(96),   .ADDR_W(7),  .MEM_FILE("mem/model_full_tokw4/head_0_w_tail_8b.mem"))   r13 (.clk(clk), .addr(rom_addr[6:0]),  .rdata(q_h0_wt));
    sync_rom #(.WIDTH(16), .DEPTH(64),   .ADDR_W(6),  .MEM_FILE("mem/model_full_tokw4/ln_norm_s_gamma_q13.mem")) r14 (.clk(clk), .addr(rom_addr[5:0]), .rdata(q_lns_g));
    sync_rom #(.WIDTH(16), .DEPTH(64),   .ADDR_W(6),  .MEM_FILE("mem/model_full_tokw4/ln_norm_s_beta_q11.mem"))  r15 (.clk(clk), .addr(rom_addr[5:0]), .rdata(q_lns_b));
    /* verilator lint_on WIDTHTRUNC */

    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] unused_addr = rom_addr;
    /* verilator lint_on UNUSEDSIGNAL */

    always @(*) begin
        case (rom_sel)
            6'd0:  rom_rdata = {32'd0, q_dt_thr};
            6'd1:  rom_rdata = q_inv_scale;
            6'd2:  rom_rdata = {48'd0, q_spatial};
            6'd3:  rom_rdata = q_inv_n;
            6'd4:  rom_rdata = {48'd0, q_log1p};
            6'd5:  rom_rdata = {56'd0, q_sig};
            6'd6:  rom_rdata = {48'd0, q_decay};
            6'd7:  rom_rdata = {48'd0, q_rsqrt};
            6'd8:  rom_rdata = {56'd0, q_tok_w};
            6'd9:  rom_rdata = {32'd0, q_tok_b};
            6'd10: rom_rdata = q_tok_c;
            6'd11: rom_rdata = {56'd0, q_rho_w};
            6'd12: rom_rdata = {56'd0, q_h0_wm};
            6'd13: rom_rdata = {56'd0, q_h0_wt};
            6'd14: rom_rdata = {48'd0, q_lns_g};
            6'd15: rom_rdata = {48'd0, q_lns_b};
            default: rom_rdata = 64'd0;
        endcase
    end
endmodule
