// =============================================================================
// g3lite_top.v : Flat Sequential FSMD Top-Level Hardware Accelerator
//   - Single physical instance of each shared engine:
//       1x linear_apot_with_tail_vec (handles all 9 Linear layers)
//       1x layernorm_int_vec         (handles all 4 LayerNorms)
//       1x quant_lsq8_vec            (handles all 6 LSQ8 quantizations)
//       1x relu_vec                  (handles E6 & S20)
//       1x each auxiliary block      (E1, E3, E7, E8, S1, S2, S3_S4, S7, S13, S14, S15, S23)
//   - Synchronous 1-cycle ROMs ($readmemh from mem/model_full_tokw4/*.mem)
//   - Synchronous 1-cycle Dual-Port Scratchpad RAMs (sync_dp_ram)
// =============================================================================
module g3lite_top #(
    parameter MEM_DIR = "mem/model_full_tokw4"
) (
    input  wire               clk,
    input  wire               rst_n,
    // External preload ports (write before asserting start=1)
    input  wire               cir_we,
    input  wire        [11:0] cir_waddr,   // a*150 + i (a=0..14, i=0..149)
    input  wire        [15:0] cir_wdata,
    input  wire               anc_we,
    input  wire        [3:0]  anc_waddr,   // a=0..14
    input  wire        [3:0]  anc_wdata,   // anc_idx in 0..14
    input  wire               h_prev_we,
    input  wire        [5:0]  h_prev_waddr,
    input  wire signed [15:0] h_prev_wdata,
    // Packet control & scalar inputs (latched on start=1)
    input  wire               start,
    input  wire               reset_flag,
    input  wire        [3:0]  n_anc,
    input  wire signed [31:0] dt_q16,
    input  wire signed [31:0] tdoa_0,
    input  wire signed [31:0] tdoa_1,
    input  wire signed [31:0] tdoa_2,
    input  wire signed [31:0] prev_tdoa_0,
    input  wire signed [31:0] prev_tdoa_1,
    input  wire signed [31:0] prev_tdoa_2,
    // Readout port for h_next state RAM (valid after done=1)
    input  wire        [5:0]  h_rd_addr,
    output wire signed [15:0] h_rd_data,
    // Outputs
    output reg                done,
    output reg  signed [15:0] delta_0,
    output reg  signed [15:0] delta_1,
    output reg  signed [15:0] delta_2,
    output reg  signed [31:0] mu_0,
    output reg  signed [31:0] mu_1,
    output reg  signed [31:0] mu_2,
    output reg         [31:0] total_cycles
);

    // =========================================================================
    // 1. MASTER FSM STATES
    // =========================================================================
    localparam [5:0]
        ST_IDLE      = 6'd0,
        ST_ANC_WAIT  = 6'd1,
        ST_E1        = 6'd2,
        ST_E2        = 6'd3,
        ST_E3        = 6'd4,
        ST_E4        = 6'd5,
        ST_E5        = 6'd6,
        ST_E6        = 6'd7,
        ST_E7        = 6'd8,
        ST_E8        = 6'd9,
        ST_E9_MAX    = 6'd10,
        ST_E9_MEAN   = 6'd11,
        ST_E10       = 6'd12,
        ST_E11       = 6'd13,
        ST_E12       = 6'd14,
        ST_S1        = 6'd15,
        ST_S2        = 6'd16,
        ST_S3_S4     = 6'd17,
        ST_PACK_GEOM = 6'd18,
        ST_S5        = 6'd19,
        ST_S6        = 6'd20,
        ST_S7        = 6'd21,
        ST_S8        = 6'd22,
        ST_S9        = 6'd23,
        ST_S10       = 6'd24,
        ST_S11       = 6'd25,
        ST_S12       = 6'd26,
        ST_S13       = 6'd27,
        ST_S14       = 6'd28,
        ST_S15       = 6'd29,
        ST_S16       = 6'd30,
        ST_S17       = 6'd31,
        ST_S18       = 6'd32,
        ST_S19       = 6'd33,
        ST_S20       = 6'd34,
        ST_S21       = 6'd35,
        ST_S22       = 6'd36,
        ST_RD_DELTA  = 6'd37,
        ST_S23       = 6'd38,
        ST_DONE      = 6'd39;

    // Linear layer IDs
    localparam [3:0]
        LIN_TOK   = 4'd0,
        LIN_PHI   = 4'd1,
        LIN_RHO   = 4'd2,
        LIN_POS   = 4'd3,
        LIN_DT    = 4'd4,
        LIN_Z     = 4'd5,
        LIN_H     = 4'd6,
        LIN_HEAD0 = 4'd7,
        LIN_HEAD3 = 4'd8;

    // LayerNorm IDs
    localparam [1:0]
        LN_NORM_S = 2'd0,
        LN_NORM_X = 2'd1,
        LN_NORM_H = 2'd2,
        LN_HEAD_1 = 2'd3;

    reg [5:0]         state;
    reg               rst_pkt_reg;
    reg [3:0]         n_anc_reg;
    reg [3:0]         anc_cnt;
    reg [3:0]         cur_anc_idx;
    reg signed [31:0] dt_reg;
    reg signed [31:0] tdoa_reg0, tdoa_reg1, tdoa_reg2;
    reg signed [31:0] prev_reg0, prev_reg1, prev_reg2;
    reg [6:0]         helper_cnt;
    reg [3:0]         lin_id;
    reg [1:0]         ln_id;
    reg               sub_busy;

    // Tiny anc_idx table [0:14]
    reg [3:0] anc_idx_tbl [0:14];
    always @(posedge clk) begin
        if (anc_we) anc_idx_tbl[anc_waddr] <= anc_wdata;
    end

    // =========================================================================
    // 2. MODEL ROMs (1-cycle synchronous $readmemh, packed into BSRAM banks)
    // =========================================================================
    wire [9:0]  sp_rom_addr;
    wire [15:0] sp_rom_rdata;
    sync_rom #(.WIDTH(16), .DEPTH(960), .ADDR_W(10), .MEM_FILE({MEM_DIR, "/spatial_q11.mem"}), .FORCE_BRAM(1))
        u_rom_spatial (.clk(clk), .addr(sp_rom_addr), .rdata(sp_rom_rdata));

    wire [9:0]  dec_rom_addr;
    wire [15:0] dec_rom_rdata;
    sync_rom #(.WIDTH(16), .DEPTH(1024), .ADDR_W(10), .MEM_FILE({MEM_DIR, "/decay_q8.mem"}), .FORCE_BRAM(1))
        u_rom_decay (.clk(clk), .addr(dec_rom_addr), .rdata(dec_rom_rdata));

    // --- Unified Bank 1 & Bank 2: CSD (512x64) and Bias+Thr (512x32) ---
    wire [3:0]  invn_rom_addr;
    wire [1:0]  invs_rom_addr;
    wire [3:0]  thr_rom_addr;
    wire [15:0] lin_wm_addr, lin_wt_addr;
    wire [7:0]  lin_c_addr;

    reg [8:0] lin_c_base;
    always @(*) begin
        case (lin_id)
            LIN_TOK:   lin_c_base = 9'd0;
            LIN_PHI:   lin_c_base = 9'd64;
            LIN_RHO:   lin_c_base = 9'd128;
            LIN_POS:   lin_c_base = 9'd192;
            LIN_DT:    lin_c_base = 9'd256;
            LIN_Z:     lin_c_base = 9'd320;
            LIN_H:     lin_c_base = 9'd384;
            LIN_HEAD0: lin_c_base = 9'd448;
            LIN_HEAD3: lin_c_base = 9'd480;
            default:   lin_c_base = 9'd0;
        endcase
    end

    /* verilator lint_off UNUSEDSIGNAL */
    wire [1:0] unused_c_hi = lin_c_addr[7:6];
    /* verilator lint_on UNUSEDSIGNAL */
    wire [8:0] lin_c_idx   = lin_c_base + {3'd0, lin_c_addr[5:0]};

    wire [8:0] csd_bank_addr = (state == ST_E8) ? (9'd483 + {5'd0, invn_rom_addr}) :
                               ((state == ST_S1) ? (9'd499 + {7'd0, invs_rom_addr}) : lin_c_idx);
    wire [63:0] csd_bank_rdata;
    sync_rom #(.WIDTH(64), .DEPTH(512), .ADDR_W(9), .MEM_FILE({MEM_DIR, "/packed_csd_64.mem"}), .FORCE_BRAM(1))
        u_rom_csd_all (.clk(clk), .addr(csd_bank_addr), .rdata(csd_bank_rdata));

    wire [8:0] bias_bank_addr = (state == ST_S3_S4) ? (9'd483 + {5'd0, thr_rom_addr}) : lin_c_idx;
    wire [31:0] bias_bank_rdata;
    sync_rom #(.WIDTH(32), .DEPTH(512), .ADDR_W(9), .MEM_FILE({MEM_DIR, "/packed_bias_32.mem"}), .FORCE_BRAM(1))
        u_rom_bias_all (.clk(clk), .addr(bias_bank_addr), .rdata(bias_bank_rdata));

    // --- Unified Bank 3: LayerNorm {gamma, beta} + rsqrt + log1p + sig (512x32) ---
    wire [6:0]  ln_gb_addr;
    wire [5:0]  rsqrt_rom_addr;
    wire        ln_rsqrt_req;
    wire [3:0]  log_rom_addr;
    wire [5:0]  sig_rom_addr;
    /* verilator lint_off UNUSEDSIGNAL */
    wire        ln_unused_hi = ln_gb_addr[6];
    /* verilator lint_on UNUSEDSIGNAL */

    wire [8:0] ln_misc_addr = (state == ST_S3_S4) ? (9'd288 + {5'd0, log_rom_addr}) :
                              ((state == ST_S13)  ? (9'd304 + {3'd0, sig_rom_addr}) :
                              (ln_rsqrt_req       ? (9'd224 + {3'd0, rsqrt_rom_addr}) :
                                                    {1'b0, ln_id, ln_gb_addr[5:0]}));
    wire [31:0] ln_misc_rdata;
    sync_rom #(.WIDTH(32), .DEPTH(512), .ADDR_W(9), .MEM_FILE({MEM_DIR, "/packed_ln_misc_32.mem"}), .FORCE_BRAM(1))
        u_rom_ln_misc (.clk(clk), .addr(ln_misc_addr), .rdata(ln_misc_rdata));

    wire signed [15:0] ln_gamma_mux   = $signed(ln_misc_rdata[31:16]);
    wire signed [15:0] ln_beta_mux    = $signed(ln_misc_rdata[15:0]);
    wire        [15:0] rsqrt_rom_rdata = ln_misc_rdata[15:0];
    wire        [15:0] log_rom_rdata   = ln_misc_rdata[15:0];
    wire        [7:0]  sig_rom_rdata   = ln_misc_rdata[7:0];

    // --- Unified Bank 4 (small 8b weights 1024x8) + Large 8b Weight ROMs ---
    /* verilator lint_off WIDTHTRUNC */
    wire [9:0] w_small_addr = (lin_id == LIN_POS)   ? {1'b0, lin_wm_addr[8:0]} :
                              ((lin_id == LIN_DT)   ? (10'd384 + {4'd0, lin_wm_addr[5:0]}) :
                              ((lin_id == LIN_HEAD3)? (10'd448 + {3'd0, lin_wm_addr[6:0]}) :
                                                      (10'd544 + {3'd0, lin_wt_addr[6:0]})));
    wire [7:0] w_small_rdata;
    sync_rom #(.WIDTH(8), .DEPTH(1024), .ADDR_W(10), .MEM_FILE({MEM_DIR, "/packed_w_small_8b.mem"}), .FORCE_BRAM(1))
        u_rom_w_small (.clk(clk), .addr(w_small_addr), .rdata(w_small_rdata));

    wire [7:0] wm_tok, wm_phi, wm_rho, wm_lz, wm_lh, wm_h0;
    sync_rom #(.WIDTH(8), .DEPTH(4800), .ADDR_W(13), .MEM_FILE({MEM_DIR, "/tok_w_main_8b.mem"}), .FORCE_BRAM(1))
        r_wm_tok (.clk(clk), .addr(lin_wm_addr[12:0]), .rdata(wm_tok));
    sync_rom #(.WIDTH(8), .DEPTH(4096), .ADDR_W(12), .MEM_FILE({MEM_DIR, "/mix_phi_0_w_main_8b.mem"}), .FORCE_BRAM(1))
        r_wm_phi (.clk(clk), .addr(lin_wm_addr[11:0]), .rdata(wm_phi));
    sync_rom #(.WIDTH(8), .DEPTH(8192), .ADDR_W(13), .MEM_FILE({MEM_DIR, "/mix_rho_w_main_8b.mem"}), .FORCE_BRAM(1))
        r_wm_rho (.clk(clk), .addr(lin_wm_addr[12:0]), .rdata(wm_rho));
    sync_rom #(.WIDTH(8), .DEPTH(4096), .ADDR_W(12), .MEM_FILE({MEM_DIR, "/temporal_lin_z_w_main_8b.mem"}), .FORCE_BRAM(1))
        r_wm_lz  (.clk(clk), .addr(lin_wm_addr[11:0]), .rdata(wm_lz));
    sync_rom #(.WIDTH(8), .DEPTH(4096), .ADDR_W(12), .MEM_FILE({MEM_DIR, "/temporal_lin_h_w_main_8b.mem"}), .FORCE_BRAM(1))
        r_wm_lh  (.clk(clk), .addr(lin_wm_addr[11:0]), .rdata(wm_lh));
    sync_rom #(.WIDTH(8), .DEPTH(2048), .ADDR_W(11), .MEM_FILE({MEM_DIR, "/head_0_w_main_8b.mem"}), .FORCE_BRAM(1))
        r_wm_h0  (.clk(clk), .addr(lin_wm_addr[10:0]), .rdata(wm_h0));
    /* verilator lint_on WIDTHTRUNC */

    /* verilator lint_off UNUSEDSIGNAL */
    wire [2:0] unused_wm_hi = lin_wm_addr[15:13];
    wire [8:0] unused_wt_hi = lin_wt_addr[15:7];
    /* verilator lint_on UNUSEDSIGNAL */

    reg [7:0] lin_wm_mux;
    always @(*) begin
        case (lin_id)
            LIN_TOK:   lin_wm_mux = wm_tok;
            LIN_PHI:   lin_wm_mux = wm_phi;
            LIN_RHO:   lin_wm_mux = wm_rho;
            LIN_Z:     lin_wm_mux = wm_lz;
            LIN_H:     lin_wm_mux = wm_lh;
            LIN_HEAD0: lin_wm_mux = wm_h0;
            default:   lin_wm_mux = w_small_rdata; // LIN_POS, LIN_DT, LIN_HEAD3
        endcase
    end
    wire [63:0]        lin_csd_mux    = csd_bank_rdata;
    wire signed [31:0] lin_bias_mux   = $signed(bias_bank_rdata);
    wire [63:0]        invn_rom_rdata = csd_bank_rdata;
    wire [63:0]        invs_rom_rdata = csd_bank_rdata;
    wire [31:0]        thr_rom_rdata  = bias_bank_rdata;
    wire [7:0]         wt_h0          = w_small_rdata;

    // =========================================================================
    // 3. SCRATCHPAD & STATE RAMs (sync_dp_ram)
    // =========================================================================
    // External CIR buffer [0:2249] (15 * 150)
    wire [7:0]  e1_cir_addr;
    wire [11:0] cir_raddr = ({8'd0, anc_cnt} * 12'd150) + {4'd0, e1_cir_addr};
    wire [15:0] cir_rdata;
    sync_dp_ram #(.WIDTH(16), .DEPTH(2250), .ADDR_W(12), .FORCE_BRAM(1)) u_cir_ram (
        .clk(clk), .we_a(cir_we), .addr_a(cir_waddr), .wdata_a(cir_wdata),
        .addr_b(cir_raddr), .rdata_b(cir_rdata)
    );

    // Ping-Pong Buf A [0:127] x s17 and Buf B [0:127] x s17
    reg         buf_a_we, buf_b_we;
    reg  [6:0]  buf_a_waddr, buf_a_raddr, buf_b_waddr, buf_b_raddr;
    reg  [16:0] buf_a_wdata, buf_b_wdata;
    wire [16:0] buf_a_rdata, buf_b_rdata;

    sync_dp_ram #(.WIDTH(17), .DEPTH(128), .ADDR_W(7), .FORCE_BRAM(1)) u_buf_a (
        .clk(clk), .we_a(buf_a_we), .addr_a(buf_a_waddr), .wdata_a(buf_a_wdata),
        .addr_b(buf_a_raddr), .rdata_b(buf_a_rdata)
    );
    sync_dp_ram #(.WIDTH(17), .DEPTH(128), .ADDR_W(7), .FORCE_BRAM(1)) u_buf_b (
        .clk(clk), .we_a(buf_b_we), .addr_a(buf_b_waddr), .wdata_a(buf_b_wdata),
        .addr_b(buf_b_raddr), .rdata_b(buf_b_rdata)
    );

    // Persistent / Accumulator RAMs
    wire        e7_hmax_we, e7_hsum_we;
    wire [5:0]  e7_hmax_waddr, e7_hmax_raddr, e7_hsum_waddr, e7_hsum_raddr;
    wire signed [15:0] e7_hmax_wdata;
    wire signed [31:0] e7_hsum_wdata;
    wire [15:0] hmax_rdata_u16;
    wire [31:0] hsum_rdata_u32;
    wire [5:0]  e8_hsum_addr;

    wire [5:0] hmax_raddr_mux = (state == ST_E9_MAX) ? helper_cnt[5:0] : e7_hmax_raddr;
    sync_dp_ram #(.WIDTH(16), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_hmax_ram (
        .clk(clk), .we_a(e7_hmax_we), .addr_a(e7_hmax_waddr), .wdata_a(e7_hmax_wdata),
        .addr_b(hmax_raddr_mux), .rdata_b(hmax_rdata_u16)
    );

    wire [5:0] hsum_raddr_mux = (state == ST_E8) ? e8_hsum_addr : e7_hsum_raddr;
    sync_dp_ram #(.WIDTH(32), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_hsum_ram (
        .clk(clk), .we_a(e7_hsum_we), .addr_a(e7_hsum_waddr), .wdata_a(e7_hsum_wdata),
        .addr_b(hsum_raddr_mux), .rdata_b(hsum_rdata_u32)
    );

    // s_ram [0:63], pos_ram [0:63], xnorm_ram [0:63], hc_ram [0:63], z_ram [0:63], g_ram [0:63], h_state_ram [0:63]
    wire        ln_y_we;
    wire [6:0]  ln_y_addr;
    wire signed [15:0] ln_y_wdata;

    wire        lin_y_we;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]  lin_y_addr;
    /* verilator lint_on UNUSEDSIGNAL */
    wire signed [15:0] lin_y_wdata;

    wire [5:0]  s7_raddr;
    wire [15:0] s_ram_rdata, pos_ram_rdata, xnorm_ram_rdata, hc_ram_rdata, g_ram_rdata, h_state_rdata;
    wire [7:0]  z_ram_rdata;

    wire        s_we = (state == ST_E12) && ln_y_we;
    sync_dp_ram #(.WIDTH(16), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_s_ram (
        .clk(clk), .we_a(s_we), .addr_a(ln_y_addr[5:0]), .wdata_a(ln_y_wdata),
        .addr_b(s7_raddr), .rdata_b(s_ram_rdata)
    );

    wire        pos_we = (state == ST_S5) && lin_y_we;
    sync_dp_ram #(.WIDTH(16), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_pos_ram (
        .clk(clk), .we_a(pos_we), .addr_a(lin_y_addr[5:0]), .wdata_a(lin_y_wdata),
        .addr_b(s7_raddr), .rdata_b(pos_ram_rdata)
    );

    wire        xnorm_we = (state == ST_S8) && ln_y_we;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]  q_x_addr;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [5:0]  xnorm_raddr_mux = q_x_addr[5:0];
    sync_dp_ram #(.WIDTH(16), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_xnorm_ram (
        .clk(clk), .we_a(xnorm_we), .addr_a(ln_y_addr[5:0]), .wdata_a(ln_y_wdata),
        .addr_b(xnorm_raddr_mux), .rdata_b(xnorm_ram_rdata)
    );

    wire        hc_we = (state == ST_S12) && lin_y_we;
    wire [5:0]  s15_raddr;
    sync_dp_ram #(.WIDTH(16), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_hc_ram (
        .clk(clk), .we_a(hc_we), .addr_a(lin_y_addr[5:0]), .wdata_a(lin_y_wdata),
        .addr_b(s15_raddr), .rdata_b(hc_ram_rdata)
    );

    wire        s13_y_we, s14_y_we, s15_y_we;
    wire [5:0]  s13_y_addr, s14_y_addr, s15_y_addr;
    wire [7:0]  s13_y_wdata;
    wire [15:0] s14_y_wdata;
    wire signed [15:0] s15_hdec_wdata, s15_hnext_wdata;

    sync_dp_ram #(.WIDTH(8), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_z_ram (
        .clk(clk), .we_a(s13_y_we), .addr_a(s13_y_addr), .wdata_a(s13_y_wdata),
        .addr_b(s15_raddr), .rdata_b(z_ram_rdata)
    );
    sync_dp_ram #(.WIDTH(16), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_g_ram (
        .clk(clk), .we_a(s14_y_we), .addr_a(s14_y_addr), .wdata_a(s14_y_wdata),
        .addr_b(s15_raddr), .rdata_b(g_ram_rdata)
    );

    // h_state_ram: written by h_prev_we (external) OR s15_y_we (S15); read by S15, S16, or external h_rd_addr
    wire        h_state_we    = h_prev_we ? 1'b1 : s15_y_we;
    wire [5:0]  h_state_waddr = h_prev_we ? h_prev_waddr : s15_y_addr;
    wire [15:0] h_state_wdata = h_prev_we ? h_prev_wdata : s15_hnext_wdata;
    wire [6:0]  ln_x_addr;
    wire [5:0]  h_state_raddr = (state == ST_S15) ? s15_raddr :
                                ((state == ST_S16) ? ln_x_addr[5:0] : h_rd_addr);
    sync_dp_ram #(.WIDTH(16), .DEPTH(64), .ADDR_W(6), .FORCE_BRAM(1)) u_h_state_ram (
        .clk(clk), .we_a(h_state_we), .addr_a(h_state_waddr), .wdata_a(h_state_wdata),
        .addr_b(h_state_raddr), .rdata_b(h_state_rdata)
    );
    assign h_rd_data = h_state_rdata;

    /* verilator lint_off UNUSEDSIGNAL */
    wire [15:0] unused_s15_hdec = s15_hdec_wdata;
    /* verilator lint_on UNUSEDSIGNAL */

    // =========================================================================
    // 4. SHARED EXECUTION ENGINES + SINGLE SHARED RSHIFT_EVEN
    // =========================================================================
    wire signed [47:0] lin_rsh_v, q_rsh_v, e8_rsh_v, s1_rsh_v;
    wire signed [5:0]  lin_rsh_sh, q_rsh_sh, e8_rsh_sh, s1_rsh_sh;
    wire signed [31:0] rsh_shared_y;

    wire q_rsh_active = (state == ST_E4  || state == ST_E10 ||
                         state == ST_S9  || state == ST_S11 ||
                         state == ST_S17 || state == ST_S21);

    wire signed [47:0] rsh_mux_v  = q_rsh_active       ? q_rsh_v  :
                                    (state == ST_E8)   ? e8_rsh_v :
                                    (state == ST_S1)   ? s1_rsh_v : lin_rsh_v;
    wire signed [5:0]  rsh_mux_sh = q_rsh_active       ? q_rsh_sh :
                                    (state == ST_E8)   ? e8_rsh_sh :
                                    (state == ST_S1)   ? s1_rsh_sh : lin_rsh_sh;

    rshift_even u_shared_rshift (
        .v  (rsh_mux_v),
        .sh (rsh_mux_sh),
        .y  (rsh_shared_y)
    );

    // --- Scalar registers for S1..S4, S18 tail, S22 delta, S23 mu ---
    wire signed [15:0] s1_tn_0, s1_tn_1, s1_tn_2;
    wire signed [15:0] s2_dp_0, s2_dp_1, s2_dp_2;
    wire [3:0]         s34_bucket;
    wire signed [15:0] s34_dt_feat;
    wire signed [31:0] s23_mu_0, s23_mu_1, s23_mu_2;

    // 1-cycle registered tail port for linear_apot_with_tail_vec (S18: tn[0..2])
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]         lin_xt_addr;
    /* verilator lint_on UNUSEDSIGNAL */
    reg  signed [16:0] lin_xt_rdata;
    always @(posedge clk) begin
        case (lin_xt_addr[1:0])
            2'd0:    lin_xt_rdata <= $signed({s1_tn_0[15], s1_tn_0});
            2'd1:    lin_xt_rdata <= $signed({s1_tn_1[15], s1_tn_1});
            default: lin_xt_rdata <= $signed({s1_tn_2[15], s1_tn_2});
        endcase
    end

    // Linear engine config MUX
    reg [7:0] lin_main_f, lin_tail_f, lin_out_f;
    reg [4:0] lin_tail_sh;
    reg [3:0] lin_w_bits;
    always @(*) begin
        case (lin_id)
            LIN_TOK:   begin lin_main_f = 8'd75;  lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd64; lin_w_bits = 4'd4; end
            LIN_PHI:   begin lin_main_f = 8'd64;  lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd64; lin_w_bits = 4'd4; end
            LIN_RHO:   begin lin_main_f = 8'd128; lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd64; lin_w_bits = 4'd4; end
            LIN_POS:   begin lin_main_f = 8'd6;   lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd64; lin_w_bits = 4'd4; end
            LIN_DT:    begin lin_main_f = 8'd1;   lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd64; lin_w_bits = 4'd4; end
            LIN_Z:     begin lin_main_f = 8'd64;  lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd64; lin_w_bits = 4'd4; end
            LIN_H:     begin lin_main_f = 8'd64;  lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd64; lin_w_bits = 4'd4; end
            LIN_HEAD0: begin lin_main_f = 8'd64;  lin_tail_f = 8'd3; lin_tail_sh = 5'd8; lin_out_f = 8'd32; lin_w_bits = 4'd8; end
            LIN_HEAD3: begin lin_main_f = 8'd32;  lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd3;  lin_w_bits = 4'd8; end
            default:   begin lin_main_f = 8'd0;   lin_tail_f = 8'd0; lin_tail_sh = 5'd0; lin_out_f = 8'd0;  lin_w_bits = 4'd4; end
        endcase
    end

    reg        lin_start;
    wire       lin_done;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0] lin_xm_addr;
    /* verilator lint_on UNUSEDSIGNAL */
    // Which linear layers read buf_a vs buf_b:
    // buf_a -> buf_b: E2(tok), E11(mix_rho), S6(dt_in), S10(lin_z), S18(head0), S22(head3)
    // buf_b -> buf_a: E5(mix_phi)
    // buf_a -> pos_ram: S5(pos)
    // buf_a -> hc_ram:  S12(lin_h)
    wire lin_reads_b = (state == ST_E5 || state == ST_S6);
    wire signed [16:0] lin_xm_rdata = lin_reads_b ? $signed(buf_b_rdata) : $signed(buf_a_rdata);

    linear_apot_with_tail_vec #(.USE_EXT_RSH(1)) u_linear (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (lin_start),
        .main_f     (lin_main_f),
        .tail_f     (lin_tail_f),
        .tail_shift (lin_tail_sh),
        .out_f      (lin_out_f),
        .w_bits     (lin_w_bits),
        .xm_addr    (lin_xm_addr),
        .xm_rdata   (lin_xm_rdata),
        .wm_addr    (lin_wm_addr),
        .wm_rdata   (lin_wm_mux),
        .xt_addr    (lin_xt_addr),
        .xt_rdata   (lin_xt_rdata),
        .wt_addr    (lin_wt_addr),
        .wt_rdata   (wt_h0),
        .c_addr     (lin_c_addr),
        .csd_rdata  (lin_csd_mux),
        .bias_rdata (lin_bias_mux),
        .y_we       (lin_y_we),
        .y_addr     (lin_y_addr),
        .y_wdata    (lin_y_wdata),
        .ext_rsh_v  (lin_rsh_v),
        .ext_rsh_sh (lin_rsh_sh),
        .ext_rsh_y  (rsh_shared_y),
        .done       (lin_done)
    );

    // LayerNorm engine
    reg        ln_start;
    wire       ln_done;
    wire [6:0] ln_d    = (ln_id == LN_HEAD_1) ? 7'd32 : 7'd64;
    wire [2:0] ln_sh_d = (ln_id == LN_HEAD_1) ? 3'd5  : 3'd6;
    // E12(norm_s): reads buf_b -> s_ram
    // S8(norm_x):  reads buf_b -> xnorm_ram
    // S16(norm_h): reads h_state_ram -> buf_b
    // S19(head.1): reads buf_b -> buf_a
    wire signed [15:0] ln_x_rdata = (state == ST_S16) ? $signed(h_state_rdata) : $signed(buf_b_rdata[15:0]);

    layernorm_int_vec u_layernorm (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (ln_start),
        .d           (ln_d),
        .sh_d        (ln_sh_d),
        .x_addr      (ln_x_addr),
        .x_rdata     (ln_x_rdata),
        .gb_addr     (ln_gb_addr),
        .gamma_rdata (ln_gamma_mux),
        .beta_rdata  (ln_beta_mux),
        .rsqrt_addr  (rsqrt_rom_addr),
        .rsqrt_req   (ln_rsqrt_req),
        .rsqrt_rdata (rsqrt_rom_rdata),
        .y_we        (ln_y_we),
        .y_addr      (ln_y_addr),
        .y_wdata     (ln_y_wdata),
        .done        (ln_done)
    );

    // Quant LSQ8 engine
    reg               q_start;
    wire              q_done;
    wire              q_y_we;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]        q_y_addr;
    /* verilator lint_on UNUSEDSIGNAL */
    wire signed [8:0] q_y_wdata;
    reg  [7:0]        q_n_in;
    reg  signed [4:0] q_exp;
    reg               q_signed;
    always @(*) begin
        case (state)
            ST_E4:   begin q_n_in = 8'd64;  q_exp = -5'sd6; q_signed = 1'b1; end
            ST_E10:  begin q_n_in = 8'd128; q_exp = -5'sd6; q_signed = 1'b0; end
            ST_S9:   begin q_n_in = 8'd64;  q_exp = -5'sd4; q_signed = 1'b1; end
            ST_S11:  begin q_n_in = 8'd64;  q_exp = -5'sd5; q_signed = 1'b1; end
            ST_S17:  begin q_n_in = 8'd64;  q_exp = -5'sd5; q_signed = 1'b1; end
            ST_S21:  begin q_n_in = 8'd32;  q_exp = -5'sd5; q_signed = 1'b0; end
            default: begin q_n_in = 8'd0;   q_exp = 5'sd0;  q_signed = 1'b1; end
        endcase
    end
    // E4:  reads buf_a -> buf_b
    // E10: reads buf_b -> buf_a
    // S9:  reads xnorm_ram -> buf_a
    // S11: reads xnorm_ram -> buf_a
    // S17: reads buf_b -> buf_a
    // S21: reads buf_b -> buf_a
    wire signed [15:0] q_x_rdata = (state == ST_E4) ? $signed(buf_a_rdata[15:0]) :
                                   ((state == ST_S9 || state == ST_S11) ? $signed(xnorm_ram_rdata) : $signed(buf_b_rdata[15:0]));

    quant_lsq8_vec #(.USE_EXT_RSH(1)) u_quant (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (q_start),
        .n_in       (q_n_in),
        .aq_exp     (q_exp),
        .aq_signed  (q_signed),
        .x_addr     (q_x_addr),
        .x_rdata    (q_x_rdata),
        .y_we       (q_y_we),
        .y_addr     (q_y_addr),
        .y_wdata    (q_y_wdata),
        .ext_rsh_v  (q_rsh_v),
        .ext_rsh_sh (q_rsh_sh),
        .ext_rsh_y  (rsh_shared_y),
        .done       (q_done)
    );

    // ReLU engine (E6: buf_a->buf_b len 64; S20: buf_a->buf_b len 32)
    reg               relu_start;
    wire              relu_done;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [7:0]        relu_x_addr, relu_y_addr;
    /* verilator lint_on UNUSEDSIGNAL */
    wire              relu_y_we;
    wire signed [15:0] relu_y_wdata;
    wire [7:0]        relu_n = (state == ST_E6) ? 8'd64 : 8'd32;
    wire signed [15:0] buf_a_s16     = $signed(buf_a_rdata[15:0]);
    wire signed [15:0] buf_b_s16     = $signed(buf_b_rdata[15:0]);
    wire signed [15:0] sp_rom_s16    = $signed(sp_rom_rdata);
    wire signed [15:0] hmax_s16      = $signed(hmax_rdata_u16);
    wire signed [31:0] hsum_s32      = $signed(hsum_rdata_u32);
    wire signed [31:0] thr_rom_s32   = $signed(thr_rom_rdata);
    wire signed [15:0] log_rom_s16   = $signed(log_rom_rdata);
    wire signed [15:0] s_ram_s16     = $signed(s_ram_rdata);
    wire signed [15:0] pos_ram_s16   = $signed(pos_ram_rdata);
    wire signed [15:0] h_state_s16   = $signed(h_state_rdata);
    wire signed [15:0] hc_ram_s16    = $signed(hc_ram_rdata);

    relu_vec u_relu (
        .clk     (clk),
        .rst_n   (rst_n),
        .start   (relu_start),
        .n       (relu_n),
        .x_addr  (relu_x_addr),
        .x_rdata (buf_a_s16),
        .y_we    (relu_y_we),
        .y_addr  (relu_y_addr),
        .y_wdata (relu_y_wdata),
        .done    (relu_done)
    );

    // --- Auxiliary blocks ---
    reg        e1_start, e3_start, e7_start, e8_start;
    wire       e1_done,  e3_done,  e7_done,  e8_done;
    wire       e1_y_we,  e3_y_we,  e8_y_we;
    wire [6:0] e1_y_addr;
    wire [15:0] e1_y_wdata;
    wire [5:0] e3_x_addr, e3_y_addr, e7_phi_addr, e8_y_addr;
    wire signed [15:0] e3_y_wdata, e8_y_wdata;

    e1_avgpool1d_2 u_e1 (
        .clk(clk), .rst_n(rst_n), .start(e1_start),
        .cir_addr(e1_cir_addr), .cir_rdata(cir_rdata),
        .y_we(e1_y_we), .y_addr(e1_y_addr), .y_wdata(e1_y_wdata), .done(e1_done)
    );

    e3_add_spatial_emb u_e3 (
        .clk(clk), .rst_n(rst_n), .start(e3_start), .anc_idx(cur_anc_idx),
        .x_addr(e3_x_addr), .x_rdata(buf_b_s16),
        .sp_addr(sp_rom_addr), .sp_rdata(sp_rom_s16),
        .y_we(e3_y_we), .y_addr(e3_y_addr), .y_wdata(e3_y_wdata), .done(e3_done)
    );

    e7_deepsets_pool_step u_e7 (
        .clk(clk), .rst_n(rst_n), .start(e7_start), .is_first(anc_cnt == 4'd0),
        .phi_addr(e7_phi_addr), .phi_rdata(buf_b_s16),
        .hmax_raddr(e7_hmax_raddr), .hmax_rdata(hmax_s16),
        .hmax_we(e7_hmax_we), .hmax_waddr(e7_hmax_waddr), .hmax_wdata(e7_hmax_wdata),
        .hsum_raddr(e7_hsum_raddr), .hsum_rdata(hsum_s32),
        .hsum_we(e7_hsum_we), .hsum_waddr(e7_hsum_waddr), .hsum_wdata(e7_hsum_wdata),
        .done(e7_done)
    );

    e8_deepsets_mean #(.USE_EXT_RSH(1)) u_e8 (
        .clk(clk), .rst_n(rst_n), .start(e8_start), .n_anc(n_anc_reg),
        .lut_addr(invn_rom_addr), .lut_rdata(invn_rom_rdata),
        .hsum_addr(e8_hsum_addr), .hsum_rdata(hsum_s32),
        .y_we(e8_y_we), .y_addr(e8_y_addr), .y_wdata(e8_y_wdata),
        .ext_rsh_v(e8_rsh_v), .ext_rsh_sh(e8_rsh_sh), .ext_rsh_y(rsh_shared_y),
        .done(e8_done)
    );

    reg  s1_start, s2_start, s34_start, s7_start, s13_start, s14_start, s15_start, s23_start;
    wire s1_done,  s2_done,  s34_done,  s7_done,  s13_done,  s14_done,  s15_done,  s23_done;
    wire s7_y_we;
    wire [5:0] s7_y_addr, s13_x_addr;
    wire signed [15:0] s7_y_wdata;

    s1_geom_tn #(.USE_EXT_RSH(1)) u_s1 (
        .clk(clk), .rst_n(rst_n), .start(s1_start),
        .tdoa_0(tdoa_reg0), .tdoa_1(tdoa_reg1), .tdoa_2(tdoa_reg2),
        .csd_addr(invs_rom_addr), .csd_rdata(invs_rom_rdata),
        .tn_0(s1_tn_0), .tn_1(s1_tn_1), .tn_2(s1_tn_2),
        .ext_rsh_v(s1_rsh_v), .ext_rsh_sh(s1_rsh_sh), .ext_rsh_y(rsh_shared_y),
        .done(s1_done)
    );

    s2_geom_dp u_s2 (
        .clk(clk), .rst_n(rst_n), .start(s2_start), .reset_flag(rst_pkt_reg),
        .tdoa_0(tdoa_reg0), .tdoa_1(tdoa_reg1), .tdoa_2(tdoa_reg2),
        .prev_0(prev_reg0), .prev_1(prev_reg1), .prev_2(prev_reg2),
        .dp_0(s2_dp_0), .dp_1(s2_dp_1), .dp_2(s2_dp_2), .done(s2_done)
    );

    s3_s4_dt_lut u_s34 (
        .clk(clk), .rst_n(rst_n), .start(s34_start), .reset_flag(rst_pkt_reg), .dt_q16(dt_reg),
        .thr_addr(thr_rom_addr), .thr_rdata(thr_rom_s32),
        .log_addr(log_rom_addr), .log_rdata(log_rom_s16),
        .dt_bucket(s34_bucket), .dt_feat_q13(s34_dt_feat), .done(s34_done)
    );

    s7_fuse_sum u_s7 (
        .clk(clk), .rst_n(rst_n), .start(s7_start),
        .raddr(s7_raddr), .s_rdata(s_ram_s16), .pos_rdata(pos_ram_s16),
        .dt_rdata(buf_a_s16),
        .y_we(s7_y_we), .y_addr(s7_y_addr), .y_wdata(s7_y_wdata), .done(s7_done)
    );

    s13_mingru_sigmoid_lut u_s13 (
        .clk(clk), .rst_n(rst_n), .start(s13_start),
        .x_addr(s13_x_addr), .x_rdata(buf_b_s16),
        .sig_addr(sig_rom_addr), .sig_rdata(sig_rom_rdata),
        .y_we(s13_y_we), .y_addr(s13_y_addr), .y_wdata(s13_y_wdata), .done(s13_done)
    );

    s14_mingru_decay_lut u_s14 (
        .clk(clk), .rst_n(rst_n), .start(s14_start), .dt_bucket(s34_bucket),
        .dec_addr(dec_rom_addr), .dec_rdata(dec_rom_rdata),
        .y_we(s14_y_we), .y_addr(s14_y_addr), .y_wdata(s14_y_wdata), .done(s14_done)
    );

    s15_mingru_state_update u_s15 (
        .clk(clk), .rst_n(rst_n), .start(s15_start), .reset_flag(rst_pkt_reg),
        .raddr(s15_raddr), .h_prev_rdata(h_state_s16),
        .z_rdata(z_ram_rdata), .g_rdata(g_ram_rdata), .hc_rdata(hc_ram_s16),
        .y_we(s15_y_we), .y_addr(s15_y_addr),
        .h_dec_wdata(s15_hdec_wdata), .h_next_wdata(s15_hnext_wdata), .done(s15_done)
    );

    s23_final_mu_add u_s23 (
        .clk(clk), .rst_n(rst_n), .start(s23_start),
        .tdoa_0(tdoa_reg0), .tdoa_1(tdoa_reg1), .tdoa_2(tdoa_reg2),
        .delta_0(delta_0), .delta_1(delta_1), .delta_2(delta_2),
        .mu_0(s23_mu_0), .mu_1(s23_mu_1), .mu_2(s23_mu_2), .done(s23_done)
    );

    // =========================================================================
    // 5. PING-PONG BUF_A / BUF_B PORT ARBITRATION MUXES
    // =========================================================================
    always @(*) begin
        buf_a_we    = 1'b0;
        buf_a_waddr = 7'd0;
        buf_a_wdata = 17'd0;
        buf_a_raddr = 7'd0;
        buf_b_we    = 1'b0;
        buf_b_waddr = 7'd0;
        buf_b_wdata = 17'd0;
        buf_b_raddr = 7'd0;

        case (state)
            ST_E1: begin
                buf_a_we    = e1_y_we;
                buf_a_waddr = e1_y_addr;
                buf_a_wdata = {1'b0, e1_y_wdata}; // u16 zero-extended to s17
            end
            ST_E2: begin
                buf_a_raddr = lin_xm_addr[6:0];
                buf_b_we    = lin_y_we;
                buf_b_waddr = lin_y_addr[6:0];
                buf_b_wdata = {lin_y_wdata[15], lin_y_wdata};
            end
            ST_E3: begin
                buf_b_raddr = {1'b0, e3_x_addr};
                buf_a_we    = e3_y_we;
                buf_a_waddr = {1'b0, e3_y_addr};
                buf_a_wdata = {e3_y_wdata[15], e3_y_wdata};
            end
            ST_E4: begin
                buf_a_raddr = q_x_addr[6:0];
                buf_b_we    = q_y_we;
                buf_b_waddr = q_y_addr[6:0];
                buf_b_wdata = {{8{q_y_wdata[8]}}, q_y_wdata};
            end
            ST_E5: begin
                buf_b_raddr = lin_xm_addr[6:0];
                buf_a_we    = lin_y_we;
                buf_a_waddr = lin_y_addr[6:0];
                buf_a_wdata = {lin_y_wdata[15], lin_y_wdata};
            end
            ST_E6: begin
                buf_a_raddr = relu_x_addr[6:0];
                buf_b_we    = relu_y_we;
                buf_b_waddr = relu_y_addr[6:0];
                buf_b_wdata = {relu_y_wdata[15], relu_y_wdata};
            end
            ST_E7: begin
                buf_b_raddr = {1'b0, e7_phi_addr};
            end
            ST_E8: begin
                buf_a_we    = e8_y_we;
                buf_a_waddr = {1'b0, e8_y_addr};
                buf_a_wdata = {e8_y_wdata[15], e8_y_wdata};
            end
            ST_E9_MAX: begin
                // helper_cnt 0..64: hmax_ram read -> buf_b[0..63]
                if (helper_cnt > 7'd0 && helper_cnt <= 7'd64) begin
                    buf_b_we    = 1'b1;
                    buf_b_waddr = helper_cnt - 7'd1;
                    buf_b_wdata = {hmax_rdata_u16[15], hmax_rdata_u16};
                end
            end
            ST_E9_MEAN: begin
                // helper_cnt 0..63 issues buf_a_raddr; 1..64 writes buf_b[64..127]
                if (helper_cnt < 7'd64)
                    buf_a_raddr = helper_cnt;
                if (helper_cnt > 7'd0 && helper_cnt <= 7'd64) begin
                    buf_b_we    = 1'b1;
                    buf_b_waddr = (helper_cnt - 7'd1) + 7'd64;
                    buf_b_wdata = buf_a_rdata;
                end
            end
            ST_E10: begin
                buf_b_raddr = q_x_addr[6:0];
                buf_a_we    = q_y_we;
                buf_a_waddr = q_y_addr[6:0];
                buf_a_wdata = {{8{q_y_wdata[8]}}, q_y_wdata};
            end
            ST_E11: begin
                buf_a_raddr = lin_xm_addr[6:0];
                buf_b_we    = lin_y_we;
                buf_b_waddr = lin_y_addr[6:0];
                buf_b_wdata = {lin_y_wdata[15], lin_y_wdata};
            end
            ST_E12: begin
                buf_b_raddr = ln_x_addr;
            end
            ST_PACK_GEOM: begin
                // Write tn[0..2], dp[0..2] -> buf_a[0..5]; dt_feat -> buf_b[0]
                if (helper_cnt < 7'd6) begin
                    buf_a_we    = 1'b1;
                    buf_a_waddr = helper_cnt;
                    case (helper_cnt[2:0])
                        3'd0: buf_a_wdata = {s1_tn_0[15], s1_tn_0};
                        3'd1: buf_a_wdata = {s1_tn_1[15], s1_tn_1};
                        3'd2: buf_a_wdata = {s1_tn_2[15], s1_tn_2};
                        3'd3: buf_a_wdata = {s2_dp_0[15], s2_dp_0};
                        3'd4: buf_a_wdata = {s2_dp_1[15], s2_dp_1};
                        default: buf_a_wdata = {s2_dp_2[15], s2_dp_2};
                    endcase
                end else if (helper_cnt == 7'd6) begin
                    buf_b_we    = 1'b1;
                    buf_b_waddr = 7'd0;
                    buf_b_wdata = {s34_dt_feat[15], s34_dt_feat};
                end
            end
            ST_S5: begin
                // pos: reads buf_a[0..5], writes pos_ram
                buf_a_raddr = lin_xm_addr[6:0];
            end
            ST_S6: begin
                // dt_in: reads buf_b[0], writes buf_a[0..63]
                // Wait! u_linear reads lin_xm_rdata which uses buf_a_rdata when state!=ST_E5!
                // Let's write dt_feat to buf_a[6] during ST_PACK_GEOM or copy to buf_a[0] right after S5!
                // Easier: copy dt_feat into buf_a[0] at helper_cnt==0 of ST_S6 before starting u_linear,
                // OR include ST_S6 in lin_reads_b! Including ST_S6 in lin_reads_b costs 0 extra cycles!
                buf_b_raddr = lin_xm_addr[6:0];
                buf_a_we    = lin_y_we;
                buf_a_waddr = lin_y_addr[6:0];
                buf_a_wdata = {lin_y_wdata[15], lin_y_wdata};
            end
            ST_S7: begin
                buf_a_raddr = {1'b0, s7_raddr};
                buf_b_we    = s7_y_we;
                buf_b_waddr = {1'b0, s7_y_addr};
                buf_b_wdata = {s7_y_wdata[15], s7_y_wdata};
            end
            ST_S8: begin
                buf_b_raddr = ln_x_addr;
            end
            ST_S9, ST_S11: begin
                buf_a_we    = q_y_we;
                buf_a_waddr = q_y_addr[6:0];
                buf_a_wdata = {{8{q_y_wdata[8]}}, q_y_wdata};
            end
            ST_S10: begin
                buf_a_raddr = lin_xm_addr[6:0];
                buf_b_we    = lin_y_we;
                buf_b_waddr = lin_y_addr[6:0];
                buf_b_wdata = {lin_y_wdata[15], lin_y_wdata};
            end
            ST_S12: begin
                buf_a_raddr = lin_xm_addr[6:0];
            end
            ST_S13: begin
                buf_b_raddr = {1'b0, s13_x_addr};
            end
            ST_S16: begin
                buf_b_we    = ln_y_we;
                buf_b_waddr = ln_y_addr;
                buf_b_wdata = {ln_y_wdata[15], ln_y_wdata};
            end
            ST_S17: begin
                buf_b_raddr = q_x_addr[6:0];
                buf_a_we    = q_y_we;
                buf_a_waddr = q_y_addr[6:0];
                buf_a_wdata = {{8{q_y_wdata[8]}}, q_y_wdata};
            end
            ST_S18: begin
                buf_a_raddr = lin_xm_addr[6:0];
                buf_b_we    = lin_y_we;
                buf_b_waddr = lin_y_addr[6:0];
                buf_b_wdata = {lin_y_wdata[15], lin_y_wdata};
            end
            ST_S19: begin
                buf_b_raddr = ln_x_addr;
                buf_a_we    = ln_y_we;
                buf_a_waddr = ln_y_addr;
                buf_a_wdata = {ln_y_wdata[15], ln_y_wdata};
            end
            ST_S20: begin
                buf_a_raddr = relu_x_addr[6:0];
                buf_b_we    = relu_y_we;
                buf_b_waddr = relu_y_addr[6:0];
                buf_b_wdata = {relu_y_wdata[15], relu_y_wdata};
            end
            ST_S21: begin
                buf_b_raddr = q_x_addr[6:0];
                buf_a_we    = q_y_we;
                buf_a_waddr = q_y_addr[6:0];
                buf_a_wdata = {{8{q_y_wdata[8]}}, q_y_wdata};
            end
            ST_S22: begin
                buf_a_raddr = lin_xm_addr[6:0];
                buf_b_we    = lin_y_we;
                buf_b_waddr = lin_y_addr[6:0];
                buf_b_wdata = {lin_y_wdata[15], lin_y_wdata};
            end
            ST_RD_DELTA: begin
                if (helper_cnt < 7'd3)
                    buf_b_raddr = helper_cnt;
            end
            default: ;
        endcase
    end

    // Wait: fix lin_reads_b check above! Let's override wire lin_reads_b cleanly:
    // Actually lin_reads_b was declared above! We can move `wire lin_reads_b = (state == ST_E5 || state == ST_S6);`
    // Let's make sure we edit that in right below or check!
    // (Will fix via edit_file immediately after write or right now — let's check!)

    // =========================================================================
    // 6. MASTER FSMD CONTROL LOGIC
    // =========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= ST_IDLE;
            rst_pkt_reg  <= 1'b0;
            n_anc_reg    <= 4'd0;
            anc_cnt      <= 4'd0;
            cur_anc_idx  <= 4'd0;
            dt_reg       <= 32'sd0;
            tdoa_reg0    <= 32'sd0; tdoa_reg1 <= 32'sd0; tdoa_reg2 <= 32'sd0;
            prev_reg0    <= 32'sd0; prev_reg1 <= 32'sd0; prev_reg2 <= 32'sd0;
            helper_cnt   <= 7'd0;
            lin_id       <= 4'd0;
            ln_id        <= 2'd0;
            sub_busy     <= 1'b0;
            lin_start    <= 1'b0; ln_start <= 1'b0; q_start <= 1'b0; relu_start <= 1'b0;
            e1_start     <= 1'b0; e3_start <= 1'b0; e7_start <= 1'b0; e8_start <= 1'b0;
            s1_start     <= 1'b0; s2_start <= 1'b0; s34_start <= 1'b0; s7_start <= 1'b0;
            s13_start    <= 1'b0; s14_start <= 1'b0; s15_start <= 1'b0; s23_start <= 1'b0;
            delta_0      <= 16'sd0; delta_1 <= 16'sd0; delta_2 <= 16'sd0;
            mu_0         <= 32'sd0; mu_1 <= 32'sd0; mu_2 <= 32'sd0;
            done         <= 1'b0;
            total_cycles <= 32'd0;
        end else begin
            // Clear 1-cycle start pulses
            lin_start  <= 1'b0; ln_start <= 1'b0; q_start <= 1'b0; relu_start <= 1'b0;
            e1_start   <= 1'b0; e3_start <= 1'b0; e7_start <= 1'b0; e8_start <= 1'b0;
            s1_start   <= 1'b0; s2_start <= 1'b0; s34_start <= 1'b0; s7_start <= 1'b0;
            s13_start  <= 1'b0; s14_start <= 1'b0; s15_start <= 1'b0; s23_start <= 1'b0;
            done       <= 1'b0;

            if (state != ST_IDLE && state != ST_DONE)
                total_cycles <= total_cycles + 32'd1;

            case (state)
                ST_IDLE: begin
                    sub_busy <= 1'b0;
                    if (start) begin
                        rst_pkt_reg  <= reset_flag;
                        n_anc_reg    <= (n_anc == 4'd0) ? 4'd1 : n_anc;
                        anc_cnt      <= 4'd0;
                        dt_reg       <= dt_q16;
                        tdoa_reg0    <= tdoa_0; tdoa_reg1 <= tdoa_1; tdoa_reg2 <= tdoa_2;
                        prev_reg0    <= prev_tdoa_0; prev_reg1 <= prev_tdoa_1; prev_reg2 <= prev_tdoa_2;
                        total_cycles <= 32'd1;
                        state        <= ST_ANC_WAIT;
                    end
                end

                ST_ANC_WAIT: begin
                    cur_anc_idx <= anc_idx_tbl[anc_cnt];
                    sub_busy    <= 1'b0;
                    state       <= ST_E1;
                end

                // --- Anchor Loop: E1 .. E7 ---
                ST_E1: begin
                    if (!sub_busy) begin e1_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (e1_done) begin sub_busy <= 1'b0; lin_id <= LIN_TOK; state <= ST_E2; end
                end
                ST_E2: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; state <= ST_E3; end
                end
                ST_E3: begin
                    if (!sub_busy) begin e3_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (e3_done) begin sub_busy <= 1'b0; state <= ST_E4; end
                end
                ST_E4: begin
                    if (!sub_busy) begin q_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (q_done) begin sub_busy <= 1'b0; lin_id <= LIN_PHI; state <= ST_E5; end
                end
                ST_E5: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; state <= ST_E6; end
                end
                ST_E6: begin
                    if (!sub_busy) begin relu_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (relu_done) begin sub_busy <= 1'b0; state <= ST_E7; end
                end
                ST_E7: begin
                    if (!sub_busy) begin e7_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (e7_done) begin
                        sub_busy <= 1'b0;
                        if (anc_cnt + 4'd1 < n_anc_reg) begin
                            anc_cnt <= anc_cnt + 4'd1;
                            state   <= ST_ANC_WAIT;
                        end else begin
                            state   <= ST_E8;
                        end
                    end
                end

                // --- Post-Anchor Scene Reduction: E8 .. E12 ---
                ST_E8: begin
                    if (!sub_busy) begin e8_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (e8_done) begin sub_busy <= 1'b0; helper_cnt <= 7'd0; state <= ST_E9_MAX; end
                end
                ST_E9_MAX: begin
                    if (helper_cnt == 7'd64) begin helper_cnt <= 7'd0; state <= ST_E9_MEAN; end
                    else helper_cnt <= helper_cnt + 7'd1;
                end
                ST_E9_MEAN: begin
                    if (helper_cnt == 7'd64) begin helper_cnt <= 7'd0; state <= ST_E10; end
                    else helper_cnt <= helper_cnt + 7'd1;
                end
                ST_E10: begin
                    if (!sub_busy) begin q_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (q_done) begin sub_busy <= 1'b0; lin_id <= LIN_RHO; state <= ST_E11; end
                end
                ST_E11: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; ln_id <= LN_NORM_S; state <= ST_E12; end
                end
                ST_E12: begin
                    if (!sub_busy) begin ln_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (ln_done) begin sub_busy <= 1'b0; state <= ST_S1; end
                end

                // --- Geometry, dt & Fusion: S1 .. S8 ---
                ST_S1: begin
                    if (!sub_busy) begin s1_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s1_done) begin sub_busy <= 1'b0; state <= ST_S2; end
                end
                ST_S2: begin
                    if (!sub_busy) begin s2_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s2_done) begin sub_busy <= 1'b0; state <= ST_S3_S4; end
                end
                ST_S3_S4: begin
                    if (!sub_busy) begin s34_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s34_done) begin sub_busy <= 1'b0; helper_cnt <= 7'd0; state <= ST_PACK_GEOM; end
                end
                ST_PACK_GEOM: begin
                    if (helper_cnt == 7'd6) begin helper_cnt <= 7'd0; lin_id <= LIN_POS; state <= ST_S5; end
                    else helper_cnt <= helper_cnt + 7'd1;
                end
                ST_S5: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; lin_id <= LIN_DT; state <= ST_S6; end
                end
                ST_S6: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; state <= ST_S7; end
                end
                ST_S7: begin
                    if (!sub_busy) begin s7_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s7_done) begin sub_busy <= 1'b0; ln_id <= LN_NORM_X; state <= ST_S8; end
                end
                ST_S8: begin
                    if (!sub_busy) begin ln_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (ln_done) begin sub_busy <= 1'b0; state <= ST_S9; end
                end

                // --- MinGRU Temporal Cell: S9 .. S16 ---
                ST_S9: begin
                    if (!sub_busy) begin q_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (q_done) begin sub_busy <= 1'b0; lin_id <= LIN_Z; state <= ST_S10; end
                end
                ST_S10: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; state <= ST_S11; end
                end
                ST_S11: begin
                    if (!sub_busy) begin q_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (q_done) begin sub_busy <= 1'b0; lin_id <= LIN_H; state <= ST_S12; end
                end
                ST_S12: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; state <= ST_S13; end
                end
                ST_S13: begin
                    if (!sub_busy) begin s13_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s13_done) begin sub_busy <= 1'b0; state <= ST_S14; end
                end
                ST_S14: begin
                    if (!sub_busy) begin s14_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s14_done) begin sub_busy <= 1'b0; state <= ST_S15; end
                end
                ST_S15: begin
                    if (!sub_busy) begin s15_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s15_done) begin sub_busy <= 1'b0; ln_id <= LN_NORM_H; state <= ST_S16; end
                end
                ST_S16: begin
                    if (!sub_busy) begin ln_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (ln_done) begin sub_busy <= 1'b0; state <= ST_S17; end
                end

                // --- Regression Head: S17 .. S23 ---
                ST_S17: begin
                    if (!sub_busy) begin q_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (q_done) begin sub_busy <= 1'b0; lin_id <= LIN_HEAD0; state <= ST_S18; end
                end
                ST_S18: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; ln_id <= LN_HEAD_1; state <= ST_S19; end
                end
                ST_S19: begin
                    if (!sub_busy) begin ln_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (ln_done) begin sub_busy <= 1'b0; state <= ST_S20; end
                end
                ST_S20: begin
                    if (!sub_busy) begin relu_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (relu_done) begin sub_busy <= 1'b0; state <= ST_S21; end
                end
                ST_S21: begin
                    if (!sub_busy) begin q_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (q_done) begin sub_busy <= 1'b0; lin_id <= LIN_HEAD3; state <= ST_S22; end
                end
                ST_S22: begin
                    if (!sub_busy) begin lin_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (lin_done) begin sub_busy <= 1'b0; helper_cnt <= 7'd0; state <= ST_RD_DELTA; end
                end
                ST_RD_DELTA: begin
                    if (helper_cnt == 7'd1) delta_0 <= $signed(buf_b_rdata[15:0]);
                    if (helper_cnt == 7'd2) delta_1 <= $signed(buf_b_rdata[15:0]);
                    if (helper_cnt == 7'd3) begin
                        delta_2    <= $signed(buf_b_rdata[15:0]);
                        helper_cnt <= 7'd0;
                        state      <= ST_S23;
                    end else begin
                        helper_cnt <= helper_cnt + 7'd1;
                    end
                end
                ST_S23: begin
                    if (!sub_busy) begin s23_start <= 1'b1; sub_busy <= 1'b1; end
                    else if (s23_done) begin
                        sub_busy <= 1'b0;
                        mu_0     <= s23_mu_0;
                        mu_1     <= s23_mu_1;
                        mu_2     <= s23_mu_2;
                        state    <= ST_DONE;
                    end
                end
                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
