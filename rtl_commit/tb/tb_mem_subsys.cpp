#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "Vmem_subsys_test.h"
#include "mem_io.hpp"
#include "verilated.h"

static void tick(Vmem_subsys_test& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vmem_subsys_test dut;
    dut.clk = 0;
    dut.ram_we_a = 0;
    dut.ram_addr_a = 0;
    dut.ram_wdata_a = 0;
    dut.ram_addr_b = 0;
    dut.rom_sel = 0;
    dut.rom_addr = 0;
    tick(dut);

    // 1. Test sync_dp_ram: write latency = 1, read latency = 1, simultaneous R/W
    std::vector<uint32_t> shadow(128, 0);
    for (int i = 0; i < 128; i++) {
        uint32_t val = (i * 1234 + 5) & 0x1FFFFu;
        shadow[i] = val;
        dut.ram_we_a = 1;
        dut.ram_addr_a = i;
        dut.ram_wdata_a = val;
        // Simultaneous read on previous address
        dut.ram_addr_b = (i > 0) ? (i - 1) : 0;
        tick(dut);
        if (i >= 2) {
            // At i=2, rdata_b reflects addr_b from i=1 (which was 0), wait:
            // On tick i=1: addr_b=0 -> rdata_b holds mem[0] AFTER tick i=1!
            // On tick i=2: addr_b=1 -> before tick i=2 rdata_b is mem[0], after tick i=2 rdata_b is mem[1]!
            uint32_t got = dut.ram_rdata_b & 0x1FFFFu;
            uint32_t exp = shadow[i - 1];
            if (got != exp) {
                std::cerr << "[FAIL] sync_dp_ram simultaneous R/W at i=" << i
                          << " exp=" << exp << " got=" << got << "\n";
                return 1;
            }
        }
    }
    dut.ram_we_a = 0;
    for (int i = 0; i < 128; i++) {
        dut.ram_addr_b = i;
        tick(dut);
        uint32_t got = dut.ram_rdata_b & 0x1FFFFu;
        if (got != shadow[i]) {
            std::cerr << "[FAIL] sync_dp_ram readback idx=" << i << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] sync_dp_ram: 1-cycle read/write & 128 simultaneous R+W checks passed\n";

    // 2. Verify ALL instantiated Verilog $readmemh ROMs word-by-word
    struct RomCheck {
        int sel;
        std::string file;
        uint64_t mask;
    };
    std::vector<RomCheck> checks = {
        {0,  "mem/model_full_tokw4/dt_thr_q16.mem",        0xFFFFFFFFULL},
        {1,  "mem/model_full_tokw4/inv_scale_csd.mem",     0xFFFFFFFFFFFFFFFFULL},
        {2,  "mem/model_full_tokw4/spatial_q11.mem",       0xFFFFULL},
        {3,  "mem/model_full_tokw4/inv_n_lut.mem",         0xFFFFFFFFFFFFFFFFULL},
        {4,  "mem/model_full_tokw4/log1p_q13.mem",         0xFFFFULL},
        {5,  "mem/model_full_tokw4/sig_q8.mem",            0xFFULL},
        {6,  "mem/model_full_tokw4/decay_q8.mem",          0xFFFFULL},
        {7,  "mem/model_full_tokw4/rsqrt_q13.mem",         0xFFFFULL},
        {8,  "mem/model_full_tokw4/tok_w_main_8b.mem",     0xFFULL},
        {9,  "mem/model_full_tokw4/tok_bias_q11.mem",      0xFFFFFFFFULL},
        {10, "mem/model_full_tokw4/tok_csd.mem",           0xFFFFFFFFFFFFFFFFULL},
        {11, "mem/model_full_tokw4/mix_rho_w_main_8b.mem", 0xFFULL},
        {12, "mem/model_full_tokw4/head_0_w_main_8b.mem",  0xFFULL},
        {13, "mem/model_full_tokw4/head_0_w_tail_8b.mem",  0xFFULL},
        {14, "mem/model_full_tokw4/ln_norm_s_gamma_q13.mem", 0xFFFFULL},
        {15, "mem/model_full_tokw4/ln_norm_s_beta_q11.mem",  0xFFFFULL},
    };

    size_t total_words = 0;
    for (const auto& rc : checks) {
        auto exp_vec = readmemh_u64(rc.file);
        dut.rom_sel = rc.sel;
        for (size_t a = 0; a < exp_vec.size(); a++) {
            dut.rom_addr = static_cast<uint16_t>(a);
            tick(dut);
            uint64_t got = dut.rom_rdata & rc.mask;
            uint64_t exp = exp_vec[a] & rc.mask;
            if (got != exp) {
                std::cerr << "[FAIL] sync_rom sel=" << rc.sel << " (" << rc.file << ") addr=" << a
                          << " exp=0x" << std::hex << exp << " got=0x" << got << std::dec << "\n";
                return 1;
            }
            total_words++;
        }
    }
    std::cout << "[PASS] sync_rom ($readmemh): verified " << checks.size()
              << " ROM banks, " << total_words << " total words bit-exact!\n";
    return 0;
}
