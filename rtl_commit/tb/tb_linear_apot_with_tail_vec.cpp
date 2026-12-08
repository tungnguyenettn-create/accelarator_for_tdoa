#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "Vlinear_apot_with_tail_vec.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vlinear_apot_with_tail_vec dut;

    std::ifstream fin("rtl_commit/vectors/linear_apot_with_tail_vec.vec");
    if (!fin) { std::cerr << "Cannot open linear_apot_with_tail_vec.vec\n"; return 1; }

    std::string name;
    int main_f, tail_f, tail_shift, out_f, w_bits;
    fin >> name >> main_f >> tail_f >> tail_shift >> out_f >> w_bits;

    std::vector<int32_t> xm_ram(main_f), xt_ram(tail_f);
    std::vector<int16_t> exp_y(out_f), y_ram(out_f, 0);
    for (int i = 0; i < main_f; i++) fin >> xm_ram[i];
    for (int i = 0; i < tail_f; i++) fin >> xt_ram[i];
    for (int i = 0; i < out_f; i++) { int v; fin >> v; exp_y[i] = static_cast<int16_t>(v); }

    std::string base = "mem/model_full_tokw4/" + name;
    auto wm_rom   = readmemh_u8(base + "_w_main_8b.mem");
    auto wt_rom   = readmemh_u8(base + "_w_tail_8b.mem");
    auto csd_rom  = readmemh_u64(base + "_csd.mem");
    auto bias_rom = readmemh_s32(base + "_bias_q11.mem");

    dut.clk = 0;
    dut.rst_n = 0;
    dut.start = 0;
    dut.main_f = main_f;
    dut.tail_f = tail_f;
    dut.tail_shift = tail_shift;
    dut.out_f = out_f;
    dut.w_bits = w_bits;
    dut.xm_rdata = 0;
    dut.wm_rdata = 0;
    dut.xt_rdata = 0;
    dut.wt_rdata = 0;
    dut.csd_rdata = 0;
    dut.bias_rdata = 0;

    auto step_cycle = [&]() {
        dut.clk = 0;
        dut.eval();
        uint32_t xma = dut.xm_addr, wma = dut.wm_addr;
        uint32_t xta = dut.xt_addr, wta = dut.wt_addr;
        uint32_t ca  = dut.c_addr;
        bool we = dut.y_we;
        uint32_t ya = dut.y_addr;
        int16_t yw = static_cast<int16_t>(dut.y_wdata);
        dut.clk = 1;
        dut.eval();
        dut.xm_rdata   = (xma < xm_ram.size())  ? (static_cast<uint32_t>(xm_ram[xma]) & 0x1FFFFu) : 0;
        dut.wm_rdata   = (wma < wm_rom.size())  ? wm_rom[wma] : 0;
        dut.xt_rdata   = (xta < xt_ram.size())  ? (static_cast<uint32_t>(xt_ram[xta]) & 0x1FFFFu) : 0;
        dut.wt_rdata   = (wta < wt_rom.size())  ? wt_rom[wta] : 0;
        dut.csd_rdata  = (ca < csd_rom.size())  ? csd_rom[ca] : 0;
        dut.bias_rdata = (ca < bias_rom.size()) ? static_cast<uint32_t>(bias_rom[ca]) : 0;
        if (we && ya < y_ram.size()) y_ram[ya] = yw;
    };

    step_cycle();
    step_cycle();
    dut.rst_n = 1;
    step_cycle();

    dut.start = 1;
    step_cycle();
    dut.start = 0;

    int cyc = 1;
    while (!dut.done) {
        step_cycle();
        cyc++;
        if (cyc > out_f * (main_f + tail_f + 30) + 50) {
            std::cerr << "[FAIL] linear_apot_with_tail_vec timeout\n";
            return 1;
        }
    }
    for (int c = 0; c < out_f; c++) {
        if (y_ram[c] != exp_y[c]) {
            std::cerr << "[FAIL] head_0 c=" << c << " exp=" << exp_y[c] << " got=" << y_ram[c] << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] linear_apot_with_tail_vec (head_0: 64+3->" << out_f << ", W" << w_bits
              << "): PASS bit-exact in " << cyc << " cycles\n";
    return 0;
}
