#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "Vlinear_apot_vec.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vlinear_apot_vec dut;

    std::ifstream fin("rtl_commit/vectors/linear_apot_vec.vec");
    if (!fin) { std::cerr << "Cannot open linear_apot_vec.vec\n"; return 1; }

    int n_cases = 0;
    fin >> n_cases;

    dut.clk = 0;
    dut.rst_n = 0;
    dut.start = 0;
    dut.in_f = 0;
    dut.out_f = 0;
    dut.w_bits = 0;
    dut.x_rdata = 0;
    dut.w_rdata = 0;
    dut.csd_rdata = 0;
    dut.bias_rdata = 0;

    auto step_cycle = [&](const std::vector<int32_t>& x_ram,
                          const std::vector<uint8_t>& w_rom,
                          const std::vector<uint64_t>& csd_rom,
                          const std::vector<int32_t>& bias_rom,
                          std::vector<int16_t>& y_ram) {
        dut.clk = 0;
        dut.eval();
        uint32_t xa = dut.x_addr;
        uint32_t wa = dut.w_addr;
        uint32_t ca = dut.c_addr;
        bool we = dut.y_we;
        uint32_t ya = dut.y_addr;
        int16_t yw = static_cast<int16_t>(dut.y_wdata);
        dut.clk = 1;
        dut.eval();
        dut.x_rdata    = (xa < x_ram.size())    ? (static_cast<uint32_t>(x_ram[xa]) & 0x1FFFFu) : 0;
        dut.w_rdata    = (wa < w_rom.size())    ? w_rom[wa] : 0;
        dut.csd_rdata  = (ca < csd_rom.size())  ? csd_rom[ca] : 0;
        dut.bias_rdata = (ca < bias_rom.size()) ? static_cast<uint32_t>(bias_rom[ca]) : 0;
        if (we && ya < y_ram.size()) y_ram[ya] = yw;
    };

    std::vector<int32_t> ex, eb;
    std::vector<uint8_t> ew;
    std::vector<uint64_t> ec;
    std::vector<int16_t> ey;
    step_cycle(ex, ew, ec, eb, ey);
    step_cycle(ex, ew, ec, eb, ey);
    dut.rst_n = 1;
    step_cycle(ex, ew, ec, eb, ey);

    for (int tc = 0; tc < n_cases; tc++) {
        std::string name, sn;
        int in_f, out_f, w_bits;
        fin >> name >> sn >> in_f >> out_f >> w_bits;

        std::vector<int32_t> x_ram(in_f);
        std::vector<int16_t> exp_y(out_f), y_ram(out_f, 0);
        for (int i = 0; i < in_f; i++) fin >> x_ram[i];
        for (int i = 0; i < out_f; i++) { int v; fin >> v; exp_y[i] = static_cast<int16_t>(v); }

        std::string base = "mem/model_full_tokw4/" + sn;
        auto w_rom    = readmemh_u8(base + "_w_main_8b.mem");
        auto csd_rom  = readmemh_u64(base + "_csd.mem");
        auto bias_rom = readmemh_s32(base + "_bias_q11.mem");

        dut.in_f = in_f;
        dut.out_f = out_f;
        dut.w_bits = w_bits;
        dut.start = 1;
        step_cycle(x_ram, w_rom, csd_rom, bias_rom, y_ram);
        dut.start = 0;

        int cyc = 1;
        while (!dut.done) {
            step_cycle(x_ram, w_rom, csd_rom, bias_rom, y_ram);
            cyc++;
            if (cyc > out_f * (in_f + 20) + 50) {
                std::cerr << "[FAIL] linear_apot_vec " << name << " timeout\n";
                return 1;
            }
        }
        for (int c = 0; c < out_f; c++) {
            if (y_ram[c] != exp_y[c]) {
                std::cerr << "[FAIL] linear_apot_vec " << name << " c=" << c
                          << " exp=" << exp_y[c] << " got=" << y_ram[c] << "\n";
                return 1;
            }
        }
        std::cout << "  layer " << name << " (" << in_f << "->" << out_f << ", W" << w_bits
                  << "): PASS bit-exact in " << cyc << " cycles\n";
    }
    std::cout << "[PASS] linear_apot_vec: " << n_cases << " real layers\n";
    return 0;
}
