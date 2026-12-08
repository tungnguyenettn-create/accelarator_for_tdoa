#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Ve8_deepsets_mean.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Ve8_deepsets_mean dut;
    auto inv_n = readmemh_u64("mem/model_full_tokw4/inv_n_lut.mem");
    std::ifstream fin("rtl_commit/vectors/e8_deepsets_mean.vec");
    if (!fin) return 1;
    int n_anc; fin >> n_anc;
    std::vector<int32_t> hsum(64);
    std::vector<int16_t> exp_y(64), y(64, 0);
    for (int i = 0; i < 64; i++) fin >> hsum[i];
    for (int i = 0; i < 64; i++) { int v; fin >> v; exp_y[i] = static_cast<int16_t>(v); }

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.n_anc = 0; dut.lut_rdata = 0; dut.hsum_rdata = 0;
    auto step = [&]() {
        dut.clk = 0; dut.eval();
        uint32_t la = dut.lut_addr, ha = dut.hsum_addr;
        bool we = dut.y_we; uint32_t ya = dut.y_addr; int16_t yw = static_cast<int16_t>(dut.y_wdata);
        dut.clk = 1; dut.eval();
        dut.lut_rdata  = (la < inv_n.size()) ? inv_n[la] : 0;
        dut.hsum_rdata = (ha < hsum.size()) ? static_cast<uint32_t>(hsum[ha]) : 0;
        if (we && ya < 64) y[ya] = yw;
    };
    step(); step(); dut.rst_n = 1; step();
    dut.n_anc = n_anc; dut.start = 1; step(); dut.start = 0;
    int cyc = 1;
    while (!dut.done) { step(); cyc++; if (cyc > 1000) return 1; }
    for (int i = 0; i < 64; i++) {
        if (y[i] != exp_y[i]) {
            std::cerr << "[FAIL] e8 i=" << i << " exp=" << exp_y[i] << " got=" << y[i] << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] e8_deepsets_mean (n_anc=" << n_anc << "): bit-exact in " << cyc << " cycles\n";
    return 0;
}
