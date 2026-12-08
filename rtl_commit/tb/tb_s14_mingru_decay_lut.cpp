#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Vs14_mingru_decay_lut.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs14_mingru_decay_lut dut;
    auto dec_rom = readmemh_u16("mem/model_full_tokw4/decay_q8.mem");
    std::ifstream fin("rtl_commit/vectors/s14_mingru_decay_lut.vec");
    if (!fin) return 1;
    int bkt; fin >> bkt;
    std::vector<uint16_t> exp_y(64), y(64, 0);
    for (int i = 0; i < 64; i++) fin >> exp_y[i];

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.dt_bucket = 0; dut.dec_rdata = 0;
    auto step = [&]() {
        dut.clk = 0; dut.eval();
        uint32_t da = dut.dec_addr;
        bool we = dut.y_we; uint32_t ya = dut.y_addr; uint16_t yw = dut.y_wdata;
        dut.clk = 1; dut.eval();
        dut.dec_rdata = (da < dec_rom.size()) ? dec_rom[da] : 0;
        if (we && ya < 64) y[ya] = yw;
    };
    step(); step(); dut.rst_n = 1; step();
    dut.dt_bucket = bkt; dut.start = 1; step(); dut.start = 0;
    int cyc = 1;
    while (!dut.done) { step(); cyc++; if (cyc > 100) return 1; }
    for (int i = 0; i < 64; i++) {
        if (y[i] != exp_y[i]) { std::cerr << "[FAIL] s14 i=" << i << "\n"; return 1; }
    }
    std::cout << "[PASS] s14_mingru_decay_lut: 64 ch bit-exact | latency = " << cyc << " cycles\n";
    return 0;
}
