#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Vs13_mingru_sigmoid_lut.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs13_mingru_sigmoid_lut dut;
    auto sig_rom = readmemh_u16("mem/model_full_tokw4/sig_q8.mem");
    std::ifstream fin("rtl_commit/vectors/s13_mingru_sigmoid_lut.vec");
    if (!fin) return 1;
    std::vector<int16_t> x_ram(64);
    std::vector<uint8_t> exp_y(64), y(64, 0);
    for (int i = 0; i < 64; i++) { int v; fin >> v; x_ram[i] = static_cast<int16_t>(v); }
    for (int i = 0; i < 64; i++) { int v; fin >> v; exp_y[i] = static_cast<uint8_t>(v); }

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.x_rdata = 0; dut.sig_rdata = 0;
    auto step = [&]() {
        dut.clk = 0; dut.eval();
        uint32_t xa = dut.x_addr, sa = dut.sig_addr;
        bool we = dut.y_we; uint32_t ya = dut.y_addr; uint8_t yw = dut.y_wdata;
        dut.clk = 1; dut.eval();
        dut.x_rdata   = (xa < 64) ? static_cast<uint16_t>(x_ram[xa]) : 0;
        dut.sig_rdata = (sa < sig_rom.size()) ? static_cast<uint8_t>(sig_rom[sa]) : 0;
        if (we && ya < 64) y[ya] = yw;
    };
    step(); step(); dut.rst_n = 1; step();
    dut.start = 1; step(); dut.start = 0;
    int cyc = 1;
    while (!dut.done) { step(); cyc++; if (cyc > 400) return 1; }
    for (int i = 0; i < 64; i++) {
        if (y[i] != exp_y[i]) {
            std::cerr << "[FAIL] s13 i=" << i << " exp=" << (int)exp_y[i] << " got=" << (int)y[i] << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] s13_mingru_sigmoid_lut: 64 ch bit-exact | latency = " << cyc << " cycles\n";
    return 0;
}
