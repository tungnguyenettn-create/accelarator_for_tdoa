#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Vs7_fuse_sum.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs7_fuse_sum dut;
    std::ifstream fin("rtl_commit/vectors/s7_fuse_sum.vec");
    if (!fin) return 1;
    std::vector<int16_t> s_ram(64), p_ram(64), d_ram(64), exp_y(64), y(64, 0);
    for (int i = 0; i < 64; i++) { int v; fin >> v; s_ram[i] = static_cast<int16_t>(v); }
    for (int i = 0; i < 64; i++) { int v; fin >> v; p_ram[i] = static_cast<int16_t>(v); }
    for (int i = 0; i < 64; i++) { int v; fin >> v; d_ram[i] = static_cast<int16_t>(v); }
    for (int i = 0; i < 64; i++) { int v; fin >> v; exp_y[i] = static_cast<int16_t>(v); }

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.s_rdata = 0; dut.pos_rdata = 0; dut.dt_rdata = 0;
    auto step = [&]() {
        dut.clk = 0; dut.eval();
        uint32_t ra = dut.raddr;
        bool we = dut.y_we; uint32_t ya = dut.y_addr; int16_t yw = static_cast<int16_t>(dut.y_wdata);
        dut.clk = 1; dut.eval();
        dut.s_rdata   = (ra < 64) ? static_cast<uint16_t>(s_ram[ra]) : 0;
        dut.pos_rdata = (ra < 64) ? static_cast<uint16_t>(p_ram[ra]) : 0;
        dut.dt_rdata  = (ra < 64) ? static_cast<uint16_t>(d_ram[ra]) : 0;
        if (we && ya < 64) y[ya] = yw;
    };
    step(); step(); dut.rst_n = 1; step();
    dut.start = 1; step(); dut.start = 0;
    int cyc = 1;
    while (!dut.done) { step(); cyc++; if (cyc > 100) return 1; }
    for (int i = 0; i < 64; i++) {
        if (y[i] != exp_y[i]) { std::cerr << "[FAIL] s7 i=" << i << "\n"; return 1; }
    }
    std::cout << "[PASS] s7_fuse_sum: 64 ch bit-exact | latency = " << cyc << " cycles\n";
    return 0;
}
