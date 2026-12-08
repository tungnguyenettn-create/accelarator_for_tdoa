#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Ve3_add_spatial_emb.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Ve3_add_spatial_emb dut;
    auto sp_rom = readmemh_s16("mem/model_full_tokw4/spatial_q11.mem");
    std::ifstream fin("rtl_commit/vectors/e3_add_spatial_emb.vec");
    if (!fin) return 1;
    int n_anc; fin >> n_anc;

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.anc_idx = 0; dut.x_rdata = 0; dut.sp_rdata = 0;
    auto step = [&](const std::vector<int16_t>& x, std::vector<int16_t>& y) {
        dut.clk = 0; dut.eval();
        uint32_t xa = dut.x_addr, sa = dut.sp_addr;
        bool we = dut.y_we; uint32_t ya = dut.y_addr; int16_t yw = static_cast<int16_t>(dut.y_wdata);
        dut.clk = 1; dut.eval();
        dut.x_rdata  = (xa < x.size()) ? static_cast<uint16_t>(x[xa]) : 0;
        dut.sp_rdata = (sa < sp_rom.size()) ? static_cast<uint16_t>(sp_rom[sa]) : 0;
        if (we && ya < y.size()) y[ya] = yw;
    };
    std::vector<int16_t> ex, ey;
    step(ex, ey); step(ex, ey); dut.rst_n = 1; step(ex, ey);

    for (int a = 0; a < n_anc; a++) {
        int anc_idx; fin >> anc_idx;
        std::vector<int16_t> x(64), exp_y(64), y(64, 0);
        for (int i = 0; i < 64; i++) { int v; fin >> v; x[i] = static_cast<int16_t>(v); }
        for (int i = 0; i < 64; i++) { int v; fin >> v; exp_y[i] = static_cast<int16_t>(v); }
        dut.anc_idx = anc_idx; dut.start = 1; step(x, y); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { step(x, y); cyc++; if (cyc > 100) return 1; }
        for (int i = 0; i < 64; i++) {
            if (y[i] != exp_y[i]) {
                std::cerr << "[FAIL] e3 anc=" << a << " i=" << i << "\n";
                return 1;
            }
        }
        if (a == 0) std::cout << "[PASS] e3_add_spatial_emb: " << n_anc << " anchors bit-exact | latency = " << cyc << " cycles\n";
    }
    return 0;
}
