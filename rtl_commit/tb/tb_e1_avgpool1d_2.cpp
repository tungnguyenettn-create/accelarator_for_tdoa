#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Ve1_avgpool1d_2.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Ve1_avgpool1d_2 dut;
    std::ifstream fin("rtl_commit/vectors/e1_avgpool1d_2.vec");
    if (!fin) return 1;
    int n_anc; fin >> n_anc;

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.cir_rdata = 0;
    auto step = [&](const std::vector<uint16_t>& cir, std::vector<uint16_t>& y) {
        dut.clk = 0; dut.eval();
        uint32_t a = dut.cir_addr;
        bool we = dut.y_we; uint32_t ya = dut.y_addr; uint16_t yw = dut.y_wdata;
        dut.clk = 1; dut.eval();
        dut.cir_rdata = (a < cir.size()) ? cir[a] : 0;
        if (we && ya < y.size()) y[ya] = yw;
    };
    std::vector<uint16_t> ec, ey;
    step(ec, ey); step(ec, ey); dut.rst_n = 1; step(ec, ey);

    for (int a = 0; a < n_anc; a++) {
        std::vector<uint16_t> cir(150), exp_y(75), y(75, 0);
        for (int i = 0; i < 150; i++) fin >> cir[i];
        for (int i = 0; i < 75; i++) fin >> exp_y[i];
        dut.start = 1; step(cir, y); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { step(cir, y); cyc++; if (cyc > 400) return 1; }
        for (int i = 0; i < 75; i++) {
            if (y[i] != exp_y[i]) {
                std::cerr << "[FAIL] e1 anc=" << a << " i=" << i << " exp=" << exp_y[i] << " got=" << y[i] << "\n";
                return 1;
            }
        }
        if (a == 0) std::cout << "[PASS] e1_avgpool1d_2: " << n_anc << " anchors bit-exact | latency = " << cyc << " cycles\n";
    }
    return 0;
}
