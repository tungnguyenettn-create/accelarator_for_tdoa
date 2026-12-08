#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Vquant_lsq8_vec.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vquant_lsq8_vec dut;

    std::ifstream fin("rtl_commit/vectors/quant_lsq8_vec.vec");
    if (!fin) { std::cerr << "Cannot open quant_lsq8_vec.vec\n"; return 1; }

    int n_cases = 0;
    fin >> n_cases;

    dut.clk = 0;
    dut.rst_n = 0;
    dut.start = 0;
    dut.n_in = 0;
    dut.aq_exp = 0;
    dut.aq_signed = 0;
    dut.x_rdata = 0;

    auto step_cycle = [&](const std::vector<int16_t>& x_ram, std::vector<int32_t>& y_ram) {
        dut.clk = 0;
        dut.eval();
        uint32_t xa = dut.x_addr;
        bool we = dut.y_we;
        uint32_t ya = dut.y_addr;
        uint32_t yw = dut.y_wdata;
        dut.clk = 1;
        dut.eval();
        dut.x_rdata = (xa < x_ram.size()) ? static_cast<uint16_t>(x_ram[xa]) : 0;
        if (we && ya < y_ram.size()) {
            int32_t s9 = (yw & 0x100u) ? static_cast<int32_t>(yw | 0xFFFFFE00u) : static_cast<int32_t>(yw);
            y_ram[ya] = s9;
        }
    };

    std::vector<int16_t> ex;
    std::vector<int32_t> ey;
    step_cycle(ex, ey);
    step_cycle(ex, ey);
    dut.rst_n = 1;
    step_cycle(ex, ey);

    for (int tc = 0; tc < n_cases; tc++) {
        int n_in, aq_exp, aq_signed;
        fin >> n_in >> aq_exp >> aq_signed;
        std::vector<int16_t> x_ram(n_in);
        std::vector<int32_t> exp_y(n_in);
        std::vector<int32_t> y_ram(n_in, 0);
        for (int i = 0; i < n_in; i++) { int v; fin >> v; x_ram[i] = static_cast<int16_t>(v); }
        for (int i = 0; i < n_in; i++) fin >> exp_y[i];

        dut.n_in = n_in;
        dut.aq_exp = static_cast<uint8_t>(aq_exp) & 0x1F;
        dut.aq_signed = aq_signed & 1;
        dut.start = 1;
        step_cycle(x_ram, y_ram);
        dut.start = 0;

        int cyc = 1;
        while (!dut.done) {
            step_cycle(x_ram, y_ram);
            cyc++;
            if (cyc > n_in + 20) { std::cerr << "[FAIL] quant_lsq8_vec timeout\n"; return 1; }
        }
        for (int i = 0; i < n_in; i++) {
            if (y_ram[i] != exp_y[i]) {
                std::cerr << "[FAIL] quant_lsq8_vec tc=" << tc << " idx=" << i
                          << " exp=" << exp_y[i] << " got=" << y_ram[i] << "\n";
                return 1;
            }
        }
        std::cout << "  case " << tc << " (n_in=" << n_in << ", aq_exp=" << aq_exp
                  << ", signed=" << aq_signed << "): PASS in " << cyc << " cycles\n";
    }
    std::cout << "[PASS] quant_lsq8_vec: " << n_cases << " cases\n";
    return 0;
}
