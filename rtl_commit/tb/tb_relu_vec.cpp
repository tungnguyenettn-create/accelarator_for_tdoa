#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Vrelu_vec.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vrelu_vec dut;

    std::ifstream fin("rtl_commit/vectors/relu_vec.vec");
    if (!fin) { std::cerr << "Cannot open relu_vec.vec\n"; return 1; }

    int n_cases = 0;
    fin >> n_cases;

    dut.clk = 0;
    dut.rst_n = 0;
    dut.start = 0;
    dut.n = 0;
    dut.x_rdata = 0;

    auto step_cycle = [&](const std::vector<int16_t>& x_ram, std::vector<int16_t>& y_ram) {
        dut.clk = 0;
        dut.eval();
        uint32_t xa = dut.x_addr;
        bool we = dut.y_we;
        uint32_t ya = dut.y_addr;
        int16_t yw = static_cast<int16_t>(dut.y_wdata);
        dut.clk = 1;
        dut.eval();
        dut.x_rdata = (xa < x_ram.size()) ? static_cast<uint16_t>(x_ram[xa]) : 0;
        if (we && ya < y_ram.size()) y_ram[ya] = yw;
    };

    std::vector<int16_t> ex, ey;
    step_cycle(ex, ey);
    step_cycle(ex, ey);
    dut.rst_n = 1;
    step_cycle(ex, ey);

    for (int tc = 0; tc < n_cases; tc++) {
        int n;
        fin >> n;
        std::vector<int16_t> x_ram(n), exp_y(n), y_ram(n, 0);
        for (int i = 0; i < n; i++) { int v; fin >> v; x_ram[i] = static_cast<int16_t>(v); }
        for (int i = 0; i < n; i++) { int v; fin >> v; exp_y[i] = static_cast<int16_t>(v); }

        dut.n = n;
        dut.start = 1;
        step_cycle(x_ram, y_ram);
        dut.start = 0;

        int cyc = 1;
        while (!dut.done) {
            step_cycle(x_ram, y_ram);
            cyc++;
            if (cyc > n + 20) { std::cerr << "[FAIL] relu_vec timeout\n"; return 1; }
        }
        for (int i = 0; i < n; i++) {
            if (y_ram[i] != exp_y[i]) {
                std::cerr << "[FAIL] relu_vec tc=" << tc << " idx=" << i
                          << " exp=" << exp_y[i] << " got=" << y_ram[i] << "\n";
                return 1;
            }
        }
        std::cout << "  case " << tc << " (n=" << n << "): PASS in " << cyc << " cycles\n";
    }
    std::cout << "[PASS] relu_vec: " << n_cases << " cases\n";
    return 0;
}
