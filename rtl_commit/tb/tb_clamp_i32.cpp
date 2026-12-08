#include <cstdint>
#include <fstream>
#include <iostream>
#include "Vclamp_i32.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vclamp_i32 dut;
    std::ifstream fin("rtl_commit/vectors/clamp_i32.vec");
    if (!fin) { std::cerr << "Cannot open clamp_i32.vec\n"; return 1; }

    int64_t x, exp_y;
    int count = 0;
    while (fin >> x >> exp_y) {
        dut.x = static_cast<uint64_t>(x) & 0xFFFFFFFFFFFFULL; // 48-bit
        dut.eval();
        int32_t got = static_cast<int32_t>(dut.y);
        if (got != exp_y) {
            std::cerr << "[FAIL] clamp_i32 x=" << x << " exp=" << exp_y << " got=" << got << "\n";
            return 1;
        }
        count++;
    }
    std::cout << "[PASS] clamp_i32: " << count << " vectors | latency = 0 cycles (combinational)\n";
    return 0;
}
