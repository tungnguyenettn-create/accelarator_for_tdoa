#include <cstdint>
#include <fstream>
#include <iostream>
#include "Vclamp_i16.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vclamp_i16 dut;
    std::ifstream fin("rtl_commit/vectors/clamp_i16.vec");
    if (!fin) { std::cerr << "Cannot open clamp_i16.vec\n"; return 1; }

    int64_t x;
    int32_t exp_y;
    int count = 0;
    while (fin >> x >> exp_y) {
        dut.x = static_cast<uint64_t>(x) & 0x1FFFFFFFFULL; // 33-bit
        dut.eval();
        int32_t got = static_cast<int16_t>(dut.y);
        if (got != exp_y) {
            std::cerr << "[FAIL] clamp_i16 x=" << x << " exp=" << exp_y << " got=" << got << "\n";
            return 1;
        }
        count++;
    }
    std::cout << "[PASS] clamp_i16: " << count << " vectors | latency = 0 cycles (combinational)\n";
    return 0;
}
