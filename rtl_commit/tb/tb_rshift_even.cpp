#include <cstdint>
#include <fstream>
#include <iostream>
#include "Vrshift_even.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vrshift_even dut;
    std::ifstream fin("rtl_commit/vectors/rshift_even.vec");
    if (!fin) { std::cerr << "Cannot open rshift_even.vec\n"; return 1; }

    int64_t v;
    int32_t sh;
    int32_t exp_y;
    int count = 0;
    while (fin >> v >> sh >> exp_y) {
        dut.v  = static_cast<uint64_t>(v) & 0xFFFFFFFFFFFFULL; // 48-bit
        dut.sh = static_cast<uint8_t>(sh) & 0x3F;               // 6-bit
        dut.eval();
        int32_t got = static_cast<int32_t>(dut.y);
        if (got != exp_y) {
            std::cerr << "[FAIL] rshift_even v=" << v << " sh=" << sh
                      << " exp=" << exp_y << " got=" << got << "\n";
            return 1;
        }
        count++;
    }
    std::cout << "[PASS] rshift_even: " << count << " vectors | latency = 0 cycles (combinational)\n";
    return 0;
}
