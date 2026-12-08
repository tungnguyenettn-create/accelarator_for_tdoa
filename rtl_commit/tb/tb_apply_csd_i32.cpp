#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include "Vapply_csd_i32.h"
#include "verilated.h"

static void tick(Vapply_csd_i32& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vapply_csd_i32 dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.start = 0;
    dut.val = 0;
    dut.csd_word = 0;
    tick(dut);
    tick(dut);
    dut.rst_n = 1;
    tick(dut);

    std::ifstream fin("rtl_commit/vectors/apply_csd_i32.vec");
    if (!fin) { std::cerr << "Cannot open apply_csd_i32.vec\n"; return 1; }

    int64_t val_in, exp_y;
    std::string csd_hex;
    int count = 0;
    int min_cyc = 999, max_cyc = 0;
    while (fin >> val_in >> csd_hex >> exp_y) {
        uint64_t cw = std::stoull(csd_hex, nullptr, 16);
        dut.val = static_cast<uint32_t>(static_cast<int32_t>(val_in));
        dut.csd_word = cw;
        dut.start = 1;
        tick(dut);
        dut.start = 0;

        int cyc = 1;
        while (!dut.done) {
            tick(dut);
            cyc++;
            if (cyc > 32) { std::cerr << "[FAIL] apply_csd_i32 timeout\n"; return 1; }
        }
        int32_t got = static_cast<int32_t>(dut.y);
        if (got != exp_y) {
            std::cerr << "[FAIL] apply_csd_i32 val=" << val_in << " csd=" << csd_hex
                      << " exp=" << exp_y << " got=" << got << "\n";
            return 1;
        }
        min_cyc = std::min(min_cyc, cyc);
        max_cyc = std::max(max_cyc, cyc);
        count++;
    }
    std::cout << "[PASS] apply_csd_i32: " << count << " vectors | latency = "
              << min_cyc << ".." << max_cyc << " cycles (1 if skip, n_terms+2 otherwise)\n";
    return 0;
}
