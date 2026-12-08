#include <cstdint>
#include <fstream>
#include <iostream>
#include "Vs1_geom_tn.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs1_geom_tn dut;
    auto csd_rom = readmemh_u64("mem/model_full_tokw4/inv_scale_csd.mem");
    std::ifstream fin("rtl_commit/vectors/s1_geom_tn.vec");
    if (!fin) return 1;
    int n; fin >> n;

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.csd_rdata = 0;
    dut.tdoa_0 = 0; dut.tdoa_1 = 0; dut.tdoa_2 = 0;
    auto step = [&]() {
        dut.clk = 0; dut.eval();
        uint32_t ca = dut.csd_addr;
        dut.clk = 1; dut.eval();
        dut.csd_rdata = (ca < csd_rom.size()) ? csd_rom[ca] : 0;
    };
    step(); step(); dut.rst_n = 1; step();

    int cyc_last = 0;
    for (int tc = 0; tc < n; tc++) {
        int32_t t0, t1, t2, e0, e1, e2;
        fin >> t0 >> t1 >> t2 >> e0 >> e1 >> e2;
        dut.tdoa_0 = static_cast<uint32_t>(t0);
        dut.tdoa_1 = static_cast<uint32_t>(t1);
        dut.tdoa_2 = static_cast<uint32_t>(t2);
        dut.start = 1; step(); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { step(); cyc++; if (cyc > 100) return 1; }
        int32_t g0 = static_cast<int16_t>(dut.tn_0), g1 = static_cast<int16_t>(dut.tn_1), g2 = static_cast<int16_t>(dut.tn_2);
        if (g0 != e0 || g1 != e1 || g2 != e2) {
            std::cerr << "[FAIL] s1 tc=" << tc << "\n";
            return 1;
        }
        cyc_last = cyc;
    }
    std::cout << "[PASS] s1_geom_tn: " << n << " cases bit-exact | latency = " << cyc_last << " cycles\n";
    return 0;
}
