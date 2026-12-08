#include <cstdint>
#include <fstream>
#include <iostream>
#include "Vs2_geom_dp.h"
#include "verilated.h"

static void tick(Vs2_geom_dp& dut) { dut.clk = 0; dut.eval(); dut.clk = 1; dut.eval(); }

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs2_geom_dp dut;
    std::ifstream fin("rtl_commit/vectors/s2_geom_dp.vec");
    if (!fin) return 1;
    int n; fin >> n;

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.reset_flag = 0;
    dut.tdoa_0 = 0; dut.tdoa_1 = 0; dut.tdoa_2 = 0;
    dut.prev_0 = 0; dut.prev_1 = 0; dut.prev_2 = 0;
    tick(dut); tick(dut); dut.rst_n = 1; tick(dut);

    int min_c = 99, max_c = 0;
    for (int tc = 0; tc < n; tc++) {
        int rst; int32_t t0, t1, t2, p0, p1, p2, e0, e1, e2;
        fin >> rst >> t0 >> t1 >> t2 >> p0 >> p1 >> p2 >> e0 >> e1 >> e2;
        dut.reset_flag = rst & 1;
        dut.tdoa_0 = t0; dut.tdoa_1 = t1; dut.tdoa_2 = t2;
        dut.prev_0 = p0; dut.prev_1 = p1; dut.prev_2 = p2;
        dut.start = 1; tick(dut); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { tick(dut); cyc++; if (cyc > 20) return 1; }
        int32_t g0 = static_cast<int16_t>(dut.dp_0), g1 = static_cast<int16_t>(dut.dp_1), g2 = static_cast<int16_t>(dut.dp_2);
        if (g0 != e0 || g1 != e1 || g2 != e2) {
            std::cerr << "[FAIL] s2 tc=" << tc << "\n";
            return 1;
        }
        if (cyc < min_c) min_c = cyc;
        if (cyc > max_c) max_c = cyc;
    }
    std::cout << "[PASS] s2_geom_dp: " << n << " cases bit-exact | latency = " << min_c << ".." << max_c << " cycles\n";
    return 0;
}
