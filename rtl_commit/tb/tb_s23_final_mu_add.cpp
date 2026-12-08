#include <cstdint>
#include <fstream>
#include <iostream>
#include "Vs23_final_mu_add.h"
#include "verilated.h"

static void tick(Vs23_final_mu_add& dut) { dut.clk = 0; dut.eval(); dut.clk = 1; dut.eval(); }

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs23_final_mu_add dut;
    std::ifstream fin("rtl_commit/vectors/s23_final_mu_add.vec");
    if (!fin) return 1;
    int n; fin >> n;

    dut.clk = 0; dut.rst_n = 0; dut.start = 0;
    dut.tdoa_0 = 0; dut.tdoa_1 = 0; dut.tdoa_2 = 0;
    dut.delta_0 = 0; dut.delta_1 = 0; dut.delta_2 = 0;
    tick(dut); tick(dut); dut.rst_n = 1; tick(dut);

    int cyc_last = 0;
    for (int tc = 0; tc < n; tc++) {
        int32_t t0, t1, t2, d0, d1, d2, e0, e1, e2;
        fin >> t0 >> t1 >> t2 >> d0 >> d1 >> d2 >> e0 >> e1 >> e2;
        dut.tdoa_0 = t0; dut.tdoa_1 = t1; dut.tdoa_2 = t2;
        dut.delta_0 = static_cast<uint16_t>(static_cast<int16_t>(d0));
        dut.delta_1 = static_cast<uint16_t>(static_cast<int16_t>(d1));
        dut.delta_2 = static_cast<uint16_t>(static_cast<int16_t>(d2));
        dut.start = 1; tick(dut); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { tick(dut); cyc++; if (cyc > 20) return 1; }
        int32_t g0 = static_cast<int32_t>(dut.mu_0), g1 = static_cast<int32_t>(dut.mu_1), g2 = static_cast<int32_t>(dut.mu_2);
        if (g0 != e0 || g1 != e1 || g2 != e2) {
            std::cerr << "[FAIL] s23 tc=" << tc << "\n";
            return 1;
        }
        cyc_last = cyc;
    }
    std::cout << "[PASS] s23_final_mu_add: " << n << " cases bit-exact | latency = " << cyc_last << " cycles\n";
    return 0;
}
