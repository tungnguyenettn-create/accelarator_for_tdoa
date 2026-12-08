#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Ve7_deepsets_pool_step.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Ve7_deepsets_pool_step dut;
    std::ifstream fin("rtl_commit/vectors/e7_deepsets_pool_step.vec");
    if (!fin) return 1;
    int n_anc; fin >> n_anc;
    std::vector<std::vector<int16_t>> phis(n_anc, std::vector<int16_t>(64));
    for (int a = 0; a < n_anc; a++)
        for (int i = 0; i < 64; i++) { int v; fin >> v; phis[a][i] = static_cast<int16_t>(v); }
    std::vector<int16_t> exp_max(64), hmax_ram(64, 999);
    std::vector<int32_t> exp_sum(64), hsum_ram(64, 999999);
    for (int i = 0; i < 64; i++) { int v; fin >> v; exp_max[i] = static_cast<int16_t>(v); }
    for (int i = 0; i < 64; i++) fin >> exp_sum[i];

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.is_first = 0;
    dut.phi_rdata = 0; dut.hmax_rdata = 0; dut.hsum_rdata = 0;

    auto step = [&](const std::vector<int16_t>& phi) {
        dut.clk = 0; dut.eval();
        uint32_t pa = dut.phi_addr, mr = dut.hmax_raddr, sr = dut.hsum_raddr;
        bool mwe = dut.hmax_we; uint32_t mwa = dut.hmax_waddr; int16_t mw = static_cast<int16_t>(dut.hmax_wdata);
        bool swe = dut.hsum_we; uint32_t swa = dut.hsum_waddr; int32_t sw = static_cast<int32_t>(dut.hsum_wdata);
        dut.clk = 1; dut.eval();
        dut.phi_rdata  = (pa < phi.size()) ? static_cast<uint16_t>(phi[pa]) : 0;
        dut.hmax_rdata = (mr < hmax_ram.size()) ? static_cast<uint16_t>(hmax_ram[mr]) : 0;
        dut.hsum_rdata = (sr < hsum_ram.size()) ? static_cast<uint32_t>(hsum_ram[sr]) : 0;
        if (mwe && mwa < 64) hmax_ram[mwa] = mw;
        if (swe && swa < 64) hsum_ram[swa] = sw;
    };
    std::vector<int16_t> ep;
    step(ep); step(ep); dut.rst_n = 1; step(ep);

    int cyc_last = 0;
    for (int a = 0; a < n_anc; a++) {
        dut.is_first = (a == 0) ? 1 : 0;
        dut.start = 1; step(phis[a]); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { step(phis[a]); cyc++; if (cyc > 100) return 1; }
        cyc_last = cyc;
    }
    for (int i = 0; i < 64; i++) {
        if (hmax_ram[i] != exp_max[i] || hsum_ram[i] != exp_sum[i]) {
            std::cerr << "[FAIL] e7 i=" << i << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] e7_deepsets_pool_step: " << n_anc << " anchors bit-exact | latency = " << cyc_last << " cycles/anchor\n";
    return 0;
}
