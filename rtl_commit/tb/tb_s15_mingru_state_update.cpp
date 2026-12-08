#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include "Vs15_mingru_state_update.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs15_mingru_state_update dut;
    std::ifstream fin("rtl_commit/vectors/s15_mingru_state_update.vec");
    if (!fin) return 1;
    int n_cases; fin >> n_cases;

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.reset_flag = 0;
    dut.h_prev_rdata = 0; dut.z_rdata = 0; dut.g_rdata = 0; dut.hc_rdata = 0;

    auto step = [&](const std::vector<int16_t>& hp, const std::vector<uint8_t>& z,
                    const std::vector<uint16_t>& g, const std::vector<int16_t>& hc,
                    std::vector<int16_t>& hd_ram, std::vector<int16_t>& hn_ram) {
        dut.clk = 0; dut.eval();
        uint32_t ra = dut.raddr;
        bool we = dut.y_we; uint32_t ya = dut.y_addr;
        int16_t hd_w = static_cast<int16_t>(dut.h_dec_wdata);
        int16_t hn_w = static_cast<int16_t>(dut.h_next_wdata);
        dut.clk = 1; dut.eval();
        dut.h_prev_rdata = (ra < hp.size()) ? static_cast<uint16_t>(hp[ra]) : 0;
        dut.z_rdata      = (ra < z.size())  ? z[ra] : 0;
        dut.g_rdata      = (ra < g.size())  ? g[ra] : 0;
        dut.hc_rdata     = (ra < hc.size()) ? static_cast<uint16_t>(hc[ra]) : 0;
        if (we && ya < 64) { hd_ram[ya] = hd_w; hn_ram[ya] = hn_w; }
    };
    std::vector<int16_t> eh; std::vector<uint8_t> ez; std::vector<uint16_t> eg;
    step(eh, ez, eg, eh, eh, eh); step(eh, ez, eg, eh, eh, eh); dut.rst_n = 1; step(eh, ez, eg, eh, eh, eh);

    for (int tc = 0; tc < n_cases; tc++) {
        int rst; fin >> rst;
        std::vector<int16_t> hp(64), hc(64), exp_hd(64), exp_hn(64), hd(64, 0), hn(64, 0);
        std::vector<uint8_t> z(64); std::vector<uint16_t> g(64);
        for (int i = 0; i < 64; i++) { int v; fin >> v; hp[i] = static_cast<int16_t>(v); }
        for (int i = 0; i < 64; i++) { int v; fin >> v; z[i] = static_cast<uint8_t>(v); }
        for (int i = 0; i < 64; i++) fin >> g[i];
        for (int i = 0; i < 64; i++) { int v; fin >> v; hc[i] = static_cast<int16_t>(v); }
        for (int i = 0; i < 64; i++) { int v; fin >> v; exp_hd[i] = static_cast<int16_t>(v); }
        for (int i = 0; i < 64; i++) { int v; fin >> v; exp_hn[i] = static_cast<int16_t>(v); }

        dut.reset_flag = rst & 1;
        dut.start = 1; step(hp, z, g, hc, hd, hn); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { step(hp, z, g, hc, hd, hn); cyc++; if (cyc > 300) return 1; }
        for (int i = 0; i < 64; i++) {
            if (hd[i] != exp_hd[i] || hn[i] != exp_hn[i]) {
                std::cerr << "[FAIL] s15 tc=" << tc << " i=" << i << "\n";
                return 1;
            }
        }
        std::cout << "  case " << tc << " (reset=" << rst << "): PASS bit-exact in " << cyc << " cycles\n";
    }
    std::cout << "[PASS] s15_mingru_state_update: " << n_cases << " cases\n";
    return 0;
}
