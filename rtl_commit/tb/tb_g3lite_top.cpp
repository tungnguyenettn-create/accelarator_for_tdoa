#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "Vg3lite_top.h"
#include "verilated.h"

static void tick(Vg3lite_top& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

static std::vector<uint32_t> load_gvec_mem(const std::string& path) {
    std::vector<uint32_t> ram(9472, 0);
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Cannot open " + path);
    uint32_t addr = 0;
    std::string line;
    while (std::getline(fin, line)) {
        auto pos = line.find("//");
        if (pos != std::string::npos) line = line.substr(0, pos);
        std::istringstream iss(line);
        std::string tok;
        while (iss >> tok) {
            if (tok[0] == '@') {
                addr = static_cast<uint32_t>(std::stoul(tok.substr(1), nullptr, 16));
            } else {
                ram[addr++] = static_cast<uint32_t>(std::stoul(tok, nullptr, 16));
            }
        }
    }
    return ram;
}

static std::vector<int16_t> read_h_state(Vg3lite_top& dut) {
    std::vector<int16_t> out(64);
    for (int i = 0; i < 64; i++) {
        dut.h_rd_addr = i;
        tick(dut);
        out[i] = static_cast<int16_t>(dut.h_rd_data);
    }
    return out;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vg3lite_top dut;

    dut.clk = 0;
    dut.rst_n = 0;
    dut.cir_we = 0; dut.cir_waddr = 0; dut.cir_wdata = 0;
    dut.anc_we = 0; dut.anc_waddr = 0; dut.anc_wdata = 0;
    dut.h_prev_we = 0; dut.h_prev_waddr = 0; dut.h_prev_wdata = 0;
    dut.start = 0; dut.reset_flag = 0; dut.n_anc = 0; dut.dt_q16 = 0;
    dut.tdoa_0 = 0; dut.tdoa_1 = 0; dut.tdoa_2 = 0;
    dut.prev_tdoa_0 = 0; dut.prev_tdoa_1 = 0; dut.prev_tdoa_2 = 0;
    dut.h_rd_addr = 0;
    tick(dut); tick(dut);
    dut.rst_n = 1;
    tick(dut);

    // =========================================================================
    // SUITE 1: 200/200 Golden Vectors (.mem) Bit-Exact Verification
    // =========================================================================
    std::ifstream glist("rtl_commit/vectors/golden_list.txt");
    if (!glist) { std::cerr << "Cannot open golden_list.txt\n"; return 1; }

    std::string gpath;
    int g_count = 0;
    std::map<int, std::pair<uint64_t, int>> cyc_by_nanc;
    uint64_t g_min_cyc = UINT64_MAX, g_max_cyc = 0, g_sum_cyc = 0;

    while (std::getline(glist, gpath)) {
        if (gpath.empty()) continue;
        auto ram = load_gvec_mem(gpath);
        uint32_t reset = ram[0x0003];
        uint32_t n_anc = ram[0x0004];
        int32_t dt_q16 = static_cast<int32_t>(ram[0x0005]);

        // Preload H_PREV_Q11
        for (int i = 0; i < 64; i++) {
            dut.h_prev_we = 1;
            dut.h_prev_waddr = i;
            dut.h_prev_wdata = static_cast<uint16_t>(ram[0x0020 + i]);
            tick(dut);
        }
        dut.h_prev_we = 0;

        // Preload active anchors & CIR
        for (uint32_t a = 0; a < n_anc; a++) {
            uint32_t base = 0x0700 + a * 0x0200;
            dut.anc_we = 1;
            dut.anc_waddr = a;
            dut.anc_wdata = ram[base + 0x000] & 0xFu;
            tick(dut);
            dut.anc_we = 0;

            for (uint32_t j = 0; j < 150; j++) {
                dut.cir_we = 1;
                dut.cir_waddr = a * 150 + j;
                dut.cir_wdata = static_cast<uint16_t>(ram[base + 0x001 + j] & 0xFFFFu);
                tick(dut);
            }
            dut.cir_we = 0;
        }

        // Launch packet
        dut.reset_flag  = reset & 1;
        dut.n_anc       = n_anc & 0xF;
        dut.dt_q16      = static_cast<uint32_t>(dt_q16);
        dut.tdoa_0      = ram[0x0010]; dut.tdoa_1 = ram[0x0011]; dut.tdoa_2 = ram[0x0012];
        dut.prev_tdoa_0 = ram[0x0014]; dut.prev_tdoa_1 = ram[0x0015]; dut.prev_tdoa_2 = ram[0x0016];
        dut.start = 1;
        tick(dut);
        dut.start = 0;

        uint32_t cyc = 1;
        while (!dut.done) {
            tick(dut);
            cyc++;
            if (cyc > 300000) {
                std::cerr << "[FAIL] Timeout on " << gpath << "\n";
                return 1;
            }
        }

        // Verify DELTA_Q11, MU_Q11, H_NEXT_Q11
        int16_t gd0 = static_cast<int16_t>(dut.delta_0), gd1 = static_cast<int16_t>(dut.delta_1), gd2 = static_cast<int16_t>(dut.delta_2);
        int16_t ed0 = static_cast<int16_t>(ram[0x0630]), ed1 = static_cast<int16_t>(ram[0x0631]), ed2 = static_cast<int16_t>(ram[0x0632]);
        int32_t gm0 = static_cast<int32_t>(dut.mu_0), gm1 = static_cast<int32_t>(dut.mu_1), gm2 = static_cast<int32_t>(dut.mu_2);
        int32_t em0 = static_cast<int32_t>(ram[0x0634]), em1 = static_cast<int32_t>(ram[0x0635]), em2 = static_cast<int32_t>(ram[0x0636]);

        if (gd0 != ed0 || gd1 != ed1 || gd2 != ed2 || gm0 != em0 || gm1 != em1 || gm2 != em2) {
            std::cerr << "[FAIL] Golden mismatch on " << gpath << "\n"
                      << "  delta got=(" << gd0 << "," << gd1 << "," << gd2 << ") exp=(" << ed0 << "," << ed1 << "," << ed2 << ")\n"
                      << "  mu    got=(" << gm0 << "," << gm1 << "," << gm2 << ") exp=(" << em0 << "," << em1 << "," << em2 << ")\n";
            return 1;
        }
        auto h_got = read_h_state(dut);
        for (int i = 0; i < 64; i++) {
            int16_t eh = static_cast<int16_t>(ram[0x04F0 + i]);
            if (h_got[i] != eh) {
                std::cerr << "[FAIL] H_NEXT mismatch on " << gpath << " ch=" << i
                          << " exp=" << eh << " got=" << h_got[i] << "\n";
                return 1;
            }
        }

        if (cyc < g_min_cyc) g_min_cyc = cyc;
        if (cyc > g_max_cyc) g_max_cyc = cyc;
        g_sum_cyc += cyc;
        cyc_by_nanc[n_anc].first += cyc;
        cyc_by_nanc[n_anc].second += 1;
        g_count++;
    }

    std::cout << "[SUITE 1 PASS] Golden Vectors: " << g_count << "/200 bit-exact (DELTA, MU, H_NEXT)\n";
    std::cout << "  Cycles: min=" << g_min_cyc << ", avg=" << (g_sum_cyc / g_count)
              << ", max=" << g_max_cyc << "\n";
    for (const auto& kv : cyc_by_nanc) {
        std::cout << "    n_anc=" << kv.first << " (" << kv.second.second << " pkts): avg "
                  << (kv.second.first / kv.second.second) << " cycles\n";
    }

    // =========================================================================
    // SUITE 2: 100 Uniform-Distribution CIR + Randomized Multi-Segment Stream
    // =========================================================================
    std::ifstream ufin("rtl_commit/vectors/uniform_random_suite.vec");
    if (!ufin) { std::cerr << "Cannot open uniform_random_suite.vec\n"; return 1; }
    int n_pkts = 0;
    ufin >> n_pkts;

    // Zero-init h_state_ram before packet 0; packets 1..99 stream h_state continuously!
    for (int i = 0; i < 64; i++) {
        dut.h_prev_we = 1; dut.h_prev_waddr = i; dut.h_prev_wdata = 0;
        tick(dut);
    }
    dut.h_prev_we = 0;

    uint64_t u_min_cyc = UINT64_MAX, u_max_cyc = 0, u_sum_cyc = 0;
    for (int pid = 0; pid < n_pkts; pid++) {
        int rst, n_anc;
        int32_t dt_q16, t0, t1, t2, p0, p1, p2;
        ufin >> rst >> n_anc >> dt_q16 >> t0 >> t1 >> t2 >> p0 >> p1 >> p2;

        for (int a = 0; a < n_anc; a++) {
            int ai;
            ufin >> ai;
            dut.anc_we = 1; dut.anc_waddr = a; dut.anc_wdata = ai & 0xF;
            tick(dut);
            dut.anc_we = 0;
            for (int j = 0; j < 150; j++) {
                uint32_t s;
                ufin >> s;
                dut.cir_we = 1; dut.cir_waddr = a * 150 + j; dut.cir_wdata = s & 0xFFFFu;
                tick(dut);
            }
            dut.cir_we = 0;
        }

        int32_t ed0, ed1, ed2, em0, em1, em2;
        ufin >> ed0 >> ed1 >> ed2 >> em0 >> em1 >> em2;
        std::vector<int16_t> exp_h(64);
        for (int i = 0; i < 64; i++) { int v; ufin >> v; exp_h[i] = static_cast<int16_t>(v); }

        dut.reset_flag = rst & 1;
        dut.n_anc = n_anc & 0xF;
        dut.dt_q16 = static_cast<uint32_t>(dt_q16);
        dut.tdoa_0 = t0; dut.tdoa_1 = t1; dut.tdoa_2 = t2;
        dut.prev_tdoa_0 = p0; dut.prev_tdoa_1 = p1; dut.prev_tdoa_2 = p2;
        dut.start = 1; tick(dut); dut.start = 0;

        uint32_t cyc = 1;
        while (!dut.done) {
            tick(dut);
            cyc++;
            if (cyc > 300000) { std::cerr << "[FAIL] Uniform suite timeout pid=" << pid << "\n"; return 1; }
        }

        int16_t gd0 = static_cast<int16_t>(dut.delta_0), gd1 = static_cast<int16_t>(dut.delta_1), gd2 = static_cast<int16_t>(dut.delta_2);
        int32_t gm0 = static_cast<int32_t>(dut.mu_0), gm1 = static_cast<int32_t>(dut.mu_1), gm2 = static_cast<int32_t>(dut.mu_2);
        if (gd0 != ed0 || gd1 != ed1 || gd2 != ed2 || gm0 != em0 || gm1 != em1 || gm2 != em2) {
            std::cerr << "[FAIL] Uniform suite mismatch pid=" << pid << "\n";
            return 1;
        }
        auto h_got = read_h_state(dut);
        for (int i = 0; i < 64; i++) {
            if (h_got[i] != exp_h[i]) {
                std::cerr << "[FAIL] Uniform suite H_NEXT mismatch pid=" << pid << " ch=" << i << "\n";
                return 1;
            }
        }
        if (cyc < u_min_cyc) u_min_cyc = cyc;
        if (cyc > u_max_cyc) u_max_cyc = cyc;
        u_sum_cyc += cyc;
    }

    std::cout << "[SUITE 2 PASS] Uniform-CIR Random Stream: " << n_pkts << "/" << n_pkts
              << " packets bit-exact (n_anc=1..15, continuous h_state)!\n";
    std::cout << "  Cycles (n_anc 1..15): min=" << u_min_cyc << ", avg=" << (u_sum_cyc / n_pkts)
              << ", max=" << u_max_cyc << "\n";
    return 0;
}
