#include <cstdint>
#include <fstream>
#include <iostream>
#include "Vs3_s4_dt_lut.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vs3_s4_dt_lut dut;
    auto thr_rom = readmemh_s32("mem/model_full_tokw4/dt_thr_q16.mem");
    auto log_rom = readmemh_s16("mem/model_full_tokw4/log1p_q13.mem");
    std::ifstream fin("rtl_commit/vectors/s3_s4_dt_lut.vec");
    if (!fin) return 1;
    int n; fin >> n;

    dut.clk = 0; dut.rst_n = 0; dut.start = 0; dut.reset_flag = 0; dut.dt_q16 = 0;
    dut.thr_rdata = 0; dut.log_rdata = 0;
    auto step = [&]() {
        dut.clk = 0; dut.eval();
        uint32_t ta = dut.thr_addr, la = dut.log_addr;
        dut.clk = 1; dut.eval();
        dut.thr_rdata = (ta < thr_rom.size()) ? static_cast<uint32_t>(thr_rom[ta]) : 0;
        dut.log_rdata = (la < log_rom.size()) ? static_cast<uint16_t>(log_rom[la]) : 0;
    };
    step(); step(); dut.rst_n = 1; step();

    int min_c = 99, max_c = 0;
    for (int tc = 0; tc < n; tc++) {
        int rst, exp_bkt, exp_feat; int32_t dt_q16;
        fin >> rst >> dt_q16 >> exp_bkt >> exp_feat;
        dut.reset_flag = rst & 1;
        dut.dt_q16 = static_cast<uint32_t>(dt_q16);
        dut.start = 1; step(); dut.start = 0;
        int cyc = 1;
        while (!dut.done) { step(); cyc++; if (cyc > 40) return 1; }
        int got_bkt = dut.dt_bucket;
        int got_feat = static_cast<int16_t>(dut.dt_feat_q13);
        if (got_bkt != exp_bkt || got_feat != exp_feat) {
            std::cerr << "[FAIL] s3_s4 tc=" << tc << " exp=(" << exp_bkt << "," << exp_feat
                      << ") got=(" << got_bkt << "," << got_feat << ")\n";
            return 1;
        }
        if (cyc < min_c) min_c = cyc;
        if (cyc > max_c) max_c = cyc;
    }
    std::cout << "[PASS] s3_s4_dt_lut: " << n << " cases bit-exact | latency = " << min_c << ".." << max_c << " cycles\n";
    return 0;
}
