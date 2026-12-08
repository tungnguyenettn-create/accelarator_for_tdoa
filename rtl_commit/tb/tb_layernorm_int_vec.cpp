#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "Vlayernorm_int_vec.h"
#include "mem_io.hpp"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vlayernorm_int_vec dut;

    std::ifstream fin("rtl_commit/vectors/layernorm_int_vec.vec");
    if (!fin) { std::cerr << "Cannot open layernorm_int_vec.vec\n"; return 1; }

    auto rsqrt_rom = readmemh_s16("mem/model_full_tokw4/rsqrt_q13.mem");

    int n_cases = 0;
    fin >> n_cases;

    dut.clk = 0;
    dut.rst_n = 0;
    dut.start = 0;
    dut.d = 0;
    dut.sh_d = 0;
    dut.x_rdata = 0;
    dut.gamma_rdata = 0;
    dut.beta_rdata = 0;
    dut.rsqrt_rdata = 0;

    auto step_cycle = [&](const std::vector<int16_t>& x_ram,
                          const std::vector<int16_t>& g_rom,
                          const std::vector<int16_t>& b_rom,
                          std::vector<int16_t>& y_ram) {
        dut.clk = 0;
        dut.eval();
        uint32_t xa  = dut.x_addr;
        uint32_t gba = dut.gb_addr;
        uint32_t ra  = dut.rsqrt_addr;
        bool we      = dut.y_we;
        uint32_t ya  = dut.y_addr;
        int16_t yw   = static_cast<int16_t>(dut.y_wdata);
        dut.clk = 1;
        dut.eval();
        dut.x_rdata     = (xa < x_ram.size())      ? static_cast<uint16_t>(x_ram[xa]) : 0;
        dut.gamma_rdata = (gba < g_rom.size())     ? static_cast<uint16_t>(g_rom[gba]) : 0;
        dut.beta_rdata  = (gba < b_rom.size())     ? static_cast<uint16_t>(b_rom[gba]) : 0;
        dut.rsqrt_rdata = (ra < rsqrt_rom.size())  ? static_cast<uint16_t>(rsqrt_rom[ra]) : 0;
        if (we && ya < y_ram.size()) y_ram[ya] = yw;
    };

    std::vector<int16_t> ex, eg, eb, ey;
    step_cycle(ex, eg, eb, ey);
    step_cycle(ex, eg, eb, ey);
    dut.rst_n = 1;
    step_cycle(ex, eg, eb, ey);

    for (int tc = 0; tc < n_cases; tc++) {
        std::string sn;
        int d, sh_d;
        fin >> sn >> d >> sh_d;
        std::vector<int16_t> x_ram(d), exp_y(d), y_ram(d, 0);
        for (int i = 0; i < d; i++) { int v; fin >> v; x_ram[i] = static_cast<int16_t>(v); }
        for (int i = 0; i < d; i++) { int v; fin >> v; exp_y[i] = static_cast<int16_t>(v); }

        auto g_rom = readmemh_s16("mem/model_full_tokw4/ln_" + sn + "_gamma_q13.mem");
        auto b_rom = readmemh_s16("mem/model_full_tokw4/ln_" + sn + "_beta_q11.mem");

        dut.d = d;
        dut.sh_d = sh_d;
        dut.start = 1;
        step_cycle(x_ram, g_rom, b_rom, y_ram);
        dut.start = 0;

        int cyc = 1;
        while (!dut.done) {
            step_cycle(x_ram, g_rom, b_rom, y_ram);
            cyc++;
            if (cyc > 4 * d + 50) { std::cerr << "[FAIL] layernorm " << sn << " timeout\n"; return 1; }
        }
        for (int i = 0; i < d; i++) {
            if (y_ram[i] != exp_y[i]) {
                std::cerr << "[FAIL] layernorm " << sn << " idx=" << i
                          << " exp=" << exp_y[i] << " got=" << y_ram[i] << "\n";
                return 1;
            }
        }
        std::cout << "  norm " << sn << " (d=" << d << ", sh_d=" << sh_d
                  << "): PASS bit-exact in " << cyc << " cycles (formula 3d+10=" << (3 * d + 10) << ")\n";
    }
    std::cout << "[PASS] layernorm_int_vec: " << n_cases << " real norms\n";
    return 0;
}
