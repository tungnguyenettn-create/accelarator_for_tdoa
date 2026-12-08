#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "Vdot_apot_row.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vdot_apot_row dut;

    std::ifstream fin("rtl_commit/vectors/dot_apot_row.vec");
    if (!fin) { std::cerr << "Cannot open dot_apot_row.vec\n"; return 1; }

    int n_cases = 0;
    fin >> n_cases;

    dut.clk = 0;
    dut.rst_n = 0;
    dut.start = 0;
    dut.row_offset = 0;
    dut.n_in = 0;
    dut.max_bits = 0;
    dut.x_rdata = 0;
    dut.w_rdata = 0;

    auto step_cycle = [&](const std::vector<int32_t>& x_ram, const std::vector<uint8_t>& w_rom) {
        dut.clk = 0;
        dut.eval();
        // Capture addresses before posedge for 1-cycle synchronous BRAM/ROM
        uint32_t xa = dut.x_addr;
        uint32_t wa = dut.w_addr;
        dut.clk = 1;
        dut.eval();
        dut.x_rdata = (xa < x_ram.size()) ? (static_cast<uint32_t>(x_ram[xa]) & 0x1FFFFu) : 0;
        dut.w_rdata = (wa < w_rom.size()) ? w_rom[wa] : 0;
    };

    std::vector<int32_t> empty_x;
    std::vector<uint8_t> empty_w;
    step_cycle(empty_x, empty_w);
    step_cycle(empty_x, empty_w);
    dut.rst_n = 1;
    step_cycle(empty_x, empty_w);

    for (int tc = 0; tc < n_cases; tc++) {
        int n_in, max_bits;
        int32_t exp_acc;
        fin >> n_in >> max_bits >> exp_acc;
        std::vector<int32_t> x_ram(n_in);
        std::vector<uint8_t> w_rom(n_in);
        for (int j = 0; j < n_in; j++) fin >> x_ram[j];
        for (int j = 0; j < n_in; j++) {
            std::string hx;
            fin >> hx;
            w_rom[j] = static_cast<uint8_t>(std::stoul(hx, nullptr, 16) & 0xFFu);
        }

        dut.row_offset = 0;
        dut.n_in = n_in;
        dut.max_bits = max_bits;
        dut.start = 1;
        step_cycle(x_ram, w_rom);
        dut.start = 0;

        int cyc = 1;
        while (!dut.done) {
            step_cycle(x_ram, w_rom);
            cyc++;
            if (cyc > n_in + 20) { std::cerr << "[FAIL] dot_apot_row timeout\n"; return 1; }
        }
        int32_t got = static_cast<int32_t>(dut.acc_out);
        if (got != exp_acc) {
            std::cerr << "[FAIL] dot_apot_row tc=" << tc << " exp=" << exp_acc << " got=" << got << "\n";
            return 1;
        }
        std::cout << "  case " << tc << " (n_in=" << n_in << ", W" << (max_bits <= 5 ? 4 : 8)
                  << "): PASS in " << cyc << " cycles (formula n_in+3=" << (n_in + 3) << ")\n";
    }
    std::cout << "[PASS] dot_apot_row: " << n_cases << " cases\n";
    return 0;
}
