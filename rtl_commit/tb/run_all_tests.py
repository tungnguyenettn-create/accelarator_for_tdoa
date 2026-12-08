"""Unified Verilator (-Wall) test runner for all RTL modules in rtl_commit/:
  1. 10 hw_ops primitive blocks
  2. Memory subsystem (sync_dp_ram + 16 $readmemh sync_rom banks)
  3. 12 auxiliary sequential layer blocks
  4. Flat FSMD g3lite_top (200/200 golden vectors + 100/100 uniform-CIR random stream)
"""

import subprocess
import sys
from pathlib import Path

TB_DIR = Path(__file__).resolve().parent
RTL_COMMIT_DIR = TB_DIR.parent
SIM_DIR = RTL_COMMIT_DIR.parent
GEN_DIR = RTL_COMMIT_DIR / "gen_vectors"
OBJ_ROOT = RTL_COMMIT_DIR / "obj"

SUITES = [
    # 1. hw_ops primitives
    ("clamp_i16",                 ["rtl_commit/rtl/clamp_i16.v"]),
    ("clamp_i32",                 ["rtl_commit/rtl/clamp_i32.v"]),
    ("rshift_even",               ["rtl_commit/rtl/rshift_even.v"]),
    ("apply_csd_i32",             ["rtl_commit/rtl/apply_csd_i32.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i32.v"]),
    ("dot_apot_row",              ["rtl_commit/rtl/dot_apot_row.v", "rtl_commit/rtl/clamp_i32.v"]),
    ("quant_lsq8_vec",            ["rtl_commit/rtl/quant_lsq8_vec.v", "rtl_commit/rtl/rshift_even.v"]),
    ("relu_vec",                  ["rtl_commit/rtl/relu_vec.v"]),
    ("linear_apot_vec",           ["rtl_commit/rtl/linear_apot_vec.v", "rtl_commit/rtl/dot_apot_row.v", "rtl_commit/rtl/apply_csd_i32.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i32.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("linear_apot_with_tail_vec", ["rtl_commit/rtl/linear_apot_with_tail_vec.v", "rtl_commit/rtl/dot_apot_row.v", "rtl_commit/rtl/apply_csd_i32.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i32.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("layernorm_int_vec",         ["rtl_commit/rtl/layernorm_int_vec.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i16.v"]),
    # 2. Memory subsystem
    ("mem_subsys_test",           ["rtl_commit/tb/mem_subsys_test.v", "rtl_commit/rtl/sync_dp_ram.v", "rtl_commit/rtl/sync_rom.v"]),
    # 3. Auxiliary sequential blocks
    ("e1_avgpool1d_2",            ["rtl_commit/rtl/e1_avgpool1d_2.v"]),
    ("e3_add_spatial_emb",        ["rtl_commit/rtl/e3_add_spatial_emb.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("e7_deepsets_pool_step",     ["rtl_commit/rtl/e7_deepsets_pool_step.v", "rtl_commit/rtl/clamp_i32.v"]),
    ("e8_deepsets_mean",          ["rtl_commit/rtl/e8_deepsets_mean.v", "rtl_commit/rtl/apply_csd_i32.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i32.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s1_geom_tn",                ["rtl_commit/rtl/s1_geom_tn.v", "rtl_commit/rtl/apply_csd_i32.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i32.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s2_geom_dp",                ["rtl_commit/rtl/s2_geom_dp.v"]),
    ("s3_s4_dt_lut",              ["rtl_commit/rtl/s3_s4_dt_lut.v"]),
    ("s7_fuse_sum",               ["rtl_commit/rtl/s7_fuse_sum.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s13_mingru_sigmoid_lut",    ["rtl_commit/rtl/s13_mingru_sigmoid_lut.v"]),
    ("s14_mingru_decay_lut",      ["rtl_commit/rtl/s14_mingru_decay_lut.v"]),
    ("s15_mingru_state_update",   ["rtl_commit/rtl/s15_mingru_state_update.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s23_final_mu_add",          ["rtl_commit/rtl/s23_final_mu_add.v", "rtl_commit/rtl/clamp_i32.v"]),
    # 4. Top-level flat FSMD
    ("g3lite_top",                ["rtl_commit/rtl/g3lite_top.v"]),
]

TB_NAME_MAP = {"mem_subsys_test": "tb_mem_subsys"}


def run_cmd(cmd: list[str]) -> str:
    res = subprocess.run(cmd, cwd=SIM_DIR, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"COMMAND FAILED: {' '.join(cmd)}")
        print(res.stdout)
        print(res.stderr)
        sys.exit(res.returncode)
    return res.stdout


def main() -> None:
    print("=== 1. Generating all RTL test vectors ===")
    print(run_cmd([sys.executable, str(GEN_DIR / "gen_test_vectors.py")]).strip())
    print(run_cmd([sys.executable, str(GEN_DIR / "gen_aux_vectors.py")]).strip())
    print(run_cmd([sys.executable, str(GEN_DIR / "gen_uniform_random_tests.py")]).strip())

    print(f"\n=== 2. Compiling & Running all {len(SUITES)} Verilator (-Wall) Testbenches ===")
    OBJ_ROOT.mkdir(parents=True, exist_ok=True)
    for mod, srcs in SUITES:
        mdir = OBJ_ROOT / mod
        tb_stem = TB_NAME_MAP.get(mod, f"tb_{mod}")
        tb = str(TB_DIR / f"{tb_stem}.cpp")
        cmd = [
            "verilator", "-Wall", "--cc", "--exe", "--build", "-j", "4", "-O2",
            "-Irtl_commit/rtl",
            "--Mdir", str(mdir),
            "--top-module", mod,
            "-CFLAGS", f"-I{TB_DIR} -O2",
            *srcs,
            tb,
        ]
        run_cmd(cmd)
        out = run_cmd([str(mdir / f"V{mod}")])
        print(f"--- {mod} ---")
        print(out.strip())

    print(f"\n[ALL {len(SUITES)} VERILOG SUITES PASSED WITH -Wall AND 0 ERRORS]")


if __name__ == "__main__":
    main()
