"""Build and run Verilator C++ testbenches for all 12 auxiliary sequential blocks."""

import subprocess
import sys
from pathlib import Path

TB_DIR = Path(__file__).resolve().parent
RTL_COMMIT_DIR = TB_DIR.parent
SIM_DIR = RTL_COMMIT_DIR.parent
GEN_DIR = RTL_COMMIT_DIR / "gen_vectors"
OBJ_ROOT = RTL_COMMIT_DIR / "obj"

AUX_MODULES = [
    ("e1_avgpool1d_2",          ["rtl_commit/rtl/e1_avgpool1d_2.v"]),
    ("e3_add_spatial_emb",      ["rtl_commit/rtl/e3_add_spatial_emb.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("e7_deepsets_pool_step",   ["rtl_commit/rtl/e7_deepsets_pool_step.v", "rtl_commit/rtl/clamp_i32.v"]),
    ("e8_deepsets_mean",        ["rtl_commit/rtl/e8_deepsets_mean.v", "rtl_commit/rtl/apply_csd_i32.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i32.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s1_geom_tn",              ["rtl_commit/rtl/s1_geom_tn.v", "rtl_commit/rtl/apply_csd_i32.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i32.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s2_geom_dp",              ["rtl_commit/rtl/s2_geom_dp.v"]),
    ("s3_s4_dt_lut",            ["rtl_commit/rtl/s3_s4_dt_lut.v"]),
    ("s7_fuse_sum",             ["rtl_commit/rtl/s7_fuse_sum.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s13_mingru_sigmoid_lut",  ["rtl_commit/rtl/s13_mingru_sigmoid_lut.v"]),
    ("s14_mingru_decay_lut",    ["rtl_commit/rtl/s14_mingru_decay_lut.v"]),
    ("s15_mingru_state_update", ["rtl_commit/rtl/s15_mingru_state_update.v", "rtl_commit/rtl/rshift_even.v", "rtl_commit/rtl/clamp_i16.v"]),
    ("s23_final_mu_add",        ["rtl_commit/rtl/s23_final_mu_add.v", "rtl_commit/rtl/clamp_i32.v"]),
]


def run_cmd(cmd: list[str]) -> str:
    res = subprocess.run(cmd, cwd=SIM_DIR, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"COMMAND FAILED: {' '.join(cmd)}")
        print(res.stdout)
        print(res.stderr)
        sys.exit(res.returncode)
    return res.stdout


def main() -> None:
    print("=== 1. Generating auxiliary vectors ===")
    print(run_cmd([sys.executable, str(GEN_DIR / "gen_aux_vectors.py")]).strip())

    print("\n=== 2. Compiling & Running 12 Auxiliary RTL Testbenches (-Wall) ===")
    OBJ_ROOT.mkdir(parents=True, exist_ok=True)
    for mod, srcs in AUX_MODULES:
        mdir = OBJ_ROOT / mod
        tb = str(TB_DIR / f"tb_{mod}.cpp")
        cmd = [
            "verilator", "-Wall", "--cc", "--exe", "--build", "-j", "4",
            "-Irtl_commit/rtl",
            "--Mdir", str(mdir),
            "--top-module", mod,
            "-CFLAGS", f"-I{TB_DIR}",
            *srcs,
            tb,
        ]
        run_cmd(cmd)
        out = run_cmd([str(mdir / f"V{mod}")])
        print(out.strip())

    print("\n[ALL 12 AUXILIARY VERILOG MODULES PASSED WITH -Wall AND 0 ERRORS]")


if __name__ == "__main__":
    main()
