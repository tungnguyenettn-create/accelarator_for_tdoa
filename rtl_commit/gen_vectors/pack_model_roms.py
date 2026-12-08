#!/usr/bin/env python3
"""
Pack small ROM tables and 8-bit APoT weight ROMs in mem/model_full_tokw4/:
  1) packed_csd_64.mem     : 512 x 64b (all 9 linear CSDs + inv_n_lut + inv_scale_csd)
  2) packed_bias_32.mem    : 512 x 32b (all 9 linear biases + dt_thr_q16)
  3) packed_ln_misc_32.mem : 512 x 32b (4 LN {gamma,beta} + rsqrt + log1p + sig)
  4) packed_w_small_16.mem : 1024 x 16b (legacy 16b small weights)
  5) *_8b.mem & packed_w_small_8b.mem : 8-bit lossless APoT compressed weights:
       w8[7]   = sign
       w8[6:3] = term0_code (4'd15 -> en0=0; 0..8 -> en0=1, p0=t0)
       w8[2:0] = term1_code (3'd0 -> en1=0; 3'd1 -> p1=8; 3'd3..7 -> p1=3..7)
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM_DIR = HERE.parent.parent
MEM_DIR = SIM_DIR / "mem" / "model_full_tokw4"


def read_mem_hex(path: Path, expected_depth: int, width_bits: int):
    vals = []
    mask = (1 << width_bits) - 1
    with open(path, "r") as f:
        for line in f:
            s = line.split("//")[0].strip()
            if not s or s.startswith("@"):
                continue
            for tok in s.split():
                vals.append(int(tok, 16) & mask)
    assert len(vals) == expected_depth, (
        f"{path.name}: expected {expected_depth} words, got {len(vals)}"
    )
    return vals


def write_mem_hex(path: Path, words, width_bits: int, header: str):
    hex_chars = width_bits // 4
    with open(path, "w") as f:
        f.write(f"// {header}\n")
        for w in words:
            f.write(f"{w:0{hex_chars}X}\n")


def encode_apot_8b(v16: int) -> int:
    sign = (v16 >> 12) & 1
    en1 = (v16 >> 9) & 1
    en0 = (v16 >> 8) & 1
    p1 = (v16 >> 4) & 0xF
    p0 = v16 & 0xF

    if en0 == 0:
        assert p0 == 0 and en1 == 0, f"Unexpected en0=0 word {hex(v16)}"
        t0 = 15
    else:
        assert 0 <= p0 <= 8, f"p0={p0} out of range 0..8 in {hex(v16)}"
        t0 = p0

    if en1 == 0:
        assert p1 == 0, f"en1=0 with p1={p1} in {hex(v16)}"
        t1 = 0
    else:
        assert p1 in (3, 4, 5, 6, 7, 8), f"Unexpected p1={p1} in {hex(v16)}"
        t1 = 1 if p1 == 8 else p1

    return (sign << 7) | (t0 << 3) | t1


def decode_apot_8b(w8: int) -> int:
    sign = (w8 >> 7) & 1
    t0 = (w8 >> 3) & 0xF
    t1 = w8 & 0x7
    en0 = 0 if ((t0 & 0xC) == 0xC) else 1
    p0 = t0 if en0 else 0
    en1 = 1 if (t1 != 0) else 0
    if t1 == 0:
        p1 = 0
    elif t1 == 1:
        p1 = 8
    else:
        p1 = t1
    return (sign << 12) | (en1 << 9) | (en0 << 8) | (p1 << 4) | p0


def main():
    # 1) Bank 1: packed_csd_64.mem (512 x 64b)
    csd_bank = [0] * 512
    lin_csd_specs = [
        ("tok_csd.mem",            64,   0),
        ("mix_phi_0_csd.mem",      64,  64),
        ("mix_rho_csd.mem",        64, 128),
        ("pos_csd.mem",            64, 192),
        ("dt_in_csd.mem",          64, 256),
        ("temporal_lin_z_csd.mem", 64, 320),
        ("temporal_lin_h_csd.mem", 64, 384),
        ("head_0_csd.mem",         32, 448),
        ("head_3_csd.mem",          3, 480),
        ("inv_n_lut.mem",          16, 483),
        ("inv_scale_csd.mem",       3, 499),
    ]
    for fname, depth, base in lin_csd_specs:
        arr = read_mem_hex(MEM_DIR / fname, depth, 64)
        csd_bank[base : base + depth] = arr
    write_mem_hex(
        MEM_DIR / "packed_csd_64.mem", csd_bank, 64,
        "packed_csd_64.mem | width=64b depth=512 | 9 linear CSDs + inv_n + inv_scale"
    )

    # 2) Bank 2: packed_bias_32.mem (512 x 32b)
    bias_bank = [0] * 512
    lin_bias_specs = [
        ("tok_bias_q11.mem",            64,   0),
        ("mix_phi_0_bias_q11.mem",      64,  64),
        ("mix_rho_bias_q11.mem",        64, 128),
        ("pos_bias_q11.mem",            64, 192),
        ("dt_in_bias_q11.mem",          64, 256),
        ("temporal_lin_z_bias_q11.mem", 64, 320),
        ("temporal_lin_h_bias_q11.mem", 64, 384),
        ("head_0_bias_q11.mem",         32, 448),
        ("head_3_bias_q11.mem",          3, 480),
        ("dt_thr_q16.mem",              14, 483),
    ]
    for fname, depth, base in lin_bias_specs:
        arr = read_mem_hex(MEM_DIR / fname, depth, 32)
        bias_bank[base : base + depth] = arr
    write_mem_hex(
        MEM_DIR / "packed_bias_32.mem", bias_bank, 32,
        "packed_bias_32.mem | width=32b depth=512 | 9 linear biases + dt_thr_q16"
    )

    # 3) Bank 3: packed_ln_misc_32.mem (512 x 32b)
    ln_bank = [0] * 512
    ln_specs = [
        ("ln_norm_s_gamma_q13.mem", "ln_norm_s_beta_q11.mem", 64,   0),
        ("ln_norm_x_gamma_q13.mem", "ln_norm_x_beta_q11.mem", 64,  64),
        ("ln_norm_h_gamma_q13.mem", "ln_norm_h_beta_q11.mem", 64, 128),
        ("ln_head_1_gamma_q13.mem", "ln_head_1_beta_q11.mem", 32, 192),
    ]
    for fg, fb, depth, base in ln_specs:
        g = read_mem_hex(MEM_DIR / fg, depth, 16)
        b = read_mem_hex(MEM_DIR / fb, depth, 16)
        for i in range(depth):
            ln_bank[base + i] = ((g[i] & 0xFFFF) << 16) | (b[i] & 0xFFFF)

    rsqrt = read_mem_hex(MEM_DIR / "rsqrt_q13.mem", 64, 16)
    ln_bank[224 : 224 + 64] = [v & 0xFFFF for v in rsqrt]
    log1p = read_mem_hex(MEM_DIR / "log1p_q13.mem", 16, 16)
    ln_bank[288 : 288 + 16] = [v & 0xFFFF for v in log1p]
    sig = read_mem_hex(MEM_DIR / "sig_q8.mem", 64, 8)
    ln_bank[304 : 304 + 64] = [v & 0xFF for v in sig]
    write_mem_hex(
        MEM_DIR / "packed_ln_misc_32.mem", ln_bank, 32,
        "packed_ln_misc_32.mem | width=32b depth=512 | {gamma,beta} + rsqrt + log1p + sig"
    )

    # 4) Bank 4: packed_w_small_16.mem (1024 x 16b) & packed_w_small_8b.mem (1024 x 8b)
    w_bank_16 = [0] * 1024
    w_bank_8 = [encode_apot_8b(0)] * 1024
    w_small_specs = [
        ("pos_w_main.mem",    384,   0),
        ("dt_in_w_main.mem",   64, 384),
        ("head_3_w_main.mem",  96, 448),
        ("head_0_w_tail.mem",  96, 544),
    ]
    for fname, depth, base in w_small_specs:
        arr = read_mem_hex(MEM_DIR / fname, depth, 16)
        w_bank_16[base : base + depth] = arr
        enc = [encode_apot_8b(v) for v in arr]
        assert [decode_apot_8b(e) for e in enc] == arr
        w_bank_8[base : base + depth] = enc
        dst_small = fname.replace(".mem", "_8b.mem")
        write_mem_hex(
            MEM_DIR / dst_small, enc, 8,
            f"{dst_small} | width=8b depth={depth} | lossless 8b APoT compressed weights from {fname}"
        )

    write_mem_hex(
        MEM_DIR / "packed_w_small_16.mem", w_bank_16, 16,
        "packed_w_small_16.mem | width=16b depth=1024 | pos + dt_in + head3_main + head0_tail"
    )
    write_mem_hex(
        MEM_DIR / "packed_w_small_8b.mem", w_bank_8, 8,
        "packed_w_small_8b.mem | width=8b depth=1024 | lossless 8b compressed small weights"
    )

    # 5) Large weight ROMs -> 8b lossless compressed versions
    large_w_specs = [
        ("tok_w_main.mem",            "tok_w_main_8b.mem",            4800),
        ("mix_phi_0_w_main.mem",      "mix_phi_0_w_main_8b.mem",      4096),
        ("mix_rho_w_main.mem",        "mix_rho_w_main_8b.mem",        8192),
        ("temporal_lin_z_w_main.mem", "temporal_lin_z_w_main_8b.mem", 4096),
        ("temporal_lin_h_w_main.mem", "temporal_lin_h_w_main_8b.mem", 4096),
        ("head_0_w_main.mem",         "head_0_w_main_8b.mem",         2048),
    ]
    total_w = sum(d for _, d, _ in w_small_specs) + sum(d for _, _, d in large_w_specs)
    for src, dst, depth in large_w_specs:
        arr = read_mem_hex(MEM_DIR / src, depth, 16)
        enc = [encode_apot_8b(v) for v in arr]
        assert [decode_apot_8b(e) for e in enc] == arr
        write_mem_hex(
            MEM_DIR / dst, enc, 8,
            f"{dst} | width=8b depth={depth} | lossless 8b APoT compressed weights from {src}"
        )

    assert read_mem_hex(MEM_DIR / "packed_csd_64.mem", 512, 64) == csd_bank
    assert read_mem_hex(MEM_DIR / "packed_bias_32.mem", 512, 32) == bias_bank
    assert read_mem_hex(MEM_DIR / "packed_ln_misc_32.mem", 512, 32) == ln_bank
    assert read_mem_hex(MEM_DIR / "packed_w_small_8b.mem", 1024, 8) == w_bank_8
    print(f"[PASS] Generated 4 packed banks + lossless 8-bit ROMs ({total_w} weights) in {MEM_DIR}")


if __name__ == "__main__":
    main()
