"""Generate deterministic test vectors (corner cases + real .mem layer vectors) for Verilator C++ testbenches."""

import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RTL_COMMIT_DIR = HERE.parent
SIM_DIR = RTL_COMMIT_DIR.parent
MEM_DIR = SIM_DIR / "mem" / "model_full_tokw4"
GVEC_PATH = SIM_DIR / "mem" / "golden_vectors" / "s100_racks2_p00026.mem"
VEC_DIR = RTL_COMMIT_DIR / "vectors"


def wire_u(x: int, bits: int) -> int:
    return x & ((1 << bits) - 1)


def wire_s(x: int, bits: int) -> int:
    m = x & ((1 << bits) - 1)
    return (m - (1 << bits)) if (m & (1 << (bits - 1))) else m


def clamp_s(x: int, bits: int) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return lo if x < lo else (hi if x > hi else x)


def clamp_u(x: int, bits: int) -> int:
    hi = (1 << bits) - 1
    return 0 if x < 0 else (hi if x > hi else x)


def rshift_even(v: int, sh: int) -> int:
    if sh == 0:
        return clamp_s(v, 32)
    if sh < 0:
        return clamp_s(v << (-sh), 32)
    half = 1 << (sh - 1)
    mask = (1 << sh) - 1
    rem = v & mask
    q = v >> sh
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return clamp_s(q, 32)


def apply_csd_u64(val: int, csd_u64: int) -> int:
    sh = (csd_u64 >> 56) & 0xFF
    n_terms = (csd_u64 >> 48) & 0xFF
    if n_terms == 0 or val == 0:
        return 0
    terms = []
    max_p = 0
    for t in range(n_terms):
        tb = (csd_u64 >> (8 * t)) & 0xFF
        sgn_neg = (tb >> 4) & 1
        p = tb & 0xF
        terms.append((sgn_neg, p))
        if p > max_p:
            max_p = p
    abs_val = -val if val < 0 else val
    pre = max(0, abs_val.bit_length() + max_p - 30)
    v = rshift_even(val, pre) if pre > 0 else val
    acc = 0
    for sgn_neg, p in terms:
        term = v << p
        acc += (-term if sgn_neg else term)
    acc = clamp_s(acc, 32)
    return rshift_even(acc, sh - pre)


def dot_apot_row_u8(x: list[int], w_apot: list[int], max_bits: int) -> int:
    acc = 0
    for xi, wa in zip(x, w_apot):
        t0 = (wa >> 3) & 0xF
        t1 = wa & 0x7
        en0 = 0 if ((t0 & 0xC) == 0xC) else 1
        en1 = 1 if (t1 != 0) else 0
        if not en0 and not en1:
            continue
        sign = (wa >> 7) & 1
        p0 = t0
        p1 = 8 if (t1 == 1) else t1
        xj = -xi if sign else xi
        if en0 and p0 < max_bits:
            acc += xj << p0
        if en1 and p1 < max_bits:
            acc += xj << p1
    return clamp_s(acc, 32)


def readmem_list(path: Path, bits: int, signed: bool) -> list[int]:
    out = []
    for raw in path.read_text().splitlines():
        idx = raw.find("//")
        s = (raw[:idx] if idx != -1 else raw).strip()
        if not s:
            continue
        for tok in s.split():
            v = int(tok, 16)
            out.append(wire_s(v, bits) if signed else wire_u(v, bits))
    return out


def read_gvec(path: Path) -> list[int]:
    ram = [0] * 9472
    addr = 0
    for raw in path.read_text().splitlines():
        idx = raw.find("//")
        s = (raw[:idx] if idx != -1 else raw).strip()
        if not s:
            continue
        for tok in s.split():
            if tok.startswith("@"):
                addr = int(tok[1:], 16)
            else:
                ram[addr] = wire_u(int(tok, 16), 32)
                addr += 1
    return ram


def main() -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(12345)

    # 1. clamp_i16.vec
    c16_vals = [-2**32, -32769, -32768, -1, 0, 1, 32767, 32768, 2**32 - 1]
    c16_vals += [rng.randint(-100000, 100000) for _ in range(200)]
    with open(VEC_DIR / "clamp_i16.vec", "w") as f:
        for v in c16_vals:
            f.write(f"{v} {clamp_s(v, 16)}\n")

    # 2. clamp_i32.vec
    c32_vals = [-(1 << 47), -(1 << 31) - 1, -(1 << 31), -1, 0, 1, (1 << 31) - 1, 1 << 31, (1 << 47) - 1]
    c32_vals += [rng.randint(-(1 << 40), (1 << 40) - 1) for _ in range(200)]
    with open(VEC_DIR / "clamp_i32.vec", "w") as f:
        for v in c32_vals:
            f.write(f"{v} {clamp_s(v, 32)}\n")

    # 3. rshift_even.vec
    rs_cases = [
        (0, 0), (123, 0), (-123, 0),
        (3, 1), (5, 1), (-3, 1), (-5, 1),
        (6, 2), (10, 2), (-6, 2), (-10, 2),
        (100, -2), (-100, -2), (1 << 30, -2), (-(1 << 30), -2),
        ((1 << 39) - 1, 12), (-(1 << 39), 12),
        (2147483647, 1), (-2147483648, 1),
    ]
    for _ in range(300):
        sh = rng.randint(-10, 24)
        v = rng.randint(-(1 << 30), (1 << 30) - 1) if sh < 0 else rng.randint(-(1 << 45), (1 << 45) - 1)
        rs_cases.append((v, sh))
    with open(VEC_DIR / "rshift_even.vec", "w") as f:
        for v, sh in rs_cases:
            f.write(f"{v} {sh} {rshift_even(v, sh)}\n")

    # 4. apply_csd_i32.vec (using real CSD ROM words + edge values)
    csd_pool = (
        readmem_list(MEM_DIR / "inv_scale_csd.mem", 64, False)
        + readmem_list(MEM_DIR / "inv_n_lut.mem", 64, False)
        + readmem_list(MEM_DIR / "tok_csd.mem", 64, False)
        + readmem_list(MEM_DIR / "head_0_csd.mem", 64, False)
    )
    csd_vals = [0, 1, -1, 100000, -100000, 1 << 26, -(1 << 26), 2147483647, -2147483648]
    csd_vals += [rng.randint(-(1 << 30), (1 << 30) - 1) for _ in range(25)]
    with open(VEC_DIR / "apply_csd_i32.vec", "w") as f:
        for cw in csd_pool:
            for _ in range(3):
                v = rng.choice(csd_vals)
                f.write(f"{v} {cw:016X} {apply_csd_u64(v, cw)}\n")
        # Explicit corner test on inv_scale_csd[0] & inv_n_lut[0]
        for v in csd_vals[:9]:
            f.write(f"{v} {csd_pool[0]:016X} {apply_csd_u64(v, csd_pool[0])}\n")
            f.write(f"{v} {csd_pool[3]:016X} {apply_csd_u64(v, csd_pool[3])}\n")

    # 5. dot_apot_row.vec (synthetic W4/W8 + real rows from tok & head.0, 8-bit compressed)
    tok_w = readmem_list(MEM_DIR / "tok_w_main_8b.mem", 8, False)
    h0_wm = readmem_list(MEM_DIR / "head_0_w_main_8b.mem", 8, False)
    gv = read_gvec(GVEC_PATH)
    pooled_anc0 = [wire_u(gv[0x0700 + 0x097 + i], 16) for i in range(75)]
    head0_in = [wire_s(gv[0x0570 + i], 16) for i in range(64)]

    dot_cases = [
        # (n_in, max_bits, x_list, w_list_8b)
        # +24=(2^4+2^3)->0x1C | -12=-(2^3+2^2)->0x93 | 0->0x78 | +384=(2^8+2^7)->0x39
        (4, 5, [10, 5, 999, 2], [0x1C, 0x93, 0x78, 0x39]),
        (4, 9, [10, 5, 999, 2], [0x1C, 0x93, 0x78, 0x39]),
        (75, 5, pooled_anc0, tok_w[0:75]),
        (75, 5, pooled_anc0, tok_w[17*75:18*75]),
        (64, 9, head0_in, h0_wm[0:64]),
        (64, 9, head0_in, h0_wm[15*64:16*64]),
    ]
    with open(VEC_DIR / "dot_apot_row.vec", "w") as f:
        f.write(f"{len(dot_cases)}\n")
        for n_in, mb, xs, ws in dot_cases:
            exp = dot_apot_row_u8(xs, ws, mb)
            f.write(f"{n_in} {mb} {exp}\n")
            f.write(" ".join(str(x) for x in xs) + "\n")
            f.write(" ".join(f"{w:02X}" for w in ws) + "\n")

    # 6. quant_lsq8_vec.vec (golden E4, E10, S9, S11, S17, S21)
    q_cases = [
        (64, -6, 1, [wire_s(gv[0x0700 + 0x122 + i], 16) for i in range(64)], [wire_s(gv[0x0700 + 0x162 + i], 16) for i in range(64)]),
        (128, -6, 0, [wire_s(gv[0x0060 + i], 16) for i in range(64)] + [wire_s(gv[0x00E0 + i], 16) for i in range(64)], [wire_u(gv[0x0120 + i], 16) for i in range(128)]),
        (64, -4, 1, [wire_s(gv[0x02F0 + i], 16) for i in range(64)], [wire_s(gv[0x0330 + i], 16) for i in range(64)]),
        (64, -5, 1, [wire_s(gv[0x02F0 + i], 16) for i in range(64)], [wire_s(gv[0x03B0 + i], 16) for i in range(64)]),
        (32, -5, 0, [wire_s(gv[0x05F0 + i], 16) for i in range(32)], [wire_u(gv[0x0610 + i], 16) for i in range(32)]),
    ]
    with open(VEC_DIR / "quant_lsq8_vec.vec", "w") as f:
        f.write(f"{len(q_cases)}\n")
        for n_in, aq_exp, aq_sgn, xs, ys in q_cases:
            f.write(f"{n_in} {aq_exp} {aq_sgn}\n")
            f.write(" ".join(str(v) for v in xs) + "\n")
            f.write(" ".join(str(v) for v in ys) + "\n")

    # 7. relu_vec.vec (golden E6 & S20 + boundary)
    relu_cases = [
        (5, [-32768, -1, 0, 1, 32767], [0, 0, 0, 1, 32767]),
        (32, [wire_s(gv[0x05D0 + i], 16) for i in range(32)], [wire_s(gv[0x05F0 + i], 16) for i in range(32)]),
    ]
    with open(VEC_DIR / "relu_vec.vec", "w") as f:
        f.write(f"{len(relu_cases)}\n")
        for n, xs, ys in relu_cases:
            f.write(f"{n}\n")
            f.write(" ".join(str(v) for v in xs) + "\n")
            f.write(" ".join(str(v) for v in ys) + "\n")

    # 8. linear_apot_vec.vec (all 8 standard Linear layers from real golden vector)
    linear_specs = [
        ("tok",           "tok",            [wire_u(gv[0x0700 + 0x097 + i], 16) for i in range(75)],  [wire_s(gv[0x0700 + 0x0E2 + i], 16) for i in range(64)]),
        ("mix_rho",       "mix_rho",        [wire_u(gv[0x0120 + i], 16) for i in range(128)],          [wire_s(gv[0x01A0 + i], 16) for i in range(64)]),
        ("pos",           "pos",            [wire_s(gv[0x0220 + i], 16) for i in range(3)] + [wire_s(gv[0x0224 + i], 16) for i in range(3)], [wire_s(gv[0x0230 + i], 16) for i in range(64)]),
        ("dt_in",         "dt_in",          [wire_s(gv[0x0229], 16)],                                  [wire_s(gv[0x0270 + i], 16) for i in range(64)]),
        ("temporal_lin_z","temporal_lin_z", [wire_s(gv[0x0330 + i], 16) for i in range(64)],           [wire_s(gv[0x0370 + i], 16) for i in range(64)]),
        ("temporal_lin_h","temporal_lin_h", [wire_s(gv[0x03B0 + i], 16) for i in range(64)],           [wire_s(gv[0x03F0 + i], 16) for i in range(64)]),
        ("head_3",        "head_3",         [wire_u(gv[0x0610 + i], 16) for i in range(32)],           [wire_s(gv[0x0630 + i], 16) for i in range(3)]),
    ]
    with open(VEC_DIR / "linear_apot_vec.vec", "w") as f:
        f.write(f"{len(linear_specs)}\n")
        for name, sn, xs, ys in linear_specs:
            cfg = readmem_list(MEM_DIR / f"{sn}_cfg.mem", 32, True)
            in_f, _, out_f, w_bits = cfg[0], cfg[1], cfg[2], cfg[3]
            assert len(xs) == in_f and len(ys) == out_f
            f.write(f"{name} {sn} {in_f} {out_f} {w_bits}\n")
            f.write(" ".join(str(v) for v in xs) + "\n")
            f.write(" ".join(str(v) for v in ys) + "\n")

    # 9. linear_apot_with_tail_vec.vec (head.0: 64 s8 + 3 s16 Q2.13 -> 32 s16)
    cfg_h0 = readmem_list(MEM_DIR / "head_0_cfg.mem", 32, True)
    xm_h0 = [wire_s(gv[0x0570 + i], 16) for i in range(64)]
    xt_h0 = [wire_s(gv[0x0220 + i], 16) for i in range(3)]
    y_h0 = [wire_s(gv[0x05B0 + i], 16) for i in range(32)]
    with open(VEC_DIR / "linear_apot_with_tail_vec.vec", "w") as f:
        f.write(f"head_0 {cfg_h0[1]} {cfg_h0[6]} {cfg_h0[7]} {cfg_h0[2]} {cfg_h0[3]}\n")
        f.write(" ".join(str(v) for v in xm_h0) + "\n")
        f.write(" ".join(str(v) for v in xt_h0) + "\n")
        f.write(" ".join(str(v) for v in y_h0) + "\n")

    # 10. layernorm_int_vec.vec (all 4 real LayerNorms: norm_s, norm_x, norm_h, head_1)
    ln_specs = [
        ("norm_s", 64, 6, [wire_s(gv[0x01A0 + i], 16) for i in range(64)], [wire_s(gv[0x01E0 + i], 16) for i in range(64)]),
        ("norm_x", 64, 6, [wire_s(gv[0x02B0 + i], 16) for i in range(64)], [wire_s(gv[0x02F0 + i], 16) for i in range(64)]),
        ("norm_h", 64, 6, [wire_s(gv[0x04F0 + i], 16) for i in range(64)], [wire_s(gv[0x0530 + i], 16) for i in range(64)]),
        ("head_1", 32, 5, [wire_s(gv[0x05B0 + i], 16) for i in range(32)], [wire_s(gv[0x05D0 + i], 16) for i in range(32)]),
    ]
    with open(VEC_DIR / "layernorm_int_vec.vec", "w") as f:
        f.write(f"{len(ln_specs)}\n")
        for sn, d, sh_d, xs, ys in ln_specs:
            f.write(f"{sn} {d} {sh_d}\n")
            f.write(" ".join(str(v) for v in xs) + "\n")
            f.write(" ".join(str(v) for v in ys) + "\n")

    print(f"[VEC GEN] Generated all 10 RTL test vector files in {VEC_DIR}")


if __name__ == "__main__":
    main()
