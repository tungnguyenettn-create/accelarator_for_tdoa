"""Generate uniform-distribution CIR + randomized multi-segment stress test suite for g3lite_top."""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RTL_COMMIT_DIR = HERE.parent
SIM_DIR = RTL_COMMIT_DIR.parent
MEM_DIR = SIM_DIR / "mem" / "model_full_tokw4"
GVEC_DIR = SIM_DIR / "mem" / "golden_vectors"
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


def apply_csd(val: int, csd_u64: int) -> int:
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
    return rshift_even(clamp_s(acc, 32), sh - pre)


def dot_apot_u16(x: list[int], w_flat: list[int], row_off: int, n_in: int, max_bits: int) -> int:
    acc = 0
    for j in range(n_in):
        wa = w_flat[row_off + j]
        en0, en1 = (wa >> 8) & 1, (wa >> 9) & 1
        if not en0 and not en1:
            continue
        sign = (wa >> 12) & 1
        p0, p1 = wa & 0xF, (wa >> 4) & 0xF
        xj = -x[j] if sign else x[j]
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


def load_roms() -> dict:
    r = {
        "dt_thr": readmem_list(MEM_DIR / "dt_thr_q16.mem", 32, True),
        "inv_scale": readmem_list(MEM_DIR / "inv_scale_csd.mem", 64, False),
        "spatial": readmem_list(MEM_DIR / "spatial_q11.mem", 16, True),
        "inv_n": readmem_list(MEM_DIR / "inv_n_lut.mem", 64, False),
        "log1p": readmem_list(MEM_DIR / "log1p_q13.mem", 16, True),
        "sig": readmem_list(MEM_DIR / "sig_q8.mem", 8, False),
        "decay": readmem_list(MEM_DIR / "decay_q8.mem", 16, False),
        "rsqrt": readmem_list(MEM_DIR / "rsqrt_q13.mem", 16, True),
        "ln": {},
        "lin": {},
    }
    for k, sn in [("norm_s", "norm_s"), ("norm_x", "norm_x"), ("norm_h", "norm_h"), ("head.1", "head_1")]:
        g = readmem_list(MEM_DIR / f"ln_{sn}_gamma_q13.mem", 16, True)
        b = readmem_list(MEM_DIR / f"ln_{sn}_beta_q11.mem", 16, True)
        r["ln"][k] = {"d": len(g), "sh": 6 if len(g) == 64 else 5, "g": g, "b": b}
    for k, sn in [
        ("tok", "tok"), ("mix.phi.0", "mix_phi_0"), ("mix.rho", "mix_rho"),
        ("pos", "pos"), ("dt_in", "dt_in"), ("lin_z", "temporal_lin_z"),
        ("lin_h", "temporal_lin_h"), ("head.0", "head_0"), ("head.3", "head_3"),
    ]:
        cfg = readmem_list(MEM_DIR / f"{sn}_cfg.mem", 32, True)
        r["lin"][k] = {
            "main_f": cfg[1], "out_f": cfg[2], "w_bits": cfg[3],
            "aq_exp": cfg[4], "aq_signed": cfg[5], "tail_f": cfg[6], "tail_sh": cfg[7],
            "csd": readmem_list(MEM_DIR / f"{sn}_csd.mem", 64, False),
            "bias": readmem_list(MEM_DIR / f"{sn}_bias_q11.mem", 32, True),
            "wm": readmem_list(MEM_DIR / f"{sn}_w_main.mem", 16, False),
            "wt": readmem_list(MEM_DIR / f"{sn}_w_tail.mem", 16, False) if cfg[6] > 0 else [],
        }
    return r


def run_linear(x: list[int], ly: dict, x_tail: list[int] | None = None) -> list[int]:
    mb = 5 if ly["w_bits"] <= 4 else 9
    out = [0] * ly["out_f"]
    for c in range(ly["out_f"]):
        acc = dot_apot_u16(x, ly["wm"], c * ly["main_f"], ly["main_f"], mb)
        if ly["tail_f"] > 0:
            acc_t = dot_apot_u16(x_tail, ly["wt"], c * ly["tail_f"], ly["tail_f"], mb)
            acc = clamp_s((acc << ly["tail_sh"]) + acc_t, 32)
        out[c] = clamp_s(apply_csd(acc, ly["csd"][c]) + ly["bias"][c], 16)
    return out


def run_quant(x: list[int], aq_exp: int, aq_signed: int) -> list[int]:
    sh = 11 + aq_exp
    return [clamp_s(rshift_even(v, sh), 8) if aq_signed else clamp_u(rshift_even(v, sh), 8) for v in x]


def run_ln(x: list[int], ln: dict, rsqrt: list[int]) -> list[int]:
    d, sh_d = ln["d"], ln["sh"]
    mean_q11 = rshift_even(sum(x), sh_d)
    dx = [v - mean_q11 for v in x]
    sq_sum = 0
    for dv in dx:
        dv10 = rshift_even(dv, 1)
        sq_sum += rshift_even(dv10 * dv10, sh_d)
    var_q16 = rshift_even(sq_sum, 4) + 1
    vc = max(4, var_q16)
    two_k = ((vc.bit_length() - 1) - 16) & ~1
    k = two_k >> 1
    m_q16 = (vc << (-two_k)) if two_k < 0 else (vc >> two_k)
    diff = max(0, m_q16 - 65536)
    q_div3 = (diff >> 2) + (diff >> 4) + (diff >> 6) + (diff >> 8) + (diff >> 10) + (diff >> 12)
    idx = min(63, q_div3 >> 10)
    r_q13 = rsqrt[idx]
    inv_std = (r_q13 << (-k)) if k < 0 else (r_q13 >> k)
    return [clamp_s(rshift_even(rshift_even(dx[i] * inv_std, 12) * ln["g"][i], 14) + ln["b"][i], 16) for i in range(d)]


def run_packet_ref(ancs, tdoa, prev_tdoa, dt_q16, reset, h_prev, r) -> tuple[list[int], list[int], list[int]]:
    h_max = [0] * 64
    h_sum = [0] * 64
    for a_i, (anc_idx, cir) in enumerate(ancs):
        pooled = []
        for j in range(75):
            s = cir[2 * j] + cir[2 * j + 1]
            q = s >> 1
            if (s & 1) and (q & 1):
                q += 1
            pooled.append(q)
        tok = run_linear(pooled, r["lin"]["tok"])
        sp_off = anc_idx * 64
        tok_sp = [clamp_s(tok[c] + r["spatial"][sp_off + c], 16) for c in range(64)]
        phi_in = run_quant(tok_sp, r["lin"]["mix.phi.0"]["aq_exp"], r["lin"]["mix.phi.0"]["aq_signed"])
        phi = run_linear(phi_in, r["lin"]["mix.phi.0"])
        phi_relu = [v if v > 0 else 0 for v in phi]
        for c in range(64):
            if a_i == 0 or phi_relu[c] > h_max[c]:
                h_max[c] = phi_relu[c]
            h_sum[c] = clamp_s(h_sum[c] + phi_relu[c], 32)
    inv_n_w = r["inv_n"][max(1, min(15, len(ancs)))]
    h_mean = [clamp_s(apply_csd(h_sum[c], inv_n_w), 16) for c in range(64)]
    rho_in = run_quant(h_max + h_mean, r["lin"]["mix.rho"]["aq_exp"], r["lin"]["mix.rho"]["aq_signed"])
    s_64 = run_ln(run_linear(rho_in, r["lin"]["mix.rho"]), r["ln"]["norm_s"], r["rsqrt"])

    tn = [clamp_s(apply_csd(tdoa[d], r["inv_scale"][d]), 16) for d in range(3)]
    dp = [0, 0, 0] if reset else [max(-8192, min(8192, (tdoa[d] - prev_tdoa[d]) << 3)) for d in range(3)]
    if reset or dt_q16 <= 0:
        bkt = 0
    else:
        bkt = 1
        for thr in r["dt_thr"]:
            if dt_q16 >= thr:
                bkt += 1
            else:
                break
        bkt = min(15, bkt)
    dt_feat = [r["log1p"][bkt]]
    pos = run_linear(tn + dp, r["lin"]["pos"])
    dt_64 = run_linear(dt_feat, r["lin"]["dt_in"])
    x_norm = run_ln([clamp_s(s_64[c] + pos[c] + dt_64[c], 16) for c in range(64)], r["ln"]["norm_x"], r["rsqrt"])

    z_log = run_linear(run_quant(x_norm, r["lin"]["lin_z"]["aq_exp"], r["lin"]["lin_z"]["aq_signed"]), r["lin"]["lin_z"])
    hc = run_linear(run_quant(x_norm, r["lin"]["lin_h"]["aq_exp"], r["lin"]["lin_h"]["aq_signed"]), r["lin"]["lin_h"])
    z_q8 = []
    for c in range(64):
        ds = z_log[c] + 12288
        if ds < 0:
            si = 0
        else:
            q3 = (ds >> 2) + (ds >> 4) + (ds >> 6) + (ds >> 8) + (ds >> 10) + (ds >> 12)
            si = min(63, q3 >> 7)
        z_q8.append(r["sig"][si])
    g_q8 = r["decay"][bkt * 64 : (bkt + 1) * 64]
    h_next = []
    for c in range(64):
        hd = 0 if reset else rshift_even(g_q8[c] * h_prev[c], 8)
        h_next.append(clamp_s(rshift_even((256 - z_q8[c]) * hd + z_q8[c] * hc[c], 8), 16))
    h_norm = run_ln(h_next, r["ln"]["norm_h"], r["rsqrt"])

    h0 = run_linear(run_quant(h_norm, r["lin"]["head.0"]["aq_exp"], r["lin"]["head.0"]["aq_signed"]), r["lin"]["head.0"], tn)
    h2 = [v if v > 0 else 0 for v in run_ln(h0, r["ln"]["head.1"], r["rsqrt"])]
    delta = run_linear(run_quant(h2, r["lin"]["head.3"]["aq_exp"], r["lin"]["head.3"]["aq_signed"]), r["lin"]["head.3"])
    mu = [clamp_s(tdoa[d] + delta[d], 32) for d in range(3)]
    return delta, mu, h_next


def main() -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    r = load_roms()
    rng = random.Random(20261206)

    # 1. Golden vector list for C++ runner
    manifest = json.loads((GVEC_DIR / "manifest.json").read_text())
    with open(VEC_DIR / "golden_list.txt", "w") as fl:
        for row in manifest["samples"]:
            fl.write(f"mem/golden_vectors/{row['mem_file']}\n")

    # 2. Uniform-distribution CIR + randomized multi-segment suite (100 packets)
    N_PKTS = 100
    h_prev = [0] * 64
    prev_tdoa = [0, 0, 0]
    with open(VEC_DIR / "uniform_random_suite.vec", "w") as f:
        f.write(f"{N_PKTS}\n")
        for pid in range(N_PKTS):
            reset = 1 if (pid == 0 or rng.random() < 0.2) else 0
            n_anc = rng.choice([1, 2, 3, 5, 6, 8, 11, 15]) if pid < 20 else rng.randint(1, 15)
            anc_slots = sorted(rng.sample(range(15), n_anc))
            # Half uniform [0..8192] (Q2.13 <= 1.0), half uniform full u16 [0..65535] stress!
            cir_hi = 8192 if (pid % 2 == 0) else 65535
            ancs = [(ai, [rng.randint(0, cir_hi) for _ in range(150)]) for ai in anc_slots]

            # Wide-range uniform coordinates (including |x| > 16m = 32768 to test s32 final add)
            tdoa = [rng.randint(-65536, 65536) for _ in range(3)]
            dt_q16 = 0 if reset else rng.randint(0, 50_000_000)

            delta, mu, h_next = run_packet_ref(ancs, tdoa, prev_tdoa, dt_q16, reset, h_prev, r)

            f.write(f"{reset} {n_anc} {dt_q16} {' '.join(map(str, tdoa))} {' '.join(map(str, prev_tdoa))}\n")
            for ai, cir in ancs:
                f.write(f"{ai} " + " ".join(map(str, cir)) + "\n")
            f.write(" ".join(map(str, delta)) + " " + " ".join(map(str, mu)) + "\n")
            f.write(" ".join(map(str, h_next)) + "\n")

            h_prev = h_next
            prev_tdoa = tdoa

    print(f"[UNIFORM SUITE] Generated {N_PKTS} uniform-CIR random packets + 200 golden list")


if __name__ == "__main__":
    main()
