"""Pure functional .hex parsers for model weights, LUTs, and sensor datasets (NO classes)."""


def parse_s16_hex(tok: str) -> int:
    v = int(tok, 16)
    return v - 0x10000 if (v & 0x8000) else v


def parse_u16_hex(tok: str) -> int:
    return int(tok, 16) & 0xFFFF


def parse_s32_hex(tok: str) -> int:
    v = int(tok, 16)
    return v - 0x100000000 if (v & 0x80000000) else v


def parse_csd(tok: str) -> tuple[int, list[tuple[int, int]]]:
    """Parse 'SH:+p0,-p1,...' into (shift_right, [(sign, shift_left), ...])."""
    sh_hex, rhs = tok.split(":")
    sh = int(sh_hex, 16)
    if rhs == "0":
        return 0, []
    terms = []
    for part in rhs.split(","):
        sgn = 1 if part[0] == "+" else -1
        p = int(part[1:])
        terms.append((sgn, p))
    return sh, terms


def load_model_hex(hex_path: str) -> dict:
    """Load quantized model parameters and LUTs into a plain dict (C struct equivalent)."""
    model = {
        "layers": {},
        "ln": {},
        "dt_thr_q16": [],
        "inv_scale_csd": [],
        "spatial_q11": [],
        "inv_n_lut": [],
        "log1p_q13": [],
        "sig_q8": [],
        "decay_q8": [],
        "rsqrt_q13": [],
    }

    with open(hex_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("//")]

    i = 0
    while i < len(lines):
        parts = lines[i].split()
        tag = parts[0]
        if tag == "DT_THR_Q16":
            model["dt_thr_q16"] = [parse_s32_hex(t) for t in parts[1:]]
        elif tag == "INV_SCALE_CSD":
            model["inv_scale_csd"] = [parse_csd(t) for t in parts[1:]]
        elif tag == "SPATIAL_Q11":
            rows, cols = int(parts[1]), int(parts[2])
            vals = [parse_s16_hex(t) for t in parts[3:]]
            model["spatial_q11"] = [vals[r * cols : (r + 1) * cols] for r in range(rows)]
        elif tag == "INV_N_LUT":
            model["inv_n_lut"] = [parse_csd(t) for t in parts[2:]]
        elif tag == "LOG1P_LUT_Q13":
            model["log1p_q13"] = [parse_s16_hex(t) for t in parts[2:]]
        elif tag == "SIG_LUT_Q8":
            model["sig_q8"] = [parse_u16_hex(t) for t in parts[2:]]
        elif tag == "DECAY_LUT_Q8":
            rows, cols = int(parts[1]), int(parts[2])
            vals = [parse_u16_hex(t) for t in parts[3:]]
            model["decay_q8"] = [vals[r * cols : (r + 1) * cols] for r in range(rows)]
        elif tag == "RSQRT_LUT_Q13":
            model["rsqrt_q13"] = [parse_s16_hex(t) for t in parts[2:]]
        elif tag == "LN":
            ln_name = parts[1]
            d = int(parts[2])
            sep = parts.index("|")
            g_q13 = [parse_s16_hex(t) for t in parts[3:sep]]
            b_q11 = [parse_s16_hex(t) for t in parts[sep + 1:]]
            model["ln"][ln_name] = {
                "d": d,
                "sh_d": 6 if d == 64 else 5,
                "gamma_q13": g_q13,
                "beta_q11": b_q11,
            }
        elif tag == "LINEAR":
            lname = parts[1]
            in_f, out_f, w_bits = int(parts[2]), int(parts[3]), int(parts[4])
            aq_type, aq_exp, aq_signed = parts[5], int(parts[6]), int(parts[7])
            tail_dims, tail_shift = int(parts[8]), int(parts[9])

            csd_list = [parse_csd(t) for t in lines[i + 1].split()[1:]]
            bias_q11 = [parse_s32_hex(t) for t in lines[i + 2].split()[1:]]
            w_flat = [parse_s16_hex(t) for t in lines[i + 3].split()[1:]]

            main_f = in_f - tail_dims
            w_main = []
            w_tail = []
            for c in range(out_f):
                row = w_flat[c * in_f : (c + 1) * in_f]
                w_main.append(row[:main_f])
                if tail_dims > 0:
                    w_tail.append(row[main_f:])

            model["layers"][lname] = {
                "name": lname,
                "in_f": in_f,
                "main_f": main_f,
                "out_f": out_f,
                "w_bits": w_bits,
                "aq_type": aq_type,
                "aq_exp": aq_exp,
                "aq_signed": aq_signed,
                "tail_dims": tail_dims,
                "tail_shift": tail_shift,
                "csd": csd_list,
                "bias_q11": bias_q11,
                "w_main": w_main,
                "w_tail": w_tail,
            }
            i += 3
        i += 1

    return model


def load_hex_dataset(cir_path: str, pkt_path: str, fold_filter: int | None = None):
    """Load compressed active-anchor CIR .hex and packet telemetry .hex."""
    pkts = []
    with open(pkt_path, "r") as fp:
        for ln in fp:
            if not ln.strip() or ln.startswith("//"):
                continue
            p = ln.split()
            fold_id = parse_s16_hex(p[1])
            seg_id = int(p[2], 16)
            dt_q16 = parse_s32_hex(p[3])
            tdoa_q11 = [parse_s32_hex(p[4]), parse_s32_hex(p[5]), parse_s32_hex(p[6])]
            gt_q11 = [parse_s32_hex(p[7]), parse_s32_hex(p[8]), parse_s32_hex(p[9])]
            pkts.append((fold_id, seg_id, dt_q16, tdoa_q11, gt_q11))

    cirs = [None] * len(pkts)
    with open(cir_path, "r") as fc:
        for ln in fc:
            if not ln.strip() or ln.startswith("//"):
                continue
            p = ln.split()
            pid = int(p[0], 16)
            if fold_filter is not None and pkts[pid][0] != fold_filter:
                continue
            anc_list = []
            for tok in p[2:]:
                ah, hrow = tok.split(":")
                anc = int(ah, 16)
                arr = [int(hrow[4 * j : 4 * j + 4], 16) for j in range(150)]
                anc_list.append((anc, arr))
            cirs[pid] = anc_list

    return pkts, cirs


def isqrt_int64(n: int) -> int:
    """Exact integer square root (Newton method) for scoring."""
    if n <= 0:
        return 0
    x = n
    y = (x + 1) >> 1
    while y < x:
        x = y
        y = (x + n // x) >> 1
    return x
