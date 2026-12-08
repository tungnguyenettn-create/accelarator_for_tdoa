"""Convert all custom .hex files in sim_py/ into Verilog $readmemh-compatible .mem files.

Outputs inside sim_py/mem/:
  1. Model ROM directories (mem/model_<variant>/):
       Each table / layer weight / bias / CSD / config is written as its own
       uniform-width .mem file (1 word per line, pure uppercase hex, optional // header)
       ready for Verilog `$readmemh("...", rom_array)`.
  2. Dataset stream memories (mem/racks{1,2}_{pkt,cir,cir_idx}.mem):
       - *_pkt.mem     : 10 x 32-bit words per packet (8 hex digits/line)
       - *_cir.mem     : sequential 16-bit words [pid_lo, avail_mask, n_anc, (anc_idx, 150x u16)...]
       - *_cir_idx.mem : N x 32-bit word start-offset into *_cir.mem
  3. Golden vector memories (mem/golden_vectors/sXXX_*.mem):
       Uniform 32-bit word memory map with @HEX_ADDR directives so a single
       Verilog `$readmemh("...", gvec_mem)` loads inputs + all 35 golden stages.
  4. MEMORY_MAP.md documenting every file's bit-width, depth, and Verilog declaration.
"""

from pathlib import Path
import json


def parse_s16_hex(tok: str) -> int:
    v = int(tok, 16)
    return v - 0x10000 if (v & 0x8000) else v


def parse_u16_hex(tok: str) -> int:
    return int(tok, 16) & 0xFFFF


def parse_s32_hex(tok: str) -> int:
    v = int(tok, 16)
    return v - 0x100000000 if (v & 0x80000000) else v


def parse_csd(tok: str) -> tuple[int, list[tuple[int, int]]]:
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


def pack_csd_u64(sh: int, terms: list[tuple[int, int]]) -> int:
    """Pack CSD constant into 64-bit word:
      [63:56] sh (u8)
      [55:48] n_terms (u8, 0..6)
      [47:40] term5, [39:32] term4, ..., [7:0] term0
      Each term byte: {3'b0, sgn_neg[0], p[3:0]} where sgn_neg=1 for '-', 0 for '+'.
    """
    assert 0 <= sh <= 255
    assert 0 <= len(terms) <= 6
    word = ((sh & 0xFF) << 56) | ((len(terms) & 0xFF) << 48)
    for idx, (sgn, p) in enumerate(terms):
        assert 0 <= p <= 15
        sgn_neg = 1 if sgn < 0 else 0
        tb = ((sgn_neg & 1) << 4) | (p & 0xF)
        word |= (tb & 0xFF) << (8 * idx)
    return word


def pack_apot_2term_u16(w: int) -> int:
    """Pack APoT weight (max 2 power-of-2 terms) into 16-bit word for 2-shifter + 2-adder RTL:
      [15:13] = 3'b000
      [12]    = sign (1 bit: 0 = +, 1 = -)
      [11:10] = 2'b00
      [9]     = en1  (1 bit: enable shifter 1)
      [8]     = en0  (1 bit: enable shifter 0)
      [7:4]   = p1   (4 bits: 0..8, shift left << p1)
      [3:0]   = p0   (4 bits: 0..8, shift left << p0)
    Example: w=0 -> 0x0000, w=-12 = -(2^3+2^2) -> 0x1332, w=+384 = +(2^8+2^7) -> 0x0387.
    """
    if w == 0:
        return 0
    sign = 1 if w < 0 else 0
    mag = -w if w < 0 else w
    shifts = [b for b in range(10) if (mag >> b) & 1]
    assert 1 <= len(shifts) <= 2 and shifts[-1] <= 8, f"Weight {w} violates 2-term APoT (shifts={shifts})"
    en0 = 1
    p0 = shifts[0]
    en1 = 1 if len(shifts) == 2 else 0
    p1 = shifts[1] if len(shifts) == 2 else 0
    word = (sign << 12) | (en1 << 9) | (en0 << 8) | ((p1 & 0xF) << 4) | (p0 & 0xF)
    recon = ((1 << p0) if en0 else 0) + ((1 << p1) if en1 else 0)
    if sign:
        recon = -recon
    assert recon == w
    return word


def fmt_w(val: int, bits: int) -> str:
    mask = (1 << bits) - 1
    hex_digits = bits // 4
    return f"{val & mask:0{hex_digits}X}"


def write_mem_file(path: Path, words: list[int], bits: int, header_comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = (1 << bits) - 1
    hex_digits = bits // 4
    with open(path, "w") as f:
        f.write(f"// {header_comment}\n")
        for w in words:
            f.write(f"{w & mask:0{hex_digits}X}\n")


def sanitize_name(name: str) -> str:
    return name.replace(".", "_")


def load_model_hex_raw(hex_path: Path) -> dict:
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
    lines = [ln.strip() for ln in hex_path.read_text().splitlines() if ln.strip() and not ln.startswith("//")]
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
            b_q11 = [parse_s16_hex(t) for t in parts[sep + 1 :]]
            model["ln"][ln_name] = {"d": d, "gamma_q13": g_q13, "beta_q11": b_q11}
        elif tag == "LINEAR":
            lname = parts[1]
            in_f, out_f, w_bits = int(parts[2]), int(parts[3]), int(parts[4])
            aq_type, aq_exp, aq_signed = parts[5], int(parts[6]), int(parts[7])
            tail_dims, tail_shift = int(parts[8]), int(parts[9])
            csd_list = [parse_csd(t) for t in lines[i + 1].split()[1:]]
            bias_q11 = [parse_s32_hex(t) for t in lines[i + 2].split()[1:]]
            w_flat = [parse_s16_hex(t) for t in lines[i + 3].split()[1:]]
            main_f = in_f - tail_dims
            w_main, w_tail = [], []
            for c in range(out_f):
                row = w_flat[c * in_f : (c + 1) * in_f]
                w_main.extend(row[:main_f])
                if tail_dims > 0:
                    w_tail.extend(row[main_f:])
            model["layers"][lname] = {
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


def convert_model_hex(hex_path: Path, out_dir: Path) -> list[tuple[str, int, int, str]]:
    """Convert one model_*.hex file into per-ROM .mem files. Returns manifest entries."""
    m = load_model_hex_raw(hex_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []

    def emit(fname: str, words: list[int], bits: int, desc: str):
        write_mem_file(out_dir / fname, words, bits, f"{fname} | width={bits}b depth={len(words)} | {desc}")
        entries.append((fname, bits, len(words), desc))

    emit("dt_thr_q16.mem", m["dt_thr_q16"], 32, "s32 Q16.16 dt thresholds (14 entries)")
    emit("inv_scale_csd.mem", [pack_csd_u64(s, t) for s, t in m["inv_scale_csd"]], 64, "u64 packed CSD for 3D coord inv_scale")
    emit("spatial_q11.mem", [x for row in m["spatial_q11"] for x in row], 16, "s16 Q4.11 spatial embedding [15 x 64], addr=anc_idx*64+c")
    emit("inv_n_lut.mem", [pack_csd_u64(s, t) for s, t in m["inv_n_lut"]], 64, "u64 packed CSD for 1/n_anc [0..15]")
    emit("log1p_q13.mem", m["log1p_q13"], 16, "s16 Q2.13 log1p(dt/dt0) LUT [0..15]")
    emit("sig_q8.mem", m["sig_q8"], 8, "u8 Q0.8 sigmoid LUT [0..63], values 1..255")
    emit("decay_q8.mem", [x for row in m["decay_q8"] for x in row], 16, "u16 Q0.8 decay LUT [16 x 64], values 0..256, addr=bucket*64+c")
    emit("rsqrt_q13.mem", m["rsqrt_q13"], 16, "s16 Q2.13 rsqrt LUT [0..63]")

    for ln_name, ln in m["ln"].items():
        sn = sanitize_name(ln_name)
        emit(f"ln_{sn}_gamma_q13.mem", ln["gamma_q13"], 16, f"s16 Q2.13 LayerNorm {ln_name} gamma (D={ln['d']})")
        emit(f"ln_{sn}_beta_q11.mem", ln["beta_q11"], 16, f"s16 Q4.11 LayerNorm {ln_name} beta (D={ln['d']})")

    for lname, ly in m["layers"].items():
        sn = sanitize_name(lname)
        aq_code = 1 if ly["aq_type"] == "LSQ8" else 0
        cfg = [
            ly["in_f"],
            ly["main_f"],
            ly["out_f"],
            ly["w_bits"],
            ly["aq_exp"],
            ly["aq_signed"],
            ly["tail_dims"],
            ly["tail_shift"],
            aq_code,
        ]
        emit(
            f"{sn}_cfg.mem",
            cfg,
            32,
            f"s32 config for {lname}: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8]",
        )
        emit(
            f"{sn}_csd.mem",
            [pack_csd_u64(s, t) for s, t in ly["csd"]],
            64,
            f"u64 packed CSD scales for {lname} ({ly['out_f']} rows)",
        )
        emit(
            f"{sn}_bias_q11.mem",
            ly["bias_q11"],
            32,
            f"s32 Q4.11 bias for {lname} ({ly['out_f']} rows)",
        )
        emit(
            f"{sn}_w_main.mem",
            [pack_apot_2term_u16(w) for w in ly["w_main"]],
            16,
            f"u16 APoT 2-term W{ly['w_bits']} main weights for {lname} [{ly['out_f']} x {ly['main_f']}]",
        )
        if ly["tail_dims"] > 0:
            emit(
                f"{sn}_w_tail.mem",
                [pack_apot_2term_u16(w) for w in ly["w_tail"]],
                16,
                f"u16 APoT 2-term W{ly['w_bits']} tail weights for {lname} [{ly['out_f']} x {ly['tail_dims']}]",
            )
    return entries


def convert_dataset_hex(pkt_hex: Path, cir_hex: Path, out_dir: Path, prefix: str) -> dict:
    """Convert *_pkt.hex and *_cir.hex into Verilog $readmemh-compatible .mem files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pkt_out = out_dir / f"{prefix}_pkt.mem"
    cir_out = out_dir / f"{prefix}_cir.mem"
    idx_out = out_dir / f"{prefix}_cir_idx.mem"

    n_pkts = 0
    with open(pkt_hex, "r") as fp, open(pkt_out, "w") as fo:
        fo.write(f"// {prefix}_pkt.mem | width=32b | 10 words/pkt: [avail_mask_u32, fold_s32, seg_u32, dt_q16_s32, tdoa_x,y,z_s32, gt_x,y,z_s32]\n")
        for ln in fp:
            s = ln.strip()
            if not s or s.startswith("//"):
                continue
            p = s.split()
            avail_u32 = parse_u16_hex(p[0])
            fold_s32 = parse_s16_hex(p[1])
            seg_u32 = int(p[2], 16) & 0xFFFFFFFF
            dt_s32 = parse_s32_hex(p[3])
            tdoa = [parse_s32_hex(p[4]), parse_s32_hex(p[5]), parse_s32_hex(p[6])]
            gt = [parse_s32_hex(p[7]), parse_s32_hex(p[8]), parse_s32_hex(p[9])]
            words = [avail_u32, fold_s32, seg_u32, dt_s32, *tdoa, *gt]
            for w in words:
                fo.write(f"{w & 0xFFFFFFFF:08X}\n")
            n_pkts += 1

    total_cir_words = 0
    with open(cir_hex, "r") as fc, open(cir_out, "w") as fo_c, open(idx_out, "w") as fo_i:
        fo_c.write(f"// {prefix}_cir.mem | width=16b | per pkt: [pid_lo, avail_mask, n_anc, (anc_idx, 150x u16_q13)...]\n")
        fo_i.write(f"// {prefix}_cir_idx.mem | width=32b depth={n_pkts} | word offset of each pid in {prefix}_cir.mem\n")
        for ln in fc:
            s = ln.strip()
            if not s or s.startswith("//"):
                continue
            p = s.split()
            pid = int(p[0], 16)
            avail = int(p[1], 16) & 0xFFFF
            anc_tokens = p[2:]
            n_anc = len(anc_tokens)

            fo_i.write(f"{total_cir_words & 0xFFFFFFFF:08X}\n")
            fo_c.write(f"{pid & 0xFFFF:04X}\n")
            fo_c.write(f"{avail:04X}\n")
            fo_c.write(f"{n_anc & 0xFFFF:04X}\n")
            total_cir_words += 3

            for tok in anc_tokens:
                ah, hrow = tok.split(":")
                anc = int(ah, 16) & 0xFFFF
                fo_c.write(f"{anc:04X}\n")
                for j in range(150):
                    fo_c.write(hrow[4 * j : 4 * j + 4].upper() + "\n")
                total_cir_words += 151

    return {"n_pkts": n_pkts, "cir_words": total_cir_words}


# Fixed 32-bit address map for golden vector .mem files (max addr < 0x2500 = 9472 words)
GOLDEN_ADDR_MAP = [
    (0x0010, "TDOA_Q11", 3, "s32"),
    (0x0014, "PREV_TDOA_Q11", 3, "s32"),
    (0x0018, "GT_Q11", 3, "s32"),
    (0x0020, "H_PREV_Q11", 64, "s16"),
    (0x0060, "H_MAX_Q11", 64, "s16"),
    (0x00A0, "H_SUM_Q32", 64, "s32"),
    (0x00E0, "H_MEAN_Q11", 64, "s16"),
    (0x0120, "RHO_IN_A8", 128, "u16"),
    (0x01A0, "RHO_Q11", 64, "s16"),
    (0x01E0, "S_Q11", 64, "s16"),
    (0x0220, "TN_Q13", 3, "s16"),
    (0x0224, "DP_Q13", 3, "s16"),
    (0x0228, "DT_BUCKET", 1, "hex"),
    (0x0229, "DT_FEAT_Q13", 1, "s16"),
    (0x0230, "POS_Q11", 64, "s16"),
    (0x0270, "DT_Q11", 64, "s16"),
    (0x02B0, "X_SUM_Q11", 64, "s16"),
    (0x02F0, "X_NORM_Q11", 64, "s16"),
    (0x0330, "LIN_Z_IN_A8", 64, "s16"),
    (0x0370, "Z_LOGITS_Q11", 64, "s16"),
    (0x03B0, "LIN_H_IN_A8", 64, "s16"),
    (0x03F0, "HC_Q11", 64, "s16"),
    (0x0430, "Z_Q8", 64, "u16"),
    (0x0470, "G_Q8", 64, "u16"),
    (0x04B0, "H_DEC_Q11", 64, "s16"),
    (0x04F0, "H_NEXT_Q11", 64, "s16"),
    (0x0530, "H_NORM_Q11", 64, "s16"),
    (0x0570, "HEAD0_IN_A8", 64, "s16"),
    (0x05B0, "HEAD0_Q11", 32, "s16"),
    (0x05D0, "HEAD1_LN_Q11", 32, "s16"),
    (0x05F0, "HEAD2_RELU_Q11", 32, "s16"),
    (0x0610, "HEAD3_IN_A8", 32, "u16"),
    (0x0630, "DELTA_Q11", 3, "s16"),
    (0x0634, "MU_Q11", 3, "s32"),
]

GOLDEN_ANCHOR_BASE = 0x0700
GOLDEN_ANCHOR_STRIDE = 0x0200
GOLDEN_ANCHOR_FIELDS = [
    (0x000, "ANC_IDX", 1, "hex"),
    (0x001, "ANC_CIR_Q13", 150, "u16"),
    (0x097, "ANC_POOLED_Q13", 75, "u16"),
    (0x0E2, "ANC_TOK_Q11", 64, "s16"),
    (0x122, "ANC_TOK_SP_Q11", 64, "s16"),
    (0x162, "ANC_PHI_IN_A8", 64, "s16"),
    (0x1A2, "ANC_PHI_RELU_Q11", 64, "s16"),
]


def convert_golden_hex(hex_path: Path, mem_path: Path) -> None:
    lines = [ln.strip() for ln in hex_path.read_text().splitlines() if ln.strip() and not ln.startswith("//")]
    fields = {}
    anchors = []
    cur_anc = None
    for ln in lines:
        parts = ln.split()
        tag = parts[0]
        if tag == "META":
            ds_id = 0 if parts[1] == "racks1" else 1
            fields["META"] = [
                ds_id,
                int(parts[2]),
                int(parts[3]),
                int(parts[4]),
                int(parts[5]),
                parse_s32_hex(parts[6]),
            ]
        elif tag == "ANC_IDX":
            cur_anc = {"ANC_IDX": [int(parts[1], 16)]}
            anchors.append(cur_anc)
        elif tag.startswith("ANC_"):
            if tag in ("ANC_CIR_Q13", "ANC_POOLED_Q13"):
                cur_anc[tag] = [parse_u16_hex(t) for t in parts[1:]]
            else:
                cur_anc[tag] = [parse_s16_hex(t) for t in parts[1:]]
        elif tag in ("TDOA_Q11", "PREV_TDOA_Q11", "H_SUM_Q32", "MU_Q11", "GT_Q11"):
            fields[tag] = [parse_s32_hex(t) for t in parts[1:]]
        elif tag in ("RHO_IN_A8", "Z_Q8", "G_Q8", "HEAD3_IN_A8"):
            fields[tag] = [parse_u16_hex(t) for t in parts[1:]]
        elif tag == "DT_BUCKET":
            fields[tag] = [int(parts[1], 16)]
        else:
            fields[tag] = [parse_s16_hex(t) for t in parts[1:]]

    mem_path.parent.mkdir(parents=True, exist_ok=True)
    with open(mem_path, "w") as f:
        f.write(f"// Golden vector {mem_path.name} | 32-bit words for Verilog $readmemh(..., gvec_mem)\n")
        f.write("@0000 // META: [dataset_id(0=racks1,1=racks2), pid, seg_id, reset, n_anc, dt_q16]\n")
        for w in fields["META"]:
            f.write(f"{w & 0xFFFFFFFF:08X}\n")

        for addr, name, expected_len, kind in GOLDEN_ADDR_MAP:
            vals = fields[name]
            assert len(vals) == expected_len, f"{name}: {len(vals)} != {expected_len}"
            f.write(f"@{addr:04X} // {name} ({expected_len} x {kind} sign/zero-extended to 32b)\n")
            for w in vals:
                f.write(f"{w & 0xFFFFFFFF:08X}\n")

        for a_idx, anc in enumerate(anchors):
            base = GOLDEN_ANCHOR_BASE + a_idx * GOLDEN_ANCHOR_STRIDE
            for off, name, expected_len, kind in GOLDEN_ANCHOR_FIELDS:
                vals = anc[name]
                assert len(vals) == expected_len, f"anc[{a_idx}].{name}: {len(vals)} != {expected_len}"
                f.write(f"@{base + off:04X} // ANC[{a_idx}].{name} ({expected_len} x {kind})\n")
                for w in vals:
                    f.write(f"{w & 0xFFFFFFFF:08X}\n")


def main() -> None:
    here = Path(__file__).resolve().parent
    mem_root = here / "mem"
    mem_root.mkdir(parents=True, exist_ok=True)

    # 1. Convert all model_*.hex
    model_files = sorted(here.glob("model_*.hex"))
    model_entries = []
    for mf in model_files:
        out_dir = mem_root / mf.stem
        entries = convert_model_hex(mf, out_dir)
        if mf.name == "model_full_tokw4.hex":
            model_entries = entries
        print(f"[MODEL] {mf.name} -> mem/{mf.stem}/ ({len(entries)} ROM .mem files)")

    # 2. Convert dataset .hex
    ds_stats = {}
    for ds in ("racks1", "racks2"):
        pkt_h = here / f"{ds}_pkt.hex"
        cir_h = here / f"{ds}_cir.hex"
        if pkt_h.exists() and cir_h.exists():
            st = convert_dataset_hex(pkt_h, cir_h, mem_root, ds)
            ds_stats[ds] = st
            print(f"[DATA ] {ds}: {st['n_pkts']} packets -> mem/{ds}_pkt.mem, mem/{ds}_cir.mem ({st['cir_words']} x 16b), mem/{ds}_cir_idx.mem")

    # 3. Convert all 200 golden vectors
    gvec_dir = here / "golden_out" / "vectors"
    gmem_dir = mem_root / "golden_vectors"
    gvec_files = sorted(gvec_dir.glob("*.hex"))
    for gf in gvec_files:
        convert_golden_hex(gf, gmem_dir / f"{gf.stem}.mem")

    # Copy manifest with updated .mem paths
    manifest_in = json.loads((here / "golden_out" / "manifest.json").read_text())
    manifest_out = {
        "model_mem_dir": Path(manifest_in["model_hex"]).stem,
        "count": len(manifest_in["samples"]),
        "samples": [
            {
                **row,
                "mem_file": Path(row["file"]).stem + ".mem",
            }
            for row in manifest_in["samples"]
        ],
    }
    (gmem_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2) + "\n")
    print(f"[GOLD ] {len(gvec_files)} golden vectors -> mem/golden_vectors/*.mem + manifest.json")

    # 4. Write MEMORY_MAP.md
    lines = [
        "# Verilog `$readmemh` Memory Map (`sim_py/mem/`)",
        "",
        "Tất cả file `.hex` gốc đã được tách và chuyển sang định dạng `.mem` chuẩn Verilog `$readmemh`:",
        "- Mỗi file `.mem` chỉ chứa **đúng 1 độ rộng bit đồng nhất** (`8b`, `16b`, `32b`, hoặc `64b`).",
        "- Chỉ dùng chữ số hex viết hoa + comment `//` + (với golden vector) chỉ thị địa chỉ `@HEX_ADDR` theo chuẩn IEEE 1364 / SystemVerilog.",
        "",
        "## 1. Cấu trúc gói CSD 64-bit (`*_csd.mem`, `inv_scale_csd.mem`, `inv_n_lut.mem`)",
        "",
        "Mỗi hằng số CSD được nén thành 1 từ **64-bit (`reg [63:0]`)** (16 ký tự hex):",
        "- `[63:56]` (`8 bit`, unsigned): `sh` — số bit dịch phải cuối cùng (`0..29`)",
        "- `[55:48]` (`8 bit`, unsigned): `n_terms` — số số hạng shift-add hợp lệ (`0..6`)",
        "- `[8*t + 7 : 8*t]` với `t = 0..5`: thông tin số hạng thứ `t`:",
        "  - bit `[4]`: `sgn_neg` (`0` = cộng `+`, `1` = trừ `-`)",
        "  - bits `[3:0]`: `p` (`0..15` — dịch trái `<< p`)",
        "",
        "## 1b. Cấu trúc gói trọng số APoT 2-term 16-bit (`*_w_main.mem`, `*_w_tail.mem`)",
        "",
        "Mỗi trọng số APoT (tối đa 2 lũy thừa của 2) được đóng gói thành 1 từ **16-bit (`reg [15:0]`)** phục vụ trực tiếp kiến trúc **2 bộ dịch + 2 bộ cộng**:",
        "- `[12]` (`1 bit`): `sign` (`0` = cộng `+`, `1` = trừ `-`)",
        "- `[9]` (`1 bit`): `en1` (bật bộ dịch thứ hai)",
        "- `[8]` (`1 bit`): `en0` (bật bộ dịch thứ nhất)",
        "- `[7:4]` (`4 bit`, unsigned): `p1` (`0..8`, dịch trái `<< p1`)",
        "- `[3:0]` (`4 bit`, unsigned): `p0` (`0..8`, dịch trái `<< p0`)",
        "- Ví dụ: `w = 0 -> 0000`, `w = -12 = -(2^3 + 2^2) -> 1332`, `w = +384 = +(2^8 + 2^7) -> 0387`.",
        "",
        "## 2. Danh sách các ROM của mỗi Model (`mem/model_*/`)",
        "",
        "| File `.mem` | Width | Depth | Khai báo Verilog mẫu | Mô tả |",
        "|---|---:|---:|---|---|",
    ]
    for fname, bits, depth, desc in model_entries:
        arr_name = Path(fname).stem
        signed_kw = "signed " if ("s16" in desc or "s32" in desc) else ""
        lines.append(f"| `{fname}` | {bits}b | {depth} | `reg {signed_kw}[{bits-1}:0] {arr_name} [0:{depth-1}];` | {desc} |")

    lines.extend([
        "",
        "## 3. Dataset Stream Memories (`mem/racks{1,2}_*.mem`)",
        "",
        "| File `.mem` | Width | Depth | Mô tả |",
        "|---|---:|---:|---|",
    ])
    for ds, st in ds_stats.items():
        lines.append(f"| `{ds}_pkt.mem` | 32b | {st['n_pkts'] * 10} | {st['n_pkts']} packets x 10 từ 32-bit |")
        lines.append(f"| `{ds}_cir.mem` | 16b | {st['cir_words']} | Luồng CIR nén: `[pid_lo, avail_mask, n_anc, (anc_idx, 150x u16)...]` |")
        lines.append(f"| `{ds}_cir_idx.mem` | 32b | {st['n_pkts']} | Offset từ 16-bit bắt đầu mỗi `pid` trong `{ds}_cir.mem` |")

    lines.extend([
        "",
        "## 4. Golden Testbench Vectors (`mem/golden_vectors/*.mem`)",
        "",
        "Nạp toàn bộ 1 vector testbench bằng 1 lệnh Verilog duy nhất:",
        "```systemverilog",
        "reg [31:0] gvec_mem [0:9471];",
        '$readmemh("mem/golden_vectors/s100_racks2_p00026.mem", gvec_mem);',
        "```",
        "Địa chỉ cố định (`@0000` .. `@24FF`):",
        "- `@0000` (6 từ): `META` (`[dataset_id, pid, seg_id, reset, n_anc, dt_q16]`)",
    ])
    for addr, name, length, kind in GOLDEN_ADDR_MAP:
        lines.append(f"- `@{addr:04X}` ({length} từ): `{name}` (`{kind}`)")
    lines.append("- `@0700 + a*0x200` (`a=0..n_anc-1`): `ANC_IDX` (`+0x000`), `ANC_CIR_Q13` (`+0x001`, 150), `ANC_POOLED_Q13` (`+0x097`, 75), `ANC_TOK_Q11` (`+0x0E2`, 64), `ANC_TOK_SP_Q11` (`+0x122`, 64), `ANC_PHI_IN_A8` (`+0x162`, 64), `ANC_PHI_RELU_Q11` (`+0x1A2`, 64)")

    (mem_root / "MEMORY_MAP.md").write_text("\n".join(lines) + "\n")
    print("[DOC  ] Wrote mem/MEMORY_MAP.md")


if __name__ == "__main__":
    main()
