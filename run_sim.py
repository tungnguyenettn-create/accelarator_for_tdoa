"""Standalone runner & bit-exact verifier for the explicit layer-by-layer simulator."""

import json
import sys
import time
from pathlib import Path

from hex_loader import (
    isqrt_int64,
    load_hex_dataset,
    load_model_hex,
    parse_s16_hex,
    parse_s32_hex,
    parse_u16_hex,
)
from model_layers import encode_packet_explicit, step_packet_explicit


def verify_golden_vectors(here: Path) -> int:
    """Replay all 200 golden vectors through explicit layer functions and assert bit-exactness."""
    t0 = time.time()
    manifest_path = here / "golden_out" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    model = load_model_hex(str(here / manifest["model_hex"]))

    key_map = [
        ("h_max_q11", "H_MAX_Q11"),
        ("h_sum_q32", "H_SUM_Q32"),
        ("h_mean_q11", "H_MEAN_Q11"),
        ("rho_in_a8", "RHO_IN_A8"),
        ("rho_q11", "RHO_Q11"),
        ("s_q11", "S_Q11"),
        ("tn_q13", "TN_Q13"),
        ("dp_q13", "DP_Q13"),
        ("dt_bucket", "DT_BUCKET"),
        ("dt_feat_q13", "DT_FEAT_Q13"),
        ("pos_q11", "POS_Q11"),
        ("dt_q11", "DT_Q11"),
        ("x_sum_q11", "X_SUM_Q11"),
        ("x_norm_q11", "X_NORM_Q11"),
        ("lin_z_in_a8", "LIN_Z_IN_A8"),
        ("z_logits_q11", "Z_LOGITS_Q11"),
        ("lin_h_in_a8", "LIN_H_IN_A8"),
        ("hc_q11", "HC_Q11"),
        ("z_q8", "Z_Q8"),
        ("g_q8", "G_Q8"),
        ("h_dec_q11", "H_DEC_Q11"),
        ("h_next_q11", "H_NEXT_Q11"),
        ("h_norm_q11", "H_NORM_Q11"),
        ("head0_in_a8", "HEAD0_IN_A8"),
        ("head0_q11", "HEAD0_Q11"),
        ("head1_ln_q11", "HEAD1_LN_Q11"),
        ("head2_relu_q11", "HEAD2_RELU_Q11"),
        ("head3_in_a8", "HEAD3_IN_A8"),
        ("delta_q11", "DELTA_Q11"),
        ("mu_q11", "MU_Q11"),
    ]

    checked = 0
    for row in manifest["samples"]:
        p = here / "golden_out" / row["file"]
        lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("//")]
        fields = {}
        anchors_exp = []
        cur_anc = None
        for ln in lines:
            parts = ln.split()
            tag = parts[0]
            if tag == "META":
                fields["reset"] = bool(int(parts[4]))
                fields["dt_q16"] = parse_s32_hex(parts[6])
            elif tag == "ANC_IDX":
                cur_anc = {"anc_idx": int(parts[1], 16)}
                anchors_exp.append(cur_anc)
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
                fields[tag] = int(parts[1], 16)
            else:
                fields[tag] = [parse_s16_hex(t) for t in parts[1:]]

        anc_in = [(a["anc_idx"], a["ANC_CIR_Q13"]) for a in anchors_exp]
        tr = {}
        s_q11 = encode_packet_explicit(anc_in, model, trace=tr)
        step_packet_explicit(
            s_q11,
            fields["TDOA_Q11"],
            fields["PREV_TDOA_Q11"],
            fields["dt_q16"],
            fields["reset"],
            fields["H_PREV_Q11"],
            model,
            trace=tr,
        )

        for a_exp, a_got in zip(anchors_exp, tr["anchors"]):
            assert a_got["pooled_q13"] == a_exp["ANC_POOLED_Q13"]
            assert a_got["tok_q11"] == a_exp["ANC_TOK_Q11"]
            assert a_got["tok_spatial_q11"] == a_exp["ANC_TOK_SP_Q11"]
            assert a_got["phi_in_a8"] == a_exp["ANC_PHI_IN_A8"]
            assert a_got["phi_relu_q11"] == a_exp["ANC_PHI_RELU_Q11"]

        for tr_k, hex_k in key_map:
            assert tr[tr_k] == fields[hex_k], f"Mismatch in {row['file']} field {hex_k}"

        checked += 1

    sec = time.time() - t0
    print(f"[GOLDEN] Verified {checked}/{len(manifest['samples'])} vectors bit-exact across ALL stages in {sec:.2f}s")
    return checked


def run_eval(model_hex: str, cir_hex: str, pkt_hex: str, fold_filter: int | None = None) -> dict:
    """Evaluate full dataset stream using explicit layer functions."""
    t0 = time.time()
    model = load_model_hex(model_hex)
    pkts, cirs = load_hex_dataset(cir_hex, pkt_hex, fold_filter=fold_filter)

    h_prev = [0] * 64
    prev_seg = -1
    prev_tdoa = [0, 0, 0]

    err_q11 = []
    tdoa_err_q11 = []

    for pid, (fold_id, seg_id, dt_q16, tdoa_q11, gt_q11) in enumerate(pkts):
        if fold_filter is not None and fold_id != fold_filter:
            continue
        reset = seg_id != prev_seg
        if reset:
            h_prev = [0] * 64
        ancs = cirs[pid]
        s_q11 = encode_packet_explicit(ancs, model)
        _, mu_q11, h_prev = step_packet_explicit(s_q11, tdoa_q11, prev_tdoa, dt_q16, reset, h_prev, model)
        prev_seg = seg_id
        prev_tdoa = tdoa_q11

        dx = mu_q11[0] - gt_q11[0]
        dy = mu_q11[1] - gt_q11[1]
        dz = mu_q11[2] - gt_q11[2]
        err_q11.append(isqrt_int64(dx * dx + dy * dy + dz * dz))

        tx = tdoa_q11[0] - gt_q11[0]
        ty = tdoa_q11[1] - gt_q11[1]
        tz = tdoa_q11[2] - gt_q11[2]
        tdoa_err_q11.append(isqrt_int64(tx * tx + ty * ty + tz * tz))

    sec = time.time() - t0
    n = len(err_q11)
    sorted_e = sorted(err_q11)

    def pct(p: int) -> float:
        idx = (p * (n - 1)) // 100
        return sorted_e[idx] / 2048.0

    mae_m = (sum(err_q11) / n) / 2048.0 if n else 0.0
    tdoa_mae_m = (sum(tdoa_err_q11) / n) / 2048.0 if n else 0.0
    return {
        "n": n,
        "seconds": sec,
        "mae_m": mae_m,
        "tdoa_mae_m": tdoa_mae_m,
        "cep50_m": pct(50),
        "cep75_m": pct(75),
        "cep90_m": pct(90),
        "cep95_m": pct(95),
        "cep99_m": pct(99),
    }


def main():
    here = Path(__file__).resolve().parent
    args = sys.argv[1:]

    if not args or args[0] == "--verify-golden":
        verify_golden_vectors(here)
        if not args:
            res = run_eval(
                str(here / "model_full_tokw4.hex"),
                str(here / "racks2_cir.hex"),
                str(here / "racks2_pkt.hex"),
            )
            print(
                f"[RACKS2] n={res['n']} | time={res['seconds']:.2f}s | MAE={res['mae_m']:.4f} m | "
                f"TDoA={res['tdoa_mae_m']:.4f} m | CEP50/75/90/95/99="
                f"{res['cep50_m']:.3f}/{res['cep75_m']:.3f}/{res['cep90_m']:.3f}/{res['cep95_m']:.3f}/{res['cep99_m']:.3f}"
            )
    elif args[0] == "--eval":
        m_path = args[1] if len(args) > 1 else str(here / "model_full_tokw4.hex")
        c_path = args[2] if len(args) > 2 else str(here / "racks2_cir.hex")
        p_path = args[3] if len(args) > 3 else str(here / "racks2_pkt.hex")
        fld = int(args[4]) if len(args) > 4 else None
        res = run_eval(m_path, c_path, p_path, fold_filter=fld)
        print(
            f"n={res['n']} | time={res['seconds']:.2f}s | MAE={res['mae_m']:.4f} m | "
            f"TDoA={res['tdoa_mae_m']:.4f} m | CEP50/75/90/95/99="
            f"{res['cep50_m']:.3f}/{res['cep75_m']:.3f}/{res['cep90_m']:.3f}/{res['cep95_m']:.3f}/{res['cep99_m']:.3f}"
        )
    else:
        print("Usage: python3 run_sim.py [--verify-golden | --eval <model.hex> <cir.hex> <pkt.hex> [fold]]")


if __name__ == "__main__":
    main()
