"""Explicit per-layer pure-integer forward pass (NO classes, 1 function = 1 layer/stage).

Architecture: G3Lite s1_wide_ln_tokw4_lut
Pipeline overview (executed per packet):

  [PART A: DeepSets Spatial-CIR Encoder -> s_q11 (64 x s16 Q4.11)]
    Loop over active anchors a = 0 .. n_anc - 1 (n_anc in 1..15):
      E1. layer_e1_avgpool1d_2        : u16 Q2.13 [150] -> u16 Q2.13 [75]
      E2. layer_e2_tok_linear         : u16 Q2.13 [75]  -> s16 Q4.11 [64]   (Linear 75->64, W4 APoT)
      E3. layer_e3_add_spatial_emb    : s16 Q4.11 [64]  + SPATIAL_Q11[anc] -> s16 Q4.11 [64]
      E4. layer_e4_phi_quant_lsq8     : s16 Q4.11 [64]  -> s8  A8 [-128..127] (aq_exp=-6)
      E5. layer_e5_phi_linear         : s8  A8    [64]  -> s16 Q4.11 [64]   (Linear 64->64, W4 APoT)
      E6. layer_e6_phi_relu           : s16 Q4.11 [64]  -> s16 Q4.11 [64]   (ReLU)
      E7. layer_e7_deepsets_pool_step : accumulate h_max_64 (s16) and h_sum_64 (s32)
    After anchor loop:
      E8. layer_e8_deepsets_mean      : s32 [64] * INV_N_LUT[n_anc] -> s16 Q4.11 [64]
      E9. layer_e9_concat_max_mean    : [h_max_64, h_mean_64] -> s16 Q4.11 [128]
      E10. layer_e10_rho_quant_lsq8   : s16 Q4.11 [128] -> u8 A8 [0..255]  (aq_exp=-6)
      E11. layer_e11_rho_linear       : u8  A8    [128] -> s16 Q4.11 [64]  (Linear 128->64, W4 APoT)
      E12. layer_e12_norm_s           : s16 Q4.11 [64]  -> s16 Q4.11 [64]  (IntLayerNorm D=64)

  [PART B: Geometry, Delta-t & Input Fusion]
      S1. layer_s1_geom_tn            : s32 Q4.11 [3] * INV_SCALE_CSD -> s16 Q2.13 [3]
      S2. layer_s2_geom_dp            : (tdoa - prev_tdoa) << 3 clamped [-8192, 8192] -> s16 Q2.13 [3]
      S3. layer_s3_dt_bucket          : dt_q16 comparator -> bucket k in 0..15
      S4. layer_s4_log1p_dt_lut       : LOG1P_LUT_Q13[k] -> s16 Q2.13 [1]
      S5. layer_s5_pos_linear         : concat(tn, dp) [6] -> s16 Q4.11 [64] (Linear 6->64, W4 APoT)
      S6. layer_s6_dt_linear          : dt_feat [1]        -> s16 Q4.11 [64] (Linear 1->64, W4 APoT)
      S7. layer_s7_fuse_sum           : s + pos + dt       -> s16 Q4.11 [64]
      S8. layer_s8_norm_x             : s16 Q4.11 [64]     -> s16 Q4.11 [64] (IntLayerNorm D=64)

  [PART C: MinGRU Temporal Cell]
      S9.  layer_s9_lin_z_quant_lsq8  : s16 Q4.11 [64] -> s8 A8 [-128..127] (aq_exp=-4)
      S10. layer_s10_lin_z_linear     : s8  A8    [64] -> s16 Q4.11 [64]    (Linear 64->64, W4 APoT)
      S11. layer_s11_lin_h_quant_lsq8 : s16 Q4.11 [64] -> s8 A8 [-128..127] (aq_exp=-5)
      S12. layer_s12_lin_h_linear     : s8  A8    [64] -> s16 Q4.11 [64]    (Linear 64->64, W4 APoT)
      S13. layer_s13_mingru_sigmoid   : z_logits [64]  -> u16 Q0.8 [64]     (SIG_LUT_Q8, 0..255)
      S14. layer_s14_mingru_decay     : dt_bucket      -> u16 Q0.8 [64]     (DECAY_LUT_Q8[k], 0..256)
      S15. layer_s15_mingru_update    : (h_prev, z, g, hc, reset) -> (h_dec, h_next) s16 Q4.11 [64]
      S16. layer_s16_norm_h           : h_next [64]    -> s16 Q4.11 [64]    (IntLayerNorm D=64)

  [PART D: Regression Head]
      S17. layer_s17_head0_quant_lsq8 : s16 Q4.11 [64] -> s8 A8 [-128..127] (aq_exp=-5)
      S18. layer_s18_head0_linear     : (head0_in [64], tn [3]) -> s16 Q4.11 [32] (Linear 67->32, W8 APoT, tail_shift=8)
      S19. layer_s19_head1_norm       : s16 Q4.11 [32] -> s16 Q4.11 [32]    (IntLayerNorm D=32)
      S20. layer_s20_head2_relu       : s16 Q4.11 [32] -> s16 Q4.11 [32]    (ReLU)
      S21. layer_s21_head3_quant_lsq8 : s16 Q4.11 [32] -> u8 A8 [0..255]    (aq_exp=-5)
      S22. layer_s22_head3_linear     : u8  A8    [32] -> s16 Q4.11 [3]     (Linear 32->3, W8 APoT)
      S23. layer_s23_final_mu_add     : tdoa [3] + delta [3] -> s32 Q4.11 [3]
"""

from hw_ops import (
    CIR_POOLED_LEN,
    D_COORD,
    D_HEAD0_MAIN,
    D_HEAD0_TAIL,
    D_HEAD_HIDDEN,
    D_MODEL,
    D_POS_IN,
    D_RHO_IN,
    apply_csd_i32,
    clamp_i16,
    clamp_i32,
    layernorm_int_vec,
    linear_apot_vec,
    linear_apot_with_tail_vec,
    quant_lsq8_vec,
    relu_vec,
    rshift_even,
)


# ==============================================================================
# PART A: PER-ANCHOR ENCODER LAYERS (E1 .. E6) + DEEPSETS POOLING (E7 .. E12)
# ==============================================================================

def layer_e1_avgpool1d_2(cir_150_q13: list[int]) -> list[int]:
    """E1: AvgPool1d(kernel=2, stride=2) on one anchor CIR.

    Input : cir_150_q13 [150] u16 Q2.13
    Output: pooled_75_q13 [75] u16 Q2.13 (round-half-to-even >> 1)
    """
    pooled = [0] * CIR_POOLED_LEN
    for j in range(CIR_POOLED_LEN):
        s = cir_150_q13[2 * j] + cir_150_q13[2 * j + 1]
        q = s >> 1
        if (s & 1) and (q & 1):
            q += 1
        pooled[j] = q
    return pooled


def layer_e2_tok_linear(pooled_75_q13: list[int], model: dict) -> list[int]:
    """E2: Token projection Linear 'tok' (75 -> 64, W4 APoT, Q2.13 input).

    Input : pooled_75_q13 [75] u16 Q2.13
    Output: tok_64_q11    [64] s16 Q4.11
    """
    ly = model["layers"]["tok"]
    return linear_apot_vec(
        pooled_75_q13, ly["w_main"], ly["csd"], ly["bias_q11"],
        ly["main_f"], ly["out_f"], ly["w_bits"],
    )


def layer_e3_add_spatial_emb(tok_64_q11: list[int], anc_idx: int, model: dict) -> list[int]:
    """E3: Add learned anchor spatial embedding SPATIAL_Q11[anc_idx].

    Input : tok_64_q11 [64] s16 Q4.11, anc_idx in 0..14
    Output: tok_sp_64_q11 [64] s16 Q4.11
    """
    sp_row = model["spatial_q11"][anc_idx]
    out = [0] * D_MODEL
    for c in range(D_MODEL):
        out[c] = clamp_i16(tok_64_q11[c] + sp_row[c])
    return out


def layer_e4_phi_quant_lsq8(tok_sp_64_q11: list[int], model: dict) -> list[int]:
    """E4: LSQ8 signed activation quantization before 'mix.phi.0' (aq_exp=-6, sh=5).

    Input : tok_sp_64_q11 [64] s16 Q4.11
    Output: phi_in_64_a8  [64] s8  [-128..127]
    """
    ly = model["layers"]["mix.phi.0"]
    return quant_lsq8_vec(tok_sp_64_q11, D_MODEL, ly["aq_exp"], ly["aq_signed"])


def layer_e5_phi_linear(phi_in_64_a8: list[int], model: dict) -> list[int]:
    """E5: DeepSets phi Linear 'mix.phi.0' (64 -> 64, W4 APoT).

    Input : phi_in_64_a8 [64] s8  [-128..127]
    Output: phi_64_q11   [64] s16 Q4.11
    """
    ly = model["layers"]["mix.phi.0"]
    return linear_apot_vec(
        phi_in_64_a8, ly["w_main"], ly["csd"], ly["bias_q11"],
        ly["main_f"], ly["out_f"], ly["w_bits"],
    )


def layer_e6_phi_relu(phi_64_q11: list[int]) -> list[int]:
    """E6: ReLU after 'mix.phi.0'.

    Input : phi_64_q11      [64] s16 Q4.11
    Output: phi_relu_64_q11 [64] s16 Q4.11 (>= 0)
    """
    return relu_vec(phi_64_q11, D_MODEL)


def layer_e7_deepsets_pool_step(
    phi_relu_64_q11: list[int],
    h_max_64: list[int],
    h_sum_64_q32: list[int],
    is_first: bool,
) -> None:
    """E7: Update running DeepSets max (s16) and sum (s32) accumulators for one anchor."""
    for c in range(D_MODEL):
        v = phi_relu_64_q11[c]
        if is_first or v > h_max_64[c]:
            h_max_64[c] = v
        h_sum_64_q32[c] += v


def layer_e8_deepsets_mean(h_sum_64_q32: list[int], n_anc: int, model: dict) -> list[int]:
    """E8: Compute DeepSets mean = h_sum * INV_N_LUT[n_anc] via CSD shift-add (zero division).

    Input : h_sum_64_q32 [64] s32 Q4.11, n_anc (clamped 1..15)
    Output: h_mean_64_q11 [64] s16 Q4.11
    """
    n_eff = n_anc
    if n_eff < 1:
        n_eff = 1
    elif n_eff > 15:
        n_eff = 15
    sh_n, terms_n = model["inv_n_lut"][n_eff]
    h_mean = [0] * D_MODEL
    for c in range(D_MODEL):
        h_mean[c] = clamp_i16(apply_csd_i32(h_sum_64_q32[c], sh_n, terms_n))
    return h_mean


def layer_e9_concat_max_mean(h_max_64_q11: list[int], h_mean_64_q11: list[int]) -> list[int]:
    """E9: Concatenate [h_max_64, h_mean_64] -> 128-dim vector for 'mix.rho'."""
    out = [0] * D_RHO_IN
    for c in range(D_MODEL):
        out[c] = h_max_64_q11[c]
        out[D_MODEL + c] = h_mean_64_q11[c]
    return out


def layer_e10_rho_quant_lsq8(rho_cat_128_q11: list[int], model: dict) -> list[int]:
    """E10: LSQ8 unsigned activation quantization before 'mix.rho' (aq_exp=-6, sh=5).

    Input : rho_cat_128_q11 [128] s16 Q4.11
    Output: rho_in_128_a8   [128] u8  [0..255]
    """
    ly = model["layers"]["mix.rho"]
    return quant_lsq8_vec(rho_cat_128_q11, D_RHO_IN, ly["aq_exp"], ly["aq_signed"])


def layer_e11_rho_linear(rho_in_128_a8: list[int], model: dict) -> list[int]:
    """E11: DeepSets rho Linear 'mix.rho' (128 -> 64, W4 APoT).

    Input : rho_in_128_a8 [128] u8  [0..255]
    Output: rho_64_q11    [64]  s16 Q4.11
    """
    ly = model["layers"]["mix.rho"]
    return linear_apot_vec(
        rho_in_128_a8, ly["w_main"], ly["csd"], ly["bias_q11"],
        ly["main_f"], ly["out_f"], ly["w_bits"],
    )


def layer_e12_norm_s(rho_64_q11: list[int], model: dict) -> list[int]:
    """E12: IntLayerNorm 'norm_s' (D=64, sh_d=6).

    Input : rho_64_q11 [64] s16 Q4.11
    Output: s_64_q11   [64] s16 Q4.11
    """
    ln = model["ln"]["norm_s"]
    return layernorm_int_vec(
        rho_64_q11, ln["gamma_q13"], ln["beta_q11"], model["rsqrt_q13"],
        ln["d"], ln["sh_d"],
    )


def encode_packet_explicit(
    active_anchors: list[tuple[int, list[int]]],
    model: dict,
    trace: dict | None = None,
) -> list[int]:
    """Explicit stage-by-stage packet encoder (E1..E12).

    Shows the anchor loop explicitly:
      for a in range(len(active_anchors)): E1 -> E2 -> E3 -> E4 -> E5 -> E6 -> E7
    Followed by:
      E8 -> E9 -> E10 -> E11 -> E12 -> s_64_q11
    """
    h_max_64 = [0] * D_MODEL
    h_sum_64_q32 = [0] * D_MODEL
    anc_traces = [] if trace is not None else None

    # --- Explicit Anchor Loop (1 .. 15 active anchors) ---
    n_anc = len(active_anchors)
    for a in range(n_anc):
        anc_idx, cir_150_q13 = active_anchors[a]
        pooled_75_q13 = layer_e1_avgpool1d_2(cir_150_q13)               # E1
        tok_64_q11 = layer_e2_tok_linear(pooled_75_q13, model)         # E2
        tok_sp_64_q11 = layer_e3_add_spatial_emb(tok_64_q11, anc_idx, model)  # E3
        phi_in_64_a8 = layer_e4_phi_quant_lsq8(tok_sp_64_q11, model)   # E4
        phi_64_q11 = layer_e5_phi_linear(phi_in_64_a8, model)          # E5
        phi_relu_64_q11 = layer_e6_phi_relu(phi_64_q11)                # E6
        layer_e7_deepsets_pool_step(                                   # E7
            phi_relu_64_q11, h_max_64, h_sum_64_q32, is_first=(a == 0)
        )
        if anc_traces is not None:
            anc_traces.append({
                "anc_idx": anc_idx,
                "pooled_q13": pooled_75_q13,
                "tok_q11": tok_64_q11,
                "tok_spatial_q11": tok_sp_64_q11,
                "phi_in_a8": phi_in_64_a8,
                "phi_relu_q11": phi_relu_64_q11,
            })

    # --- Post-Loop Scene Reduction ---
    h_mean_64_q11 = layer_e8_deepsets_mean(h_sum_64_q32, n_anc, model)     # E8
    rho_cat_128_q11 = layer_e9_concat_max_mean(h_max_64, h_mean_64_q11)    # E9
    rho_in_128_a8 = layer_e10_rho_quant_lsq8(rho_cat_128_q11, model)       # E10
    rho_64_q11 = layer_e11_rho_linear(rho_in_128_a8, model)                # E11
    s_64_q11 = layer_e12_norm_s(rho_64_q11, model)                         # E12

    if trace is not None:
        trace["anchors"] = anc_traces
        trace["h_max_q11"] = h_max_64
        trace["h_sum_q32"] = h_sum_64_q32
        trace["h_mean_q11"] = h_mean_64_q11
        trace["rho_in_a8"] = rho_in_128_a8
        trace["rho_q11"] = rho_64_q11
        trace["s_q11"] = s_64_q11

    return s_64_q11


# ==============================================================================
# PART B: GEOMETRY, DELTA-T & INPUT FUSION LAYERS (S1 .. S8)
# ==============================================================================

def layer_s1_geom_tn(tdoa_3_q11: list[int], model: dict) -> list[int]:
    """S1: Scale 3D TDoA coordinates via INV_SCALE_CSD -> normalized tn_q13.

    Input : tdoa_3_q11 [3] s32 Q4.11
    Output: tn_3_q13   [3] s16 Q2.13
    """
    tn_q13 = [0] * D_COORD
    for d in range(D_COORD):
        sh, terms = model["inv_scale_csd"][d]
        tn_q13[d] = clamp_i16(apply_csd_i32(tdoa_3_q11[d], sh, terms))
    return tn_q13


def layer_s2_geom_dp(tdoa_3_q11: list[int], prev_tdoa_3_q11: list[int], reset: bool) -> list[int]:
    """S2: Compute TDoA velocity proxy dp_q13 = clamp((tdoa - prev_tdoa) << 3, -8192, 8192).

    Input : tdoa_3_q11 [3] s32 Q4.11, prev_tdoa_3_q11 [3] s32 Q4.11, reset flag
    Output: dp_3_q13   [3] s16 Q2.13 (zeros when reset=True)
    """
    dp_q13 = [0] * D_COORD
    if reset:
        return dp_q13
    for d in range(D_COORD):
        dv = (tdoa_3_q11[d] - prev_tdoa_3_q11[d]) << 3
        if dv < -8192:
            dv = -8192
        elif dv > 8192:
            dv = 8192
        dp_q13[d] = dv
    return dp_q13


def layer_s3_dt_bucket(dt_q16: int, reset: bool, model: dict) -> int:
    """S3: 4-bit log2(dt / dt0) bucket comparator (returns k in 0..15).

    Input : dt_q16 s32 Q16.16, reset flag
    Output: dt_bucket int in 0..15
    """
    if reset or dt_q16 <= 0:
        return 0
    thrs = model["dt_thr_q16"]
    k = 1
    for thr in thrs:
        if dt_q16 >= thr:
            k += 1
        else:
            break
    if k > 15:
        k = 15
    return k


def layer_s4_log1p_dt_lut(dt_bucket: int, model: dict) -> list[int]:
    """S4: Look up LOG1P_LUT_Q13[dt_bucket].

    Input : dt_bucket in 0..15
    Output: dt_feat_1_q13 [1] s16 Q2.13
    """
    return [model["log1p_q13"][dt_bucket]]


def layer_s5_pos_linear(tn_3_q13: list[int], dp_3_q13: list[int], model: dict) -> list[int]:
    """S5: Position/velocity embedding Linear 'pos' (6 -> 64, W4 APoT, Q2.13 input).

    Input : tn_3_q13 [3] + dp_3_q13 [3] = [6] s16 Q2.13
    Output: pos_64_q11 [64] s16 Q4.11
    """
    pos_in = [tn_3_q13[0], tn_3_q13[1], tn_3_q13[2], dp_3_q13[0], dp_3_q13[1], dp_3_q13[2]]
    ly = model["layers"]["pos"]
    return linear_apot_vec(
        pos_in, ly["w_main"], ly["csd"], ly["bias_q11"],
        D_POS_IN, ly["out_f"], ly["w_bits"],
    )


def layer_s6_dt_linear(dt_feat_1_q13: list[int], model: dict) -> list[int]:
    """S6: Delta-t embedding Linear 'dt_in' (1 -> 64, W4 APoT, Q2.13 input).

    Input : dt_feat_1_q13 [1] s16 Q2.13
    Output: dt_64_q11     [64] s16 Q4.11
    """
    ly = model["layers"]["dt_in"]
    return linear_apot_vec(
        dt_feat_1_q13, ly["w_main"], ly["csd"], ly["bias_q11"],
        ly["main_f"], ly["out_f"], ly["w_bits"],
    )


def layer_s7_fuse_sum(s_64_q11: list[int], pos_64_q11: list[int], dt_64_q11: list[int]) -> list[int]:
    """S7: Fuse scene + position + delta-t embeddings: x_sum = clamp_i16(s + pos + dt).

    Input : s_64_q11 [64], pos_64_q11 [64], dt_64_q11 [64] (all s16 Q4.11)
    Output: x_sum_64_q11 [64] s16 Q4.11
    """
    out = [0] * D_MODEL
    for c in range(D_MODEL):
        out[c] = clamp_i16(s_64_q11[c] + pos_64_q11[c] + dt_64_q11[c])
    return out


def layer_s8_norm_x(x_sum_64_q11: list[int], model: dict) -> list[int]:
    """S8: IntLayerNorm 'norm_x' (D=64, sh_d=6).

    Input : x_sum_64_q11  [64] s16 Q4.11
    Output: x_norm_64_q11 [64] s16 Q4.11
    """
    ln = model["ln"]["norm_x"]
    return layernorm_int_vec(
        x_sum_64_q11, ln["gamma_q13"], ln["beta_q11"], model["rsqrt_q13"],
        ln["d"], ln["sh_d"],
    )


# ==============================================================================
# PART C: MINGRU TEMPORAL LAYERS (S9 .. S16)
# ==============================================================================

def layer_s9_lin_z_quant_lsq8(x_norm_64_q11: list[int], model: dict) -> list[int]:
    """S9: LSQ8 signed activation quantization before 'temporal.lin_z' (aq_exp=-4, sh=7).

    Input : x_norm_64_q11  [64] s16 Q4.11
    Output: lin_z_in_64_a8 [64] s8  [-128..127]
    """
    ly = model["layers"]["temporal.lin_z"]
    return quant_lsq8_vec(x_norm_64_q11, D_MODEL, ly["aq_exp"], ly["aq_signed"])


def layer_s10_lin_z_linear(lin_z_in_64_a8: list[int], model: dict) -> list[int]:
    """S10: MinGRU update gate Linear 'temporal.lin_z' (64 -> 64, W4 APoT).

    Input : lin_z_in_64_a8 [64] s8  [-128..127]
    Output: z_logits_64_q11 [64] s16 Q4.11
    """
    ly = model["layers"]["temporal.lin_z"]
    return linear_apot_vec(
        lin_z_in_64_a8, ly["w_main"], ly["csd"], ly["bias_q11"],
        ly["main_f"], ly["out_f"], ly["w_bits"],
    )


def layer_s11_lin_h_quant_lsq8(x_norm_64_q11: list[int], model: dict) -> list[int]:
    """S11: LSQ8 signed activation quantization before 'temporal.lin_h' (aq_exp=-5, sh=6).

    Input : x_norm_64_q11  [64] s16 Q4.11
    Output: lin_h_in_64_a8 [64] s8  [-128..127]
    """
    ly = model["layers"]["temporal.lin_h"]
    return quant_lsq8_vec(x_norm_64_q11, D_MODEL, ly["aq_exp"], ly["aq_signed"])


def layer_s12_lin_h_linear(lin_h_in_64_a8: list[int], model: dict) -> list[int]:
    """S12: MinGRU candidate Linear 'temporal.lin_h' (64 -> 64, W4 APoT).

    Input : lin_h_in_64_a8 [64] s8  [-128..127]
    Output: hc_64_q11      [64] s16 Q4.11
    """
    ly = model["layers"]["temporal.lin_h"]
    return linear_apot_vec(
        lin_h_in_64_a8, ly["w_main"], ly["csd"], ly["bias_q11"],
        ly["main_f"], ly["out_f"], ly["w_bits"],
    )


def layer_s13_mingru_sigmoid_lut(z_logits_64_q11: list[int], model: dict) -> list[int]:
    """S13: 64-entry Sigmoid LUT over [-6.0, +6.0) in Q4.11 (shift-add /384 indexing).

    Input : z_logits_64_q11 [64] s16 Q4.11
    Output: z_64_q8         [64] u16 Q0.8 (0..255)
    """
    sig_lut = model["sig_q8"]
    z_q8 = [0] * D_MODEL
    for c in range(D_MODEL):
        d_sig = z_logits_64_q11[c] + 12288
        if d_sig < 0:
            s_idx = 0
        else:
            q3 = (d_sig >> 2) + (d_sig >> 4) + (d_sig >> 6) + (d_sig >> 8) + (d_sig >> 10) + (d_sig >> 12)
            s_idx = q3 >> 7
            if s_idx > 63:
                s_idx = 63
        z_q8[c] = sig_lut[s_idx]
    return z_q8


def layer_s14_mingru_decay_lut(dt_bucket: int, model: dict) -> list[int]:
    """S14: Look up channel-wise exponential decay g_q8[c] for dt_bucket in 0..15.

    Input : dt_bucket in 0..15
    Output: g_64_q8 [64] u16 Q0.8 (0..256)
    """
    return list(model["decay_q8"][dt_bucket])


def layer_s15_mingru_state_update(
    h_prev_64_q11: list[int],
    z_64_q8: list[int],
    g_64_q8: list[int],
    hc_64_q11: list[int],
    reset: bool,
) -> tuple[list[int], list[int]]:
    """S15: MinGRU state decay and convex blend:
      h_dec  = 0 if reset else rshift_even(g * h_prev, 8)
      h_next = clamp_i16(rshift_even((256 - z) * h_dec + z * hc, 8))

    Inputs: h_prev [64] s16, z [64] u16 Q0.8, g [64] u16 Q0.8, hc [64] s16 Q4.11
    Output: (h_dec_64_q11 [64] s16, h_next_64_q11 [64] s16)
    """
    h_dec = [0] * D_MODEL
    h_next = [0] * D_MODEL
    for c in range(D_MODEL):
        if reset:
            hd = 0
        else:
            hd = rshift_even(g_64_q8[c] * h_prev_64_q11[c], 8)
        h_dec[c] = hd
        one_m_z = 256 - z_64_q8[c]
        h_next[c] = clamp_i16(rshift_even(one_m_z * hd + z_64_q8[c] * hc_64_q11[c], 8))
    return h_dec, h_next


def layer_s16_norm_h(h_next_64_q11: list[int], model: dict) -> list[int]:
    """S16: IntLayerNorm 'norm_h' (D=64, sh_d=6).

    Input : h_next_64_q11 [64] s16 Q4.11
    Output: h_norm_64_q11 [64] s16 Q4.11
    """
    ln = model["ln"]["norm_h"]
    return layernorm_int_vec(
        h_next_64_q11, ln["gamma_q13"], ln["beta_q11"], model["rsqrt_q13"],
        ln["d"], ln["sh_d"],
    )


# ==============================================================================
# PART D: REGRESSION HEAD LAYERS (S17 .. S23)
# ==============================================================================

def layer_s17_head0_quant_lsq8(h_norm_64_q11: list[int], model: dict) -> list[int]:
    """S17: LSQ8 signed activation quantization on main 64 dims of 'head.0' (aq_exp=-5, sh=6).

    Input : h_norm_64_q11 [64] s16 Q4.11
    Output: head0_in_64_a8 [64] s8  [-128..127]
    """
    ly = model["layers"]["head.0"]
    return quant_lsq8_vec(h_norm_64_q11, D_HEAD0_MAIN, ly["aq_exp"], ly["aq_signed"])


def layer_s18_head0_linear(head0_in_64_a8: list[int], tn_3_q13: list[int], model: dict) -> list[int]:
    """S18: Head hidden Linear 'head.0' (64 A8 main + 3 Q13 tail -> 32, W8 APoT, tail_shift=8).

    Input : head0_in_64_a8 [64] s8, tn_3_q13 [3] s16 Q2.13
    Output: head0_32_q11   [32] s16 Q4.11
    """
    ly = model["layers"]["head.0"]
    return linear_apot_with_tail_vec(
        head0_in_64_a8, tn_3_q13,
        ly["w_main"], ly["w_tail"],
        ly["csd"], ly["bias_q11"],
        D_HEAD0_MAIN, D_HEAD0_TAIL, ly["tail_shift"],
        ly["out_f"], ly["w_bits"],
    )


def layer_s19_head1_norm(head0_32_q11: list[int], model: dict) -> list[int]:
    """S19: IntLayerNorm 'head.1' (D=32, sh_d=5).

    Input : head0_32_q11   [32] s16 Q4.11
    Output: head1_ln_32_q11 [32] s16 Q4.11
    """
    ln = model["ln"]["head.1"]
    return layernorm_int_vec(
        head0_32_q11, ln["gamma_q13"], ln["beta_q11"], model["rsqrt_q13"],
        ln["d"], ln["sh_d"],
    )


def layer_s20_head2_relu(head1_ln_32_q11: list[int]) -> list[int]:
    """S20: ReLU 'head.2'.

    Input : head1_ln_32_q11   [32] s16 Q4.11
    Output: head2_relu_32_q11 [32] s16 Q4.11 (>= 0)
    """
    return relu_vec(head1_ln_32_q11, D_HEAD_HIDDEN)


def layer_s21_head3_quant_lsq8(head2_relu_32_q11: list[int], model: dict) -> list[int]:
    """S21: LSQ8 unsigned activation quantization before 'head.3' (aq_exp=-5, sh=6).

    Input : head2_relu_32_q11 [32] s16 Q4.11
    Output: head3_in_32_a8    [32] u8  [0..255]
    """
    ly = model["layers"]["head.3"]
    return quant_lsq8_vec(head2_relu_32_q11, D_HEAD_HIDDEN, ly["aq_exp"], ly["aq_signed"])


def layer_s22_head3_linear(head3_in_32_a8: list[int], model: dict) -> list[int]:
    """S22: Output residual Linear 'head.3' (32 -> 3, W8 APoT).

    Input : head3_in_32_a8 [32] u8  [0..255]
    Output: delta_3_q11    [3]  s16 Q4.11
    """
    ly = model["layers"]["head.3"]
    return linear_apot_vec(
        head3_in_32_a8, ly["w_main"], ly["csd"], ly["bias_q11"],
        ly["main_f"], ly["out_f"], ly["w_bits"],
    )


def layer_s23_final_mu_add(tdoa_3_q11: list[int], delta_3_q11: list[int]) -> list[int]:
    """S23: Residual coordinate addition in s32 Q4.11 (prevents s16 overflow at |x| > 16 m).

    Input : tdoa_3_q11 [3] s32 Q4.11, delta_3_q11 [3] s16 Q4.11
    Output: mu_3_q11   [3] s32 Q4.11
    """
    mu_q11 = [0] * D_COORD
    for d in range(D_COORD):
        mu_q11[d] = clamp_i32(tdoa_3_q11[d] + delta_3_q11[d])
    return mu_q11


def step_packet_explicit(
    s_64_q11: list[int],
    tdoa_3_q11: list[int],
    prev_tdoa_3_q11: list[int],
    dt_q16: int,
    reset: bool,
    h_prev_64_q11: list[int],
    model: dict,
    trace: dict | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Explicit stage-by-stage packet temporal & head step (S1..S23)."""
    # --- Part B: Geometry, Delta-t & Input Fusion ---
    tn_3_q13 = layer_s1_geom_tn(tdoa_3_q11, model)                              # S1
    dp_3_q13 = layer_s2_geom_dp(tdoa_3_q11, prev_tdoa_3_q11, reset)             # S2
    dt_bucket = layer_s3_dt_bucket(dt_q16, reset, model)                        # S3
    dt_feat_1_q13 = layer_s4_log1p_dt_lut(dt_bucket, model)                    # S4
    pos_64_q11 = layer_s5_pos_linear(tn_3_q13, dp_3_q13, model)                 # S5
    dt_64_q11 = layer_s6_dt_linear(dt_feat_1_q13, model)                        # S6
    x_sum_64_q11 = layer_s7_fuse_sum(s_64_q11, pos_64_q11, dt_64_q11)           # S7
    x_norm_64_q11 = layer_s8_norm_x(x_sum_64_q11, model)                        # S8

    # --- Part C: MinGRU Temporal Cell ---
    lin_z_in_64_a8 = layer_s9_lin_z_quant_lsq8(x_norm_64_q11, model)            # S9
    z_logits_64_q11 = layer_s10_lin_z_linear(lin_z_in_64_a8, model)             # S10
    lin_h_in_64_a8 = layer_s11_lin_h_quant_lsq8(x_norm_64_q11, model)           # S11
    hc_64_q11 = layer_s12_lin_h_linear(lin_h_in_64_a8, model)                   # S12
    z_64_q8 = layer_s13_mingru_sigmoid_lut(z_logits_64_q11, model)              # S13
    g_64_q8 = layer_s14_mingru_decay_lut(dt_bucket, model)                      # S14
    h_dec_64_q11, h_next_64_q11 = layer_s15_mingru_state_update(                # S15
        h_prev_64_q11, z_64_q8, g_64_q8, hc_64_q11, reset
    )
    h_norm_64_q11 = layer_s16_norm_h(h_next_64_q11, model)                      # S16

    # --- Part D: Regression Head ---
    head0_in_64_a8 = layer_s17_head0_quant_lsq8(h_norm_64_q11, model)           # S17
    head0_32_q11 = layer_s18_head0_linear(head0_in_64_a8, tn_3_q13, model)      # S18
    head1_ln_32_q11 = layer_s19_head1_norm(head0_32_q11, model)                 # S19
    head2_relu_32_q11 = layer_s20_head2_relu(head1_ln_32_q11)                   # S20
    head3_in_32_a8 = layer_s21_head3_quant_lsq8(head2_relu_32_q11, model)       # S21
    delta_3_q11 = layer_s22_head3_linear(head3_in_32_a8, model)                 # S22
    mu_3_q11 = layer_s23_final_mu_add(tdoa_3_q11, delta_3_q11)                  # S23

    if trace is not None:
        trace["tn_q13"] = tn_3_q13
        trace["dp_q13"] = dp_3_q13
        trace["dt_bucket"] = dt_bucket
        trace["dt_feat_q13"] = dt_feat_1_q13
        trace["pos_q11"] = pos_64_q11
        trace["dt_q11"] = dt_64_q11
        trace["x_sum_q11"] = x_sum_64_q11
        trace["x_norm_q11"] = x_norm_64_q11
        trace["lin_z_in_a8"] = lin_z_in_64_a8
        trace["z_logits_q11"] = z_logits_64_q11
        trace["lin_h_in_a8"] = lin_h_in_64_a8
        trace["hc_q11"] = hc_64_q11
        trace["z_q8"] = z_64_q8
        trace["g_q8"] = g_64_q8
        trace["h_dec_q11"] = h_dec_64_q11
        trace["h_next_q11"] = h_next_64_q11
        trace["h_norm_q11"] = h_norm_64_q11
        trace["head0_in_a8"] = head0_in_64_a8
        trace["head0_q11"] = head0_32_q11
        trace["head1_ln_q11"] = head1_ln_32_q11
        trace["head2_relu_q11"] = head2_relu_32_q11
        trace["head3_in_a8"] = head3_in_32_a8
        trace["delta_q11"] = delta_3_q11
        trace["mu_q11"] = mu_3_q11

    return delta_3_q11, mu_3_q11, h_next_64_q11
