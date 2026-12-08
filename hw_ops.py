"""Pure integer / bit-level hardware primitives (NO classes, NO external libs).

Designed for 1-to-1 mechanical translation to C (int16_t / int32_t) and Verilog/SystemVerilog RTL.
Every function uses explicit fixed-size loops, integer bit-shifts, and saturation bounds.
"""

I16_MIN = -32768
I16_MAX = 32767
I32_MIN = -2147483648
I32_MAX = 2147483647

# Fixed architecture dimensions (for static array allocation in C / RTL)
MAX_ANCHORS = 15
CIR_RAW_LEN = 150
CIR_POOLED_LEN = 75
D_MODEL = 64
D_RHO_IN = 128
D_HEAD_HIDDEN = 32
D_COORD = 3
D_POS_IN = 6
D_HEAD0_MAIN = 64
D_HEAD0_TAIL = 3
D_HEAD0_TOTAL = 67
DT_LUT_SIZE = 16
SIG_LUT_SIZE = 64
RSQRT_LUT_SIZE = 64


def clamp_i16(x: int) -> int:
    """Saturate integer to signed 16-bit [-32768, 32767]."""
    if x < I16_MIN:
        return I16_MIN
    if x > I16_MAX:
        return I16_MAX
    return x


def clamp_i32(x: int) -> int:
    """Saturate integer to signed 32-bit [-2147483648, 2147483647]."""
    if x < I32_MIN:
        return I32_MIN
    if x > I32_MAX:
        return I32_MAX
    return x


def rshift_even(v: int, sh: int) -> int:
    """Round-half-to-even right shift (or left shift if sh < 0) saturated to int32."""
    if sh == 0:
        return clamp_i32(v)
    if sh < 0:
        return clamp_i32(v << (-sh))
    half = 1 << (sh - 1)
    mask = (1 << sh) - 1
    rem = v & mask
    q = v >> sh
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return clamp_i32(q)


def apply_csd_i32(val: int, sh: int, terms: list[tuple[int, int]]) -> int:
    """Multiply `val` by CSD constant sum(sgn_i * 2^p_i) >> sh in signed int32."""
    if not terms or val == 0:
        return 0
    max_p = 0
    for _, p in terms:
        if p > max_p:
            max_p = p
    abs_val = -val if val < 0 else val
    bl = abs_val.bit_length()
    pre = bl + max_p - 30
    if pre < 0:
        pre = 0
    v = rshift_even(val, pre) if pre > 0 else val
    acc = 0
    for sgn, p in terms:
        term = v << p
        if sgn > 0:
            acc += term
        else:
            acc -= term
    acc = clamp_i32(acc)
    rem_sh = sh - pre
    return rshift_even(acc, rem_sh)


def dot_apot_row(x: list[int], w_row: list[int], n_in: int, max_bits: int) -> int:
    """Shift-add inner product for one output neuron in int32 (zero hardware multipliers).

    Iterates j = 0 .. n_in - 1, checks explicit bits of |w_row[j]| (5-bit for W4, 9-bit for W8).
    """
    acc = 0
    for j in range(n_in):
        w = w_row[j]
        if w == 0:
            continue
        xj = x[j] if w > 0 else -x[j]
        mag = w if w > 0 else -w
        if mag & 1:
            acc += xj
        if mag & 2:
            acc += xj << 1
        if mag & 4:
            acc += xj << 2
        if mag & 8:
            acc += xj << 3
        if mag & 16:
            acc += xj << 4
        if max_bits > 5 and mag >= 32:
            if mag & 32:
                acc += xj << 5
            if mag & 64:
                acc += xj << 6
            if mag & 128:
                acc += xj << 7
            if mag & 256:
                acc += xj << 8
    return clamp_i32(acc)


def quant_lsq8_vec(x_q11: list[int], n_in: int, aq_exp: int, aq_signed: int) -> list[int]:
    """Quantize Q4.11 s16 vector to 8-bit LSQ code (signed [-128..127] or unsigned [0..255])."""
    qmin = -128 if aq_signed else 0
    qmax = 127 if aq_signed else 255
    sh = 11 + aq_exp
    out = [0] * n_in
    for i in range(n_in):
        q = rshift_even(x_q11[i], sh)
        if q < qmin:
            q = qmin
        elif q > qmax:
            q = qmax
        out[i] = q
    return out


def linear_apot_vec(
    x_codes: list[int],
    w_mat: list[list[int]],
    csd_list: list[tuple[int, list[tuple[int, int]]]],
    bias_q11: list[int],
    in_f: int,
    out_f: int,
    w_bits: int,
) -> list[int]:
    """Execute one dense APoT Linear layer: y[c] = clamp_i16(CSD_c(dot(x, w[c])) + bias[c])."""
    max_bits = 5 if w_bits <= 4 else 9
    out = [0] * out_f
    for c in range(out_f):
        acc = dot_apot_row(x_codes, w_mat[c], in_f, max_bits)
        sh, terms = csd_list[c]
        val = apply_csd_i32(acc, sh, terms) + bias_q11[c]
        out[c] = clamp_i16(val)
    return out


def linear_apot_with_tail_vec(
    x_main_codes: list[int],
    x_tail_q13: list[int],
    w_main_mat: list[list[int]],
    w_tail_mat: list[list[int]],
    csd_list: list[tuple[int, list[tuple[int, int]]]],
    bias_q11: list[int],
    main_f: int,
    tail_f: int,
    tail_shift: int,
    out_f: int,
    w_bits: int,
) -> list[int]:
    """Execute APoT Linear layer with dual-precision input: (acc_main << tail_shift) + acc_tail."""
    max_bits = 5 if w_bits <= 4 else 9
    out = [0] * out_f
    for c in range(out_f):
        acc_m = dot_apot_row(x_main_codes, w_main_mat[c], main_f, max_bits)
        acc_t = dot_apot_row(x_tail_q13, w_tail_mat[c], tail_f, max_bits)
        acc = clamp_i32((acc_m << tail_shift) + acc_t)
        sh, terms = csd_list[c]
        val = apply_csd_i32(acc, sh, terms) + bias_q11[c]
        out[c] = clamp_i16(val)
    return out


def layernorm_int_vec(
    x_q11: list[int],
    gamma_q13: list[int],
    beta_q11: list[int],
    rsqrt_lut_q13: list[int],
    d: int,
    sh_d: int,
) -> list[int]:
    """Pure integer LayerNorm using power-of-2 mean/var shift, MSB bit-scan, and 64-entry rsqrt LUT."""
    # Step 1: mean_q11 = sum(x) >> sh_d
    sx = 0
    for i in range(d):
        sx += x_q11[i]
    mean_q11 = rshift_even(sx, sh_d)

    # Step 2: centered dx_q11 and variance in Q16
    dx_q11 = [0] * d
    sq_sum = 0
    for i in range(d):
        dv = x_q11[i] - mean_q11
        dx_q11[i] = dv
        dv10 = rshift_even(dv, 1)
        sq_sum += rshift_even(dv10 * dv10, sh_d)

    var_q16 = rshift_even(sq_sum, 4) + 1
    vc = var_q16 if var_q16 >= 4 else 4

    # Step 3: MSB integer bit-scan -> even exponent 2k -> mantissa m_q16 in [65536, 262144)
    b = (vc.bit_length() - 1) - 16
    two_k = b & ~1
    k = two_k >> 1
    m_q16 = (vc << (-two_k)) if two_k < 0 else (vc >> two_k)

    # Step 4: 64-bin index for m in [1.0, 4.0) via pure shift-add approx of /3072
    diff = m_q16 - 65536
    if diff < 0:
        diff = 0
    q_div3 = (diff >> 2) + (diff >> 4) + (diff >> 6) + (diff >> 8) + (diff >> 10) + (diff >> 12)
    idx = q_div3 >> 10
    if idx > 63:
        idx = 63

    # Step 5: rsqrt lookup & exponent rescale -> inv_std_q13
    r_q13 = rsqrt_lut_q13[idx]
    inv_std_q13 = (r_q13 << (-k)) if k < 0 else (r_q13 >> k)

    # Step 6: normalize and apply affine gamma/beta -> Q4.11 s16
    out = [0] * d
    for i in range(d):
        norm_q12 = rshift_even(dx_q11[i] * inv_std_q13, 12)
        out[i] = clamp_i16(rshift_even(norm_q12 * gamma_q13[i], 14) + beta_q11[i])
    return out


def relu_vec(x: list[int], n: int) -> list[int]:
    """Elementwise ReLU on integer vector of length n."""
    out = [0] * n
    for i in range(n):
        v = x[i]
        out[i] = v if v > 0 else 0
    return out
