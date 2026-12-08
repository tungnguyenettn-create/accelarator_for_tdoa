"""Generate test vectors from real .mem golden vectors + boundary cases for all 12 auxiliary RTL blocks."""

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


def clamp_s16(x: int) -> int:
    return -32768 if x < -32768 else (32767 if x > 32767 else x)


def rshift_even(v: int, sh: int) -> int:
    if sh == 0:
        return v
    half = 1 << (sh - 1)
    mask = (1 << sh) - 1
    rem = v & mask
    q = v >> sh
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return q


def main() -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((GVEC_DIR / "manifest.json").read_text())
    gv = read_gvec(GVEC_DIR / "s100_racks2_p00026.mem")
    # Build an explicit synthetic reset=1 test case derived from gv
    gv_reset = list(gv)
    gv_reset[0x0003] = 1
    gv_reset[0x0224 : 0x0227] = [0, 0, 0]
    gv_reset[0x0228] = 0
    gv_reset[0x0229] = 0
    for i in range(64):
        z_i = wire_u(gv[0x0430 + i], 16)
        hc_i = wire_s(gv[0x03F0 + i], 16)
        gv_reset[0x04B0 + i] = 0
        gv_reset[0x04F0 + i] = wire_u(clamp_s16(rshift_even(z_i * hc_i, 8)), 32)

    n_anc = gv[0x0004]

    # 1. e1_avgpool1d_2.vec (all anchors of gv)
    with open(VEC_DIR / "e1_avgpool1d_2.vec", "w") as f:
        f.write(f"{n_anc}\n")
        for a in range(n_anc):
            base = 0x0700 + a * 0x0200
            cir = [wire_u(gv[base + 0x001 + i], 16) for i in range(150)]
            pooled = [wire_u(gv[base + 0x097 + i], 16) for i in range(75)]
            f.write(" ".join(str(x) for x in cir) + "\n")
            f.write(" ".join(str(x) for x in pooled) + "\n")

    # 2. e3_add_spatial_emb.vec (all anchors of gv)
    with open(VEC_DIR / "e3_add_spatial_emb.vec", "w") as f:
        f.write(f"{n_anc}\n")
        for a in range(n_anc):
            base = 0x0700 + a * 0x0200
            anc_idx = gv[base + 0x000]
            tok = [wire_s(gv[base + 0x0E2 + i], 16) for i in range(64)]
            tok_sp = [wire_s(gv[base + 0x122 + i], 16) for i in range(64)]
            f.write(f"{anc_idx}\n")
            f.write(" ".join(str(x) for x in tok) + "\n")
            f.write(" ".join(str(x) for x in tok_sp) + "\n")

    # 3. e7_deepsets_pool_step.vec (multi-anchor sequence -> final H_MAX, H_SUM)
    with open(VEC_DIR / "e7_deepsets_pool_step.vec", "w") as f:
        f.write(f"{n_anc}\n")
        for a in range(n_anc):
            base = 0x0700 + a * 0x0200
            phi_relu = [wire_s(gv[base + 0x1A2 + i], 16) for i in range(64)]
            f.write(" ".join(str(x) for x in phi_relu) + "\n")
        f.write(" ".join(str(wire_s(gv[0x0060 + i], 16)) for i in range(64)) + "\n")
        f.write(" ".join(str(wire_s(gv[0x00A0 + i], 32)) for i in range(64)) + "\n")

    # 4. e8_deepsets_mean.vec
    with open(VEC_DIR / "e8_deepsets_mean.vec", "w") as f:
        f.write(f"{n_anc}\n")
        f.write(" ".join(str(wire_s(gv[0x00A0 + i], 32)) for i in range(64)) + "\n")
        f.write(" ".join(str(wire_s(gv[0x00E0 + i], 16)) for i in range(64)) + "\n")

    # 5. s1_geom_tn.vec (test on 10 golden vectors)
    with open(VEC_DIR / "s1_geom_tn.vec", "w") as f:
        f.write("10\n")
        for row in manifest["samples"][:10]:
            g = read_gvec(GVEC_DIR / row["mem_file"])
            tdoa = [wire_s(g[0x0010 + i], 32) for i in range(3)]
            tn = [wire_s(g[0x0220 + i], 16) for i in range(3)]
            f.write(" ".join(str(v) for v in tdoa) + " " + " ".join(str(v) for v in tn) + "\n")

    # 6. s2_geom_dp.vec (10 golden vectors including reset=1)
    dp_gvs = [gv_reset] + [read_gvec(GVEC_DIR / row["mem_file"]) for row in manifest["samples"][:9]]
    with open(VEC_DIR / "s2_geom_dp.vec", "w") as f:
        f.write(f"{len(dp_gvs)}\n")
        for g in dp_gvs:
            rst = g[0x0003]
            t = [wire_s(g[0x0010 + i], 32) for i in range(3)]
            p = [wire_s(g[0x0014 + i], 32) for i in range(3)]
            dp = [wire_s(g[0x0224 + i], 16) for i in range(3)]
            f.write(f"{rst} " + " ".join(str(v) for v in t + p + dp) + "\n")

    # 7. s3_s4_dt_lut.vec (20 golden vectors including reset=1 & high buckets)
    dt_gvs = [gv_reset] + [read_gvec(GVEC_DIR / row["mem_file"]) for row in manifest["samples"][:19]]
    with open(VEC_DIR / "s3_s4_dt_lut.vec", "w") as f:
        f.write(f"{len(dt_gvs)}\n")
        for g in dt_gvs:
            rst = g[0x0003]
            dt = wire_s(g[0x0005], 32)
            bkt = g[0x0228]
            feat = wire_s(g[0x0229], 16)
            f.write(f"{rst} {dt} {bkt} {feat}\n")

    # 8. s7_fuse_sum.vec
    with open(VEC_DIR / "s7_fuse_sum.vec", "w") as f:
        f.write(" ".join(str(wire_s(gv[0x01E0 + i], 16)) for i in range(64)) + "\n")
        f.write(" ".join(str(wire_s(gv[0x0230 + i], 16)) for i in range(64)) + "\n")
        f.write(" ".join(str(wire_s(gv[0x0270 + i], 16)) for i in range(64)) + "\n")
        f.write(" ".join(str(wire_s(gv[0x02B0 + i], 16)) for i in range(64)) + "\n")

    # 9. s13_mingru_sigmoid_lut.vec
    with open(VEC_DIR / "s13_mingru_sigmoid_lut.vec", "w") as f:
        f.write(" ".join(str(wire_s(gv[0x0370 + i], 16)) for i in range(64)) + "\n")
        f.write(" ".join(str(wire_u(gv[0x0430 + i], 16)) for i in range(64)) + "\n")

    # 10. s14_mingru_decay_lut.vec
    with open(VEC_DIR / "s14_mingru_decay_lut.vec", "w") as f:
        f.write(f"{gv[0x0228]}\n")
        f.write(" ".join(str(wire_u(gv[0x0470 + i], 16)) for i in range(64)) + "\n")

    # 11. s15_mingru_state_update.vec (test both reset=0 gv and reset=1 gv_reset)
    with open(VEC_DIR / "s15_mingru_state_update.vec", "w") as f:
        f.write("2\n")
        for g in (gv, gv_reset):
            f.write(f"{g[0x0003]}\n")
            f.write(" ".join(str(wire_s(g[0x0020 + i], 16)) for i in range(64)) + "\n")
            f.write(" ".join(str(wire_u(g[0x0430 + i], 16)) for i in range(64)) + "\n")
            f.write(" ".join(str(wire_u(g[0x0470 + i], 16)) for i in range(64)) + "\n")
            f.write(" ".join(str(wire_s(g[0x03F0 + i], 16)) for i in range(64)) + "\n")
            f.write(" ".join(str(wire_s(g[0x04B0 + i], 16)) for i in range(64)) + "\n")
            f.write(" ".join(str(wire_s(g[0x04F0 + i], 16)) for i in range(64)) + "\n")

    # 12. s23_final_mu_add.vec (10 golden vectors)
    with open(VEC_DIR / "s23_final_mu_add.vec", "w") as f:
        f.write("10\n")
        for row in manifest["samples"][:10]:
            g = read_gvec(GVEC_DIR / row["mem_file"])
            t = [wire_s(g[0x0010 + i], 32) for i in range(3)]
            d = [wire_s(g[0x0630 + i], 16) for i in range(3)]
            m = [wire_s(g[0x0634 + i], 32) for i in range(3)]
            f.write(" ".join(str(v) for v in t + d + m) + "\n")

    print("[AUX VEC] Generated 12 auxiliary RTL vector files")


if __name__ == "__main__":
    main()
