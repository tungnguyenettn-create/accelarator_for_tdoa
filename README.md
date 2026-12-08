# `sim_py` — Explicit Layer-by-Layer Integer Simulator (C / RTL Blueprint)

Thư mục này là bản tách nhỏ từ `../int_sim.py`, **không dùng class**, **mỗi hàm = đúng 1 layer hoặc 1 phép toán phần cứng**, dùng mảng/số nguyên tĩnh để chuyển sang C (`int16_t` / `int32_t`) hoặc RTL (Verilog/SystemVerilog) một cách thuần túy thủ công.

## 1. Cấu trúc file trong `sim_py/`

- `hw_ops.py`: Các phép toán nguyên thủy phần cứng (`clamp_i16`, `clamp_i32`, `rshift_even`, `apply_csd_i32`, `dot_apot_row`, `quant_lsq8_vec`, `linear_apot_vec`, `linear_apot_with_tail_vec`, `layernorm_int_vec`, `relu_vec`).
- `hex_loader.py`: Đọc `.hex` sang `dict` phẳng (tương đương `struct` chứa mảng tĩnh trong C hoặc ROM/BRAM init trong RTL).
- `model_layers.py`: **35 hàm tầng riêng biệt** (`E1..E12` và `S1..S23`), tách tường minh vòng lặp qua các anchor và từng bước forward.
- `run_sim.py`: Kiểm chứng bit-exact 200 golden vectors (`golden_out/`) và chạy đánh giá toàn tập `RACKS2`.
- Dữ liệu đi kèm (độc lập hoàn toàn): `model_*.hex`, `racks1_*.hex`, `racks2_*.hex`, `int_sim_verify.json`, `golden_out/`.

## 2. Luồng chạy tường minh (1 Packet)

### Phần A: Encoder qua vòng lặp các Active Anchors (`a = 0 .. n_anc - 1`, `n_anc` tối đa `15`)

Với mỗi anchor `(anc_idx, cir_150_q13)` trong vòng lặp:
1. `E1` `layer_e1_avgpool1d_2`: `u16 Q2.13 [150]` -> `u16 Q2.13 [75]` (cộng cặp, `>> 1` round-half-even).
2. `E2` `layer_e2_tok_linear`: `u16 Q2.13 [75]` -> `s16 Q4.11 [64]` (Linear `75->64`, W4 APoT, 5-bit mag).
3. `E3` `layer_e3_add_spatial_emb`: `s16 Q4.11 [64]` + `SPATIAL_Q11[anc_idx]` -> `s16 Q4.11 [64]`.
4. `E4` `layer_e4_phi_quant_lsq8`: `s16 Q4.11 [64]` -> `s8 [-128..127] [64]` (`rshift_even >> 5`, `aq_exp=-6`).
5. `E5` `layer_e5_phi_linear`: `s8 [64]` -> `s16 Q4.11 [64]` (Linear `64->64`, W4 APoT).
6. `E6` `layer_e6_phi_relu`: `s16 Q4.11 [64]` -> `s16 Q4.11 [64]` (`max(0, x)`).
7. `E7` `layer_e7_deepsets_pool_step`: cập nhật `h_max_64` (`s16 [64]`) và cộng dồn `h_sum_64_q32` (`s32 [64]`).

Sau khi kết thúc vòng lặp anchor:
8. `E8` `layer_e8_deepsets_mean`: `h_sum_64_q32` * `INV_N_LUT[n_anc]` (CSD) -> `h_mean_64_q11` (`s16 Q4.11 [64]`).
9. `E9` `layer_e9_concat_max_mean`: ghép `[h_max_64, h_mean_64]` -> `s16 Q4.11 [128]`.
10. `E10` `layer_e10_rho_quant_lsq8`: `s16 Q4.11 [128]` -> `u8 [0..255] [128]` (`rshift_even >> 5`, `aq_exp=-6`).
11. `E11` `layer_e11_rho_linear`: `u8 [128]` -> `s16 Q4.11 [64]` (Linear `128->64`, W4 APoT).
12. `E12` `layer_e12_norm_s`: `IntLayerNorm("norm_s", D=64, sh_d=6)` -> `s_64_q11` (`s16 Q4.11 [64]`).

### Phần B: Geometry, Delta-t & Input Fusion

13. `S1` `layer_s1_geom_tn`: `tdoa_3_q11` (`s32 [3]`) * `INV_SCALE_CSD[0..2]` -> `tn_3_q13` (`s16 Q2.13 [3]`).
14. `S2` `layer_s2_geom_dp`: `(tdoa - prev_tdoa) << 3` clamp `[-8192, 8192]` (hoặc `0` nếu `reset`) -> `dp_3_q13` (`s16 Q2.13 [3]`).
15. `S3` `layer_s3_dt_bucket`: so sánh `dt_q16` với 14 ngưỡng `DT_THR_Q16` -> `dt_bucket` (`0..15`, hoặc `0` nếu `reset`).
16. `S4` `layer_s4_log1p_dt_lut`: tra bảng `LOG1P_LUT_Q13[dt_bucket]` -> `dt_feat_1_q13` (`s16 Q2.13 [1]`).
17. `S5` `layer_s5_pos_linear`: ghép `[tn_3_q13, dp_3_q13]` (`[6]`) -> Linear `6->64` W4 APoT -> `pos_64_q11` (`s16 Q4.11 [64]`).
18. `S6` `layer_s6_dt_linear`: `dt_feat_1_q13` (`[1]`) -> Linear `1->64` W4 APoT -> `dt_64_q11` (`s16 Q4.11 [64]`).
19. `S7` `layer_s7_fuse_sum`: `clamp_i16(s_64_q11 + pos_64_q11 + dt_64_q11)` -> `x_sum_64_q11` (`s16 Q4.11 [64]`).
20. `S8` `layer_s8_norm_x`: `IntLayerNorm("norm_x", D=64, sh_d=6)` -> `x_norm_64_q11` (`s16 Q4.11 [64]`).

### Phần C: MinGRU Temporal Cell

21. `S9` `layer_s9_lin_z_quant_lsq8`: `s16 Q4.11 [64]` -> `s8 [-128..127] [64]` (`rshift_even >> 7`, `aq_exp=-4`).
22. `S10` `layer_s10_lin_z_linear`: `s8 [64]` -> Linear `64->64` W4 APoT -> `z_logits_64_q11` (`s16 Q4.11 [64]`).
23. `S11` `layer_s11_lin_h_quant_lsq8`: `s16 Q4.11 [64]` -> `s8 [-128..127] [64]` (`rshift_even >> 6`, `aq_exp=-5`).
24. `S12` `layer_s12_lin_h_linear`: `s8 [64]` -> Linear `64->64` W4 APoT -> `hc_64_q11` (`s16 Q4.11 [64]`).
25. `S13` `layer_s13_mingru_sigmoid_lut`: `z_logits` (`+12288`, shift-add `/384`, clamp `0..63`) -> `SIG_LUT_Q8` -> `z_64_q8` (`u16 Q0.8 [64]`).
26. `S14` `layer_s14_mingru_decay_lut`: tra hàng `DECAY_LUT_Q8[dt_bucket]` -> `g_64_q8` (`u16 Q0.8 [64]`).
27. `S15` `layer_s15_mingru_state_update`:
    - `h_dec[c] = 0 if reset else rshift_even(g[c] * h_prev[c], 8)`
    - `h_next[c] = clamp_i16(rshift_even((256 - z[c]) * h_dec[c] + z[c] * hc[c], 8))`
28. `S16` `layer_s16_norm_h`: `IntLayerNorm("norm_h", D=64, sh_d=6)` -> `h_norm_64_q11` (`s16 Q4.11 [64]`).

### Phần D: Regression Head

29. `S17` `layer_s17_head0_quant_lsq8`: `s16 Q4.11 [64]` -> `s8 [-128..127] [64]` (`rshift_even >> 6`, `aq_exp=-5`).
30. `S18` `layer_s18_head0_linear`: `head0_in [64]` (`s8`) + `tn_3_q13 [3]` (`s16 Q2.13`) -> Linear `67->32` W8 APoT (`(acc_main << 8) + acc_tail`) -> `head0_32_q11` (`s16 Q4.11 [32]`).
31. `S19` `layer_s19_head1_norm`: `IntLayerNorm("head.1", D=32, sh_d=5)` -> `head1_ln_32_q11` (`s16 Q4.11 [32]`).
32. `S20` `layer_s20_head2_relu`: `ReLU [32]` -> `head2_relu_32_q11` (`s16 Q4.11 [32]`).
33. `S21` `layer_s21_head3_quant_lsq8`: `s16 Q4.11 [32]` -> `u8 [0..255] [32]` (`rshift_even >> 6`, `aq_exp=-5`).
34. `S22` `layer_s22_head3_linear`: `u8 [32]` -> Linear `32->3` W8 APoT -> `delta_3_q11` (`s16 Q4.11 [3]`).
35. `S23` `layer_s23_final_mu_add`: `clamp_i32(tdoa_3_q11 + delta_3_q11)` -> `mu_3_q11` (`s32 Q4.11 [3]`).

## 3. Chạy kiểm chứng

```bash
cd sim_py
python3 run_sim.py --verify-golden   # Kiểm chứng bit-exact 200 golden vectors
python3 run_sim.py                   # Verify golden + chạy full RACKS2 (6888 gói)
```
