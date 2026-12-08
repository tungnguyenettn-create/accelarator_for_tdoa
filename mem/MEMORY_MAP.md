# Verilog `$readmemh` Memory Map (`sim_py/mem/`)

Tất cả file `.hex` gốc đã được tách và chuyển sang định dạng `.mem` chuẩn Verilog `$readmemh`:
- Mỗi file `.mem` chỉ chứa **đúng 1 độ rộng bit đồng nhất** (`8b`, `16b`, `32b`, hoặc `64b`).
- Chỉ dùng chữ số hex viết hoa + comment `//` + (với golden vector) chỉ thị địa chỉ `@HEX_ADDR` theo chuẩn IEEE 1364 / SystemVerilog.

## 1. Cấu trúc gói CSD 64-bit (`*_csd.mem`, `inv_scale_csd.mem`, `inv_n_lut.mem`)

Mỗi hằng số CSD được nén thành 1 từ **64-bit (`reg [63:0]`)** (16 ký tự hex):
- `[63:56]` (`8 bit`, unsigned): `sh` — số bit dịch phải cuối cùng (`0..29`)
- `[55:48]` (`8 bit`, unsigned): `n_terms` — số số hạng shift-add hợp lệ (`0..6`)
- `[8*t + 7 : 8*t]` với `t = 0..5`: thông tin số hạng thứ `t`:
  - bit `[4]`: `sgn_neg` (`0` = cộng `+`, `1` = trừ `-`)
  - bits `[3:0]`: `p` (`0..15` — dịch trái `<< p`)

## 1b. Cấu trúc gói trọng số APoT 2-term 16-bit (`*_w_main.mem`, `*_w_tail.mem`)

Mỗi trọng số APoT (tối đa 2 lũy thừa của 2) được đóng gói thành 1 từ **16-bit (`reg [15:0]`)** phục vụ trực tiếp kiến trúc **2 bộ dịch + 2 bộ cộng**:
- `[12]` (`1 bit`): `sign` (`0` = cộng `+`, `1` = trừ `-`)
- `[9]` (`1 bit`): `en1` (bật bộ dịch thứ hai)
- `[8]` (`1 bit`): `en0` (bật bộ dịch thứ nhất)
- `[7:4]` (`4 bit`, unsigned): `p1` (`0..8`, dịch trái `<< p1`)
- `[3:0]` (`4 bit`, unsigned): `p0` (`0..8`, dịch trái `<< p0`)
- Ví dụ: `w = 0 -> 0000`, `w = -12 = -(2^3 + 2^2) -> 1332`, `w = +384 = +(2^8 + 2^7) -> 0387`.

## 2. Danh sách các ROM của mỗi Model (`mem/model_*/`)

| File `.mem` | Width | Depth | Khai báo Verilog mẫu | Mô tả |
|---|---:|---:|---|---|
| `dt_thr_q16.mem` | 32b | 14 | `reg signed [31:0] dt_thr_q16 [0:13];` | s32 Q16.16 dt thresholds (14 entries) |
| `inv_scale_csd.mem` | 64b | 3 | `reg [63:0] inv_scale_csd [0:2];` | u64 packed CSD for 3D coord inv_scale |
| `spatial_q11.mem` | 16b | 960 | `reg signed [15:0] spatial_q11 [0:959];` | s16 Q4.11 spatial embedding [15 x 64], addr=anc_idx*64+c |
| `inv_n_lut.mem` | 64b | 16 | `reg [63:0] inv_n_lut [0:15];` | u64 packed CSD for 1/n_anc [0..15] |
| `log1p_q13.mem` | 16b | 16 | `reg signed [15:0] log1p_q13 [0:15];` | s16 Q2.13 log1p(dt/dt0) LUT [0..15] |
| `sig_q8.mem` | 8b | 64 | `reg [7:0] sig_q8 [0:63];` | u8 Q0.8 sigmoid LUT [0..63], values 1..255 |
| `decay_q8.mem` | 16b | 1024 | `reg [15:0] decay_q8 [0:1023];` | u16 Q0.8 decay LUT [16 x 64], values 0..256, addr=bucket*64+c |
| `rsqrt_q13.mem` | 16b | 64 | `reg signed [15:0] rsqrt_q13 [0:63];` | s16 Q2.13 rsqrt LUT [0..63] |
| `ln_norm_s_gamma_q13.mem` | 16b | 64 | `reg signed [15:0] ln_norm_s_gamma_q13 [0:63];` | s16 Q2.13 LayerNorm norm_s gamma (D=64) |
| `ln_norm_s_beta_q11.mem` | 16b | 64 | `reg signed [15:0] ln_norm_s_beta_q11 [0:63];` | s16 Q4.11 LayerNorm norm_s beta (D=64) |
| `ln_norm_x_gamma_q13.mem` | 16b | 64 | `reg signed [15:0] ln_norm_x_gamma_q13 [0:63];` | s16 Q2.13 LayerNorm norm_x gamma (D=64) |
| `ln_norm_x_beta_q11.mem` | 16b | 64 | `reg signed [15:0] ln_norm_x_beta_q11 [0:63];` | s16 Q4.11 LayerNorm norm_x beta (D=64) |
| `ln_norm_h_gamma_q13.mem` | 16b | 64 | `reg signed [15:0] ln_norm_h_gamma_q13 [0:63];` | s16 Q2.13 LayerNorm norm_h gamma (D=64) |
| `ln_norm_h_beta_q11.mem` | 16b | 64 | `reg signed [15:0] ln_norm_h_beta_q11 [0:63];` | s16 Q4.11 LayerNorm norm_h beta (D=64) |
| `ln_head_1_gamma_q13.mem` | 16b | 32 | `reg signed [15:0] ln_head_1_gamma_q13 [0:31];` | s16 Q2.13 LayerNorm head.1 gamma (D=32) |
| `ln_head_1_beta_q11.mem` | 16b | 32 | `reg signed [15:0] ln_head_1_beta_q11 [0:31];` | s16 Q4.11 LayerNorm head.1 beta (D=32) |
| `tok_cfg.mem` | 32b | 9 | `reg signed [31:0] tok_cfg [0:8];` | s32 config for tok: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `tok_csd.mem` | 64b | 64 | `reg [63:0] tok_csd [0:63];` | u64 packed CSD scales for tok (64 rows) |
| `tok_bias_q11.mem` | 32b | 64 | `reg signed [31:0] tok_bias_q11 [0:63];` | s32 Q4.11 bias for tok (64 rows) |
| `tok_w_main.mem` | 16b | 4800 | `reg [15:0] tok_w_main [0:4799];` | u16 APoT 2-term W4 main weights for tok [64 x 75] |
| `mix_phi_0_cfg.mem` | 32b | 9 | `reg signed [31:0] mix_phi_0_cfg [0:8];` | s32 config for mix.phi.0: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `mix_phi_0_csd.mem` | 64b | 64 | `reg [63:0] mix_phi_0_csd [0:63];` | u64 packed CSD scales for mix.phi.0 (64 rows) |
| `mix_phi_0_bias_q11.mem` | 32b | 64 | `reg signed [31:0] mix_phi_0_bias_q11 [0:63];` | s32 Q4.11 bias for mix.phi.0 (64 rows) |
| `mix_phi_0_w_main.mem` | 16b | 4096 | `reg [15:0] mix_phi_0_w_main [0:4095];` | u16 APoT 2-term W4 main weights for mix.phi.0 [64 x 64] |
| `mix_rho_cfg.mem` | 32b | 9 | `reg signed [31:0] mix_rho_cfg [0:8];` | s32 config for mix.rho: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `mix_rho_csd.mem` | 64b | 64 | `reg [63:0] mix_rho_csd [0:63];` | u64 packed CSD scales for mix.rho (64 rows) |
| `mix_rho_bias_q11.mem` | 32b | 64 | `reg signed [31:0] mix_rho_bias_q11 [0:63];` | s32 Q4.11 bias for mix.rho (64 rows) |
| `mix_rho_w_main.mem` | 16b | 8192 | `reg [15:0] mix_rho_w_main [0:8191];` | u16 APoT 2-term W4 main weights for mix.rho [64 x 128] |
| `pos_cfg.mem` | 32b | 9 | `reg signed [31:0] pos_cfg [0:8];` | s32 config for pos: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `pos_csd.mem` | 64b | 64 | `reg [63:0] pos_csd [0:63];` | u64 packed CSD scales for pos (64 rows) |
| `pos_bias_q11.mem` | 32b | 64 | `reg signed [31:0] pos_bias_q11 [0:63];` | s32 Q4.11 bias for pos (64 rows) |
| `pos_w_main.mem` | 16b | 384 | `reg [15:0] pos_w_main [0:383];` | u16 APoT 2-term W4 main weights for pos [64 x 6] |
| `dt_in_cfg.mem` | 32b | 9 | `reg signed [31:0] dt_in_cfg [0:8];` | s32 config for dt_in: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `dt_in_csd.mem` | 64b | 64 | `reg [63:0] dt_in_csd [0:63];` | u64 packed CSD scales for dt_in (64 rows) |
| `dt_in_bias_q11.mem` | 32b | 64 | `reg signed [31:0] dt_in_bias_q11 [0:63];` | s32 Q4.11 bias for dt_in (64 rows) |
| `dt_in_w_main.mem` | 16b | 64 | `reg [15:0] dt_in_w_main [0:63];` | u16 APoT 2-term W4 main weights for dt_in [64 x 1] |
| `temporal_lin_z_cfg.mem` | 32b | 9 | `reg signed [31:0] temporal_lin_z_cfg [0:8];` | s32 config for temporal.lin_z: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `temporal_lin_z_csd.mem` | 64b | 64 | `reg [63:0] temporal_lin_z_csd [0:63];` | u64 packed CSD scales for temporal.lin_z (64 rows) |
| `temporal_lin_z_bias_q11.mem` | 32b | 64 | `reg signed [31:0] temporal_lin_z_bias_q11 [0:63];` | s32 Q4.11 bias for temporal.lin_z (64 rows) |
| `temporal_lin_z_w_main.mem` | 16b | 4096 | `reg [15:0] temporal_lin_z_w_main [0:4095];` | u16 APoT 2-term W4 main weights for temporal.lin_z [64 x 64] |
| `temporal_lin_h_cfg.mem` | 32b | 9 | `reg signed [31:0] temporal_lin_h_cfg [0:8];` | s32 config for temporal.lin_h: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `temporal_lin_h_csd.mem` | 64b | 64 | `reg [63:0] temporal_lin_h_csd [0:63];` | u64 packed CSD scales for temporal.lin_h (64 rows) |
| `temporal_lin_h_bias_q11.mem` | 32b | 64 | `reg signed [31:0] temporal_lin_h_bias_q11 [0:63];` | s32 Q4.11 bias for temporal.lin_h (64 rows) |
| `temporal_lin_h_w_main.mem` | 16b | 4096 | `reg [15:0] temporal_lin_h_w_main [0:4095];` | u16 APoT 2-term W4 main weights for temporal.lin_h [64 x 64] |
| `head_0_cfg.mem` | 32b | 9 | `reg signed [31:0] head_0_cfg [0:8];` | s32 config for head.0: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `head_0_csd.mem` | 64b | 32 | `reg [63:0] head_0_csd [0:31];` | u64 packed CSD scales for head.0 (32 rows) |
| `head_0_bias_q11.mem` | 32b | 32 | `reg signed [31:0] head_0_bias_q11 [0:31];` | s32 Q4.11 bias for head.0 (32 rows) |
| `head_0_w_main.mem` | 16b | 2048 | `reg [15:0] head_0_w_main [0:2047];` | u16 APoT 2-term W8 main weights for head.0 [32 x 64] |
| `head_0_w_tail.mem` | 16b | 96 | `reg [15:0] head_0_w_tail [0:95];` | u16 APoT 2-term W8 tail weights for head.0 [32 x 3] |
| `head_3_cfg.mem` | 32b | 9 | `reg signed [31:0] head_3_cfg [0:8];` | s32 config for head.3: [in_f, main_f, out_f, w_bits, aq_exp, aq_signed, tail_dims, tail_shift, aq_is_lsq8] |
| `head_3_csd.mem` | 64b | 3 | `reg [63:0] head_3_csd [0:2];` | u64 packed CSD scales for head.3 (3 rows) |
| `head_3_bias_q11.mem` | 32b | 3 | `reg signed [31:0] head_3_bias_q11 [0:2];` | s32 Q4.11 bias for head.3 (3 rows) |
| `head_3_w_main.mem` | 16b | 96 | `reg [15:0] head_3_w_main [0:95];` | u16 APoT 2-term W8 main weights for head.3 [3 x 32] |

## 3. Dataset Stream Memories (`mem/racks{1,2}_*.mem`)

| File `.mem` | Width | Depth | Mô tả |
|---|---:|---:|---|
| `racks1_pkt.mem` | 32b | 130760 | 13076 packets x 10 từ 32-bit |
| `racks1_cir.mem` | 16b | 12301938 | Luồng CIR nén: `[pid_lo, avail_mask, n_anc, (anc_idx, 150x u16)...]` |
| `racks1_cir_idx.mem` | 32b | 13076 | Offset từ 16-bit bắt đầu mỗi `pid` trong `racks1_cir.mem` |
| `racks2_pkt.mem` | 32b | 68880 | 6888 packets x 10 từ 32-bit |
| `racks2_cir.mem` | 16b | 5142131 | Luồng CIR nén: `[pid_lo, avail_mask, n_anc, (anc_idx, 150x u16)...]` |
| `racks2_cir_idx.mem` | 32b | 6888 | Offset từ 16-bit bắt đầu mỗi `pid` trong `racks2_cir.mem` |

## 4. Golden Testbench Vectors (`mem/golden_vectors/*.mem`)

Nạp toàn bộ 1 vector testbench bằng 1 lệnh Verilog duy nhất:
```systemverilog
reg [31:0] gvec_mem [0:9471];
$readmemh("mem/golden_vectors/s100_racks2_p00026.mem", gvec_mem);
```
Địa chỉ cố định (`@0000` .. `@24FF`):
- `@0000` (6 từ): `META` (`[dataset_id, pid, seg_id, reset, n_anc, dt_q16]`)
- `@0010` (3 từ): `TDOA_Q11` (`s32`)
- `@0014` (3 từ): `PREV_TDOA_Q11` (`s32`)
- `@0018` (3 từ): `GT_Q11` (`s32`)
- `@0020` (64 từ): `H_PREV_Q11` (`s16`)
- `@0060` (64 từ): `H_MAX_Q11` (`s16`)
- `@00A0` (64 từ): `H_SUM_Q32` (`s32`)
- `@00E0` (64 từ): `H_MEAN_Q11` (`s16`)
- `@0120` (128 từ): `RHO_IN_A8` (`u16`)
- `@01A0` (64 từ): `RHO_Q11` (`s16`)
- `@01E0` (64 từ): `S_Q11` (`s16`)
- `@0220` (3 từ): `TN_Q13` (`s16`)
- `@0224` (3 từ): `DP_Q13` (`s16`)
- `@0228` (1 từ): `DT_BUCKET` (`hex`)
- `@0229` (1 từ): `DT_FEAT_Q13` (`s16`)
- `@0230` (64 từ): `POS_Q11` (`s16`)
- `@0270` (64 từ): `DT_Q11` (`s16`)
- `@02B0` (64 từ): `X_SUM_Q11` (`s16`)
- `@02F0` (64 từ): `X_NORM_Q11` (`s16`)
- `@0330` (64 từ): `LIN_Z_IN_A8` (`s16`)
- `@0370` (64 từ): `Z_LOGITS_Q11` (`s16`)
- `@03B0` (64 từ): `LIN_H_IN_A8` (`s16`)
- `@03F0` (64 từ): `HC_Q11` (`s16`)
- `@0430` (64 từ): `Z_Q8` (`u16`)
- `@0470` (64 từ): `G_Q8` (`u16`)
- `@04B0` (64 từ): `H_DEC_Q11` (`s16`)
- `@04F0` (64 từ): `H_NEXT_Q11` (`s16`)
- `@0530` (64 từ): `H_NORM_Q11` (`s16`)
- `@0570` (64 từ): `HEAD0_IN_A8` (`s16`)
- `@05B0` (32 từ): `HEAD0_Q11` (`s16`)
- `@05D0` (32 từ): `HEAD1_LN_Q11` (`s16`)
- `@05F0` (32 từ): `HEAD2_RELU_Q11` (`s16`)
- `@0610` (32 từ): `HEAD3_IN_A8` (`u16`)
- `@0630` (3 từ): `DELTA_Q11` (`s16`)
- `@0634` (3 từ): `MU_Q11` (`s32`)
- `@0700 + a*0x200` (`a=0..n_anc-1`): `ANC_IDX` (`+0x000`), `ANC_CIR_Q13` (`+0x001`, 150), `ANC_POOLED_Q13` (`+0x097`, 75), `ANC_TOK_Q11` (`+0x0E2`, 64), `ANC_TOK_SP_Q11` (`+0x122`, 64), `ANC_PHI_IN_A8` (`+0x162`, 64), `ANC_PHI_RELU_Q11` (`+0x1A2`, 64)
