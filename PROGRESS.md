# G3-Lite Hardware Accelerator — Progress & Architecture Report

**Workspace:** `/home/mpeclab/Downloads/Thuan/quant/out_int_sim/sim_py`  
**Target Architecture:** Flat Sequential Multiplierless-Linear FSMD (`g3lite_top`)  
**Verification Status:** **24/24 Verilator (`-Wall`) suites PASS** (`200/200` golden packets + `100/100` uniform-CIR stream packets bit-exact)

---

## 1. Tổng quan những gì đã hoàn thành

1. **Chuẩn hóa dữ liệu & Bộ nhớ `.mem` (`convert_hex_to_mem.py`, `pack_model_roms.py`)**
   - Chuyển đổi toàn bộ trọng số, CSD, bias, LUT và 200 vector kiểm thử sang định dạng `.mem` (`$readmemh`) tại `mem/model_full_tokw4/` (tổng **31,677** từ gốc + 4 bank ROM gộp `packed_*.mem`).
   - Áp dụng mã hóa **2-term APoT** (gốc `u16`: `[12]=sign`, `[9]=en1`, `[8]=en0`, `[7:4]=p1`, `[3:0]=p0`, nay đã chuẩn hóa toàn bộ sang **8-bit lossless `[7:0]`**) giới hạn đúng **2 bộ dịch + 2 bộ cộng** trong `dot_apot_row`, và nén scale đầu ra về **tối đa 6 hạng tử CSD** (`64-bit word`) trong `apply_csd_i32`.
   - Đối chiếu bit-exact 100% ở cấp Python (`hardware_rtl_walkthrough.ipynb`) trên cả 200/200 golden vectors qua đủ 35 stage (`E1..E12`, `S1..S23`).

2. **Thiết kế & Kiểm thử RTL từng module (`rtl/*.v`, `rtl/tb/tb_*.cpp`)**
   - Tách thành **24 bộ testbench Verilator (`-Wall`, 0 warnings/errors)**:
     - **Khối toán tử cơ bản (`hw_ops`)**: `clamp_i16`, `clamp_i32`, `rshift_even`, `apply_csd_i32`, `dot_apot_row`, `quant_lsq8_vec`, `relu_vec`, `linear_apot_vec`, `linear_apot_with_tail_vec`, `layernorm_int_vec`.
     - **Khối bộ nhớ**: `sync_rom`, `sync_dp_ram` (`mem_subsys_test` kiểm tra simultaneous R+W và 16 ROM bank / 17,553 từ).
     - **12 khối phụ trợ tuần tự**: `e1_avgpool1d_2`, `e3_add_spatial_emb`, `e7_deepsets_pool_step`, `e8_deepsets_mean`, `s1_geom_tn`, `s2_geom_dp`, `s3_s4_dt_lut`, `s7_fuse_sum`, `s13_mingru_sigmoid_lut`, `s14_mingru_decay_lut`, `s15_mingru_state_update`, `s23_final_mu_add`.
     - **Toàn hệ thống (`g3lite_top`)**: 200/200 golden vectors (`n_anc = 3..9`) + 100/100 uniform-CIR random stream packets (`n_anc = 1..15`, giữ liên tục `h_state` qua stream).

3. **Tối ưu phần cứng đợt 1 (đã implement & re-verify bit-exact)**
   - Viết lại `rshift_even.v` dùng chung 1 barrel right-shifter 48-bit + thermometer sticky mask 30-bit (bỏ 64-bit shifter/adder/comparator).
   - Dùng chung **1 `rshift_even`** giữa pre-shift và post-shift bên trong `apply_csd_i32.v`, đồng thời mở cổng `USE_EXT_RSH=1` để **4 khối (`u_linear`, `u_e8`, `u_s1`, `u_quant`) chia sẻ duy nhất 1 `u_shared_rshift`** trên `g3lite_top.v`.
   - Gộp 2 bản `dot_apot_row` (`u_dot_main`, `u_dot_tail`) bên trong `linear_apot_with_tail_vec.v` thành 1 bản dùng chung, bỏ barrel shifter `tail_shift` thay bằng MUX `0` vs `<< 8`.
   - Thêm 1 tầng pipeline trong `layernorm_int_vec.v` (`S_VAR_CALC` $\rightarrow$ `S_VAR_CALC2`), tách chuỗi MSB scan 28-bit khỏi phép dịch + chia 3; chuyển `dx_mem` (`64×17`) sang `sync_dp_ram` (`FORCE_BRAM=1`).
   - **[ĐÃ HOÀN THÀNH] Chuyển hẳn toàn bộ 27,968 trọng số (`W4` + `W8`) từ 16-bit sang chuẩn 8-bit lossless (`*_8b.mem` + bus `w_rdata[7:0]`)**: `sign` (1b) + `term0` (4b) + `term1` (3b), giải mã trực tiếp bằng vài cổng logic trong `dot_apot_row.v` (0 chu kỳ trễ), cắt giảm **50%** dung lượng trọng số mà vẫn giữ **100% bit-exact** trên cả Verilator (24/24 suites) và `hardware_rtl_walkthrough.ipynb`.

4. **Tổng hợp FPGA (Tang Nano 20K `GW2AR-LV18QN88C8/I7`) & ASIC (`Yosys`)**
   - Đã chạy `yosys` + `nextpnr-himbaechel` qua wrapper bus 26 chân `g3lite_tn20k_wrap.v` + `tang_nano_20k.cst`.
   - Đã chạy Yosys ASIC synthesis (`aigmap`, `cmos2`, `cmos`) kèm thống kê cổng từng module để định hướng cắt dưới 15–25 kGE.

---

## 2. Kiến trúc FSMD hiện tại (`g3lite_top`)

Hệ thống được thiết kế theo mô hình **FSMD phẳng tuần tự (Flat Sequential Finite-State Machine with Datapath)**: chỉ duy nhất 1 stage hoạt động tại mỗi chu kỳ, giúp tái sử dụng phần cứng tối đa giữa 35 tầng tính toán.

### 2.1. Sơ đồ khối tổng thể (Datapath + Memory + Control FSM)

```
                   +-------------------------------------------+
                   |         MASTER FSM (40 States)            |
                   |  ST_IDLE -> [Anchor Loop E1..E7]          |
                   |  -> E8..E12 -> S1..S23 -> ST_DONE         |
                   +---------------------+---------------------+
                                         | (lin_id, ln_id, start/done, mux sel)
         +-------------------------------+-------------------------------+
         v                               v                               v
+-------------------+       +-------------------------+       +--------------------+
| SHARED ENGINES    |       | AUXILIARY BLOCKS (12x)  |       | SCRATCHPAD & ROMs  |
| - linear_tail_vec |       | - E1, E3, E7, E8        |       | - 12 sync_rom      |
| - layernorm_vec   | <===> | - S1, S2, S3_S4, S7     | <===> |   (4 packed banks  |
| - quant_lsq8_vec  |       | - S13, S14, S15, S23    |       |    + 8 weight/LUT) |
| - relu_vec        |       |                         |       | - 13 sync_dp_ram   |
| - u_shared_rshift |       | (Time-muxed via FSM)    |       |   (buf_a/b + vecs) |
+-------------------+       +-------------------------+       +--------------------+
```

### 2.2. Luồng điều khiển Master FSM (`ST_IDLE` $\rightarrow$ `ST_DONE`)

| Nhóm pha | Trạng thái FSM (`state`) | Tác vụ / Khối thực thi | Đầu vào $\rightarrow$ Đầu ra RAM/Reg |
| :--- | :--- | :--- | :--- |
| Khởi tạo | `ST_IDLE` | Chốt `n_anc`, `dt`, `tdoa[0..2]`, `prev[0..2]`, `reset_flag` | External inputs $\rightarrow$ regs |
| **Vòng lặp Anchor** | `ST_ANC_WAIT` | Nạp `cur_anc_idx = anc_idx_tbl[anc_cnt]` (1 chu kỳ sync) | `anc_idx_tbl` $\rightarrow$ `cur_anc_idx` |
| (`anc_cnt = 0..n_anc-1`) | `ST_E1` | `u_e1` (`e1_avgpool1d_2`) | `u_cir_ram` $\rightarrow$ `buf_a[0..74]` |
| | `ST_E2` | `u_linear` (`LIN_TOK`: `75 -> 64`, W4) | `buf_a` $\rightarrow$ `buf_b[0..63]` |
| | `ST_E3` | `u_e3` (`e3_add_spatial_emb` + `u_rom_spatial`) | `buf_b` $\rightarrow$ `buf_a[0..63]` |
| | `ST_E4` | `u_quant` (LSQ8, `exp=-6`, signed) | `buf_a` $\rightarrow$ `buf_b[0..63]` |
| | `ST_E5` | `u_linear` (`LIN_PHI`: `64 -> 64`, W4) | `buf_b` $\rightarrow$ `buf_a[0..63]` |
| | `ST_E6` | `u_relu` (`n=64`) | `buf_a` $\rightarrow$ `buf_b[0..63]` |
| | `ST_E7` | `u_e7` (`e7_deepsets_pool_step`) | `buf_b` $\rightarrow$ `u_hmax_ram`, `u_hsum_ram` |
| **Gom cảnh (DeepSets)** | `ST_E8` | `u_e8` (`h_sum * inv_n[n_anc]`) | `u_hsum_ram` $\rightarrow$ `buf_a[0..63]` |
| | `ST_E9_MAX` | Copy `u_hmax_ram[0..63]` | `u_hmax_ram` $\rightarrow$ `buf_b[0..63]` |
| | `ST_E9_MEAN` | Copy `buf_a[0..63]` | `buf_a` $\rightarrow$ `buf_b[64..127]` |
| | `ST_E10` | `u_quant` (LSQ8, `n=128, exp=-6`, unsigned) | `buf_b[0..127]` $\rightarrow$ `buf_a[0..127]` |
| | `ST_E11` | `u_linear` (`LIN_RHO`: `128 -> 64`, W4) | `buf_a[0..127]` $\rightarrow$ `buf_b[0..63]` |
| | `ST_E12` | `u_layernorm` (`LN_NORM_S`, `d=64`) | `buf_b` $\rightarrow$ `u_s_ram` |
| **Hình học & Fusion** | `ST_S1` | `u_s1` (`tn = tdoa * inv_scale`) | `tdoa_reg` $\rightarrow$ `s1_tn_0..2` |
| | `ST_S2` | `u_s2` (`dp = (tdoa - prev) << 3`) | `tdoa_reg, prev_reg` $\rightarrow$ `s2_dp_0..2` |
| | `ST_S3_S4` | `u_s34` (`dt_thr` search + `log1p`) | `dt_reg` $\rightarrow$ `s34_bucket, s34_dt_feat` |
| | `ST_PACK_GEOM` | Nạp `{tn[0..2], dp[0..2]}` và `dt_feat` | Regs $\rightarrow$ `buf_a[0..5]`, `buf_b[0]` |
| | `ST_S5` | `u_linear` (`LIN_POS`: `6 -> 64`, W4) | `buf_a[0..5]` $\rightarrow$ `u_pos_ram` |
| | `ST_S6` | `u_linear` (`LIN_DT`: `1 -> 64`, W4) | `buf_b[0]` $\rightarrow$ `buf_a[0..63]` |
| | `ST_S7` | `u_s7` (`s + pos + dt`) | `s, pos, buf_a` $\rightarrow$ `buf_b[0..63]` |
| | `ST_S8` | `u_layernorm` (`LN_NORM_X`, `d=64`) | `buf_b` $\rightarrow$ `u_xnorm_ram` |
| **MinGRU Temporal Cell** | `ST_S9` | `u_quant` (`exp=-4`, signed) | `u_xnorm_ram` $\rightarrow$ `buf_a[0..63]` |
| | `ST_S10` | `u_linear` (`LIN_Z`: `64 -> 64`, W4) | `buf_a` $\rightarrow$ `buf_b[0..63]` |
| | `ST_S11` | `u_quant` (`exp=-5`, signed) | `u_xnorm_ram` $\rightarrow$ `buf_a[0..63]` |
| | `ST_S12` | `u_linear` (`LIN_H`: `64 -> 64`, W4) | `buf_a` $\rightarrow$ `u_hc_ram` |
| | `ST_S13` | `u_s13` (sigmoid LUT) | `buf_b` $\rightarrow$ `u_z_ram` |
| | `ST_S14` | `u_s14` (decay LUT theo `s34_bucket`) | `u_rom_decay` $\rightarrow$ `u_g_ram` |
| | `ST_S15` | `u_s15` (`hd = g*h_prev; h_next = blend`) | `h_state, z, g, hc` $\rightarrow$ `u_h_state_ram` |
| | `ST_S16` | `u_layernorm` (`LN_NORM_H`, `d=64`) | `u_h_state_ram` $\rightarrow$ `buf_b[0..63]` |
| **Regression Head** | `ST_S17` | `u_quant` (`exp=-5`, signed) | `buf_b` $\rightarrow$ `buf_a[0..63]` |
| | `ST_S18` | `u_linear` (`LIN_HEAD0`: `64 + tail 3 -> 32`, W8) | `buf_a + tn` $\rightarrow$ `buf_b[0..31]` |
| | `ST_S19` | `u_layernorm` (`LN_HEAD_1`, `d=32`) | `buf_b` $\rightarrow$ `buf_a[0..31]` |
| | `ST_S20` | `u_relu` (`n=32`) | `buf_a` $\rightarrow$ `buf_b[0..31]` |
| | `ST_S21` | `u_quant` (`n=32, exp=-5`, unsigned) | `buf_b` $\rightarrow$ `buf_a[0..31]` |
| | `ST_S22` | `u_linear` (`LIN_HEAD3`: `32 -> 3`, W8) | `buf_a` $\rightarrow$ `buf_b[0..2]` |
| | `ST_RD_DELTA` | Đọc 3 giá trị `delta_0..2` từ `buf_b` | `buf_b[0..2]` $\rightarrow$ `delta_0..2` |
| | `ST_S23` | `u_s23` (`mu = tdoa + delta`) | `tdoa_reg, delta` $\rightarrow$ `mu_0..2` |
| | `ST_DONE` | Bật xung `done=1`, quay về `ST_IDLE` | Outputs valid |

### 2.3. Tổ chức bộ nhớ (12 ROM macros + 13 SRAM macros = 375,264 bits / 45.81 KiB sau nén weight 8-bit)
- **4 ROM gộp (đóng gói bằng `rtl/pack_model_roms.py`)**:
  - `u_rom_csd_all` (`512 × 64b`): 9 CSD của Linear + `inv_n_lut` + `inv_scale_csd`
  - `u_rom_bias_all` (`512 × 32b`): 9 bias của Linear + `dt_thr_q16`
  - `u_rom_ln_misc` (`512 × 32b`): `{gamma, beta}` của 4 LayerNorm + `rsqrt_q13` + `log1p_q13` + `sig_q8`
  - `u_rom_w_small` (`1024 × 8b`, `packed_w_small_8b.mem`): `pos_w_main` + `dt_in_w_main` + `head_3_w_main` + `head_0_w_tail`
- **8 ROM lớn (`*_w_main_8b.mem` nén 8-bit)**: `spatial_q11` (`960×16`), `decay_q8` (`1024×16`), `tok` (`4800×8`), `mix_phi` (`4096×8`), `mix_rho` (`8192×8`), `temporal_lin_z` (`4096×8`), `temporal_lin_h` (`4096×8`), `head_0_main` (`2048×8`).
- **13 Simple Dual-Port SRAM (`sync_dp_ram`, 1-cycle R/W)**: `u_cir_ram` (`2250×16`), `u_buf_a` (`128×17`), `u_buf_b` (`128×17`), `u_hsum_ram` (`64×32`), `u_dx_ram` trong LayerNorm (`64×17`), và 8 SRAM vector (`u_hmax_ram`, `u_s_ram`, `u_pos_ram`, `u_xnorm_ram`, `u_hc_ram`, `u_g_ram`, `u_h_state_ram` `64×16`; `u_z_ram` `64×8`).

---

## 3. Bảng Latency chính (đã kiểm chứng trên Verilator)

### 3.1. Latency từng module tính toán (`start=1` $\rightarrow$ `done=1`)

| Module | Công thức Latency (chu kỳ) | Giá trị đo thực tế từ Testbench |
| :--- | :--- | :--- |
| `clamp_i16`, `clamp_i32`, `rshift_even` | `0` (combinational) | `0` chu kỳ |
| `apply_csd_i32` | `1` (nếu skip) hoặc `n_terms + 2` (`n_terms <= 6`) | `1..8` chu kỳ |
| `dot_apot_row` | `n_in + 3` | `7` (`n_in=4`), `67` (`n_in=64`), `78` (`n_in=75`) |
| `quant_lsq8_vec` | `n_in + 3` | `35` (`n=32`), `67` (`n=64`), `131` (`n=128`) |
| `relu_vec` | `n + 3` | `8` (`n=5`), `35` (`n=32`) |
| `layernorm_int_vec` *(có pipeline S_VAR_CALC2)* | `3*d + 10` | `106` (`d=32`), `202` (`d=64`) |
| `linear_apot_vec` *(đơn khối, không tail)* | `~ out_f * (main_f + 4..12)` | `tok`: `5,599`; `mix_rho`: `9,031`; `pos`: `1,202`; `dt_in`: `857`; `lin_z`: `4,905`; `lin_h`: `4,899`; `head_3`: `138` |
| `linear_apot_with_tail_vec` *(share `u_dot`)* | `out_f * (main_f + tail_f + csd)` | `head_0` (`64+3 -> 32`): `2,690` chu kỳ |
| `e1_avgpool1d_2` | `75*3 + 2 = 227` | `227` chu kỳ / anchor |
| `e3_add_spatial_emb` | `64 + 3 = 67` | `67` chu kỳ / anchor |
| `e7_deepsets_pool_step` | `64 + 3 = 67` | `67` chu kỳ / anchor |
| `e8_deepsets_mean` | phụ thuộc số term CSD của `inv_n` | `340` chu kỳ (`n_anc=4`) |
| `s1_geom_tn` | phụ thuộc CSD `inv_scale[0..2]` | `35` chu kỳ (cố định trên bộ 3 hệ số hiện tại) |
| `s2_geom_dp` | `1` (reset=1) hoặc `4` (reset=0) | `1..5` chu kỳ (đo trên TB gồm 1 `S_DONE` latch) |
| `s3_s4_dt_lut` | `4..9` | `4..9` chu kỳ |
| `s7_fuse_sum` | `67` | `67` chu kỳ |
| `s13_mingru_sigmoid_lut` | `64*4 + 2 = 258` | `258` chu kỳ |
| `s14_mingru_decay_lut` | `67` | `67` chu kỳ |
| `s15_mingru_state_update` | `64*3 + 2 = 194` | `194` chu kỳ |
| `s23_final_mu_add` | `5` *(đo TB)* | `5` chu kỳ |

### 3.2. Latency toàn gói tin (`g3lite_top`, từ `start=1` $\rightarrow$ `done=1`)

Mỗi anchor tốn **~11,050 chu kỳ** (chủ yếu cho `tok` + `mix_phi` + `E1/E3/E4/E6/E7`), cộng phần đuôi cố định (`E8..S23`) **~25,950 chu kỳ**:

| Tập kiểm thử (`g3lite_top`) | Số lượng | Min (cycles) | Avg (cycles) | Max (cycles) | Thời gian Avg @ 27 MHz | Thời gian Avg @ 60 MHz |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Golden vectors (`n_anc=3..9`) | 200 pkts | 59,110 | **87,805** | 125,278 | **3.25 ms** | **1.46 ms** |
| — `n_anc=3` | 27 pkts | — | 59,129 | — | 2.19 ms | 0.99 ms |
| — `n_anc=4` | 32 pkts | — | 70,122 | — | 2.60 ms | 1.17 ms |
| — `n_anc=5` | 33 pkts | — | 81,201 | — | 3.01 ms | 1.35 ms |
| — `n_anc=6` | 45 pkts | — | 92,236 | — | 3.42 ms | 1.54 ms |
| — `n_anc=7` | 32 pkts | — | 103,269 | — | 3.82 ms | 1.72 ms |
| — `n_anc=8` | 27 pkts | — | 114,247 | — | 4.23 ms | 1.90 ms |
| — `n_anc=9` | 4 pkts | — | 125,276 | — | 4.64 ms | 2.09 ms |
| Uniform-CIR Stream (`n_anc=1..15`) | 100 pkts | 36,730 | **115,614** | 191,437 | **4.28 ms** | **1.93 ms** |

---

## 4. Kết quả Tài nguyên FPGA & ASIC đã đo được

### 4.1. Tang Nano 20K (`GW2AR-LV18QN88C8/I7`, `nextpnr-himbaechel router1`)

| Tài nguyên | Bản gốc (16-bit weight) | Bản tối ưu + Weight 8-bit (đã PnR) | Giới hạn chip GW2A-18 |
| :--- | :--- | :--- | :--- |
| **LUT4** | 16,126 (77%) | **9,534 (45%)** | 20,736 |
| **ALU** | 3,886 (24%) | **2,696 (17%)** | 15,552 |
| **DFF** | 5,546 (35%) | **3,609 (23%)** | 15,552 |
| **RAM16SDP4** | 117 (18%) | **1 (~0%)** | 648 |
| **BSRAM** | 24 (52%) | **35 (76%)** *(14 DPX9B + 1 SDPX9B + 10 SP + 10 SPX9)* | 46 |
| **DSP (`MULT18` / `MULT9`)** | 7 / 3 | **7 / 3** | 48 / 96 |
| **Setup `Fmax`** | 60.71 MHz *(PASS 27 MHz)* | **97.19 MHz** *(PASS 27 MHz)* | — |
| **Hold check (`router1`)** | 0 errors | **10 hold errors** ở `u_rom_ln_misc.ADB{9,11,13}` | *(BSRAM clk skew ~1.9 ns trong chipdb)* |

### 4.2. ASIC Standard-Cell Synthesis (`Yosys`, tách riêng 25 Macro nhớ)

- **Thư viện `cmos2` (`NAND2 / NOR2 / NOT`) — trên RTL chuẩn hóa weight 8-bit (`w_rdata[7:0]`)**:
  - `$_NAND_`: **9,884** | `$_NOR_`: **23,884** | `$_NOT_`: **10,732**
  - Tổng tổ hợp: **44,500 cells** $\approx$ **39,134 GE** *(tính `NAND2=NOR2=1 GE`, `NOT=0.5 GE`; trước khi nén weight 8-bit là **39,268 GE**)*
  - Flip-Flops (`$_DFF*`): **2,935 FFs** (`2,687 $_DFFE_PN0P_`, `60 $_DFFE_PP_`, `172 $_DFF_PN0_`, `16 $_DFF_P_`) $\approx$ **14.7 – 17.6 kGE**
  - **Tổng Logic + FF**: **~53.8 – 56.7 kGE (~57 kGE)**
- **Thư viện `cmos` đầy đủ (`AOI/OAI/MUX/XOR`, đo ở bản weight 16-bit)**: **33,612 cells** (gồm **2,935 DFF**, **25 mem macros**, **30,652 combinational std-cells**).
- **Phân bổ AIG gates trước `abc` (theo từng module để xác định điểm nóng, đo ở bản trước khi nén 8-bit)**:
  - `layernorm_int_vec`: **35,496 AIG** (`199 FF`) $\leftarrow$ *chiếm gần 50% logic do 3 bộ nhân combinational (`17×17`, `17×22`, `32×16`)*
  - `apply_csd_i32` (×3 bản): **4,491 AIG × 3 = 13,473 AIG** (`450 FF`)
  - `s15_mingru_state_update`: **9,863 AIG** (`90 FF`) $\leftarrow$ *3 bộ nhân (`9×16`, `9×16`, `8×16`)*
  - `g3lite_top`: **7,875 AIG** (`462 FF`) $\leftarrow$ *MUX 35 state + phép nhân `anc_cnt * 150`*
  - `rshift_even`: **4,254 AIG**
  - `linear_apot_with_tail_vec` + `dot_apot_row`: **4,018 + 3,341 AIG** (`398 FF`)
  - `s1_geom_tn` / `s2_geom_dp` / `s23_final_mu_add`: **728 FF**
- **Memory Macros**:
  - Bản 16-bit cũ: **12 ROM (`550,912 bits` = 67.25 KiB)** + **13 SRAM (`51,168 bits` = 6.25 KiB)** = **73.50 KiB**.
  - **Bản chuẩn hóa 8-bit hiện tại (`*_8b.mem`)**: **12 ROM (`324,096 bits` = 39.56 KiB, giảm 41.2%)** + **13 SRAM (`51,168 bits` = 6.25 KiB)** = **375,264 bits (45.81 KiB)**; tổng dung lượng nhớ toàn chip giảm **-37.7%**, FPGA Tang Nano 20K giảm từ **36 xuống 35 BSRAM**.

---

## 5. Lộ trình tối ưu & Đánh giá mục tiêu `< 15 kGE` trên ASIC

### 5.1. Đánh giá thẳng thắn: Mục tiêu `< 15 kGE` có khả thi không?
- **Nếu giữ nguyên kiến trúc FSMD hiện tại (chỉ tối ưu/chia sẻ các module)**: **KHÓ đạt `< 15 kGE`**, mà mức thực tế sẽ rơi vào **~22 – 27 kGE** (tương đương 1 core RISC-V 32-bit `RV32IM` có bộ nhân phần cứng như PicoRV32 / Ibex cơ bản).
  - *Lý do định lượng*: Sau khi dọn hết FF dư (`s1/s2/s23`, 3×`apply_csd`, FSM con), hệ thống vẫn còn tối thiểu khoảng **1,300 – 1,500 FFs** ($\approx$ **7.5 – 8.5 kGE** chỉ riêng Flip-Flops!), cộng với `dot_apot_row` + `apply_csd` + `rshift_even` + LayerNorm + MUX top thêm khoảng **14 – 18 kGE** logic tổ hợp.
- **Nếu muốn ép thực sự xuống `< 15 kGE` (~11 – 14 kGE, ngang các MCU core siêu nhỏ)**: **KHẢ THI**, nhưng phải chuyển sang **một trong hai hướng kiến trúc lại datapath**:
  - Đưa toàn bộ datapath về dạng **Tiny Custom Micro-coded ALU/VPU** (chỉ giữ 1 ALU 32-bit + 1 barrel shifter + 1 serial shift-add multiplier + thanh ghi tối thiểu ~500–700 FF, chuyển logic điều khiển 35 state vào bảng microcode ROM nhỏ). Đánh đổi: số chu kỳ/packet sẽ tăng thêm ~1.5×–3×.

### 5.2. Danh sách các cải tiến cụ thể (xếp theo mức giảm GE / Silicon Area)

1. **Dùng chung 1 bộ nhân tuần tự (serial shift-add, ~500 GE) cho toàn chip**: Thay thế toàn bộ 6 bộ nhân combinational (`3` ở `layernorm_int_vec`, `3` ở `s15_mingru_state_update`). Cắt ngay ~**25%–35%** tổng gates (đặc biệt biến `layernorm_int_vec` từ 35.5k AIG xuống mức nhỏ gọn đúng tinh thần ít phần cứng nhân).
2. **Thu hẹp độ rộng nhân trong `layernorm_int_vec`**: Tránh nhân `32×16` ở `prod2_w` (cắt `norm_q12_w` về dải bit có ích ~17-bit) và tránh mở rộng `inv_std` thành `22-bit` trước khi nhân `17×22` (nhân `dx` với `rsqrt` 16-bit rồi mới dịch theo `k_reg`).
3. **Dùng chung 1 khối `apply_csd_i32` cho `u_linear`, `u_e8`, `u_s1`**: Cắt bỏ 2 bản sao (`-9,000 AIG`, `-300 FF`).
4. **Thu gọn `u_shared_rshift` xuống 32-bit** (bỏ phần mở rộng 48-bit không dùng tới ở `apply_csd_i32` / `quant_lsq8_vec`).
5. **Xóa thanh ghi `tdoa` / `prev` bị copy trong `s1`, `s2`, `s23`**: Đọc thẳng từ top-level hoặc dùng chung thanh ghi, bỏ ngay **~500–600 FF (~3 kGE)**.
6. **Gộp biến đổi `s15` + bỏ phép nhân `anc_cnt * 150`**: Thay `anc_cnt * 150` trong `g3lite_top` bằng thanh ghi cộng dồn `+150`; kiểm tra biến đổi `(hd << 8) + z*(hc - hd)` để giảm 1 phép nhân ở `s15`.
7. **Gộp các khối vector phụ (`e1`, `e3`, `e7`, `s7`, `relu`) vào 1 engine vector tuần tự chung**: Giảm trùng lặp FSM và bộ cộng/clamp.
8. **[ĐÃ HOÀN THÀNH — BỎ 16-BIT WEIGHT ĐỂ TIẾT KIỆM BỘ NHỚ] Chuẩn hóa ROM trọng số APoT từ 16-bit sang 8-bit lossless (`*_8b.mem`, cắt 50% bảng weight):** Trong thực tế cả model (`27,968` trọng số cả W4 lẫn W8), term 1 chỉ có 9 giá trị (`en0=0` hoặc `p0 in 0..8` $\rightarrow$ **4 bit**) và term 2 chỉ có đúng **7 giá trị** (`en1=0` hoặc `p1 in 3..8` $\rightarrow$ **3 bit**), ghép với `sign` (1 bit) thành chuẩn **8-bit lossless**. Đã thay thế dứt điểm bus 16-bit trên toàn bộ RTL (`dot_apot_row`, `linear_*`, `g3lite_top`), `hardware_rtl_walkthrough.ipynb`, Verilator **24/24 suites bit-exact**, FPGA PnR (**35 BSRAM**) và Yosys ASIC (**39.56 KiB ROM**, tổng **45.81 KiB**). *(Ngoài ra cả mạng chỉ dùng 24 mẫu độ lớn không dấu $\le 32$, có thể ép xuống 6-bit nếu dùng codebook LUT!)*
9. **Streaming `u_cir_ram` từng anchor (`150×16 = 2.4 kbits`)** thay vì chứa sẵn 15 anchor (`36 kbits`): giảm **7.5×–15×** SRAM đầu vào.
10. **Gộp 13 SRAM vector nhỏ thành 3–4 macro SRAM dùng chung theo vòng đời** (chỉ `h_state_ram` và `hsum_ram` sống xuyên suốt; các vector trung gian dùng chung 2–3 bank scratchpad).
11. *(Riêng cho Tang Nano 20K PnR)*: Tách hoặc thêm 1 tầng thanh ghi/đệm địa chỉ trước `u_rom_ln_misc` (hoặc đặt riêng `u_rom_rsqrt` / `log1p` / `sig` không qua 1-LUT MUX vào `SPX9`) để xóa sạch 10 lỗi hold từ clock skew BSRAM trên `nextpnr-himbaechel`.
