# 06 · C4 `ops-transformer` 核心算子改造（TGR + QLIV2）

不改 KV 布局、泛化性极高的两项 CANN `ops-transformer` 算子优化：

1. **`c4_p2_s3_tgr_v0_combine_pipelined_9934.patch`**：
   - 修复原厂 `hc_forward_mul_sum_kernel.hpp` 漏判 `compactModel (hidden=2048, r=256)` 导致回退慢路径（`1,682.6 ms`）的缺陷；
   - 在 `LargeV0OneVf::BlockV0` `V0` 输入端融合 `_hc_combine_final_rowpair_kernel`（`178.5 ms`）并做跨行 ping-pong 双缓冲（100% BIT-EXACT）。
   - 叠加 Wave 1+D/E/F 后官方 1P1D RAW 提升 **`-990.7 ms/req`**（`17,369.6 → 19,994.5 tok/s`）。
2. **`c4_tgr_mtask160_2wave_9934_v2.patch`**（Wave 6C）：
   - 将 A5 大形状 TGR 从 3 波 64 任务（`mTask=128`）压至 **2 波 52 任务（`mTask=160`）**，权重读取减少 `18.75%`，并修复 `L1_TILE_N == 512` 硬编码分支。
   - 官方 1P1D RAW 净省 **`-195.22 ms/req`**（`24,379.3 → 25,297.9 tok/s`）。
3. **`w10s32_qliv2.patch`**（Wave 10）：
   - 将 `QuantLightningIndexerV2` 的 `s1BaseSize` 从 `4` 提至 `32`（`mBaseSize=128`），对齐 AICPU metadata 与 `liboptiling.so` workspace 分配。
   - 算子耗时 `587.9 → 223.4 ms`，官方 1P1D RAW 净省 **`-327.74 ms/req`**（`25,297.9 → 27,006.2 tok/s`）。
