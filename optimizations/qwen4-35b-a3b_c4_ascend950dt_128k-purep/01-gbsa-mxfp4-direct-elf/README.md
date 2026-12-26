# 05 · C4 Union GBSA MXFP4 Direct-ELF (`R2-S2B-C4`)

替代原厂无 Union（`blockShapeX=1`, `QueryTile=16`, `2,157.03 ms/req`）的 MXFP4 GBSA，采用 `KKVV-NZ-FP4`（`64 KB/page`）三核 Direct-ELF 链路：

- `c4_r2_s2b_write_kkvv_fp4.patch`：Stage 1 零重量化 shadow pack + `V` `2×2` nibble 预重排。
- `c4_r2_s2b_meta_kkvv_fp4_v8_noksg.patch`：Stage 2A/2B `pg_shift=16` 元数据打包（去 KSG DMA）。
- `c4_r2_s2b_full16_mxfp4_v11c.py`：Stage 3 `A4C4 G=4 Union` 主核（`PROGS=28`、纯向量 `vintlv` `V→V^T`、砍 `16/19 mem_bar(VST_VLD)`）。
- `stage_12b_desc_merge.patch`（Wave 12B）：合并 KV 与 K-scale 描述符遍历（`771.48 → 591.75 ms/req`, `-23.30%`）。
- `stage_29b_align192.patch`（Wave 29B）：`PIECE_CNT` 变长 DMA 步长 `176 B → 192 B` 对齐（`-8.52 ms/req`）。
- `export_c4_r2_s2b_tq8192.py`：一键打补丁并编译 Direct-ELF 的导出脚本。

**累计收益**：`GenericBlockSparseAttention` 从 `2,157.03 ms` 压降至 `~586 ms`（累计净省 **`~1,000+ ms/req`**，128K NIAH `5/5`、GSM8K `5/5` 逐字节一致）。
