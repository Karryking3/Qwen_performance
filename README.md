# Qwen4-35B-A3B · 128K Pure-P Optimization (C8 & C4)

Ascend950DT（CANN `9.3.0.P253`）上 **Qwen4-35B-A3B** 128K 纯 P 优化记录与按 `modelname_kvtype_devicetype_casename` 规范归档的源码/补丁仓库。

- **交互式报告站（GitHub Pages）**：
  - **C8（W4A8C8 · MXFP8）**：https://karryking3.github.io/Qwen_performance/
  - **C4（W4A4C4 · MXFP4）**：https://karryking3.github.io/Qwen_performance/c4.html

## 核心成果总览（官方 1P1D `ais_bench` RAW，`131072→1, c=16, rr=0, --no-enable-prefix-caching`）

| 归档目录（`modelname_kvtype_devicetype_casename`） | 基线吞吐 | 1.8× 目标 | 终版实测 RAW | SLO (`avg TTFT < 15 s`) | 精度与缓存隔离 |
|---|---:|---:|---:|---|---|
| `qwen4-35b-a3b_c8_ascend950dt_128k-purep` | `H0`: `16,451.72`<br>`B8`: `24,060.31` | `29,613.10` | **`29,645.38 tok/s`**<br>(`1.8020× H0` / `+23.21% vs B8`) | `rr=0.20`: `10.28 s` | GSM8K 5/5 · 128K NIAH 5/5 · Cache `0/0` |
| `qwen4-35b-a3b_c4_ascend950dt_128k-purep` | `H0_C4`: `17,273.57` | `31,092.43` | **`31,100.05 tok/s`**<br>(`1.8004× H0_C4` / Wave 30B `31,153.79`) | `rr=0.10/0.20/0.23`:<br>`5.21 / 7.23 / 8.24 s` | GSM8K 5/5 逐字节一致 · 128K NIAH 5/5 · Cache `0/0` |

## 目录结构

- `index.html`、`c4.html`、`pages/`、`catalog.json`：C8 与 C4 交互式进展讲解站（支持分类筛选、关键词搜索、深浅色自适应）。
- `optimizations/qwen4-35b-a3b_c8_ascend950dt_128k-purep/`：
  - `01-gbsa-direct-elf-c8/`：Direct-ELF Union GBSA C8 核链（`v8d_noksg` + `mt44_dks_v2_chunk11` + `SHADOW_SLAB=1`）。
  - `02-ops-transformer-tgr-p2s3/`：`ops-transformer` `mhc/text_gated_residual`（P2-S3 pipelined）。
  - `03-triton-split-qkv-dense/`：`split_qkv_rmsnorm_mrope` 56 核常驻连续读（`Q4_SPLIT_DENSE=1`, `-11.54 ms/req`）。
  - `04-triton-hotpath-cluster/`：GDN / QSA / PLE / MoE Gate / Z2D / Indexer RoPE Triton 热路径集群。
- `optimizations/qwen4-35b-a3b_c4_ascend950dt_128k-purep/`：
  - `01-gbsa-mxfp4-direct-elf/`：Union GBSA MXFP4 Direct-ELF（`v11c` + `12B` 描述符合并 + `29B` 192B 对齐）。
  - `02-ops-transformer-tgr-qliv2/`：TGR（`r=256` 修复 + `P2-S3` + `2-wave v2`）与 QLIV2（`s1BaseSize=32`）。
  - `03-ascendc-gdn-moe-kernels/`：AscendC 独立算子群（`11H` / `12A` / `17C` / `20B` / `21V` / `22Q` / `23F`）。
  - `04-wave31-release/`：Wave 31 固化装配（82 个 FP4 权重加载期 `FRACTAL_NZ` 预转）与集成文档。
- `scripts/`：脱敏后的 1P1D 启动、Coordinator 与 `ais_bench` 评测脚本。
