# Qwen4-35B-A3B · 128K Pure-P Optimization

Ascend950DT（CANN `9.3.0.P253`）上 **Qwen4-35B-A3B（W4A8C8 · MXFP8）** 128K 纯 P 优化记录与按模块拆分的 Pull Request 归档。

- **交互式报告站（GitHub Pages）**：https://karryking3.github.io/Qwen_performance/
- **官方 1P1D `ais_bench` RAW（`131072→1, c=16, rr=0, --no-enable-prefix-caching`）**：
  - 历史基线 `H0`：`16,451.723 tok/s`
  - 现场起点 `B8`（Union GBSA C8）：`24,060.3135 tok/s`
  - **终版 `ALL19_DENSE`（`e8gjmD`）**：**`29,645.3822 tok/s`**（**`1.8020× H0` / `+80.20%`**，**`+23.21% vs B8`**）
- **SLO（`rr=0.20`, `VMG61r`）**：`TTFT avg = 10,276.0 ms`（`< 15 s` 达标）
- **精度与隔离**：`GSM8K 5/5`、`128K NIAH 5/5`、`1P1D GSM0 & NIAH 101K 50%` 全绿，内外 `prefix_cache_hits_total = 0.0`。

## 目录结构

- `index.html`、`pages/`、`catalog.json`：交互式进展讲解站（支持分类筛选、关键词搜索、深浅色自适应）。
- `optimizations/01-gbsa-direct-elf-c8/`：Direct-ELF Union GBSA C8 核链（`v8d_noksg` + `mt44_dks_v2_chunk11` + `SHADOW_SLAB=1`）。
- `optimizations/02-ops-transformer-tgr-p2s3/`：`ops-transformer` 中唯一修改的算子 `mhc/text_gated_residual`（P2-S3 pipelined）。
- `optimizations/03-triton-split-qkv-dense/`：`split_qkv_rmsnorm_mrope` 56 核常驻连续读（`Q4_SPLIT_DENSE=1`, `-11.54 ms/req`）。
- `optimizations/04-triton-hotpath-cluster/`：GDN / QSA / PLE / MoE Gate / Z2D / Indexer RoPE Triton 热路径集群。
- `scripts/`：脱敏后的 1P1D 启动、Coordinator 与 `ais_bench` 评测脚本。
