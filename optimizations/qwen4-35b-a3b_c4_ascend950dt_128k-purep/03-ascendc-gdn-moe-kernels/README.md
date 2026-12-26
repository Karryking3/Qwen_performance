# 07 · C4 AscendC 独立算子群（GDN / MoE / 量化 / QSA）

全部通过真实输入逐字节零差异对拍、128K NIAH `5/5` 与 GSM8K `5/5` 逐字节一致门禁：

- **Wave 11H（`wave11h_pack.py`, `wave11h_hnd.py`）**：AscendC FA3 主 Q（`10.06×`）、Indexer Q（`3.82×`）打包 + 标准 HND KV 写入（`1.90×`），端到端 **`-131.84 ms/req`**。
- **Wave 12A（`wave12a_conv1d.asc`）**：AscendC 重写 `CausalConv1d`（`137.95 → 76.63 ms`, `-44.45%`）。
- **Wave 17C（`wave17c_moe_route_quant.py`）**：融合 `MoeInitRoutingV3 + DynamicMxQuant`（`206.86 → 132.58 ms`, `-74.27 ms/req`）。
- **Wave 20B（`wave20b_conv_strided.asc`）**：GDN 卷积按 `12,288` 跨度直读 QKVZ 投影，消除 `8,192` 连续化搬运，正反序均省 **`-56.57 ms/req`**（首破 `30,000 tok/s`）。
- **Wave 21V（`wave21v_gate_add.asc`）**：AscendC 8 行分块 Gate Add（`40.69 → 20.60 ms`，端到端 `-23.93 ms/req`）。
- **Wave 22Q（`wave22q_qsa_sigmoid_mul.asc`）**：AscendC QSA `Sigmoid+Mul` 融合（保留中间 BF16 舍入，正反序均省 **`-6.66 ms/req`**）。
- **Wave 23F（`wave23f_fast17_direct.asc`, `wave23f_spec.h`）**：`fast17` 28 核 8 阶段均衡分段调度（FP32 状态交接消除 32 head 尾波空等，`408.64 → 256.32 ms`，端到端正反序均省 **`-90.96 ms/req`**，冷轮首破 `1.8×`）。
