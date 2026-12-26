# 03 · split_qkv_rmsnorm_mrope · Q4_SPLIT_DENSE=1

56 核常驻循环 + 权重复用 + 单次 8192 元素 BF16 连续读（`num_warps=2`），实测 `-11.54 ms/req`（`bit_eq=True`, `max_diff=0.000e+00`）。
