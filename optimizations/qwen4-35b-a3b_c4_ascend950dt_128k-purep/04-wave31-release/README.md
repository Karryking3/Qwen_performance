# 08 · C4 Wave 31 固化发布与权重预转

- `install30.py`：Wave 30B/31 固化安装与加载期 82 个 FP4 GMM 权重 `FRACTAL_NZ` 预转（`29A`，设备事件 `-11.11 ms/req`）。
- `C4-integration.md`：C4 全栈集成门禁、波次规划与验收规范。

**终版成绩（Wave 31 干净冷启动稳态热轮）**：
- 官方 1P1D RAW：**`31,100.05 tok/s`**（`1.8004× H0_C4`，Wave 30B 首轮 `31,153.79 tok/s`）
- 三档 SLO（`rr=0.10/0.20/0.23`）：`avg TTFT = 5.21 / 7.23 / 8.24 s < 15 s`
- 全量精度：`GSM8K 5/5` 完整 JSONL 逐字节一致、`128K NIAH 5/5`、`1P1D GSM0 & NIAH 101K 50%` PASS，P 缓存命中 `0/0`。
