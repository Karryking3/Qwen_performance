# Qwen Extreme Performance Archive

[![Archive Validation & Public Safety Gate](https://github.com/Karryking3/Qwen_Extreme_Performance/actions/workflows/validate.yml/badge.svg)](https://github.com/Karryking3/Qwen_Extreme_Performance/actions/workflows/validate.yml)
[![GitHub Pages](https://img.shields.io/badge/Portal-GitHub%20Pages-167567)](https://karryking3.github.io/Qwen_Extreme_Performance/)

团队级 **Qwen 系列大模型推理极限性能实践、实测数据、算子优化武器库与淘汰实验避坑记录** 的公开归档仓库。

- **团队总览门户（GitHub Pages）**：https://karryking3.github.io/Qwen_Extreme_Performance/
  - **C4 (W4A4C4 · MXFP4) 专题**：https://karryking3.github.io/Qwen_Extreme_Performance/c4.html
  - **C8 (W4A8C8 · MXFP8) 专题**：https://karryking3.github.io/Qwen_Extreme_Performance/c8.html
- **3 分钟归档指南**：[CONTRIBUTING.md](./CONTRIBUTING.md)
- **多智能体编排 Skill**：[`skills/clowder-pm/SKILL.md`](./skills/clowder-pm/SKILL.md)（配合 [Clowder 猫咖](https://github.com/zts212653/clowder-ai) 使用）

---

## 🏆 归档成绩总览（无 `--profiler-config` · `--no-enable-prefix-caching`）

| 归档目录（`modelname_kvtype_devicetype_casename`） | 硬件 / 量化 | 基线 RAW | 终版实测 RAW | 加速比 | SLO 时延 | 精度与缓存隔离 | 专题报告 |
|---|---|---:|---:|---:|---|---|---|
| [`qwen4-35b-a3b_c4_ascend950dt_128k-purep`](./optimizations/qwen4-35b-a3b_c4_ascend950dt_128k-purep/) | Ascend950DT · `W4A4C4 (MXFP4)` | `H0_C4`: `17,273.57` | **`31,100.05 tok/s`**<br>(Wave 30B `31,153.79`) | **`1.8004×`** | `rr=0.10/0.20/0.23`:<br>`5.21 / 7.23 / 8.24 s` | GSM8K 5/5 逐字节一致 · 128K NIAH 5/5 · Cache `0/0` | [C4 专题](https://karryking3.github.io/Qwen_Extreme_Performance/c4.html) |
| [`qwen4-35b-a3b_c8_ascend950dt_128k-purep`](./optimizations/qwen4-35b-a3b_c8_ascend950dt_128k-purep/) | Ascend950DT · `W4A8C8 (MXFP8)` | `H0`: `16,451.72`<br>`B8`: `24,060.31` | **`29,645.38 tok/s`** | **`1.8020× H0`**<br>(`+23.21% vs B8`) | `rr=0.20`: `10.28 s` | GSM8K 5/5 · 128K NIAH 5/5 · Cache `0/0` | [C8 专题](https://karryking3.github.io/Qwen_Extreme_Performance/c8.html) |

---

## 📁 仓库结构

```text
Qwen_Extreme_Performance/
├── index.html                  # 团队总览门户（由 catalog.json 动态驱动：排行榜 / 算子武器库 / 避坑录）
├── c4.html / c8.html / pages/  # 深度专题报告页
├── catalog.json                # 自动汇总的全局索引（由 tools/build_catalog.py 生成，勿手改）
├── schema/case.schema.json     # Case 元数据标准 JSON Schema
├── optimizations/
│   ├── _template/              # 新 Case 脚手架模板（复制改名即可开始归档）
│   ├── qwen4-35b-a3b_c4_ascend950dt_128k-purep/
│   └── qwen4-35b-a3b_c8_ascend950dt_128k-purep/
├── scripts/                    # 脱敏后的 1P1D 启动、Coordinator 与 ais_bench 评测脚本
├── skills/                     # 团队多智能体编排 Skills（含 clowder-pm）
├── tools/
│   ├── build_catalog.py        # 校验所有 manifest.json 并生成 catalog.json
│   └── sanitize_check.py       # GitHub Public 脱敏与大文件红线扫描
└── .github/                    # PR/Issue 模板与 CI 自动校验工作流
```

---

## 🚀 团队成员如何提交新 Case（3 分钟流程）

无需手写任何 HTML，只需提交源码/补丁 + 一份 `manifest.json`：

1. **复制模板**：将 `optimizations/_template/` 复制为 `optimizations/<modelname>_<kvtype>_<devicetype>_<casename>/`。
2. **填写清单与复盘**：按 `schema/case.schema.json` 填写 `manifest.json`（含基线/终版指标、优化技法、淘汰实验避坑记录与 SHA-256），并补充 `README.md` 与源码/补丁。
3. **本地自检并生成索引**：
   ```bash
   python3 tools/sanitize_check.py
   python3 tools/build_catalog.py
   ```
4. **提交 PR**：按 PR 模板勾选验收与脱敏红线，CI 通过合入 `main` 后，GitHub Pages 门户会自动展示你的 Case、算子技法与避坑记录。

详细规范请见 [CONTRIBUTING.md](./CONTRIBUTING.md)。

---

## 🛠️ 配套工具链与多智能体生态（RedRSI + Clowder）

| 组件 | 链接 | 说明 |
|---|---|---|
| **Clowder（猫咖）** | https://github.com/zts212653/clowder-ai | 多智能体协作与专家编排平台 |
| **PM 编排 Skill (`clowder-pm`)** | [`skills/clowder-pm/SKILL.md`](./skills/clowder-pm/SKILL.md) | 极限性能优化战役的 PM 调度、门禁与台账规范 |
| **RedRSI-Serve** | https://github.com/redai-studio/RedRSI-Serve | 1P1D / RSI 极限性能推理服务框架 |
| **vllm-ascend** | https://github.com/vllm-project/vllm-ascend | Ascend 推理引擎后端 |
| **ops-transformer** | https://gitcode.com/Erkong/ops-transformer_9934 | Ascend 融合算子库 |
