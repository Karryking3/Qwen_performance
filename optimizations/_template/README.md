# `<modelname_kvtype_devicetype_casename>` 极限性能优化归档

> 复制本模板目录并重命名为 `<modelname>_<kvtype>_<devicetype>_<casename>`（全小写，仅含字母、数字、连字符 `-` 与下划线 `_`）。

## 1. 核心成绩与验收口径

- **基线版本**：`H0` = `xxxx tok/s`（注明 `vllm` / `vllm-ascend` / `CANN` 版本，无外挂 OPP）
- **终版实测 RAW**：`xxxx tok/s`（`x.xx×` 基线，无 `--profiler-config`，`--no-enable-prefix-caching`）
- **SLO 时延**：`avg TTFT = x.xx s`
- **精度门禁**：`GSM8K x/x`、`NIAH x/x`、Prefix Cache 命中 `0/0`

## 2. 瓶颈拆解与优化清单

| 编号 | 模块 / 目录 | 类别 | 核心改动 | 实测收益 |
|---|---|---|---|---|
| 01 | `01-xxx/` | Triton / AscendC / Kernel / Ops | 简述原理 | `-xx ms/req` |

## 3. 淘汰与负向实验（避坑记录）

- **方案 A**：简述为什么放弃（吞吐回退、Bank 冲突、精度退化等）。

## 4. 复现步骤

1. 准备基线源码并应用本目录下的补丁（建议先 `patch --dry-run -p1`）。
2. 启动服务与压测（确保脚本已脱敏，不含内网 IP、个人路径与 Token）。
3. 运行 `python3 tools/sanitize_check.py` 与 `python3 tools/build_catalog.py` 校验通过后提 PR。
