## 归档类型
- [ ] 新增极限性能 Case（`optimizations/<model>_<kv>_<device>_<case>/`）
- [ ] 更新已有 Case 补丁 / 数据 / 专题报告
- [ ] 工具链 / 门户页面 / 文档优化

## 核心指标摘要
- **Case ID**：
- **基线 RAW**：`xxxx tok/s`
- **终版 RAW**：`xxxx tok/s`（`x.xx×`）
- **SLO / 精度**：

## 强制验收与 Public 安全自检
- [ ] 目录名符合 `modelname_kvtype_devicetype_casename` 规范且包含完整 `manifest.json`
- [ ] 正式实测已关闭 `--profiler-config`，Prefix Cache 命中为 `0/0`
- [ ] 已补充至少 1 条可复现说明与（如有）淘汰实验避坑记录
- [ ] 已在本地运行 `python3 tools/sanitize_check.py`（无内网 IP / 个人路径 / Token / 超大二进制）
- [ ] 已在本地运行 `python3 tools/build_catalog.py` 并提交更新后的 `catalog.json`
