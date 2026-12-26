# 团队极限性能归档指南（CONTRIBUTING）

本仓库为 **GitHub Public** 仓库，旨在沉淀团队在 Qwen 系列大模型上的极限性能实践、可复现补丁、严格口径实测数据与淘汰实验避坑记录。

---

## 1. 目录命名规范

所有 Case 必须放在 `optimizations/` 下，目录名严格遵循四段式全小写规范：

```text
optimizations/<modelname>_<kvtype>_<devicetype>_<casename>/
```

示例：
- `qwen4-35b-a3b_c8_ascend950dt_128k-purep`
- `qwen4-35b-a3b_c4_ascend950dt_128k-purep`
- `qwen3-235b_bf16_ascend950dt_decode-bs64`

---

## 2. 强制验收口径（拒绝“注水跑分”）

提交正式 `status: "verified"` 的 Case 时，必须满足以下口径：

1. **基线隔离**：明确记录纯净基线（`H0`）的框架 commit、CANN/驱动版本，显式说明无外挂 OPP。
2. **零 Profiler 污染**：正式计分轮次必须完全移除 `--profiler-config`（`environment.profiler_disabled: true`）。
3. **缓存隔离**：纯预填充/吞吐测试必须显式开启 `--no-enable-prefix-caching`，且实测 Prefix Cache 命中增量为 `0.0 / 0.0`。
4. **精度门禁**：必须提供同进程/同配置的精度验收结果（如 GSM8K、NIAH 或等效任务）。
5. **鼓励记录淘汰实验**：请在 `manifest.json` 的 `abandoned_attempts` 中记录试错失败或收益为负的方案，帮助团队避坑。

---

## 3. GitHub Public 脱敏红线（CI 强制拦截）

提交前必须确保**零敏感信息**，CI 会运行 `python3 tools/sanitize_check.py` 自动拦截：

- ❌ **禁止真实内网 IP**（`10.x.x.x` / `172.16-31.x.x` / `192.168.x.x`）：统一用 `${VLLM_HOST_IP:-127.0.0.1}` 等环境变量替代。
- ❌ **禁止个人本机路径**（`/Users/<name>/`、`/home/<name>/`）：统一使用相对路径或环境变量（如 `${OPT_ROOT}`）。
- ❌ **禁止 Token / 密钥 / 内网域名 / 未公开内部代号日志**。
- ❌ **禁止直接提交 > 5 MB 的二进制产物**（`.elf` / `.so` / 大日志）：仓库只保留构建脚本、源码/补丁与 SHA-256 指纹，大产物请走 GitHub Releases。

---

## 4. 提交流程

```bash
# 1. 复制模板目录
cp -r optimizations/_template optimizations/<modelname>_<kvtype>_<devicetype>_<casename>

# 2. 编辑 manifest.json、README.md 并放入补丁/源码

# 3. 本地运行脱敏检查 + 自动更新 catalog.json
python3 tools/sanitize_check.py
python3 tools/build_catalog.py

# 4. 提交并创建 Pull Request
git checkout -b feat/archive-<casename>
git add optimizations/<modelname>_<kvtype>_<devicetype>_<casename> catalog.json
git commit -m "feat(archive): add <modelname>_<kvtype>_<devicetype>_<casename>"
```
