# Agent Skills · 团队多智能体编排与优化方法论

本目录沉淀团队在极限性能优化战役中实际使用的 Agent Skills，方便团队成员直接复用到本地 Agent / IDE 环境中。

## 已收录 Skills

| Skill | 路径 | 用途说明 |
|---|---|---|
| **`clowder-pm`** | [`skills/clowder-pm/SKILL.md`](./clowder-pm/SKILL.md) | 多智能体项目经理（PM）编排规范：立项对齐、角色分工、独占资源互斥锁、只读巡检、反“假通过”门禁、每批一次送审、追加式台账与 Token/Cache 成本治理。 |

## 配套工具链生态

- **Clowder（猫咖）多智能体编排平台**：https://github.com/zts212653/clowder-ai
- **RedRSI-Serve 推理服务框架**：https://github.com/redai-studio/RedRSI-Serve
- **vllm-ascend（上游/开发仓）**：https://github.com/vllm-project/vllm-ascend
- **ops-transformer（Ascend 算子仓）**：https://gitcode.com/Erkong/ops-transformer_9934

## 本地安装方式

将需要的 skill 目录软链或复制到你的 Agent skills 目录即可（例如 `~/.gemini/config/skills/`）：

```bash
ln -s "$(pwd)/skills/clowder-pm" ~/.gemini/config/skills/clowder-pm
```
