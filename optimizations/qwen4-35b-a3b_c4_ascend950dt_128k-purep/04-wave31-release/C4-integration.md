# C4 128K 纯 P 隔离集成验收

远端执行目录为 `$P_C4/opt/`。以 `cc_qwen4_35b_rc` 的 vllm-ascend `bc1185b4c`、vLLM `4cc0dd4` 为基线。保留 `baseline_rc/` 及其原始日志。编译和应用补丁均在 opt 下的独立源码副本，运行前记录实际导入路径、源码提交、patch/ELF/so SHA-256、完整启动命令和生效环境。

## 上机前

- 确认 NPU 2/3 的执行授权与归属。保留 0/1 基线，候选 P/D 使用 2/3。若 21413 profiler 仍在线，先完成既定采集并确认该实例退出。候选端口及 Mooncake、Coordinator metaserver 端口与 21410–21413 隔离。
- 基线 RAW `17,273.5728 tok/s`（XhgdfH），目标 `31,092.4310 tok/s`。保留 `131072→1`、C4 权重、`mxfp4`、block size 2304、MTP2。基线运行显式 unset 外挂 OPP，候选只加载当前 wave 的隔离制品；计分两侧均关闭 profiler 与 prefix cache。
- 在隔离副本用 `patch --dry-run -p1 --fuzz=0 -i "$patch"` 检查对应基线，再实打、反打并比对全部受影响文件的字节。只读参考本地 `ops-transformer_9934/mhc/text_gated_residual` 与 `neon-r1-r2/patches/`，Astra A0/A1/B 以远端 `astra/` 交付清单为准。

## Wave 1

1. 以 C4 原厂为 A，分别接入 `c4_p2_s3_tgr_v0_combine_pipelined_9934.patch` 和 Astra C4-A0/A1/B，确认独立效果后合跑。TGR 记录设备对象、tiling 和 opapi 动态库实际加载，校验 V2 符号、关闭/开启两个路径以及融合命中。TGR 设备冒烟先验零超时和逐位对照，再进服务。
2. Astra 候选默认关闭。逐个运行交付的 check.py 和 NPU 对照，再按交付开关启用；检查 GDN overwrite 的混批、padding、spec decode/图捕获回退和 Z pair 尾部。计分版本记录确切开关及 trace 调用次数。
3. Wave 1 合跑通过同输入精度和 Coordinator 冒烟后产出版本清单，作为 Wave 2 的固定父版本。每个候选可单独关闭，切回 A 时只重启隔离服务。

## Wave 2

1. 待收到 FP4 shadow 写核、Stage2A/2B、完整 full16 主体及框架接线后，按交付构建命令编译，保存原始日志、ABI、内存预算和哈希。本地 Host 模型覆盖 2304=18×128 分页和 A4C4 数值契约，设备精度另验。
2. 先跑三核串联设备冒烟，对照原厂 A4C4。覆盖跨页、尾组、空组、乱序页、长 KV 与上限前后；记录 K/V、scale、PIECES/PIECE_CNT、mask 和注意力输出。核对每次实际 union 长度、截断块数和回退命中。固定已约定数值门槛，记录部署版本的实际 UB/L1 使用。
3. 接入服务后核对独立 KKVV-NZ shadow 与原厂缓存同时有效，短 prefill、decode、混批及尾块回退可读原厂布局，原厂 D 的 Mooncake 交接正常。按 Wave 1 → Wave 1+2 对照，回退时关闭 Direct-ELF 并使用 Wave 1 进程配置。

## 计分顺序

1. 每个能计分的候选用同一 C4 题集核对 GSM8K 5/5（max tokens 512）、128K NIAH 5/5、1P1D GSM0 与 NIAH 101K 50%。C4 已记录的五题参考为 18/3/70000/540/20，NIAH fixture 待与验收方的固定样本绑定。精度失败的轮次留原始输出。
2. 用 baseline 的 AISBench driver/prepare 配置副本换成候选端点，核验实际输入/输出计数。执行 `bash /绝对路径/bench.sh P 131072 16 0 16`，比较无 profiler 的 A/B、B/A、A/B。记录完成 TPS、Duration、16/16、失败、TTFT、P 内外缓存差量、D 传输、排队与回退。计分目标为 RAW ≥31,092.4310 tok/s。
3. SLO 从已通过的 `rr=0.10` 或实际容量适配点验证，avg TTFT 严格小于 15 s。记录 RR 和完成 TPS，饱和项单列。另采单 P trace 与 Top-25，采后停止该 profiling 实例。

## Wave 2 v7 证据与放行顺序

- 原始 `opt/r2_s2b_c4/gate1_smoke_v7.log` 确认 Stage 1/2A/2B/3 均完成，合计 2.5827 ms，输出 finite。实读 full16 SHA-256 为 `b84c3ef6c86e1df1b04742356750f29fac2d609fb201204401788f16c50453af`。该轮未给出原厂 A4C4 的 cos/max_abs，数值门禁待验。
- **设备数值**。真实 V 转置、动态 K scale 和 P scale 路径落盘后，以同一输入和原厂 A4C4 做逐样本对照，保留 cos/max_abs、原始输出、长 KV 与尾块证据。使用项目已确认数值阈值，记录 2304→18×128 映射、静态 V scale、回退和原始 union 长度及丢弃量。
- **服务精度**。以 `combo_tgr_w1_def` 为对照、`combo_w2_full` 为候选，绑定实加载 ELF、守卫与 shadow/native 布局。先跑固定 GSM8K 5/5、128K NIAH 5/5，并经 Coordinator 验证 GSM0 与 101K NIAH 50% 和原厂 D 的 PD 交接。
- **正式性能**。精度通过后，经 Coordinator 跑无 profiler 的 `P 131072 16 0 16`，核对 16/16、P 本地与外部 prefix 命中增量均为 0、RAW 输入 TPS 和候选算子调用次数。目标 31,092.4310 tok/s，另验证正 RR 的 avg TTFT <15 s。以 `vy99Is` 实测 19,994.488 tok/s 为组合对照。
- 2.5827 ms × 176 为 454.56 ms。从 H0 的 GBSA 累计扣减约 1702.47 ms，再从 `vy99Is` 的容量倒数扣减，条件估算得到 4.8529 s/req、约 27,009 tok/s，尚差 0.6374 s/req。此计算假设替换覆盖、关键路径和 176 次调用保持成立。

### v8 数值回执

只读复核远端 `[GATE1_ACC]`。ELF `e812eb69…` 在 KV=2048 高斯样本下对照 FP32 为 `min_cos=0.990605`、`max_err=0.007004`，满足本轮 `min_cos≥0.990`、`max_err≤0.01`。attention 140.2022 ms，整链 140.4375 ms。v7 的 2.5827 ms 来自早期功能冒烟，不能用作该数值路径的已实测性能；标量 V 转置的单独贡献待同输入消融。转置下沉后须重跑同一数值用例和与原厂 A4C4 的对照，补齐长 KV 及服务门禁，再更新性能预算。

### v9 服务验收放行

已只读复核 `gate1_acc_v9.log` 和三个 ELF 哈希，分别为 full16 `ddfe0da7…`、Stage2B `16349f78…`、写核 `bd3d5bde…`，均与交付回执一致。KV=2048 的 FP32 对照 `min_cos=0.990361`、`max_err=0.006291`，满足已约定数值门槛。写入/元数据/注意力分别为 120.43 µs / 158.21 µs / 3.1064 ms，总计 3.3850 ms。放行该版本进入 `combo_w2_full` 的服务验收，待接线和长 KV、短/尾块回退、同样本 GSM8K/NIAH、PD 交接及正式 Coordinator RAW/SLO 实测。KV=2048 合成耗时相对 H0 算子值的折算保留为规划估计。
