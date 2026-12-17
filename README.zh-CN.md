# ninfer-v100xN

[English](README.md) · [GUI](docs/gui.md) · [TUI](docs/tui.md) · [Docker](docs/docker.md) · [详细测评](docs/performance.md) · [HTTP API](docs/serving.md)

## 最新版本 · [v0.4.1](https://github.com/tuxKOH/ninfer-v100xN/releases/tag/v0.4.1) · Qwen4 前缀树和图片缓存

插入其他请求后，切回之前的会话也能复用已保存的输入检查点。
WebUI、GUI 和 TUI 置顶[三套推荐配置](docs/qwen4-release.md)，默认开启历史分支。
长上下文选 **全速 MTP4（1M）**，写代码选 **固定 DF2-7（256K）**，先思考再写代码选 **自适应（256K）**。

## 赞助与致谢

感谢 **meglinge**（qh984963655@outlook.com）借出一号四卡机一周以上，感谢 **胡桃的C137伺服器工坊** 借出二号四卡机。
有了两位的支持，我们才能在四张 V100 上反复优化和验证。

想支持后续开发，欢迎[在爱发电请我喝杯咖啡](https://afdian.com/a/tuxjhtd)。

## v0.4.0 · Qwen4 DFlash2、自适应与四卡并发

Qwen4-35B-A3B 在四张 NVLink V100-SXM2 16 GB 上实测，代码输入 2K／85K
时，**原生 MTP4 为 607.7／545.3 tok/s，DF2-7 为 733.5／581.8 tok/s**。
同机 1Cat 1.6.1 的 DF2-7 为 604.1／516.7。单请求贪心、关闭思考，每格预热后测一次。
NInfer MTP4 预留 1M，其他组预留 256K。NInfer 使用 INT8-G64 KV，1Cat 使用 FP16 KV。

原生 MTP4 另测 GPQA **19/20**，真实 DSH 最高输入 **69,353**，48 次工具调用均有返回。
长回答有一处混淆文件路径与 JSON 属性。1M 容量下的满长质量仍待验证。

关闭可选优化的对照中，1Cat DF2-7 在 85K 代码项测得 **602.8 tok/s**。

![Qwen4 代码解码速度](docs/assets/qwen4-tp4/code-controls.svg)

新建 **35B** 配置时，带内嵌索引和离线控制的完整 FC32 模型默认用 MTP4，W16 DF2 模型默认用固定 DF2-7。
WebUI、PyQt GUI、TUI同时提供原生MTP4、自适应MTP4/DF2和四卡八并发预设。
完整写作＋代码任务中，自适应超过两个原生模式；单独中文作文则是MTP4更快。
八路同时解码为 **1604.49 tok/s**，同机1Cat为 **1565.80**；包含预填充
和收尾的整批吞吐仍较低。

![Qwen4四卡解码矩阵](docs/assets/qwen4-tp4/decode-on.svg)

两套 XHigh 策略均在 GPQA 子集得到 19/20，并完成了超过 60K 输入的真实 DSH 工具任务。

![XHigh phase](docs/assets/qwen4-tp4/phase.png)

[下载v0.4.0](https://github.com/tuxKOH/ninfer-v100xN/releases/tag/v0.4.0) ·
[完整配置、矩阵与质量范围](docs/qwen4-release.md) ·
[双方关闭可选路径的对照](docs/assets/qwen4-tp4/decode-off.svg) ·
[Docker](docs/docker.md#qwen4-35b-a3b)。
模型需另行获取：公开的旧FC32 MTP文件 **不包含DF2**，新默认配置需要按
[转换说明](docs/qwen4-release.md#model-acquisition-and-conversion)生成带伴随模型的容器。

## v0.3.1 · 四卡并发长注意力修复

修复 v0.3.0 在 TP4 MTP 并发流式请求中启用 `--volta-long-attention` 时的非法显存访问
（[#23](https://github.com/tuxKOH/ninfer-v100xN/issues/23)）。原发布二进制已在四张 V100
上复现，修复版通过 186 个流式请求、Graph/eager 检查和专项内存检查。
本版同时包含无头 Docker Compose 启动配置（[#22](https://github.com/tuxKOH/ninfer-v100xN/pull/22)）。
[下载 v0.3.1](https://github.com/tuxKOH/ninfer-v100xN/releases/tag/v0.3.1) · [修复与验证](docs/tp4.md#concurrent-long-attention-memory-fix)

## v0.3.0 · QUASAR 四卡解码和启动器

四张 NVLink V100-SXM2 16 GB 运行 QUASAR MTP4，无思考代码的 2K / 85K 单流实测
**409.78 / 326.23 tok/s**。8K 输入八路同时解码的稳态总吞吐为
**1,596.96 / 1,598.35 tok/s**，同机 1Cat 1.5.4 为 **1,470.78 / 1,483.20 tok/s**。
两套引擎使用不同的激活和 KV 精度。

![四卡单流 Decode 对照](docs/assets/ninfer-tp4-decode.svg)

本版包含双卡动态 RAM-KV、动态 MTP、外置视觉、WebUI / PyQt / TUI 硬件配置和可选的
TP2 / TP4 ESP，提供 Linux SM70 预编译包与 Docker 镜像归档。
[下载](https://github.com/tuxKOH/ninfer-v100xN/releases/tag/v0.3.0) · [四张单流对照表](docs/performance.md#v030-tp4-single-request-decode-matrix) · [8K/C8 口径](docs/tp4.md#v030-8k-c8-release-check)

**相比 v0.1.0 前的上代解码实现，同一 85K-token 代码任务的已提交 decode 吞吐从 143.46 提升至 198.10 tok/s，约提升 38.1%。**
两次测评均使用双 V100 16 GB、180K 容量、TP2/MTP4、INT8 KV、CUDA Graphs 和 greedy 采样。
本代成绩同时开启实验长注意力与快速数值路径，输出可能变化，当前组合未跑 GPQA。
[本代成绩](docs/performance.md#quasar-v3-mtp4-retained-decode-profile-2026-10-19) · [上代成绩](docs/performance.md#quasar-v3-final-long-context-decode-evaluation)。

此前 220 W 主机的四卡 NVLink 在 **85K 输入、QUASAR/MTP4** 下实测 **283.118 / 283.367 committed wall tok/s**，
均值 **283.242 ± 0.176**，保留 **220 W / 1200 MHz** 限制。借鉴 1Cat 的通信与 Split-D
机制后，prefill 从约 1743 提高到 **2334.73 tok/s**。TP4 普通模式、前缀及实际 85K
Graph/eager 状态检查已通过。Split-D 和实验数值路径可能改变输出，当前组合未跑 GPQA，
另一台 **300 W** 主机现以同一 85K/MTP4 fixture 实测 **322.138 / 322.218 tok/s**，
均值 **322.178**，prefill **2731.60 tok/s**；这是不同主机与功耗条件下的实测，不能视为纯代码提速。
这些 TP4 改动随 **v0.2.0** 发布，同时提供 Linux SM70 预编译包和 Docker 镜像归档。
[方法与结果](docs/tp4.md)。

面向 **双卡 Tesla V100-SXM2 16 GB** 的 Qwen3.8-27B 单请求推理，CUDA 12.8 / SM70。
本机使用 SXM2 转 PCIe，已启用 PCIe P2P，**没有 NVLink**。
主推 **QUASAR NVFP4 v3**，采用 TP2、INT8 group-64 KV 和 CUDA Graphs。
同一份 QUASAR 文件可在 TP2 和实验性 TP4 上处理图片与视频。GUI/TUI 的视觉和 Fast Decode 开关均默认关闭。
[视觉验证](docs/tp4.md#quasar-vision)。

维护者个人实际体验是跟 FP8 一档的。作者公布的源模型 GPQA-D 为 90.91%，BF16 为
91.41%；AIME'26 两者均为 100%。这些是外部源模型成绩，不是本机转换后的质量分数，
也不代表数学无损。[公开来源、独立对比和限制](docs/model-quality.md)。

## 此前的 xhigh 思考代码解码实测

同一台四卡 NVLink 主机，V100-SXM2 16 GB 每卡限额 300 W，QUASAR NVFP4 单请求。
两个引擎使用相同的输入 token IDs 和采样参数。

| 路线 | 2K decode（tok/s） | 85K decode（tok/s） |
|---|---:|---:|
| NInfer TP2 MTP3 | 132.78 | 99.19 |
| NInfer TP2 MTP4 | 147.52 | 117.12 |
| NInfer TP2 DFlash2 / 7 | 113.63 | 87.74 |
| NInfer TP4 MTP3 | 193.11 | 142.48 |
| NInfer TP4 MTP4 | 220.24 | 193.89 |
| NInfer TP4 DFlash2 / 7 | **252.66** | **219.34** |
| NInfer TP4 DSpine / 15（实验性） | 94.00 | 78.40 |
| 1Cat 1.5.4 TP4 MTP3 | 183.35 | 152.09 |
| 1Cat 1.5.4 TP4 MTP4 | 167.34 | 158.23 |
| 1Cat 1.5.4 TP4 DFlash2 / 7 | 233.87 | 167.35 |

全部样本在思考阶段耗尽 4096 个输出 token。DFlash2 使用 7 个草稿时，
NInfer 在这组任务的 2K、85K 解码速度分别高 8.0%、31.1%。两套引擎采用不同的 KV 格式和验证算术。
[接受率与测量方法](docs/performance.md#tp2-and-tp4-xhigh-coding-decode).

## v0.2.2 · 单张 16 GB V100 运行 QUASAR

单张 V100-SXM2 16 GB 支持 QUASAR NVFP4 纯文本 MTP4。同一份 85,000-token 代码输入上，
v0.2.2 发布构建测得冷 prefill **951.5 tok/s**，首字后的已提交 decode **113.8 tok/s**。
GPU 保留 9,472-token 窗口，从主存检索历史 KV。相同窗口和 prefill chunk 下，较早的开发版测得
decode **91.0 tok/s**。近似检索和实验数值路径可能改变输出，该 RAM-KV 配置的质量尚未评测。
[测量结果](docs/performance.md#v022-single-v100-16-gb) · [单卡启动参数](docs/prebuilt.md#single-v100-16-gb)

## v0.2.1：双卡 / 四卡并发与服务修复

QUASAR NVFP4 / MTP4 在 TP2、TP4 使用 packed 批量投影、直接 packet 发布与 sum/norm 融合。
**完整 2K 代码任务**，每请求输出 512 tokens：

| 路线 | 单并发 | 两并发 | 四并发 | 八并发 |
|---|---:|---:|---:|---:|
| 四张 V100 16 GB，NVLink TP4 | 312.1 | 436.6 | 702.0 | **1083.4** |
| 双张 V100 16 GB，NVLink TP2 | 223.5 | 312.4 | 471.4 | **677.9** |
| 双张 V100 16 GB，PCIe P2P、无 NVLink | 220.8 | 297.2 | 436.0 | **603.9** |

单位为 executor round 统计的总 committed decode tok/s，排除 prefill；使用 Graph、greedy、
优化 proposal 的 MTP4，两个数值实验均开启。八并发草稿接受率为四卡 **74.4%**、两种双卡均 **76.4%**。
两台双卡主机还存在驱动等差别，不能把速度差全归于 NVLink。
新 2K 输入保留完整代码任务与 assistant prefix；此前 **493.1 / 554.0** 使用截断 raw prefix，
单独保留为诊断结果，不能把换任务带来的差别算作代码优化收益。

**85K 的 1/2/4/8 并发矩阵**同时报告实际批大小、整组延迟与纯 decode。
180K 共享 KV 只能同时容纳两个 85K 请求，提交八并发不代表八路一直同时 decode。
85K 八并发的四卡 NVLink／双卡 NVLink／本机双卡 PCIe 分别为 **317.8／200.3／198.2 tok/s**，
实际平均 decode batch 均约 **1.23**。
同机对照已更新为 **1Cat 1.5.2 / QUASAR NVFP4 / MTP4**，
**2K/85K × 1/2/4/8 并发八项均已实测**。1Cat 使用 FP16 / E4M3-KV，按 HTTP 返回 token IDs 计数；
与 NInfer 的 BF16 / INT8-G64 及 executor 计时面分列，不能作为同质量胜负。
2K 八并发共同 decode 窗口中，NInfer TP4 的 executor 采样为 **1160.9 tok/s**，
1Cat 两轮 SSE 窗口为 **549.96 / 552.96 tok/s**，均值 **551.46**；
包含 prefill 的整组吞吐分别为 NInfer **444.6**、1Cat **169.02 / 170.49 tok/s**。
85K 八并发两边都没有覆盖全部请求的共同 decode 窗口。1Cat 加入每请求 128-token prefill cap 后，
按**活跃 decode 时间段并集**统计为 **92.17 tok/s**，不代表八路同时 decode；整组耗时 **322.04 s**。
计时窗口、调度与 KV 容量差异见详细方法。
[完整矩阵、接受率、源码前后对照与方法](docs/performance.md#tp4-concurrent-packed-batch-decode-2026-11-05)。

![完整代码任务并发测量](docs/assets/tp4-concurrency/quasar-concurrency.svg)

四卡新增按 batch 选择的短上下文 attention 和请求隔离的 GDN record/norm 融合。
独立 FP64 算子检查、C2/C4/C8 普通与长/快模式的 Graph/eager 输出和投机计数、实际 85K 状态与 replay
检查均通过。归约顺序和草稿接受率可能改变，**未跑新 GPQA**；长注意力和快速解码仍默认关闭。
这些改动包含在 v0.2.1 源码、Linux SM70 预编译包与可加载的 Docker 镜像附件中。

同时修复分词期间的超时/取消（#6），以及 DSH Responses 的 `prompt_cache_key`
和思考选项兼容（#4）。

## v0.2.0：四卡 TP4、模型热卸载与 Docker 成品

QUASAR TP4 Text/MTP4 支持已验证的长注意力与快速解码，两项仍默认关闭。
300 W 四 V100 主机在 **85K 实际输入**下达到 **322.18 committed tok/s**，
prefill **2731.60 tok/s**；同机 TP2 为 199.23 tok/s。这里改变了并行宽度，
不是相同输出或纯代码提速对比。此前 220 W 主机为 283.24 tok/s。
[完整条件、数值限制与无 P2P 对照](docs/tp4.md)。

GUI/TUI 新增空闲时卸载到内存、从内存重载 GPU；模型保留在 RAM，KV/前缀/媒体缓存清空。
包含实验性 WSL2 TP2 通信适配。附件提供源码、[Linux SM70 预编译包](docs/prebuilt.md)、
[可直接加载的 Docker 镜像](docs/docker.md)、校验文件和所打包 FFmpeg 运行库的原版源码。
Docker 使用相同预编译程序，默认下载模型后进入 TUI。
服务新增 `--max-output-tokens`，可为三个 API 设置统一输出硬上限。

## v0.1.2：视觉长注意力与可选 CPU 视觉塔

- 实验性完整历史长注意力支持 TP2 图片/视频、None/MTP、完整 INT8 KV；快速数值路径仍仅限文本。
- 新增 `--vision --vision-device cpu`，视觉塔只驻主机 RAM、CPU 编码，最后上传 BF16 视觉特征。
  GUI/TUI 可选 GPU/CPU 并保存到配置；显存预估同步区分 CPU 权重和 GPU 特征缓冲。
- CPU 编码在进入 GPU 队列前进行，已有请求可以继续解码；图片/视频首字会更慢。
  CPU/GPU 数值路径和长注意力可能改变输出，未做新 GPQA，不宣称无损。
- 提供可选的 [Linux x86_64 / V100 预编译包](docs/prebuilt.md)和源码包；不含模型、驱动或 Qt。
- [Docker](docs/docker.md) 默认下载 QUASAR v3 后打开 TUI，支持指定其他模型链接。
  QUASAR TP4 的资格验证留给 **0.2.0**。

## v0.1.1：并发、历史分枝缓存与 Responses

实验长注意力现支持 **1–8 个活跃请求**，使用 TP2/MTP4。实际同时执行的请求数仍受共享
KV 容量限制，超出后排队。2K / 16K / 85K 输入矩阵同时报告总解码吞吐与实际批大小。
**12/12 组均已完成**；85K/4、8 受共享 KV 限制以两请求波次排队，decode 分别为
192.50 / 192.95 tok/s。
本版不宣称相比 v0.1.0 有额外单请求提速。
[测量结果和方法](docs/performance.md#experimental-long-context-concurrency-2026-10-20)。

![并发总解码吞吐与实际批大小](docs/assets/quasar-concurrency.svg)

前缀缓存现保留历史分枝和多棵对话树：`ABD → ABC → ABDE` 可以恢复保存过的 ABD 检查点。
历史 KV 原始字节与完整 GDN/MTP 状态恢复到各请求独占的 GPU pages。
GUI/TUI 可设置 `--prefix-cache-tokens`，默认推荐 **384,000 tokens**，超预算淘汰最旧分枝。
QUASAR INT8 主 KV 加 MTP 在该预算下约占 **12.8 GiB 主机内存**，另有状态与临时所有权；
按 1M tokens 折算约为 33.4 GiB；
归档状态另受 2 GiB 上限限制。设为 0 仅关闭历史保留，仍可复用当前 GPU 前缀。
视觉、DFlash、稀疏 RAM-KV 不使用历史分枝。
[缓存语义与限制](docs/maintainer/paged-kv-cache.md#104-historical-branches)。

Responses 可用 `reasoning: {"effort": "high"}`，按当前 Qwen 模板映射；`none` 关闭思考。
七档入参均通过实际端口的流式/非流式检查。[接口说明](docs/serving.md)。
Release 记录更新日志及 85K 输入的性能变化；除源码外，按版本附带已验证的预编译包和镜像。

## QUASAR NVFP4 单请求测评 · 2026-10-19

已完成 **80 次速度测量**，覆盖四种文本任务、原生短输入至 **85,000 实际输入 tokens**，
使用下方两份 GUI 保存配置。两份均为 TP2、优化草稿头 **MTP4**、完整 INT8 group-64 KV、
CUDA Graphs、chunk 2560，**快速数值路径均关闭**；无视觉配置开启实验长注意力。

| 实际输入 85,000 tokens | 加载视觉，容量 248,000 | 纯文本，容量 262,144 + 长注意力 |
|---|---:|---:|
| 中文故事 | 86.44 tok/s | 103.43 tok/s |
| 英译中 | 143.57 tok/s | 179.43 tok/s |
| 32 条 JSONL | 185.04 tok/s | **230.40 tok/s** |
| 五槽逻辑题 | 165.22 tok/s | **209.63 tok/s** |

吞吐为**已提交 token 的 decode wall 速度**，不计首个输出和被拒绝的草稿。
两组输入均为文本，加载视觉的一组也不是图片/视频测速。测量时使用 greedy、零惩罚、
关闭前缀复用；排除模型加载、Graph 预热及每个用例的一次完整热启。
原生输入重复两次，其余长度各一次。两份配置同时存在容量、视觉、注意力差异，不能将差值
归因于某一个优化。85K 时平均 prefill 约 1314–1321 tok/s，首字约 64–65 秒。
本轮只测速度，未评分答案，未跑新 GPQA 或其他能力测评。
[全部长度、接受率、输出数与计时](docs/performance.md#quasar-v3-saved-configuration-mtp4-speed-matrix-2026-10-19)。

`--volta-long-attention` 保留全部历史 KV，但改变浮点归约，输出可能变化；
`--volta-fast-decode` 改变 NVFP4/MTP 算术路径。两者均默认关闭，在 GUI/TUI 的实验入口选择，
视觉模式现可使用长注意力，仍不支持快速数值路径。另一份 **85K 实际输入、180K 容量的代码任务**，同时开启两者时测得
**198.105 / 198.097 tok/s**，仍使用 MTP4，当前组合未跑 GPQA。
速度取决于任务与草稿接受率，不能据此宣称通用 200 tok/s。
[数值影响与已保留的解码优化](docs/performance.md#quasar-v3-mtp4-retained-decode-profile-2026-10-19)。

此前的 DFlash7 和 10 月 13 日代码任务成绩保留在
[详细性能文档](docs/performance.md#quasar-v3-final-long-context-decode-evaluation)。

## 全缓存首字延迟

场景为 **300-token prompt、300 tokens 全部命中缓存、实际 prefill 为零**。
现在先发布首个 token，再准备 MTP 桥接/草稿并恢复后续推理所需状态。
使用上方纯文本配置，每条路径测量 15 次、每次输出 64 tokens：

| 缓存路径 | 首字中位数：优化前 → 后 | 降幅 |
|---|---:|---:|
| 原始 tokens，RAM 检查点 | 25.963 → **1.996 ms** | 92.31% |
| Chat，GPU rewrite 检查点 | 5.313 → **2.640 ms** | 50.31% |

计时从公开 `Engine::generate()` 到首次非空流式输出，排除 prompt 准备、HTTP/网络与客户端显示。
这次调整推理调度，没有引入新的数值近似；前后输出、logits、MTP 和状态检查通过。
后续 token 所需工作移到首字发布之后，因此这是 TTFT 改进，不代表 prefill 或持续 decode 同幅加速。
原有长注意力的数值影响仍适用。[测量方法与验证](docs/performance.md#300-token-fully-cached-ttft-2026-10-19)。

## llama.cpp / LM Studio 对比

目前**没有同模型的 QUASAR 与 llama.cpp 对照**。已有历史测试是两边都用 Q4_K_M，
85,000 输入、180,000 请求容量、Q8/INT8 KV、greedy、MTP 最大三最小零，
当时本机尚未开启 PCIe P2P：

| 历史 Q4_K_M 路线 | Decode tok/s | Prefill |
|---|---:|---:|
| NInfer，staging 路线，两次 | 50.68 ± 0.04 | 1251.44 tok/s |
| LM Studio llama.cpp CUDA 2.33.0，一次 | 35.4977 | 185.374 秒 |

它只能作为历史参考，**不能拿来算 QUASAR 的加速倍数**：模型、输出轨迹、通信方式和
重复次数与当前成绩不同；NInfer 计时窗口为 128 tokens，LM 为 512。
早期 512-token 输入的容量测试中，NInfer 约 60 tok/s，
LM Studio 约 62.5–62.8 tok/s。[完整表格与条件](docs/llama-comparison.md)。

## 构建和启动

Docker 首次启动自动下载 QUASAR NVFP4 v3，随后默认打开 TUI：

```bash
docker compose build
docker compose run --rm --service-ports ninfer
```

按 `s` 加载模型并启动 API。模型和配置保存在命名卷中，换模型可传 `--model HF链接`。
需要 NVIDIA Container Toolkit；[Docker 配置及完整参数](docs/docker.md)。

需要 Linux、NVIDIA 驱动、CUDA 12.8、CMake 3.28+、C++20 编译器、Ninja、
pkg-config、FFmpeg 开发库和 libcurl。系统版本不足时先构建本地依赖：

```bash
bash tools/v100/build_dependencies.sh
PKG_CONFIG_PATH="$PWD/build/_deps/install/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
cmake -S . -B build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/_deps/install" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DBUILD_TESTING=OFF
cmake --build build-v100 --target ninfer ninfer-serve -j2
```

下载 QUASAR v3，无需本地转换：

```bash
hf download MirkoCovizzi/Qwen3.8-27B-QUASAR-NVFP4-NInfer \
  qwen3_8_27b_nvfp4.ninfer SHA256SUMS \
  --revision v3 --local-dir /Models/ninfer-V100X2/quasar-v3
(cd /Models/ninfer-V100X2/quasar-v3 && sha256sum --check SHA256SUMS)
```

**GUI 控制台**使用 PyQt6 或 PyQt5，安装方式见 [GUI 文档](docs/gui.md#安装)：

```bash
bash tools/v100/ninfer-gui.sh
```

提供每卡显存预估、权重加载进度、日志、指标和命令预览。顶部“配置”支持命名保存/加载、
导入/导出与删除，首次配置库包含两份默认配置：**视觉 / 248000 上下文 / 1024 视觉预算**，
以及**无视觉 / 262144 上下文 / 长注意力**；两份均为 MTP4，快速数值路径关闭。
选择配置后点击“加载”，再核对本机模型与程序路径。内置文件中分别为
`models/quasar-v3/qwen3_8_27b_nvfp4.ninfer` 和 `build-v100/apps/ninfer-serve`，
请将模型路径改为实际下载位置。
KV 默认跟随上下文，展开“独立 KV”后才单独设置；视觉开关在重启服务后生效。
[配置管理与模型路径设置](docs/gui.md)。

也可以用 **TUI 终端启动器**，只需 Python 3.11 标准库：

```bash
bash tools/v100/ninfer-tui.sh
```

选择预设、编辑模型路径/显卡/上下文，查看命令后启动 API。界面显示日志、health 和
Engine 吞吐；`s` 停止自己的服务，`q` 退出。默认 QUASAR MTP4 / 180K，打开 Graph
和前缀缓存；约 198.1 tok/s 的实验组合需要显式选择。TUI 视觉预设为 98K 容量、4096 视觉预算，
复用同一 QUASAR 文件。[完整用法](docs/tui.md)。

直接启动 API：

```bash
env LD_LIBRARY_PATH="$PWD/build/_deps/install/lib:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build-v100/apps/ninfer-serve /Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 --port 8080 --tp 2 --devices 0,1 --max-concurrency 1 \
  --max-context 180000 --kv-dtype int8 --prefill-chunk 2560 \
  --spec mtp --draft-tokens 4 --lm-head-draft --default-max-tokens 65536 \
  --request-log-jsonl profiles/serve.jsonl --log-stats-interval-ms 1000 --no-thinking
```

DFlash7 改成容量 98304、chunk 1024、`--spec dflash --draft-tokens 7`，去掉
`--lm-head-draft`。QUASAR 支持 TP2 和实验性 TP4。两者均可开启默认关闭的长注意力和
快速解码选项，选项会影响输出和草稿接受率。输出上限受剩余上下文限制。
CLI 用 `build-v100/apps/ninfer`，相同推理参数加 `--prompt TEXT --max-new N`。
多卡主机可用 `--tp 2 --devices 4,6` 选其中两张；设置
`CUDA_VISIBLE_DEVICES=4,6` 后设备会重编号，此时填 `0,1`。
[测试用卡选择](tests/README.md#build-and-run)。

## 专题文档

| 文档 | 内容 |
|---|---|
| [TP4 / NVLink](docs/tp4.md) | 远端四卡、QUASAR/官方 NVFP4/native FP8 与同机 TP2 对照 |
| [其他 V100 测评](docs/performance-v100.md) | 官方 NVFP4、Q4_K_M、P2P/staging、前缀缓存 |
| [RAM-KV / PP2 实验](docs/experiments.md) | 稀疏检索与启动时固定的分层流水线 |
| [替代模型 / 视觉](docs/alternatives.md) | Q4_K_M 转换、QUASAR 图片/视频入口 |
| [V100 实现说明](docs/v100-implementation.md) | kernel、通信和数值验证细节 |
| [解码源码调研](docs/v100-decode-survey.md) | 已读项目、采用机制和待引入/继续优化候选 |
| [上游继承数据](docs/performance-upstream.md) | 其他硬件、模型、并发和长上下文测评 |
| [文档索引](docs/README.md) | CLI、API、GUI、测试和维护参考 |

主推路线是 **张量并行 TP2**。PP2 是单独的启动时配置，不计入以上 TP2 成绩。

## 致谢与许可

### 算力赞助

- [meglinge](mailto:qh984963655@outlook.com) 提供了一号四卡机，支持我们进行了一周多的开发和实测。
- **胡桃的C137伺服器工坊** 提供了二号四卡机，支持我们并行开发与验证。

[在爱发电请我喝杯咖啡 ☕](https://afdian.com/a/tuxjhtd)

### 项目致谢

本分支基于 [Neroued/ninfer](https://github.com/Neroued/ninfer)、RTX 3060 TP2 工作和
[geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100)，并参考了
[plus1998/Ninfer-V100-Duo](https://github.com/plus1998/Ninfer-V100-Duo) 的 Volta NVFP4 路线。
TP2/TP4 BF16 packet-push 通信借鉴 [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM)
的双 epoch 机制，其上游注明来自 [haohervchb/sglang-V100](https://github.com/haohervchb/sglang-V100)。
TP4 直接 attention combine 也参考其 grouped combine；投影调度参考其 QPN kernel 与
[v100-skinny](https://github.com/dnv2003/v100-skinny)。
[解码源码调研与接入状态](docs/v100-decode-survey.md)。
DFlash2 参考 [Inco AI](https://inco.ai/blog/dflash2/) 和
[草稿 checkpoint](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)；
[KVMem](https://github.com/kvmem/kvmem-llama.cpp) 为 RAM-KV 检索提供参考。
[Li3age](https://github.com/Li3age) 在 [PR #1](https://github.com/tuxKOH/ninfer-V100X2/pull/1)
贡献实验 TP2 视觉与可配置视觉预算。

模型来自 [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B)，QUASAR 来自
[QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)，
NInfer 转换来自 [MirkoCovizzi](https://huggingface.co/MirkoCovizzi/Qwen3.8-27B-QUASAR-NVFP4-NInfer)。
项目使用 [Apache-2.0](LICENSE)，相关声明见 [NOTICE](NOTICE)。
