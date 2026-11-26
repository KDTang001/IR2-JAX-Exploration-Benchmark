# Phase 7 论文核心协议 v2

2026-11-19 起草，2026-11-25 冻结设计，2026-11-26 完成资源补验并冻结正式任务。
**正式执行尚未启动。** 工程基线为
[`98aa3206`](https://github.com/KDTang001/IR2-JAX-Exploration-Benchmark/commit/98aa3206dd28af091e245ff9963759f8279f0221)。
[发布记录](RELEASE_RECORD_V1.md)已随 PR #3 合入 [`890de64d`](https://github.com/KDTang001/IR2-JAX-Exploration-Benchmark/commit/890de64d1764fe00fc8ae0dc2ba9be9e47755ca4)。
本方案采用新身份 `paper-core-v2`，保留 [v1 全因子草案](PAPER_CORE_PROTOCOL_V1.md)、
原正式矩阵、240 项 Validation 清单和所有原始证据。本轮只读取地图输入与既有工程证据。

## 样本和主问题

核心问题是在同一最近前沿导航下，固定 mixed 通信能否提高探索覆盖，以及两种独立通信故障
如何改变这项收益。两种通信配置为 `nf_off` 和 `nf_mixed`。它们使用相同的一跳候选和导航规则。
mixed 的固定发送周期和消息序列沿用[当前实现](../src/ir2_benchmark/agents/baselines.py)。

| 因子 | 设计决定 |
| --- | --- |
| 地图 | `test`、768 桶，四个来源 × 地图族分层，各 12 张，共 **48 张** |
| 场景重复 | 每图 seed 0、1，按现有 `make_scenario` 派生出生和故障 seed |
| 环境 | C1024、N=4、机器人数组桶 6、最多 512 轮、99% 物理覆盖终止 |
| 每台机器人预算 | 8,192 字节，attempt 扣费，broadcast，保留物理信号门限 |
| 链路 | Normal、Dropout 0.3、Burst 64 各单独执行。Burst 为零基第 128–191 轮，按预定故障 seed 隔离 2 台 |
| 配置 | 最近前沿 × off / mixed，保留 off 在三种链路下的实际任务 |
| 总量 | **48 × 2 × 3 × 2 = 576 回合**，以地图为独立样本，配对分析 `n=48` |

静态读取 [IR2 清单](../artifacts/maps/ir2_manifest_enriched.jsonl) 和
[程序化 test 清单](../artifacts/maps/procedural/test/manifest.jsonl)，按 split、
exclusion_reason、实际桶过滤后得到以下资格池。按下述规则预检可选出 48 个不同 canonical
及 occupancy 身份。IR2 Complex、Hybrid 在 test 分别属于 1024、512 桶，核心结论只覆盖表中
四个 768 桶分层。

| test 分层 | 合格地图 | 选取 |
| --- | ---: | ---: |
| IR2 / Corridor | 400 | 12 |
| 程序化 / Corridor | 32 | 12 |
| 程序化 / Hybrid | 34 | 12 |
| 程序化 / Rooms | 35 | 12 |

固定选择规则是在各分层内按 `SHA256(UTF-8("paper-core-v2|" + canonical_hash + "|" + scenario_hash))`
排序，再按相对路径打破并列，取前 12 张；不得按策略效果、时长或是否容易完成来替换。
[设计锁](evidence/paper-core-v2-design-lock.json)已保存 48 张地图的路径、PNG SHA-256、占据、
canonical、场景摘要和实测尺寸。由原 PNG 重新计算的三个地图摘要均与资格清单吻合。以 Phase 4
[逐任务表](evidence/phase4-episodes-20261114.csv)中的 test/OOD 地图占据摘要匹配，此次
48 张图没有发现重叠。该字段只表明这份已公开记录的匹配结果。

设计锁给出了 576 个逻辑组合的有序键摘要。目标服务器用现有 runner 的场景与任务接口
生成了正式 manifest，绑定出生/故障 seed、隔离 ID、实际任务 ID 和代码提交。
[正式清单的校验记录](evidence/paper-core-v2-freeze-20261126/manifest.json)

### 样本量依据

在原有两天资源目标下，优先保留每个地图族的独立地图数，再用两个场景重复降低单次出生和
故障抽样的影响。规划上把覆盖 AUC 的 **0.03** 作为有实用意义的差异，即 512 轮的平均物理
覆盖相差 3 个百分点。48 张图下，若 seed 平均后的地图配对差标准差为 0.10，简单等权规划
近似的 95% 区间半宽约 `2 × 0.10 / sqrt(48) = 0.029`。标准差为 0.07 或 0.15 时，
半宽分别约 0.020 或 0.043。当前没有足以估计主对比方差的 off/mixed Validation 配对。
这是给定资源和假设的精度敏感性分析。正式结果按实际分层配对区间判读，区间过宽时报告不确定性。
样本量论证参考 [Lakens, Sample Size Justification](https://doi.org/10.1525/collabra.33267)。

## 比较指标与统计

- **唯一主终点**为 512 轮物理覆盖 AUC，即各轮末覆盖率均值。成功后以实际终态覆盖填充剩余轮；
  预算耗尽继续照常执行。分母为出生锚点可达的自由栅格，通信收到的地图不计作物理覆盖。
  沿用[现有指标实现](../src/ir2_benchmark/evaluation/metrics.py)。
- **主比较**为 Normal 下 `AUC(mixed) − AUC(off)`。先对同图同 seed 配对求差，再在图内
  平均两个 seed，最后对四个分层的均值等权平均。报告差异的百分点、双侧 95% 区间及各层
  有效地图数，按 0.03 讨论实际意义。分层配对 bootstrap 使用 10,000 次重采样和
  固定分析 seed 20261119（NumPy PCG64）。每个分层内以地图为单位有放回抽样，保留该图
  所有 seed 和配置，以重采样分布的百分位数构建区间。
- **故障次比较**固定为 `Δ(Dropout) − Δ(Normal)`、`Δ(Burst) − Δ(Normal)`，
  `Δ` 为对应链路的 mixed–off 差。直接估计这两个交互差，各报告 97.5% 区间
  （Bonferroni 同时区间的两项家族），配对样本及判读范围分别列出。主次对比都以效应和区间
  为主，地图族小样本结果用于描述。区间方法参考
  [Agarwal 等人的多任务 RL 评估](https://papers.nips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)。
- **次指标**记录最终覆盖、99% 成功率、达到阈值的轮次、团队实际移动距离和有效机器人事件。
  成功时间配成功率和截尾分布一起展示，512 轮未成功标为右截尾。通信分开发射字节、实际扣费、
  按接收副本统计的送达、预算利用率。Burst 另外报告窗口内物理可投递数、实际受阻数以及
  恢复后的活动与投递，包含零暴露与提前成功的场景。在所有冻结场景上估计故障条件效应，
  暴露分层只作机制诊断。
- **失败规则**保留合法 512 轮超时的实测 AUC。OOM、图溢出、非法动作、文件或 wall-clock
  错误单列，指标缺失。按对比使用所需条件和两个 seed 都完整的地图块，同时报告缺失数和原因。
  若出现方法相关失败，标注完整样本结果的选择偏差风险，并报告以缺失 AUC 的 `[0,1]`
  范围推得的保守差值界限。任何一层缺少完整地图块时，暂停报告该四层汇总的点估计，
  提供剩余层的描述结果及保守界限。正式完成要求冻结任务均有有效终态。

## C1024 的适用范围

首个论文核心使用 [C1024](../configs/benchmark_capacity1024.json) 的 N4、768 桶、8 KiB、
关闭全局图融合、reachable-only 会合规则、传感器半径 80 和 K=30。C400 作为原始容量对照，
历史容量错误保留，两个容量的结果使用不同任务身份。

已有五张 Validation 地图的 N4/768/mixed 完整回合覆盖 8 KiB Normal/Burst 和 2 KiB
Normal/Dropout/Burst。8 KiB Burst 已实测 784 个实际受阻的接收副本，2 KiB Burst 的发射
暴露为零。终态节点统计只是终态，过去未触发溢出也不能代表其他地图保证不溢出。
余下的 8 KiB Dropout 和 off 组合、其他尺寸、N=2/6、OOD、全局图融合和其他通信策略的
适用性需要各自的完整回合证据。[既有 C1024 证据](EXTENDED_CAPACITY_REPORT.md) ·
[2 KiB 故障探针](RESOURCE_PILOT_V2_C1024.md) · [8 KiB Burst 证据](BURST8K_PROBE_REPORT.md)

## 学习基线决定

**当前核心不以 train-only SAC 为前置条件。** 核心论文比较同一固定导航下的通信效果，
不声称学习方法间公平排名。外部 IR2 checkpoint 的训练暴露无法按本 Benchmark 划分逐图
认证。它可在单独获批后用同一 48 图 × 2 seed、Normal 下 off/mixed 补充 192 个回合，
标为外部预训练参考。该附表独立于 576 个核心回合和资源预算。[IR2 原论文](https://arxiv.org/abs/2409.04730v3) ·
[基线公平性审计](BASELINE_FAIRNESS_REPORT.md)

若论文要比较学习方法，必须补至少一个可复现、严格使用 train 图的学习基线。
首选沿用现有 train-only 离散 SAC 设计，单独冻结数据、训练预算和评测身份。
随机初始化，至少三个独立训练种子，Validation 只用于 checkpoint/超参选择，Test/OOD 不参与训练或选择。
同一训练 seed 的 checkpoint 复用于各通信条件。报告各训练 seed 与失败，训练 seed 与地图
作为不同重复层级。本阶段只定这个门槛，未实现或训练 SAC。

## 资源和开跑前的核验

既有 C1024 低预算五图冷进程约 633–906 秒，8 KiB Burst 最近前沿五图约 758 秒，
都含编译、加载和写盘。用 **150–210 秒/回合** 做预算情景，576 回合约 **24–33.6 小时**；
若留总窗口的 20% 给等待和重试等开销，对应约 **30–42 小时**。共享负载、off 行为及新
测试地图会改变成本。上述数字是规划假设。若以 48 小时为总窗口，保留 20% 后，
含常规冷启动及落盘的有效平均耗时必须不超过 240 秒/回合，另计的固定开销需从该额度扣除。
[整回合成本证据](RESOURCE_PILOT_V2_C1024.md#completed-h100-probe) · [共享负载记录](BURST8K_PROBE_REPORT.md)

### Validation 补验结果（2026-11-26）

从既有 C1024 Validation 清单提取四组各五图，并与 10 个参考任务核对地图、种子与结果身份。
窗口于北京时间 11 月 25 日 23:41 开始，11 月 26 日 00:13 关闭，历时约 32 分钟，包含空闲等待
及编译。新增 20 回合全部通过 CPU 审计，5 个覆盖成功，15 个正常超时，共 40,603 个有效事件。
未见非法动作、OOM 或图容量错误。5 张图在 off 下的三种链路轨迹分别一致。8 KiB mixed
随机丢包在全部五图实际阻断了接收副本，合计 815 个。 [审计证据](evidence/paper-core-v2-validation-20261125/probe-audit.json)

六组各五图的冷进程端到端耗时为 408–758 秒。按六组平均每回合 109.0 秒和最慢组平均
151.5 秒计算，576 回合含 20% 总窗口预留约 **21.8 或 30.3 小时**。最慢组情景仍低于
48 小时规划上限。两种情景都沿用五图 Validation 时长，正式地图的路径长度和共享负载
仍可能改变实际成本。新回合的轨迹压缩后共 1,037,541 字节，按均值估计 576 条轨迹
约 30 MB，实际调度保留额外日志和结果空间。 [完整成本与 30 项配对记录](evidence/paper-core-v2-validation-20261125/evaluation-summary.json)

### 正式候选清单及调度

目标服务器已在 CPU 上复核 48 个 PNG，生成 576 个唯一正式任务。每个地图与场景种子的
组合有三种链路、两种通信共六项。清单 SHA-256 为
`e49d68710068e1847fa3df46fc4867014287a8d0ef3bb73e9daedcb52c348fd6`。
分片按链路和通信方式分组，每组 96 个任务，拆为四片各 24 个。24 片是完整清单的不重叠分区。
服务器文件在 `~/Tz/acceptance/paper-core-v2-freeze-20261126/frozen/`。正式执行时
从服务器地图仓库根目录运行相对路径，单 H100、B=4、串行分片，规划总窗口 48 小时。
加载、编译、写盘和等待均计入。建议每片墙钟保护 90 分钟。报告发生超时、图错误或 OOM 的
准确任务，保留已完成结果与尚未执行列表。 [CPU 冻结校验](evidence/paper-core-v2-freeze-20261126/freeze-verification.json)

现有 runner 用 [冻结脚本](protocols/phase7-20261126/freeze.py) 生成任务。论文主比较使用
[配对统计脚本](protocols/phase7-20261126/analyze.py)，按冻结清单逐项核验已完成结果。
三个效应的方向、双侧区间和缺失界限通过合成数据核验。服务器的空结果检查列出 576 项
待执行，全部正式效应为空。 [空结果验证](evidence/paper-core-v2-freeze-20261126/unrun-analysis.json)

正式 576 项、全量 240 项和训练均未启动。

### 只读交接与校验

下载[服务器冻结输入原件](evidence/paper-core-v2-freeze-20261126/frozen-inputs.tar.gz)。
压缩包来自服务器已封存的 `frozen/`，内含原始 `manifest.json`、`tasks.jsonl` 和
24 个 `shards/*.jsonl`。校验时无需重新生成任务。48 张图的路径、原 PNG 哈希和
地图身份见[设计锁](evidence/paper-core-v2-design-lock.json)。

| 对象 | SHA-256 |
| --- | --- |
| 48 图设计锁 | `6c6271f2f6771d8feab6509afea6a94b52b06bd882a9264adf97ddbab75f80e0` |
| [分片哈希表 `manifest.json`](evidence/paper-core-v2-freeze-20261126/manifest.json) | `4ae7e437c838f8d146450d5e7db85f991cf30381382320a73530bd35a6747d5a` |
| 压缩包内 576 项主清单 `tasks.jsonl` | `e49d68710068e1847fa3df46fc4867014287a8d0ef3bb73e9daedcb52c348fd6` |
| 输入压缩包 | `eb7bb428a66044bb62649457ba7500fceeb86ba1e6dd7fdc12cb5730715fcd83` |

解压后，对主清单重算 SHA-256 并与 `tasks_sha256` 对照。对每个分片重算并与
`manifest.json` 的 `shards` 表对应。24 个分片各 24 项，加总后是主清单 576 行的
无重叠分区。主清单逐项绑定设计锁中的 48 个地图场景身份。

正式窗口须另行授权。开窗时写定北京时间和 UTC 的硬截止，等待空闲、编译和写盘都计入；
`48 小时`是预算上限。默认单 H100 串行运行 B=4，连续空闲至少 60 秒后开始且派发每片前
重新核对。检测到其他计算进程时停止派发，本方运行中的分片按当前窗口的保护规则停止并
保留已落盘结果。单片上限 90 分钟，全局截止优先，超时后不得自动续开窗口。

中断后在获批的窗口内复用同一分片及原输出目录。runner 按原任务 ID 核验已落盘结果和轨迹，
跳过有效记录并继续待执行任务。已有执行错误和异常证据保留，不开启自动重试。
报告仍以 576 项为分母，待执行项和不可用计分按本协议的缺失规则处理。
