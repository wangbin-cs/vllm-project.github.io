---
layout: post
title: "vLLM-GR 如何支撑 TikTok OneTrans 的在线推理"
author: "TikTok-Global E-commerce + vLLM-GR Team"
summary: "介绍 TikTok 如何使用 vLLM-GR 为 OneTrans 提供实时商品召回服务，以及其中的关键设计。"
image: /assets/figures/2026-11-24-vllm-gr-announcement/vLLM-GR.jpg
social_image: /assets/figures/2026-11-24-vllm-gr-announcement/vLLM-GR.jpg
tags:
  - generative-recommendation
  - production-serving
  - performance
---

在[第一篇 vLLM-GR 博客](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement)中，我们介绍了这款面向生成式推荐的推理引擎。本文以 TikTok 生产环境中的 OneTrans 在线推理为例，介绍我们在 vLLM-GR 服务链路上的几项设计，包括如何降低请求处理开销、如何通过路由提高前缀缓存复用率，以及如何在批处理过程中实现过载保护。我们还会介绍如何在服务持续处理请求的同时更新模型权重和商品目录。

## 1. OneTrans 的召回任务

TikTok 电商使用 **OneTrans** 基础模型进行候选召回。一个模型就能覆盖商品、短视频和直播三种电商内容形态。模型根据用户的历史行为和当前请求的上下文，召回候选内容，供下游排序。下文以商品 SID 召回为例。

OneTrans 将用户的每次交互编码为一组上下文 token，后面紧跟由三个 token 组成的商品语义 ID（Semantic ID，SID）。模型采用六层纯解码器 Transformer，学习预测序列中的下一个 token。应用侧还可以传入一个可选的 CoT token，引导模型侧重不同的召回目标，例如提高相关性或帮助用户发现新内容。

![OneTrans 的输入包含上下文 token、SID token 和可选的 CoT token。六层解码器均采用分组查询注意力和稀疏 MoE，模型还配有三个 SID 输出头。](/assets/figures/vllm-gr-production-serving/onetrans.svg)

一个典型请求包含**约 4,000 个输入 token**。OneTrans 只需对历史序列做一次预填充（prefill），随后用较大的束宽进行束搜索（beam search），生成 SID 的三个 token，返回**约 1,000 个带分数且符合商品目录约束的候选结果**。

## 2. 整体在线推理架构

![在线 SID 召回架构包含多 GPU 服务副本、共享缓存、近线兜底，以及负责更新模型和商品目录的 Sidecar。](/assets/figures/vllm-gr-production-serving/online_serving.svg)

Proxy 根据用户 ID，通过一致性哈希选择服务副本。同一用户的后续请求就有机会复用同一台主机上缓存的结果和前缀。当首选副本负载较高时，会做二次的负载均衡，Proxy 可以在分流预算允许的范围内选择其他副本。如果 Batcher 过载，或 RPC 调用失败，Proxy 可以使用近线任务预先计算的候选结果兜底。

每个服务副本运行一个 Batcher，每张 GPU 运行一个 vLLM-GR Worker。命中结果缓存时，Batcher 直接返回缓存结果。对于未命中的请求，Batcher 将它们组成多个批次，每个批次交给一个空闲的 Worker 处理。同一用户的请求可能落到副本内的不同 GPU 上。在生产环境中，我们通过共享主机内存，让不同 Worker 能够复用 KV cache block。

## 3. 在线推理的关键设计

### 3.1 低开销的推理链路

为了最大化吞吐量，LLM 推理服务通常将 API 前端和 EngineCore 部署在不同进程中。GPU 执行当前批次时，前端可以准备下一批请求，但每个批次都要承担一次跨进程往返的开销。搜推服务需要在严格的尾延迟约束下保持高吞吐。一次召回请求可能携带数千个 token ID，生成候选结果却只需要几个解码步骤。因此，解析输入并将其交给引擎就可能占用相当一部分延迟预算。

**gRPC with packed inputs and outputs.** vLLM-GR 从三个方面降低推理链路的开销。

- **Packed inputs.** 前端通过零拷贝的 NumPy 视图直接读取二进制缓冲区中的 token ID，既无需为每个 token 创建一个 Python 对象，也省去了后续从列表到张量的拷贝。
- **Packed outputs.** 当束搜索的束宽较大时，逐个为候选结果构造 Python 对象并序列化，开销尤其大。一个批次包含 4 个请求，每个请求返回 1,000 个候选结果，就需要构造 4,000 个这样的对象。vLLM-GR 以连续的二进制数组返回 token ID 和分数，省去了逐个构造候选对象和将 token 还原为文本的开销。
- **协议开销。** gRPC 接口通过 Protobuf 的二进制字段传输这些数组，省去了输入端的 JSON 解析和输出端的 JSON 序列化。

我们在单张 H20 上使用 Qwen3-MoE 模型进行基准测试。每批 4 个请求，每个请求输入 4K 个 token，返回 1,000 个候选结果。平均延迟从 **HTTP/JSON 的 152 ms 降至 gRPC 的 114 ms**。统计口径为 Client 端到端延迟（两条链路均采用独立的 EngineCore 进程）。

**In-process execution.** 前端在同一进程内直接调用 EngineCore，省去了请求和结果在进程间传递时的序列化、反序列化和传输开销，**平均延迟再降低 2 ms**。

![HTTP/JSON 链路先构造 Python 列表，跨进程发送批次，再将 token 拷贝到 CPU 张量中，并为每个候选结果序列化一个 JSON 对象。优化后的 gRPC 链路使用 NumPy 视图，在进程内调用 EngineCore，并以连续的二进制数组返回 token ID 和分数。两条链路都会将输入传到 GPU 上执行预填充和束搜索。](/assets/figures/vllm-gr-production-serving/serving-path.svg)

### 3.2 高效组批和过载保护

#### 高效组批

请求协议将组批所需的元数据与请求数据分开。Batcher 只反序列化轻量级的元数据，在组批时直接复用请求数据，避免额外拷贝。扣除排队时间后，Batcher 自身处理耗时的 P99 低于 1 ms。

同一副本内的所有 GPU Worker 共用一个队列。当批次达到目标大小，或最早入队的请求等待时间达到阈值时，Batcher 就会将这一批请求交给最先空闲的 GPU Worker。同时每个 Worker 同一时间只处理一个批次。

#### 过载保护

- **后进先出（LIFO）调度。** Batcher 优先处理最新到达的请求，保证过载情况下的吞吐/长尾稳定。
- **按截止时间主动淘汰。** Batcher 从上游的超时预算中预留引擎执行所需的时间，主动清理已耗尽排队时间预算的请求。

在过载的情况下，LIFO 调度和主动淘汰可以有效保证基础服务能力，保障成功请求的平均延迟和 P99 延迟。在没有过载保护的测试中，P99 延迟迅速恶化，服务陷入不可用状态。随着队列不断增长，服务始终优先处理等待最久的请求，端到端延迟的大部分时间都花在了排队上。

<div markdown="1" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); column-gap: 16px;">

![不同请求发送速率下的成功 QPS。](/assets/figures/vllm-gr-production-serving/batcher-throughput.svg)

![不同请求发送速率下的平均延迟和 P99 延迟。](/assets/figures/vllm-gr-production-serving/batcher-latency.svg)

</div>

*压测配置为 1 个 Proxy、4 个 Batcher，每个 Batcher 对应 1 张 GPU。生产环境的上游超时时间为 200 ms。*

### 3.3 多级缓存

#### Bounded consistent hashing

同一用户的下一次请求往往只在原有行为序列的末尾增加几个 token。把请求路由回同一个副本，模型就能复用已缓存的前缀，只计算新增的后缀。我们对用户 ID 做一致性哈希，以保持这种缓存局部性。

固定映射也可能带来热点。某个副本接收的流量可能更大，或者处理请求的时间更长。在尾延迟约束下，单个热点副本就可能限制整个服务能承载的流量。为此，我们在 Proxy 中加入了二次负载均衡机制。

1. **选择首选副本。** 将用户 ID 映射到哈希环上。正常负载下，请求发往对应的首选副本。
2. **热点检测。** Proxy 维护每个副本的在途请求数来判断热点。过载阈值包含绝对值和相对值。同时首选副本的在途请求数超出阈值越多，Proxy 尝试分流的概率就越高。
3. **限制分流比例。** 同时我们限制了二次负载的比例。比例内，Proxy 沿哈希环扫描有限个位置，将请求发给找到的第一个可用且负载未超过阈值的副本。如果超过比例，或者没有找到合适的副本，请求仍由首选副本处理。

![用户映射到的首选副本处于过载状态。Proxy 获取分流令牌后，沿哈希环选择符合条件的副本。](/assets/figures/vllm-gr-production-serving/hash.svg)

#### 跨 GPU 共享前缀 KV

**同时复用结果和前缀。** 当用户行为序列和请求上下文都没有变化时，Batcher 可以直接返回缓存的候选结果和分数。当行为序列发生变化时，模型需要重新生成候选结果，但仍能复用未变部分的前缀 KV。

**按副本路由。** 将每个用户固定路由到一张 GPU 上可以保持缓存局部性，但在相同的延迟预算下，组批效率就会下降。所以我们只将用户路由到服务副本，GPU 之间共享 KV Cache。在我们的生产部署中，每个副本运行在一台配有多张 PCIe GPU 的主机上，卡间没有 NVLink 互连。我们通过共享主机内存，让不同 GPU 上的 Worker 都能访问同一份前缀 KV。

**本地 HBM 与共享主机内存。** 每张 GPU 将热点 KV cache block 保存在本地 HBM 中。主机上的共享缓存保存同一台主机内各个 Worker 写入的完整前缀页。所有 Worker 都映射同一段共享内存。后台写入线程先预留空间，再从 GPU 显存拷贝 KV，拷贝完成后提交写入。其他 Worker 随后就可以查询该前缀，利用返回的偏移量，在各自的共享内存映射中定位对应的页面。

![所有 GPU Worker 都映射同一段主机内存。Host Cache Manager 为读写操作提供页面偏移量，Worker 直接在主机内存和 HBM 之间传输 KV。](/assets/figures/vllm-gr-production-serving/hostram.svg)

**调度时查询前缀。** 在典型的 LLM 推理场景中，vLLM 可以在后台恢复 KV，等传输完成后再调度请求。实时召回的延迟预算很难容纳额外一轮调度。检查本地 HBM 后，调度器只需短暂阻塞，查询主机缓存中匹配的块 ID（chunk ID）及其偏移量。随后，Worker 在同一次预填充中逐层异步恢复 KV。

**逐层异步恢复。** 在下图的例子中，页面 A 已在 HBM 中，页面 B 和 C 位于共享主机内存中。Worker 在专用的 CUDA 流上逐层拷贝 B 和 C 的 KV。第一层的 KV 就绪后，Worker 就可以对新增后缀执行注意力计算，同时继续传输后续各层的 KV。对于支持 CUDA Graph 的 prefill 输入 shape，逐层等待机制在 CUDA Graph replay 时同样生效。

为了保护异步读取操作，每次查询后，Host Cache Manager 都会留出一段短暂的保护期。即使页面被淘汰，对应的内存也要等保护期结束后才能复用。vLLM-GR 会检查传输是否在安全时间窗口内完成。如果发生极少见的超时，系统会重新计算受影响的前缀。

![页面 A 命中本地 HBM。Worker 在计算新增后缀的注意力时，逐层从共享主机内存恢复页面 B 和 C 的 KV。](/assets/figures/vllm-gr-production-serving/scheduler-host-kv-restore.svg)

**命中主机内存缓存的开销。** 我们在单张 H20 上测试，每个 KV 页包含 128 个 token。命中相同数量的 token 时，从共享主机内存恢复 KV 比直接命中本地 HBM 的 EngineCore 批次平均延迟高 **0.27–3.85 ms**。以历史序列长度为 4K 个 token、批大小为 4 的请求为例，未命中缓存时的延迟为 103.83 ms。历史前缀全部命中时，延迟降至 37.75 ms（共享主机内存）和 33.91 ms（本地 HBM）。计时范围包括预填充、束搜索解码（三步的束宽依次为 256、512 和 1,024）以及 Top-K 选择。

![单张 H20 上的 EngineCore 批次平均延迟。历史序列长度为 1K 和 4K 个 token，批大小为 1 至 4。每张子图均给出未命中缓存时的基线，并对比相同前缀命中率下本地 HBM 和共享主机内存的延迟。](/assets/figures/vllm-gr-production-serving/prefix-cache-latency.png)

#### 服务稳定性

缓存召回结果和复用前缀 KV 能够提高吞吐量，但服务也因此依赖缓存命中率，可能引入或加剧稳定性问题，尤其是在副本意外重启时。

我们通过两项措施保障缓存预热期间的召回服务可用性。

1. **Batcher 过载保护。** Batcher 限制队列深度和等待时间，让 GPU Worker 在过载时仍能持续处理请求。每完成一个批次，缓存就能逐步得到补充。
2. **Proxy 兜底。** 当 Batcher 拒绝请求或 RPC 调用失败时，Proxy 可以返回近线预先计算好的候选结果。恢复期间，Proxy 会对兜底查询限流，保护近线存储。

在一次压测中，我们在峰值负载下同时重启了所有服务副本。整个恢复期间，计入近线兜底响应的整体请求成功率始终保持在较高水平。随着副本陆续恢复服务、缓存逐渐预热，兜底请求占比在几分钟内从接近 100% 降至接近零。

### 3.4 模型与商品目录的在线热更新

商品不断上架、下架，用于约束召回结果的前缀树（Trie）也需要及时更新。在服务持续处理请求的同时，Sidecar 可以分别对商品目录和模型的更新进行校验并使其生效。

- **模型权重。** 各个 Worker 逐一加载新权重。每个 Worker 先等待在途请求处理完毕，再加载新权重并恢复服务。在此期间，其他 Worker 继续处理流量。
- **商品目录 Trie。** 各个 Worker 在持续处理请求的同时并行更新 Trie。每个 Worker 都将新 Trie 加载到独立的缓冲区中，再通过原子操作切换到新缓冲区，延迟回收旧缓冲区，以保护仍在执行的 GPU 操作。

文件系统、发布策略和单个 Worker 的更新流程均可插拔，便于 Sidecar 适配不同的存储后端和部署方式。

<div markdown="1" style="max-width: 560px; margin: 0 auto;">

![模型权重采用滚动更新，Trie 采用并行在线更新。](/assets/figures/vllm-gr-production-serving/weight_update_sidecar_flow.svg)

</div>

**更新期间的缓存一致性。** 滚动更新期间，不同 Worker 可能暂时运行不同版本的模型。

- **结果缓存。** 缓存条目的版本由模型权重版本和 Trie 版本共同决定。任一版本发生变化后，Batcher 一旦感知到新版本，旧的缓存结果就会失效。
- **本地 HBM KV 缓存。** 每个 Worker 在重新加载权重前清空本地 KV 缓存。
- **共享主机内存 KV 缓存。** KV 条目按模型权重版本划分命名空间，新旧版本可以安全共存。

## 4. 生产实践中的推理效率

**GPU 利用率。** 我们在 H20 上回放生产请求进行压测。GPU 利用率平均为 **86.1%**，SM 活跃度为 **77.6%**，Tensor Core 活跃度为 **56.2%**，服务延迟保持在预算范围内。由于线上流量在一天中不断波动，生产环境的利用率通常略低于压测结果。

**缓存复用。** 在不同地区和推荐场景中，Batcher 的结果缓存可以直接响应 **30%–50% 的请求**，无需运行模型。对于进入推理引擎的请求，前缀缓存可以复用 **35%–60% 的输入 token**。假设结果缓存命中与未命中的请求输入长度相近，我们估计，两级缓存合计能让 **55%–80% 的输入 token** 免于预填充计算。

## 5. 后续计划

本文介绍的部分设计（主要是共享主机内存缓存和 Batcher）已在我们的生产分支上运行。我们正在推进这些功能合入 vLLM-GR 主干。在此期间，OneTrans 的部署实践可以为同样需要在缓存局部性、批处理和尾延迟之间做取舍的团队提供参考。欢迎在 [vLLM-GR 2027 年第一季度路线图讨论](https://github.com/vllm-project/vllm-gr/issues/578)中分享你的推理服务负载特点，以及对后续工作优先级的建议。
