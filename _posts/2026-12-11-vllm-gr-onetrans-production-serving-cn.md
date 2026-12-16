---
layout: post
title: "vLLM-GR in Production: Serving OneTrans at TikTok"
author: "TikTok-Global E-commerce + vLLM-GR Team"
summary: "以 TikTok 电商的 OneTrans 在线召回为例，介绍 vLLM-GR 在推理链路、组批、缓存以及 Checkpoint 和 Trie 树热更新上的设计。"
image: /assets/figures/2026-11-24-vllm-gr-announcement/vLLM-GR.jpg
social_image: /assets/figures/2026-11-24-vllm-gr-announcement/vLLM-GR.jpg
tags:
  - generative-recommendation
  - production-serving
  - performance
---

在[上一篇博客](https://vllm.ai/blog/2026-11-24-vllm-gr-announcement)中，我们介绍了面向生成式推荐的推理引擎 vLLM-GR。本文以 TikTok 电商的 OneTrans 在线召回为例，介绍我们在 vLLM-GR 中为在线搜推场景做的几项关键设计。

为了在严格的延迟约束下提高吞吐量，我们优化了前端与推理引擎之间的数据传输，通过组批提高 GPU 利用率，并结合请求路由和多级缓存减少重复计算。文章还会介绍过载保护、近线兜底，以及 Checkpoint 和 Trie 树的在线热更新。

## 1. OneTrans 的召回任务

TikTok 电商通过同一个 **OneTrans** 基础模型，统一召回商品、短视频和直播三类内容。给定用户的历史行为和当前请求的上下文，OneTrans 会召回一批候选，交给下游排序。下文以商品 SID 召回为例。

OneTrans 将用户的每次交互编码成一段 token 序列，前面是描述交互上下文的 token，后面是商品的语义 ID（Semantic ID，简称 SID）。模型采用六层 Decoder-only Transformer，训练目标是预测序列中的下一个 token。业务侧还可以在输入中加入一个 CoT token，用来指定召回目标，比如侧重相关性，或鼓励用户探索新内容。

![OneTrans 的输入和模型结构。每次交互包含上下文 token 和商品 SID，业务侧可在请求中加入 CoT token。六层解码器均采用分组查询注意力和稀疏 MoE，模型还配有三个 SID 输出头。](/assets/figures/vllm-gr-production-serving/onetrans.svg)

一次典型的召回请求包含 **约 4,000 个输入 token**。OneTrans 先对历史序列做一次 prefill，再通过 beam search 生成商品 SID。每个 SID 只有三个 token，但每一步都会保留大量候选路径。因此，只需三步解码，就能召回 **约 1,000 个符合商品目录约束的候选**，并给出各自的分数。

## 2. 整体在线推理架构

![在线 SID 召回架构。Proxy 负责路由和近线兜底，副本内的 GPU 共享缓存，Sidecar 负责更新 Checkpoint 和 Trie 树。](/assets/figures/vllm-gr-production-serving/online_serving.svg)

收到请求后，Proxy 根据用户 ID 做一致性哈希，尽量把同一用户的请求发往同一个服务副本，方便复用已缓存的召回结果和前缀 KV。如果首选副本负载过高，Proxy 会在限定的流量比例内做二次负载均衡。如果 Batcher 因过载拒绝请求，或 RPC 调用失败，Proxy 还可以用近线任务提前算好的候选结果兜底。

每个服务副本部署一个 Batcher，每张 GPU 上运行一个 vLLM-GR Worker。Batcher 先查结果缓存，命中就直接返回。未命中的请求由 Batcher 组批，交给空闲的 Worker 执行。同一用户的请求即使落在副本内的不同 GPU 上，也能通过 Shared host RAM 复用 KV cache block。

## 3. 在线推理的关键设计

### 3.1 低开销的推理链路

典型的 vLLM 推理会把 API 前端和 EngineCore 放在两个进程里。GPU 执行当前 batch 时，前端就能准备下一个 batch。不过，每个 batch 都要在两个进程之间往返一次，带来额外的序列化、反序列化和数据传输开销。

但是，搜推服务对吞吐和尾延迟都有很高的要求。以 OneTrans 为例，一次请求要传入数千个 token ID，返回上千个候选，却只需几步解码。解析输入、跨进程通信和构造返回结果的开销，在端到端延迟中占比很高。

**gRPC with packed inputs and outputs.** 我们在 vLLM-GR 的 gRPC 链路上做了三项优化。

- **Packed inputs.** 前端用 NumPy 视图直接读取二进制缓冲区中的 token ID，Worker 再基于同一块内存创建 CPU tensor。整个过程无需拷贝数据，也不用为每个 token 创建 Python 对象。
- **Packed outputs.** 在大 beam 场景下，逐个构造 Python 对象并序列化的开销很高。以每批 4 个请求、每个请求返回 1,000 个候选为例，仅一个 batch 就要创建 4,000 个 Python 对象。vLLM-GR 直接用连续的二进制数组返回 token ID 和分数，省去了逐个创建对象和将 token 还原成文本的开销。
- **协议开销。** gRPC 通过 Protobuf 的二进制字段传输这些数组，输入端无需解析 JSON，输出端也无需将结果序列化为 JSON。

我们在单张 H20 上用 Qwen3-MoE 做了对比测试。每批 4 个请求，每个请求输入 4K 个 token，返回 1,000 个候选。平均延迟从 **HTTP/JSON 的 152 ms 降至 gRPC 的 114 ms**。统计口径为 Client 端到端延迟（两条链路均采用独立的 EngineCore 进程）。

**In-process execution.** 前端在同一进程内直接调用 EngineCore，省去了请求和结果在进程间传递时的序列化、反序列化和传输开销，**平均延迟再降低 2 ms**。

![两条推理链路的对比。HTTP/JSON 链路需要构造 Python list、跨进程传递 batch、将 token ID 拷贝到 CPU tensor，并逐个序列化候选结果。优化后的链路使用 NumPy 视图、进程内调用和二进制数组。两条链路都会将输入传到 GPU 上执行 prefill 和 beam search。](/assets/figures/vllm-gr-production-serving/serving-path.svg)

### 3.2 高效组批和过载保护

#### 高效组批

我们在协议层将组批所需的元数据与请求数据分开。Batcher 只反序列化少量元数据，组批时直接复用请求数据，无需额外拷贝。不计排队时间，Batcher 自身的 P99 处理耗时低于 1 ms。

同一副本内的所有 GPU Worker 共享一个队列。一旦请求数达到目标 batch size，或最早入队的请求达到等待时限，Batcher 就把当前 batch 交给最先空闲的 Worker。每个 Worker 同一时间只处理一个 batch。

#### 过载保护

当请求大量积压时，队首的请求可能已经等了很久，即使立即开始推理也来不及在上游超时前返回。为了把算力留给有机会按时完成的请求，Batcher 采用了两项策略。

- **后进先出（LIFO）。** 优先处理新到达的请求，给模型推理留出更充足的时间。
- **主动淘汰。** Batcher 从上游的超时预算中扣除引擎执行所需的时间，得到每个请求的最长排队时间。超过这个时限的请求会被直接移出队列。

如下图所示，即使持续过载，这两项策略也能维持成功 QPS，并有效控制成功请求的平均延迟和 P99 延迟。在关闭过载保护的对照测试中，服务总是先处理最早入队的请求。队列越积越长，请求的大部分时间都花在排队上，P99 延迟迅速恶化，服务最终不可用。

<div markdown="1" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); column-gap: 16px;">

![成功 QPS 随请求发送速率的变化。](/assets/figures/vllm-gr-production-serving/batcher-throughput.svg)

![平均延迟和 P99 延迟随请求发送速率的变化。](/assets/figures/vllm-gr-production-serving/batcher-latency.svg)

</div>

*压测使用 1 个 Proxy 和 4 个 Batcher，每个 Batcher 对应 1 张 GPU。生产环境中，上游超时时间为 200 ms。*

### 3.3 多级缓存

#### Bounded consistent hashing

同一用户连续发起两次请求，行为序列往往只在末尾多了几个 token。如果两次请求落到同一个副本，模型就有机会复用上一次的前缀 KV，只计算新增的部分。

但固定路由容易产生热点。有的副本收到的请求更多，有的副本处理单个请求耗时更长。在 P99 延迟约束下，即使其他副本还有余量，最忙的副本也可能先达到上限，进而限制整个服务的吞吐量。

为此，我们在一致性哈希的基础上增加了二次负载均衡，并限制参与分流的请求比例。

1. **确定首选副本。** Proxy 将用户 ID 映射到哈希环上，正常情况下直接将请求发给首选副本。
2. **检测热点。** Proxy 跟踪各副本的在途请求数，结合各副本的相对负载和在途请求数的绝对值来确定过载阈值。首选副本的在途请求数超出阈值越多，Proxy 尝试分流的概率就越高。
3. **限制分流比例。** 每次分流前，Proxy 都需要先拿到一个 token。拿到 token 后，Proxy 沿哈希环在限定范围内查找，选取第一个可用且负载未超过阈值的副本。如果拿不到 token，或在限定范围内找不到合适的副本，请求仍发往首选副本。

![首选副本过载时，Proxy 获取分流 token，沿哈希环跳过热点副本，选择负载符合要求的副本。](/assets/figures/vllm-gr-production-serving/hash.svg)

#### 跨 GPU 共享前缀 KV

**结果缓存 + 前缀缓存。** 如果用户行为序列和请求上下文都没变，Batcher 命中结果缓存后就可以直接返回候选和分数，无需执行推理。如果行为序列有更新，模型需要重新生成候选，但前缀中没变的部分仍可以复用上次计算的 KV。

**为什么只按副本做一致性哈希？** 将同一用户的请求固定到一张 GPU 上，后续请求就能复用这张卡上的 KV。但流量一旦按卡拆分，每张卡在相同时间内能拿到的请求就少了，组批效率也会随之下降。

因此，我们只在副本层面做一致性哈希。副本内的 GPU 共享请求队列，哪张卡先空闲，就由哪张卡处理下一个 batch。这样一来，同一用户的两次请求就可能落在不同的 GPU 上。我们的生产环境中，每个副本部署在一台多卡服务器上，GPU 通过 PCIe 连接，卡间没有 NVLink。为了让不同 GPU 复用同一份 KV，我们在主机内存中增加了一层共享缓存。

**本地 HBM 和 Shared host RAM。** 每张 GPU 在本地 HBM 中缓存热点 KV cache block。同一台服务器上的所有 Worker 映射同一段共享内存，用来存放各个 Worker 写入的完整 KV 页。

- **写入。** Worker 的后台线程先向 Host Cache Manager 申请空间，再把 KV 从 HBM 异步拷贝到共享内存。拷贝完成后，后台线程提交写入。
- **读取。** 其他 Worker 向 Host Cache Manager 查询前缀。命中后，Worker 根据返回的偏移量，在自己的地址空间中定位对应的 KV 页，再将数据拷贝到本地 HBM。

![Host Cache Manager 负责分配空间和返回页面偏移量。各个 Worker 直接在 Shared host RAM 和本地 HBM 之间读写 KV。](/assets/figures/vllm-gr-production-serving/hostram.svg)

**调度器只等查询结果。** 在典型的 LLM 推理场景下，vLLM 可以把 KV 加载放到后台，等数据传输完成后再调度这条请求。实时召回对延迟更敏感，多等一轮调度的代价较高。

我们调整了 vLLM-GR 的调度逻辑。调度器先查本地 HBM，再到共享缓存中查询剩余的前缀。整个过程中，调度器只需短暂等待 Host Cache Manager 返回命中的 chunk ID 和偏移量。拿到结果后，Worker 就可以开始 prefill，边计算边逐层异步加载 KV。

**逐层异步加载 KV。** 以下图为例，A 页已在本地 HBM 中，B、C 两页命中共享缓存。Worker 在独立的 CUDA stream 上，按模型层的顺序将 B、C 两页的 KV 从主机内存拷贝到 GPU（H2D）。

每层计算只需等待本层的 KV 就绪。第一层的 KV 就绪后，GPU 随即开始计算新增 token 在第一层的 attention，同时继续拷贝后续层的 KV。对于支持 CUDA Graph 的 prefill 输入 shape，逐层等待机制在 CUDA Graph replay 时同样生效。

为避免 H2D 完成前页面被覆盖，Host Cache Manager 会在每次查询命中后留出一段保护期。即使页面被淘汰，这段内存也要等保护期结束后才能复用。vLLM-GR 会检查 H2D 是否在保护期内完成。非预期情况下，如果传输超时，系统会重新计算受影响的前缀。

![A 页直接复用本地 KV。B、C 两页按层执行异步 H2D，当前层的 attention 计算与后续层的 KV 传输可以并行。](/assets/figures/vllm-gr-production-serving/scheduler-host-kv-restore.svg)

**从 Shared host RAM 加载 KV 的开销。** 我们在单张 H20 上做了分档测试，每个 KV 页包含 128 个 token。命中的前缀长度相同时，相比直接命中本地 HBM，从 Shared host RAM 加载 KV 的额外开销平均为每个 batch **0.27–3.85 ms**。

以 batch size 为 4、每条请求包含 4K 个历史 token 为例。未命中前缀缓存时，EngineCore 处理一个 batch 平均需要 103.83 ms。历史序列全部命中 Shared host RAM 时，平均耗时降至 37.75 ms，全部命中本地 HBM 时则为 33.91 ms。

这里统计的是 EngineCore 处理整个 batch 的耗时，包括 prefill、beam search 解码和 Top-K。三个 SID 位置的 beam width 依次为 256、512 和 1,024。

![单张 H20 上的 EngineCore 平均耗时。图中按历史序列长度（1K、4K）和 batch size（1 至 4）分组，以未命中缓存为基线，对比相同前缀命中率下本地 HBM 和 Shared host RAM 的耗时。](/assets/figures/vllm-gr-production-serving/prefix-cache-latency.png)

#### 服务稳定性

多级缓存提高了吞吐量，也让服务能承载的流量与缓存命中率密切相关。副本意外重启后，缓存需要重新预热。此时即使请求量不变，GPU 要做的计算也会陡增，服务很容易过载。

为了在这段时间里维持召回服务，我们在 Batcher 和 Proxy 两处做了保护。

1. **Batcher 过载保护。** Batcher 限制队列长度和请求等待时间，让 GPU 在过载时仍能持续处理请求。每完成一个 batch，就有一批召回结果和前缀 KV 可以供后续请求复用，缓存也随之逐步预热。
2. **Proxy 近线兜底。** 如果 Batcher 拒绝了请求，或 RPC 调用失败，Proxy 可以返回近线预先计算好的候选结果。为了避免大量兜底请求压垮近线存储，Proxy 也会对这部分查询限流。

压测时，我们在流量峰值同时重启了所有服务副本。计入近线兜底返回的结果后，整个恢复期间的请求成功率始终保持在较高水平。随着副本陆续恢复、缓存逐步预热，**走近线兜底的请求占比在几分钟内从接近 100% 降至接近零**。

### 3.4 Checkpoint 与 Trie 树的在线热更新

电商场景下，商品随时可能上架或下架，用于约束召回结果的 Trie 树也要及时更新。我们通过 Sidecar 分别校验和更新 Checkpoint 与 Trie 树，两条更新流程可以独立执行。

- **Checkpoint 滚动更新。** 每次只更新一个 Worker。这个 Worker 先处理完在途请求，再加载新版本的 Checkpoint，随后重新接收请求。其余 Worker 在此期间正常处理请求。
- **Trie 树并行更新。** 所有 Worker 在处理请求的同时并行更新 Trie 树。每个 Worker 先把新版 Trie 树加载到独立的缓冲区，再原子切换到新缓冲区。由于 GPU 上的在途请求可能仍在读取旧版 Trie 树，Worker 会延迟回收旧缓冲区。

我们将 File system、Update Mode 和 Update Process 设计为可插拔组件，便于适配不同的存储后端和部署方式。

<div markdown="1" style="max-width: 560px; margin: 0 auto;">

![Checkpoint 逐个 Worker 滚动更新，Trie 树在所有 Worker 上并行更新。](/assets/figures/vllm-gr-production-serving/weight_update_sidecar_flow.svg)

</div>

**更新期间的缓存一致性。** 滚动更新期间，部分 Worker 已加载新版 Checkpoint，其余 Worker 仍使用旧版 Checkpoint 处理请求。三层缓存分别按以下方式处理版本切换。

- **结果缓存。** 结果缓存的版本由 Checkpoint 和 Trie 树的版本共同决定。只要其中一个发生变化，Batcher 感知到新版本后，旧的缓存结果就不再命中。
- **本地 HBM KV 缓存。** Worker 在加载新版 Checkpoint 前清空本地 KV 缓存。
- **Shared host RAM KV 缓存。** 不同版本的 Checkpoint 对应不同的缓存命名空间。新旧版本的 KV 可以同时保留，各个 Worker 只会命中对应版本的 KV。

## 4. 生产实践中的推理效率

**GPU 利用率。** 我们在 H20 上回放线上请求进行压测。在满足服务延迟要求的前提下，平均 GPU 利用率达到 **86.1%**，SM 活跃度为 **77.6%**，Tensor Core 活跃度为 **56.2%**。实际线上流量有峰有谷，GPU 利用率通常会比压测时略低。

**缓存复用。** 在不同地区和推荐场景中，**30%–50% 的请求**可以直接命中 Batcher 的结果缓存，跳过模型推理。剩余请求进入引擎后，还有 **35%–60% 的输入 token** 可以复用前缀 KV。

这两个命中率不能直接相加。前者按请求数统计，后者按输入 token 数统计。假设命中和未命中结果缓存的请求平均输入长度相近，按上述比例估算，两级缓存合计可省去 **55%–80% 的输入 token** 对应的 prefill 计算。

## 5. 后续计划

Shared host RAM 缓存和 Batcher 已在生产分支上线。我们正在推进这两项功能合入 vLLM-GR 主干。对于同样需要在缓存复用、组批效率和尾延迟之间做取舍的团队，OneTrans 的在线部署方案可以作为参考。

欢迎参与 [vLLM-GR 2027 年第一季度路线图讨论](https://github.com/vllm-project/vllm-gr/issues/578)，分享你的推理场景，以及希望我们优先解决的问题。
