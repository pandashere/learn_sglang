# 第 2 章：架构亮点——三段式运行时、RadixAttention 与重叠调度

第 1 章给了地图，这一章给"为什么地图长这样"。SGLang 的每个结构选择都可以追溯到
同一个目标：**在一组持续变化的请求上，把 GPU 喂满，同时让已算过的 KV 尽量复用**。
围绕这个目标，它做了五个决定：拆三段进程、用基数树管前缀、把 CPU 调度与 GPU 执行
重叠、用 CUDA Graph 压掉 launch 开销、把并行拆成 TP/PP/DP/EP 四个维度。

本章按"从上到下"讲这五个设计，每个都给出动机、源码落点和对后续章节的指向。

## 本课定位

### 你将学会

- 画出 SGLang 的进程拓扑，并解释 TokenizerManager / Scheduler / DetokenizerManager
  为什么必须分开。
- 用"共享前缀"解释 RadixAttention 省下的到底是什么，以及它的代价。
- 说清 `event_loop_overlap` 如何用"处理上一批 + 发射下一批"隐藏 CPU 时间，并算一笔账。
- 说明 CUDA Graph 在 decode 阶段省的是哪一段，为什么需要按尺寸捕获。
- 区分 TP / PP / DP / EP 四个维度，知道它们在代码里的落点。

### 前置知识

第 0、1 章。KV cache 的概念、TP/PP 的基本含义。

### 本章不深入

不逐行讲实现：调度细节在第 7 章，基数树在第 9 章，KV 池在第 10 章，forward 在
第 11 章，并行在第 14 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 三段式运行时 | three-process runtime | HTTP/分词、调度、反分词各占一类进程 | `srt/entrypoints/engine.py:1178` |
| 前缀共享 | prefix sharing | 相同前缀的 KV 只算一次，多个请求引用同一份 | `srt/mem_cache/radix_cache.py` |
| 基数树 | radix tree | 按 token 序列分叉的树，节点是公共前缀（`RadixCache` 在 282 行） | `srt/mem_cache/radix_cache.py:282` |
| 命中长度 | matched prefix len | 新请求与树中已有路径的最长公共前缀 | `RadixCache.match_prefix` |
| 锁引用 | lock_ref | 树节点被正在跑的请求引用时不许淘汰 | `RadixCache.inc_lock_ref` |
| 重叠调度 | overlap scheduling | CPU 处理第 N-1 批结果时，GPU 正在算第 N 批 | `scheduler.py:2286` |
| 图捕获 | graph capture | 把 decode 的 kernel 序列录成 CUDA Graph 供重放 | `model_executor/runner/decode_cuda_graph_runner.py:276` |
| 批次 | batch | 一步里要一起算的请求集合 | `srt/managers/schedule_batch.py` |
| 数据并行 | data parallel (DP) | 复制整个模型，请求分散到副本 | `parallel_state.py` |
| 专家并行 | expert parallel (EP) | MoE 专家分散到不同 rank | `srt/eplb/` |

## 一、进程模型：为什么必须拆三段

![图 2-1 三段式运行时](img/fig-1-topology.svg)

`Engine._launch_subprocesses` 的 docstring 把分工写得很直白：

```python
"""Launch the TokenizerManager in the main process, the Scheduler in a subprocess, and the DetokenizerManager in another subprocess."""
```

拆开的理由有三条：

1. **GIL 与阻塞**：tokenize/模板/多模态预处理是 CPU 密集的 Python 代码，调度循环
   是忙循环，反分词是逐 token 的字符串处理；放一个进程里互相拖慢。
2. **故障隔离**：某个 TP rank 的 Scheduler 崩了，不应该带走 HTTP 服务与 tokenizer；
   反分词卡住也不该阻塞调度。
3. **水平扩展**：TokenizerManager 与 HTTP 在同一进程，多开 HTTP 进程就能多核
   tokenize（开关是 `--enable-http-worker-reuseport`，`arg_groups/fields/serving.py:71`）；
   Scheduler 按 `(pp, tp)` 复制，互不干扰。

代价是跨进程序列化：请求与 token 都要过 ZMQ，`TokenizerManager` 与
`DetokenizerManager` 各有一份请求状态，必须保持一致。第 6、7 章会具体讲消息格式。

数量关系（第 7 章复核）：HTTP+TokenizerManager 1 个进程，DetokenizerManager 1 个，
**Scheduler 每个 `(pp_rank, tp_rank)` 一个**（`engine.py:930-970` 的两层循环）；每个 Scheduler 内部有一个 `TpModelWorker`
（`srt/managers/tp_worker.py:295`），与 Scheduler 同进程。

## 二、RadixAttention：把"已算过的前缀"变成可复用资产

### 2.1 问题

多轮对话、few-shot 模板、系统提示词、代码补全，都有大量相同前缀。如果每个请求
都从第 0 个 token 重新 prefill，这些前缀的 KV 就被反复计算——而 prefill 是
算力密集的。

RadixAttention 的做法：把所有请求的 token 序列组织成一棵**基数树**，节点是一段
公共 token 序列，边是"下一个 token 段"。新请求到来时，先在树上找最长公共前缀
（`match_prefix`），命中部分直接复用 KV，只对剩余后缀做 prefill。

![图 2-2 RadixAttention：共享前缀，分叉后缀](img/fig-2-radix.svg)

图 2-2 里绿色是命中路径（system prompt + 同一个问题），橙色是本次新增的分叉。
图只画了**一条**命中路径 + 两个分叉；把它想象成 100 个请求都走同一条绿色路径，
就省下 100 × 18 = 1,800 个 token 的 prefill（KV 也只存一份）。

### 2.2 三个操作

| 操作 | 作用 | 位置 |
|---|---|---|
| `match_prefix` | 查最长公共前缀，返回命中的 KV 索引与"切到哪个节点" | `radix_cache.py:369` |
| `insert` | 把新算完的 token 序列插入树；必要时分裂节点 | `radix_cache.py:433` |
| `evict` | 显存不够时按策略淘汰叶节点 | `radix_cache.py:559` |

另有一个关键操作 `inc_lock_ref`（`:589`）：正在被请求使用的节点要加锁，淘汰时
跳过。**没有这个锁，树会把还在用的 KV 回收掉**——这是第 9 章的核心不变量。

### 2.3 代价

- 树的维护要 CPU：查前缀、插入、分裂、淘汰都是 Python/Rust 侧的指针操作。
- 命中粒度受"块/页"对齐影响：前缀尾部不满一块通常无法复用。
- 淘汰策略不好会让命中率骤降（缓存抖动）。
- 树节点持有 KV 引用，会推迟显存回收。

这些正是第 8、9 章要展开的内容。

## 三、重叠调度：把 CPU 时间藏进 GPU 时间里

### 3.1 朴素循环的问题

```text
for each step:
    batch = schedule()          # CPU：几毫秒
    result = execute(batch)     # GPU：几十毫秒，CPU 在等
    process(result)             # CPU：几毫秒
```

GPU 算的时候 CPU 闲着，CPU 调度的时候 GPU 闲着。一步的墙上时间 = CPU 时间 +
GPU 时间。

### 3.2 SGLang 的做法

`event_loop_overlap` 的 docstring 只有一句："A scheduler loop that overlaps the
CPU processing and GPU computation."（`scheduler.py:2286`）。实现上它维护一个
`result_queue`，每轮循环的顺序是：

1. 组下一批（`get_next_batch_to_run`）；
2. 把这一批发给 worker（`run_batch`），**不等它算完**；
3. 处理**上一批**的结果（`pop_and_process`），此时 GPU 正在算刚发射的这批；
4. 记住这一批（`self.last_batch = batch`），进入下一轮。

例外：prefill、需要 grammar 同步等场景会**先把上一批结果处理掉**
（`should_process_last_batch_early`，`scheduler.py:2363`），避免启动一个已经结束的
请求。所以准确说法是「发射当前批 → 处理上一批」，而不是「先处理再组批」。

![图 2-3 重叠调度](img/fig-3-overlap.svg)

图 2-3 的动画就是这条流水线：`launch N` 之后，CPU 立刻去处理 `N-1` 的结果并组
`N+1`，而 GPU 在算 `N`。

### 3.3 算一笔账

假设单步 CPU 调度 2 ms、GPU 执行 20 ms：

| 模式 | 每步墙上时间 | 相对吞吐 |
|---|---|---|
| 串行（`event_loop_normal`） | 2 + 20 = 22 ms | 1.0× |
| 重叠（`event_loop_overlap`） | max(2, 20) ≈ 20 ms | 1.1× |
| 重叠，CPU 更重（CPU 30 ms、GPU 20 ms） | max(30, 20) = 30 ms | 1.73×（串行是 50 ms） |

CPU 越重（大 batch、复杂采样、结构化输出），重叠收益越大；GPU 越饱和，收益越小。
这也解释了为什么第 7 章要专门讲两条事件循环。

## 四、CUDA Graph：压掉 decode 的 launch 开销

decode 阶段每步只算 1 个 token，GPU 上 kernel 数量不少但每个都很短，launch 开销
占比高。SGLang 的 decode CUDA Graph runner（`model_executor/runner/decode_cuda_graph_runner.py:276`，
另有 prefill 版）把一段 decode 的 kernel 序列录成图，之后直接 replay。

代价是**形状必须固定**：batch 大小每步都在变，所以按若干尺寸捕获，运行时把实际
batch padding 到最近的已捕获尺寸。padding 出来的空行照样走完前向，算力按档位付。

第 11 章会展开捕获流程与 padding 策略；第 20 章会讲怎么判断"图没命中、退回了
eager"（eager = 不走 CUDA Graph，逐 kernel 发射，每步多付一次 launch 开销）。

## 五、并行维度与多引擎路由

| 维度 | 切什么 | 通信 | 落点 |
|---|---|---|---|
| TP | 同一层的权重 | 每层 all-reduce | `srt/managers/tp_worker.py`、`layers/linear.py` |
| PP | 按层切 | 层间激活 send/recv；每个 stage 有自己的 Scheduler | `srt/managers/scheduler_pp_mixin.py` |
| DP | 复制整份模型 | 通常无；请求分流由实例内的 DP controller 做，跨实例由 Rust router 做 | `srt/distributed/parallel_state.py` |
| EP | MoE 专家 | all-to-all | `srt/eplb/`、`layers/moe/` |

一个部署的卡数 = `TP × PP × DP`。TP 与 PP 决定"一个模型副本占几张卡"，DP 决定
副本数；EP 是 MoE 模型内部的再切分，不改变副本数。

**多引擎**是另一个维度：`sgl-router/` 把多个 SGLang 实例组成桶，按负载、前缀命中、
会话绑定选引擎；P/D 分离时分别发给 prefill 与 decode 引擎，KV 由引擎之间直传
（第 19 章）。这一段是"集群级调度"，与进程内的调度器是两回事。

## 六、这些设计的代价

| 设计 | 代价（谁还账） |
|---|---|
| 三段式进程 | 跨进程序列化、状态必须一致、调试要看多份日志 |
| RadixAttention | 树的 CPU 开销、命中粒度受页对齐限制、淘汰策略敏感 |
| 重叠调度 | 结果乱序/延迟处理、边界条件多（abort、prefill 混排） |
| CUDA Graph | 固定形状 → 按档位 padding，多付算力与显存 |
| 多引擎 router | 部署复杂、跨实例 KV 传输、路由策略调参 |

理解了这张表，你在第 3 章看端到端时序时就不会把"为什么这里要两次跨进程"、
"为什么这一步不能立刻拿到结果"当成偶然。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/entrypoints/engine.py` | 2,193 行 | `_launch_subprocesses`（1178 行） |
| `python/sglang/srt/managers/scheduler.py` | 7,614 行 | `event_loop_normal`（2249）、`event_loop_overlap`（2286） |
| `python/sglang/srt/managers/schedule_batch.py` | 2,135 行 | `ScheduleBatch` |
| `python/sglang/srt/managers/tp_worker.py` | 842 行 | `TpModelWorker`（295） |
| `python/sglang/srt/mem_cache/radix_cache.py` | 839 行 | `match_prefix`（369）、`insert`（433）、`evict`（559）、`inc_lock_ref`（589） |
| `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` | 2,341 行 | decode 图捕获与重放（类在 276 行） |
| `python/sglang/srt/distributed/parallel_state.py` | 3,704 行 | 通信组初始化（`initialize_model_parallel` 2695） |

## 常见误读

**误读 1：RadixAttention 是一种 attention 算法。**
实际：它是**KV 前缀的组织与复用方式**（基数树 + 引用计数），不改 attention 的
数学；kernel 仍然算普通 attention，只是 KV 来自共享的树。

**误读 2：重叠调度让单请求变快。**
实际：它主要提高吞吐（GPU 利用率）。单请求的首 token 时延（TTFT = 从发出请求到收到
第一个 token 的时间，由排队 + prefill 决定）几乎不受重叠影响。

**误读 3：Prefix cache 就是把 KV 存磁盘。**
实际：树在显存里；落 host/disk 是 HiCache（第 19 章）。

**误读 4：一个 Scheduler 管所有卡。**
实际：每个 `(pp_rank, tp_rank)` 一个 Scheduler 进程；PP 的每个 stage 也有自己的 Scheduler。

**误读 5：CUDA Graph 越大越好（一个图覆盖所有 batch）。**
实际：图必须固定形状，所以按档位捕获；档位越密浪费越少但图越多、占显存越多。

## 自测

**1.** 为什么 TokenizerManager 与 Scheduler 必须分开进程？给出两条理由。

<details><summary>参考答案</summary>

GIL/CPU 争用（分词与调度都是 CPU 密集），以及故障隔离与水平扩展（HTTP/tokenize
可多进程，Scheduler 按 `(pp, tp)` 复制）。

</details>

**2.** RadixAttention 命中 18 个 token 的系统提示词，100 个请求能省多少 prefill？

<details><summary>参考答案</summary>

1,800 个 token 的 prefill 计算（每请求省 18 个，100 个请求）。KV 显存也只需存
一份（引用计数共享）。

</details>

**3.** `event_loop_overlap` 默认路径上，为什么是"先发射当前批、再处理上一批"，
而不是反过来？

<details><summary>参考答案</summary>

因为发射（`run_batch`）之后 GPU 就开始算了，CPU 立刻有空去处理上一批的结果；
这样"处理上一批"的 CPU 时间被 GPU 计算遮住。若先处理再发射，GPU 会在 CPU 处理期间
空转。例外是 prefill / grammar 需要同步时，会先用 `should_process_last_batch_early`
把上一批结果处理掉，避免启动一个已结束的请求。

</details>

**4.** CUDA Graph 的 padding 空行要不要付算力？为什么还要这么做？

<details><summary>参考答案</summary>

要，空行走完整前向。这么做是为了换取"形状固定"从而能 replay，省下的 launch
开销通常大于 padding 的浪费。

</details>

**5.** TP=4、PP=2、DP=2 需要几张卡？几个 Scheduler 进程？

<details><summary>参考答案</summary>

16 张卡（4×2×2）。Scheduler 每个 `(pp, tp)` 一个、每个 DP 副本一组，共 4×2×2=16 个
Scheduler 进程（PP 在 Scheduler 内用 mixin 处理）。

</details>

**6.** 多引擎 router 与进程内 Scheduler 是同一层吗？

<details><summary>参考答案</summary>

不是。router 是集群级的"把请求发给哪个实例"，Scheduler 是实例内"这一步跑哪些
请求"。两者解耦，通过 HTTP + 事件通信。

</details>

## 延伸阅读

- `docs/source-map.md`：进程模型与主干调用链。
- `sgl-router/ARCHITECTURE.md`：多引擎与 P/D 桶。
- 下一章：[第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)。
