# 第 7 章：调度器：连续批处理、chunked prefill 与 overlap

第 6 章把一条 HTTP 请求变成了 `TokenizedGenerateReqInput`，交给 ZMQ 送进 Scheduler 进程。
从这一章开始，请求不再是一个"待处理的输入"，而是一个要排队、要占 KV 槽位、要一轮一轮
往前推的状态机。Scheduler 就是维护这台状态机的唯一地方。

它要回答三个问题。第一，**这一步（scheduling step）到底跑哪些请求**：新来的请求、正在解码
的请求、被切成几段的预填充请求，谁先上、谁等下一轮。第二，**长 prompt 怎么办**：一条 3000
token 的 prompt 不能一口气塞进显存，得切成块，块与块之间还要把已经算好的 KV 保住。第三，
**CPU 怎么不挡 GPU**：采样、组 batch、分配槽位都是 Python 活，如果每步都等 GPU 跑完再干，
GPU 就会周期性空转；`event_loop_overlap` 就是为这件事存在的。先澄清一个常见误解：3000 token
的 prompt 在很多配置下塞得下，chunked prefill 不是为了救 OOM，而是把单步的 token 预算关进
一个上限里，免得一条长 prompt 占住整步 GPU、把正在 decode 的请求拖出毛刺。

不读这一章，后面几章会卡在具体位置上：第 8 章的 `RadixCache.match_prefix` 是谁在什么时机
调的、第 9 章的 `alloc_for_extend` 拿到的 `extend_lens` 从哪来、第 10 章的 `ForwardBatch`
为什么和 `ScheduleBatch` 几乎一一对应、第 19 章的 TTFT/TPOT 为什么被 prefill 步打断。

本章的分工是：只讲**调度决策与 batch 生命周期**。KV 池的内部布局、radix tree 的匹配与淘汰、
attention kernel 怎么读这些槽位，分别留给第 8、9、11 章。本章提到它们时只点名调用点。

## 本课定位

### 你将学会

- 说清 `Scheduler.__init__` 里队列、策略、KV 池三者的初始化顺序，以及为什么是这个顺序。
- 区分 `event_loop_normal` 与 `event_loop_overlap`：各自每一步做什么、overlap 靠什么与 GPU
  重叠、主机到底在哪个调用上阻塞。
- 沿着 `get_next_batch_to_run` → `_get_new_batch_prefill_raw` → `run_batch` →
  `process_batch_result` 走完一个 batch 的一生，并指出每一步改了哪些字段。
- 解释 chunked prefill 的切点是怎么算出来的：为什么同一份 `chunked_prefill_size` 预算会被
  两个请求分掉，切出来的长度不是 2 的幂。
- 列出 `ScheduleBatch` 的核心字段与不变量，知道每个字段由谁写、被谁读。
- 说出 FCFS / LPM / 优先级 / 抢占在本基线里的真实策略名与代码入口，以及抢占后 KV 与请求
  状态各自怎么回滚。
- 自己动手算一遍 3 个请求、`chunked_prefill_size=2048`、`max_running_requests=2` 时每一步的
  batch 组成与 KV 分配/释放数字（正文第六节给了完整对账）。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：请求对象怎么从 HTTP 走到
  Scheduler。
- [第 6 章 分词与输入处理](../06-input-processing/README.md)：`TokenizedGenerateReqInput`
  的字段，以及它和 `Req` 的区别。
- 需要知道 prefill / decode 的区别、KV cache 是按 token 位置索引的、张量并行下每个 rank
  各跑一份模型。attention 的具体实现不需要。

### 本章不深入

- `RadixCache` 的树结构、匹配、淘汰、`lock_ref`：见[第 8 章](../08-radix-cache/README.md)。
- `ReqToTokenPool` / `TokenToKVPool` 的布局、page 分配器：见[第 9 章](../09-kv-memory-pool/README.md)。
- `ForwardBatch` 的字段与 `ModelRunner.forward` 的分派：见[第 10 章](../10-model-runner/README.md)。
- 采样器内部（top-k/top-p/grammar mask）：见[第 12 章](../12-sampling/README.md)。
- 分离式 P/D、HiCache、PP/DP 专用的调度分支：本章只在边界一节点名，细节见第 18 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 调度步 | scheduling step | 一次"选 batch + 跑一次 forward + 处理结果"的循环体 | `scheduler.py:2249`、`:2286` |
| 连续批处理 | continuous batching | 每步重新组 batch，完成的请求立刻离开、新请求立刻补位 | `get_next_batch_to_run`，`scheduler.py:4458` |
| 运行批 | running batch | 已经过 prefill、正在逐 token 解码的请求集合 | `self.running_batch`，`scheduler.py:1441` |
| 等待队列 | waiting queue | 已通过输入校验、还没拿到 KV 的请求 | `self.waiting_queue`，`scheduler.py:1437` |
| 分块预填充 | chunked prefill | 把一条长 prompt 的 prefill 切成多步执行 | `self.chunked_prefill_size`，`scheduler.py:1477` |
| 续块请求 | chunked request | 上一步没填完、这一步继续填的那一个请求 | `self.chunked_reqs`、`chunked_req` 属性，`scheduler.py:4336` |
| 准入 | admission | 判断一个请求能否在这一步进入 prefill batch | `PrefillAdder.add_one_req`，`schedule_policy.py:2142` |
| 抢占 / 撤回 | preemption / retraction | KV 不够时把运行中的请求退出、释放其 KV | `preempt_to_schedule`、`retract_decode` |
| 重叠调度 | overlap scheduling | CPU 组下一步 batch 的同时，GPU 还在跑上一步 forward | `event_loop_overlap`，`scheduler.py:2286` |
| 中继 | relay | 把 GPU 上一步采到的 token 直接传给下一步 forward，不回主机 | `FutureMap`，`overlap_utils.py:309` |
| 前缀长度 | prefix length | 请求中已经由缓存提供、不需要重算的 token 数 | `Req.prefix_len`，`req.py:495` |
| 扩展区间 | extend | 这一步真正要 forward 的 token 区间 `[prefix_len, extend_end)` | `Req.extend_len`，`req.py:1001` |

## 一、模块总览：它在系统里的位置

Scheduler 是每个 `(pp_rank, tp_rank)` 一个的常驻进程（Ray 模式例外），进程内持有 `TpModelWorker`，
后者再持有 `ModelRunner` 与 KV 池。它**负责**：收请求、排队、决定每步跑什么、分配与释放
KV 槽位、把结果送回 TokenizerManager/DetokenizerManager。它**不负责**：tokenize/detokenize
（在另外两个 manager 进程）、attention 的具体算法、KV 池的物理布局。

在读任何字段之前，先建立几个物理对象的心智模型，本章后面会反复用到：

- **请求行**：`req_to_token_pool` 的一行（编号 `req_pool_idx`），一个请求占一行，行里按位置存
  它每个 token 的 KV 槽位号；行 0 是填充行，不归任何请求。
- **KV 槽位**：KV 池里的一个 token 位置。`out_cache_loc` 是"这一步写哪些槽位"的号段：extend
  一步发 `sum(extend_lens)` 个，decode 一步每请求发 1 个；`req_to_token` 表把
  `[请求行, 位置]` 翻译成槽位号。
- **stream**：GPU 上的有序指令队列，不同 stream 可并发。调度器有 `schedule_stream`、
  `forward_stream`、`copy_stream` 三条。
- **batch**：`ScheduleBatch` 是"这一步跑哪些行"的描述；请求跨步存在，batch 本身每步新建或合并。

图 7-1 把这些东西分开画：调度状态（队列与 batch）、决策组件（策略与准入器），以及它只持有引用的两块存储（radix cache 留给第 8 章）。

![图 7-1 Scheduler 的内部结构与它持有的资源](img/fig-1-arch.svg)

图 7-1 Scheduler 的内部结构：`ScheduleBatch（本步）` 是对象而不是动作，`running_batch` 是它的常驻兄弟；绿色线写请求行池，紫色线写 KV 池，两者都由 `kv_cache_builder` 建好后注入。

### 1.1 初始化顺序：为什么队列排在 KV 池之后

`__init__` 被刻意写成一个"编排器"：只按顺序调用 `init_*` / `maybe_init_*`，不塞具体逻辑
（`scheduler.py:549-553` 的注释明确要求保持这种风格）。真正的约束来自依赖关系：
`init_model_worker` 先建 `TpModelWorker` 和 KV 池（因为要拿 `forward_stream`、显存容量、
`max_running_requests`），然后 `kv_cache_builder.build_kv_cache` 把 `req_to_token_pool`、
`token_to_kv_pool_allocator`、`tree_cache` 三件套挂到 `self` 上：

```python
# python/sglang/srt/managers/scheduler.py:685-695
        self.req_to_token_pool = result.req_to_token_pool
        self.sampling_params_pool = result.sampling_params_pool
        self.token_to_kv_pool_allocator = result.token_to_kv_pool_allocator
        self.logical_page_size = self.page_size
        if is_cp_sharded_padded():
            self.logical_page_size *= get_cp_strategy().cp_size
        self.kv_shard_widening = page_interleave_shard_size(
            self.token_to_kv_pool_allocator
        )
        self.disable_radix_cache = result.disable_radix_cache
        self.tree_cache = result.tree_cache
```

紧接着才是队列与策略：

```python
# python/sglang/srt/managers/scheduler.py:723-743
        # Init running status
        self.init_running_status()
        self.init_pause_state()

        # Init chunked prefill
        self.init_chunked_prefill()
        self.maybe_init_dynamic_chunk_sizer()

        # Init diffusion LLM
        self.init_diffusion_llm()

        self.init_metrics_reporter()
        self.scheduler_stage_metrics = self.metrics_reporter.scheduler_stage_metrics

        # The Rust frontend snapshots local KV-event discovery metadata while it
        # builds its typed server info, so the publisher must exist before the
        # frontend starts.
        self.init_kv_events_publisher()

        # Init schedule policy and new token estimation
        self.init_schedule_policy()
```

顺序的理由可以从"谁读谁"倒推：`init_running_status` 里的 `SessionController(self.tree_cache)`
要 tree_cache；`init_schedule_policy` 构造 `PrefillAdder` 时要读 `chunked_prefill_size`
（作为 `rem_chunk_tokens` 的来源），所以 `init_chunked_prefill` 必须在前；`init_overlap`
（`scheduler.py:1851`）要建 `FutureMap`，而它的缓冲区大小取自 `req_to_token_pool` 的行数
（`overlap_utils.py:332`），也只能在 KV 池之后。

一个容易忽略的细节：`self.max_running_requests` 不是从命令行直接抄过来的，而是
`tp_worker.get_worker_info()` 返回的 12 元组里的第三项（`scheduler.py:1320-1329`），
和它并排的是 `max_total_num_tokens`、`max_prefill_tokens`、`forward_stream`。
也就是说，并发上限是**显存与模型布局算出来的**，不是调度器自己拍的。若用户显式传了
`--max-running-requests N`，它决定 `ReqToTokenPool` 的行数（`size=N`，另加一行
`req_pool_indices == 0` 的填充行，见 `memory_pool.py:491-500`）；若没传，则由可用 KV 字节
与上下文长度估一个值（`pool_configurator.py:1897-1904`）。调度器这边再把它折算成单步的
micro-batch 预算：

```python
# python/sglang/srt/managers/scheduler.py:1347-1353
        if not get_parallel().pp_max_micro_batch_size:
            get_context().override(
                "scheduler.pp_max_micro_batch_size_default",
                pp_max_micro_batch_size=max(
                    self.max_running_requests // get_parallel().pp_size, 1
                ),
            )
```

所以 `max_running_requests` 在本基线里**不是** `if len(running) < N`，而是"请求行池有多少行
+ 单步 micro-batch 上限是多少"这两个事实的来源；真正执行准入的是 `get_num_allocatable_reqs`
（`scheduler.py:4602-4628`），它取 `pp_budget` 与 `req_to_token_pool.available_size()` 的
较小值。这是读这份源码最容易先入为主搞错的地方。

### 1.2 三个关键成员

- **请求队列**：`self.waiting_queue`（`IndexedReqList`，带 abort 回调，`scheduler.py:1437`）、
  `self.running_batch`（一个常驻的 `ScheduleBatch`，不是每步新建，`scheduler.py:1441`）、
  `self.chunked_reqs`（`IndexedReqList`，最多一个活跃元素，`scheduler.py:1499`）。
  另有 `running_reqs` / `prefill_launched_reqs` 两个"归属表"追踪请求此刻在哪个容器里
  （`scheduler.py:1444-1448`），`move()` 在容器间搬移时同步它们。
- **`chunked_prefill_size`**：单个 prefill batch 里"新 token"的预算。注意它的取值
  `None` 或 `<=0` 表示**关闭**分块（`scheduler.py:1497-1498`），不是"每块 0 个 token"。
- **KV 池引用**：`token_to_kv_pool_allocator`（实际分配 token 槽位）、`req_to_token_pool`
  （请求行，`req_to_token_pool.req_to_token` 是一张 `[行, 上下文位置] -> KV 槽位` 的表）、
  `tree_cache`（前缀缓存 + 淘汰）。

## 二、关键数据结构

### 2.1 调度器手里的五个容器

| 容器 | 类型 | 放什么 | 谁放进去 | 谁取走 |
|---|---|---|---|---|
| `waiting_queue` | `IndexedReqList(WAITING)` | 等 KV 的新请求 | `_add_request_to_queue` | 准入成功时 `move` 到 `prefill_launched_reqs` |
| `chunked_reqs` | `IndexedReqList(CHUNKED)` | 填了一半的 prefill 请求 | `_get_new_batch_prefill_raw` 里 `adder.new_chunked_req` | 下一块填完时 `move` 到 `prefill_launched_reqs` |
| `running_batch` | `ScheduleBatch` | 正在 decode 的请求 | `merge_batch(last_batch)` | `filter_batch` 移除完成/被抢占的 |
| `result_queue` | `deque` | `(batch 快照, forward 结果)` | `event_loop_overlap` 追加 | `pop_and_process` 弹出 |
| `last_batch` | `ScheduleBatch` | 上一步实际跑的 batch | 循环末尾赋值 | 下一步开头合批或作为结果处理的依据 |

`result_queue` 只在 overlap 模式存在；非 overlap 模式下 `run_batch` 返回时 forward 已同步完成，结果立刻被 `process_batch_result` 消费，没有队列。

### 2.2 `ScheduleBatch`：字段、写者、读者

`ScheduleBatch` 由 Scheduler 管理、大部分数据在 CPU 上；`ForwardBatch` 由 ModelRunner 管理、
大部分是 GPU 张量，二者由 `ForwardBatch.init_new` 直接转换（`schedule_batch.py:21-29`）。

| 字段 | 形状 / 含义 | 谁写 | 谁读 |
|---|---|---|---|
| `reqs` | `List[Req]`，batch 的行顺序 | `init_new`、`merge_batch`、`filter_batch` | 几乎所有下游（含 `ForwardBatch` 派生 `lora_ids/rids`） |
| `input_ids` | `[b]` int64，这一步每行的输入 token | `resolve_forward_inputs`（prefill 从 pinned CPU 拷、decode 从 `FutureMap` gather） | worker 的 embedding 与 lm_head |
| `seq_lens` | `[b]` int64，每行**这一步之后**的序列长度 | `prepare_for_extend`（=`extend_end`）、`prepare_for_decode`（+1） | attention 的变长元信息、`out_cache_loc` 分配 |
| `prefix_lens` | `List[int]`，每行已缓存、不重算的 token 数 | `prepare_for_extend`（抄 `Req.prefix_len`） | `alloc_for_extend`、input logprob 计算 |
| `extend_lens` | `List[int]`，每行这一步要 forward 的 token 数 | `prepare_for_extend`（抄 `Req.extend_len`） | 分配长度、prefill 统计 |
| `out_cache_loc` | `[b]`（decode）或 `[sum(extend_lens)]`（extend），KV 槽位编号 | `alloc_for_extend` / `alloc_for_decode` | worker 写 KV；统一内存池下还用于记录写集 |
| `req_pool_indices` | `[b]`，每行占的请求行号 | `alloc_for_extend` 返回 | `FutureMap` 的索引、`req_to_token` 定位 |
| `forward_mode` | `EXTEND` / `DECODE` / `MIXED` 等 | `prepare_for_extend` / `prepare_for_decode` | 结果处理、worker 分派 |
| `sampling_info` | 采样参数与运行时状态 | `prepare_for_extend` 新建；每次 launch 前 `copy_for_forward` | 采样器 |
| `chunked_req` | 本步里"没填完"的那一个请求 | `init_new(..., chunked_req=...)` | 结果处理判断"是否提交输出 token" |
| `decoding_reqs` | 混排时搭车的 decode 请求 | mixed chunk 分支 | 结果处理 |

不变量（都有人维护，破坏会立刻在别处炸）：

1. `len(reqs) == len(seq_lens) == len(req_pool_indices)`；extend 时
   `len(out_cache_loc) == sum(extend_lens)`，decode 时 `len(out_cache_loc) == len(reqs)`。
2. extend 时 `seq_lens[i] == prefix_lens[i] + extend_lens[i]`。
3. `batch.chunked_req` 必须在 `scheduler.chunked_reqs` 里，且是唯一一个"输出 token 不提交"
   的请求（例外：`decoding_reqs` 里的混排行）。
4. `out_cache_loc` 会在 `filter_batch` / `merge_batch` 里被置 `None`，下一次
   `prepare_for_*` 重新分配；不要在两次 prepare 之间读它。

字段落在具体数字上是什么样？取第六节 S2 那一步（A 已算完 2048、B 首次进场）：

| 字段 | 值 | 说明 |
|---|---|---|
| `reqs` | `[A, B]` | 两行，顺序就是后面所有张量的行顺序 |
| `seq_lens` | `[3000, 1096]` | 这一步之后每行的序列长度 |
| `prefix_lens` | `[2048, 0]` | A 的前 2048 个 token 已在缓存里 |
| `extend_lens` | `[952, 1096]` | 本步真正 forward 的 token 数 |
| `out_cache_loc` | 长度 `2048` | `952 + 1096`，这一批要写的 KV 槽位 |
| `req_pool_indices` | `[1, 2]` | A、B 各占一行（行 0 是填充行） |

字段的来源在 `prepare_for_extend` 开头一次性算好：

```python
# python/sglang/srt/managers/schedule_batch.py:821-838
        # Init tensors
        reqs = self.reqs
        input_ids = [r.get_fill_ids()[r.prefix_len :] for r in reqs]
        extend_num_tokens = sum(len(ids) for ids in input_ids)
        seq_lens = [r.extend_end for r in reqs]
        orig_seq_lens = [max(r.extend_end, len(r.origin_input_ids)) for r in reqs]
        prefix_lens = [r.prefix_len for r in reqs]
        extend_lens = [r.extend_len for r in reqs]
        extend_logprob_start_lens = [
            compute_extend_logprob_start_len(
                logprob_start_len=r.logprob_start_len,
                prefix_len=prefix_lens[i],
                extend_len=extend_lens[i],
                full_untruncated_fill_len=len(r.full_untruncated_fill_ids),
            )
            for i, r in enumerate(reqs)
        ]
```

注意第 823 行：`get_fill_ids()` 返回 `full_untruncated_fill_ids[:extend_end]`，再切掉
`prefix_len`，剩下的才是这一步真正要算的 token。所以"切块"在数据层面只是把 `extend_end`
设小一点，`input_ids` 自然就短了——没有复制、没有重排。

### 2.3 `Req` 上的四个长度

调度器的所有算术都落在这四个量上（`req.py:495`、`:1000-1011`）：

- `len(full_untruncated_fill_ids)`：prompt + 已生成 token 的总长（名字里的 untruncated 指
  没有被本轮的 `extend_end` 截断）。
- `prefix_len`：已经算过、KV 可复用（来自 radix cache 命中或上一步的 checkpoint）的长度。
- `extend_end`：这一步 forward 到哪个位置为止。新请求默认等于总长；被切成块时小于总长。
- `extend_len = extend_end - prefix_len`：本步 forward 的 token 数。

`extend_end` 是调度器每步**直接设定**的切点；`prefix_len` 不直接设，而由 checkpoint（推到
`extend_end`）或 retract（清 0）间接触发。续块时 `init_next_round_input` 会先用 radix cache
重新匹配前缀（`req.py:1033` 起）；若别的请求也用了这段前缀，匹配到的 `prefix_len` 会更大，
块相应变短。

### 2.4 生命周期

一个 `ScheduleBatch` 对象从生到死只有一条路径：

1. `ScheduleBatch.init_new(...)`：只填配置与资源引用，`reqs` 就是准入列表（`schedule_batch.py:606`）。
2. `prepare_for_extend()`：算长度、分配 `req_pool_indices` 与 `out_cache_loc`、建
   `sampling_info`，`forward_mode=EXTEND`。
3. `run_batch()`：交给 worker，经 `ForwardBatch.init_new` 转成 `ForwardBatch`。
4. 结果处理之后，如果请求还没完成，`checkpoint_kv_cache(req, tree_cache)` 把 KV 挂进 radix
   tree，并把 `req.prefix_len` 推到 `extend_end`（`mem_cache/common.py:246-255`）。
5. 下一步 `get_next_batch_to_run` 把 `last_batch` 里完成的请求滤掉，剩下的 `merge_batch` 进
   `running_batch`；`prepare_for_decode()` 分配每行 1 个 KV 槽位，`forward_mode=DECODE`。
6. 请求完成 / 被抢占时 `release_kv_cache`，`filter_batch` 把它从 batch 里去掉；空 batch 被丢弃。

decode 的准备就是一次"每行一个槽位"的分配（`schedule_batch.py:1723-1725`：
`self.out_cache_loc = alloc_for_decode(self, token_per_req=1)`）。紧接着 `seq_lens` 整体 +1。
源码写成 `self.seq_lens = self.seq_lens + 1` 而不是 `+= 1`：上一步 forward 的引用还挂在
`batch_record_buf` 里（`scheduler.py:5431` 的 `record_batch_in_overlap`），原地改会改到
正在被 GPU 读的缓冲区。

图 7-2 把这条路径按因果顺序排开，并标出 k/k-1——同一个 batch 的入队与 forward 在同一轮，结果却要到下一轮才处理。

![图 7-2 一个 batch 的一生](img/fig-2-batch-life.svg)

图 7-2 一个 batch 的一生：第 k 轮组 batch(k)、分配槽位、发起 forward(k)，随后处理的是 `result(k-1)`；`next_token_ids(k)` 要到第 k+1 轮才被消费。

## 三、主流程逐步拆解

比较两个版本只需要盯住一个差别：非 overlap 版本是严格串行的，`run_batch` 返回时结果已经可用，
于是立刻处理；overlap 版本先发起下一步的 forward，再回头处理上一步的结果。

```python
# python/sglang/srt/managers/scheduler.py:2249-2283
    def event_loop_normal(self):
        """A normal scheduler loop."""
        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            self.tick_elastic_scale()

            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                # When the server is idle, do self-check and re-init some states.
                self._sched_idled = True
                self.on_idle()

            # Update last_batch
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)
```

`run_batch` 返回时结果已经在 CPU 上（默认流同步），所以第 2275 行可以直接处理。overlap 版本
把这一行拆成"先发起、稍后处理"，下一节展开。

下面按一次迭代的顺序拆开。

### 3.1 第 0 步：收请求并挂到等待队列

`ingest_requests` 从 `request_receiver` 收一批输入（ZMQ），`process_input_requests` 用
`TypeBasedDispatcher` 按类型分派（`scheduler.py:2027` 起），生成请求走
`handle_generate_request` → `_handle_generate_request` → `_add_request_to_queue`。
后者做三件事：校验/设定优先级、按分离式模式选队列、打时间戳
`req.time_stats.set_wait_queue_entry_time()`（`scheduler.py:4027-4068`）。到这里请求还**没有**
KV、没有请求行，`prefix_len == 0`。

### 3.2 第 1 步：合批、暂存续块

`get_next_batch_to_run` 一进来先处理"上一步的续块"：

```python
# python/sglang/srt/managers/scheduler.py:4474-4482
        if self.chunked_req is not None:
            # Move the chunked request out of the batch so that we can merge
            # only finished requests to running_batch.
            reqs_to_exclude.add(self.chunked_req)

            # A parked chunk (add_chunked_req found no budget) leaves extend_end
            # at prefix_len: it computed no new KV, so nothing to stash.
            if self.chunked_req.extend_end > self.chunked_req.prefix_len:
                self.stash_chunked_request(self.chunked_req)
```

`stash_chunked_request` 最终走到 `checkpoint_kv_cache`：把这段 KV 挂进 radix tree，并把
`req.prefix_len = req.extend_end`（`mem_cache/common.py:246-255`）。**这一步是 chunked prefill
能"接上"的全部秘密**：切点不是被记在某个调度器变量里，而是被推进请求自己的 `prefix_len`。

然后是合批：如果 `last_batch` 是 extend（上一步跑的是 prefill），把其中完成的、或者属于
续块的请求滤掉，剩下的并入 `running_batch`（`scheduler.py:4497-4524`）。如果 `last_batch`
是 decode，它通常**就是** `running_batch` 本身，只需在下面统一 `filter_batch()` 一次。

### 3.3 第 2 步：prefill 准入与切块

真正决定"这一步塞谁"的是 `_get_new_batch_prefill_raw`。它先做三个早退：队列空/批满、
最小空闲槽延迟器、没有可分配请求行。然后按策略给等待队列排序，再用 `PrefillAdder` 逐个试。

续块请求不走等待队列，它单独先加：

```python
# python/sglang/srt/managers/scheduler.py:4842-4855
        # The request between two chunks: in chunked_reqs, not in waiting_queue.
        resumed_req = self.chunked_req
        if resumed_req is not None:
            resumed_req.init_next_round_input()
            adder.chunked_req_limit = self.policy.shortest_prefill_chunk_limit(
                resumed_req,
                self.waiting_queue,
                adder.rem_chunk_tokens or 0,
                self.page_size,
                processed_tokens=self.processed_tokens_counter,
            )
            if adder.add_chunked_req(resumed_req) is None:
                # Its last chunk is in this batch.
                move([resumed_req], self.prefill_launched_reqs)
```

`add_chunked_req` 返回 `None` 表示"这一块填完了"，返回请求本身表示"还没填完、下一轮继续"。
后者会留在 `chunked_reqs` 里，且本步不再准入任何新请求（否则新请求会占掉它下一块的预算）。

新请求的循环里，每加一个都要重新核对 `adder.budget_state()` 与 `get_num_allocatable_reqs`；
预算花完或行用完就 `break`（`scheduler.py:4907-4913`）。

切块长度由三件事决定：本步剩余的 chunk 预算、token 预算、以及内存池实际能给出多少 token。
`PrefillAdder._add_chunked_req` 把三者取最小，然后才落成 `extend_end`：

```python
# python/sglang/srt/managers/schedule_policy.py:1820-1846
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        _rem_tokens = self.grid_continuation_limit(_rem_tokens, cand_extend_input_len)
        # …（CP 分片时 prefix_tokens 的记账略）
        _rem_tokens = self.memory_budget.fit_chunk(
            req,
            state_slots=self._state_slots_for_req(req),
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=_rem_tokens,
            # A chunk cut short of the prompt lands on the cut grid.
            chunk_align=self.mamba_chunk_grid if self.mamba_chunk_grid > 1 else None,
        )
        if _rem_tokens is None:
            return req
        truncated = cand_extend_input_len > _rem_tokens
        new_len = self.floor_chunked_tokens(
            min(cand_extend_input_len, _rem_tokens), cand_extend_input_len
        )
        if new_len <= 0:
            # No progress this pass: wait rather than run an empty chunk.
            return req
        request_slot_reserve = self._request_slot_reserve_for_req(
            req, extend_input_len=new_len
        )
```

`truncated` 为真才算"切了"，才会把请求放进 `chunked_reqs`；否则这一块就是最后一块。
这段代码里五个不熟悉的符号各自回答一个问题：

| 符号 | 回答的问题 |
|---|---|
| `fit_chunk` | 内存池允许的最大 chunk 是多少 token（放不下返回 `None`，本步等） |
| `_state_slots_for_req` | 这个请求还要几个递归状态槽（纯 attention 模型为 0） |
| `_swa_new_tokens` | 它后面还要 decode 多少 token，用来给滑动窗口留余量 |
| `grid_continuation_limit` | 续块要不要对齐到 mamba checkpoint 的网格 |
| `mamba_chunk_grid` | 那条网格的步长；非混合模型为 1，等于不对齐 |

`floor_chunked_tokens` 再把长度对齐到 page 与该网格（本例 `page_size=1`、非 mamba，数值不变）。

准入循环结束后，`ScheduleBatch.init_new` 建 batch、`prepare_for_extend()` 分配槽位，
`new_batch.contains_last_prefill_chunk` 记录"这批里是否含最后一块"。

**关键选择在准入之后**：本步到底跑 prefill 还是跑 decode？

```python
# python/sglang/srt/managers/scheduler.py:4567-4580
        if new_batch is not None:
            # Run prefill first if possible
            ret = new_batch
        else:
            # Run decode (skip for prefill-only batches)
            if not running_batch.is_empty() and not running_batch.is_prefill_only:
                decode_batch = self.update_running_batch(running_batch)
                ret = (
                    decode_batch
                    if decode_batch is not None and not decode_batch.is_empty()
                    else None
                )
            else:
                ret = None
```

**默认行为是 prefill 优先**：只要有 prefill batch，这一步就整步跑 prefill，正在解码的请求
顺延一步（`seq_lens` 不动，KV 也不动）。这让长 prompt 的 TTFT 不被 decode 拖长，代价是
decode 的 TPOT 出现毛刺。想让两者共用一次 forward，要显式开 `--enable-mixed-chunk`：此时
`_get_new_batch_prefill_raw` 末尾会把 `running_batch` 的 decode 行 `mix_with_running` 进
prefill batch，`forward_mode` 仍是 `EXTEND`，但行里既有 prefill 也有 decode，
`num_prefill_rows()` 指出前几行是 prefill（`schedule_batch.py:652`）。限制源码里写得很清楚：
两边都不能要 logprob、不能有 `input_embeds`、不能有 beam 成员（`scheduler.py:5139-5148`）。

### 3.4 第 3 步：`run_batch` 与 `ScheduleBatch → ForwardBatch`

`run_batch` 把 batch 变成一次 forward；普通（非 overlap、非投机）路径如下：

```python
# python/sglang/srt/managers/tp_worker.py:672-699
        # Get forward batch from schedule batch
        folded = None
        if batch is not None:
            # update the consumer index of hicache to the running batch
            self.set_hicache_consumer(batch.hicache_consumer_index)
            # …
            forward_batch = ForwardBatch.init_new(
                batch if folded is None else folded.batch,
                self.model_runner,
                capture_hidden_mode=capture_hidden_mode,
                return_hidden_states_before_norm=False,
                input_ids_from_graph=input_ids_from_graph,
                pp_loras=pp_loras,
            )
```

这里才是"`ScheduleBatch` 什么时候变成执行期 batch"的答案：本基线**没有**
`ModelWorkerBatch` 这个类，转换点是 `TpModelWorker.forward_batch_generation` 内部调用
`ForwardBatch.init_new(batch, model_runner)`（`tp_worker.py:692`）。`ForwardBatch` 直接借用
`ScheduleBatch` 的 `input_ids` / `req_pool_indices` / `seq_lens` / `out_cache_loc`
（`forward_batch_info.py:456`），所以调度器必须保证这些张量在调用期间既不被释放也不被改写：
`_forward_isolation` 与 `batch_record_buf` 就是为此存在的。

overlap 模式的 forward 段多做了两件事：先在 forward 流上 resolve 本步输入，再把本步采到的
token 中继给下一步：

```python
# python/sglang/srt/managers/scheduler.py:5607-5640
                    input_ids_from_graph = self.resolve_forward_inputs(
                        batch, self.future_map
                    )

                    with self._forward_isolation(batch, overlap=True):
                        future_indices = batch.req_pool_indices
                        # …
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
                        # Deferred decode graph I/O owns this step's relay.
                        if batch.spec_algorithm.is_none() and not input_ids_from_graph:
                            self.future_map.publish(future_indices, batch.seq_lens + 1)
```

`resolve_forward_inputs` 对 decode 做的是 `batch.input_ids = future_map.output_tokens_buf[batch.req_pool_indices]`
（`overlap_utils.py:165-166`）——在 GPU 上按请求行号 gather，主机不知道 token 是什么，也不需要
知道。这就是"in-flight token"：上一步的采样结果还在 GPU 上，下一步的 forward 已经在用它了。

### 3.5 第 4 步：结果处理

结果处理分为 prefill 与 decode 两条，都在
`scheduler_components/batch_result_processor.py` 里。decode 分支逐请求提交 token、判断
停止条件；prefill 分支对"中间块"特殊对待：不提交输出 token、不流式返回，只记录 logprob。
请求完成时走释放：

```python
# python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1654-1661
            else:
                self._prepare_kv_cache_release(req)
                checkpoint = (
                    req.mamba_lazy_checkpoint
                    if get_exec().mamba.enable_mamba_extra_buffer_lazy
                    else True
                )
                self.request_retirer.release(req, checkpoint=checkpoint)
```

`checkpoint=True` 表示把 KV **插入 radix tree**（变成可被后续请求命中的前缀），然后释放请求行；
`checkpoint=False` 用于 abort 或抢占，KV 直接丢弃、不入树。这个布尔值是第 8 章"谁能命中谁"
的源头，也是本章抢占一节的关键。

结果处理完成后，如果请求没结束且不是中间块，会调用 `checkpoint_kv_cache` 把 `prefix_len`
推到 `extend_end`（prefill 分支，`batch_result_processor.py:552-555`）。下一步它进
`running_batch` 时 `prefix_len` 已等于 prompt 长度，decode 从正确位置继续。

### 3.6 第 5 步：回收与下一步

`update_running_batch` 每步先滤掉"本步要完成"的请求，再用 `check_decode_mem()` 检查 KV 是否
够下一步 decode；不够触发撤回，够就 `prepare_for_decode()` 把 batch 交给 worker。

调度器对缓存与内存池只有四个接触点：准入前 `init_next_round_input` 调 `match_prefix`（读树、
定前缀）、建 batch 时 `alloc_for_extend` / `alloc_for_decode`（分配槽位）、续块与收尾时
`checkpoint_kv_cache`（把 KV 挂进树）、完成或抢占时 `release_kv_cache`（入树或 `free_kv_row`）。
这些调用的内部不变量见[第 8 章](../08-radix-cache/README.md)与[第 9 章](../09-kv-memory-pool/README.md)。

## 四、实现细节与设计取舍：两条主循环与 overlap

### 4.1 差别只有一个：结果什么时候处理

非 overlap 版本是严格串行的：`run_batch` 在默认流上同步跑完 forward，返回时结果张量已就绪；
真正的 D2H 是结果处理里 `.tolist()` 触发的阻塞拷贝。CPU 在 GPU 跑 forward 的整段时间里闲着。

overlap 版本把顺序调成"先发起下一步、再处理上一步"：

```python
# python/sglang/srt/managers/scheduler.py:2311-2358
            process_last_batch_early = self.should_process_last_batch_early(
                self.last_batch
            )
            # …（early 分支会先 pop_and_process，见 4.3）

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                batch_result = self.run_batch(batch)
                # Fence result processing behind this forward's shared reads.
                self._apply_war_barrier()
                self.result_queue.append((batch.copy(), batch_result))
            else:
                batch_result = None
                self._sched_idled = True

            # Process the last batch
            if self.last_batch:
                if not process_last_batch_early:
                    pop_and_process()
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()
```

记法统一一下：本轮 `get_next_batch_to_run` 产出的是**本步** `batch(k)`，`run_batch` 发起
`forward(k)`，而 `pop_and_process` 处理的是**上一步**的 `result(k-1)`（`should_process_last_batch_early`
会在组 batch 之前提前处理，见 4.3）。第 2334 行发起、第 2337 行入队、第 2343-2345 行才处理
`k-1`。所以一步迭代里 CPU 干的是：组 `batch(k)` → 发起 `forward(k)` → 处理 `result(k-1)`；
GPU 在 CPU 组 `batch(k)` 时跑的是 `forward(k-1)`，这就是重叠。

### 4.2 靠什么重叠：三条通道，一个同步点

**stream 是 GPU 上的有序指令队列**，同一 stream 内按序执行、不同 stream 可并发；
`A.wait_stream(B)` 只保证 A 排在 B 之后，**不让 CPU 等**——主机唯一的阻塞点是
`copy_done.synchronize()`。

| 机制 | 做什么 | 源码 |
|---|---|---|
| `result_queue` + `last_batch` | 结果留在队列里，下一步再处理；`batch.copy()` 出快照，避免与原地修改竞争 | `scheduler.py:2337`、`schedule_batch.py:1938` |
| `FutureMap` | 上一步采到的 token、新的 `seq_lens` 写在按请求行索引的 GPU 缓冲里，下一步 forward 直接 gather | `overlap_utils.py:309`、`scheduler.py:5640` |
| `copy_stream` | 结果 D2H 排在 forward 流之后，但不阻塞主机 | `scheduler.py:5994-6013` |
| 同步点 | `process_batch_result` 开头 `result.copy_done.synchronize()`：只在这里等 GPU | `batch_result_processor.py:410`、`:1165` |

```python
# python/sglang/srt/managers/scheduler.py:5994-6013
    def _copy_result_to_cpu(
        self, batch_result: GenerationBatchResult, batch: ScheduleBatch
    ) -> None:
        """Issue the result readback on copy_stream so it overlaps the next forward.

        copy_stream is a leaf gated by copy_done that forward_stream never waits
        for. Under Confidential Computing the copy would block this thread until
        the forward is done, so the worker issues it from its own thread instead.
        """
        copy_fn = partial(
            batch_result.copy_to_cpu,
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )
        self.copy_stream.wait_stream(self.forward_stream)
        if batch_result.side_stream_done is not None:
            self.copy_stream.wait_event(batch_result.side_stream_done)
        with self.copy_stream_ctx:
            if not self.enable_async_d2h_copy:
                copy_fn()
            # …（另有 CC 场景：copy 交给 worker 线程，copy_done 由它兑现）
```

`copy_stream.wait_stream(self.forward_stream)` 是设备端的排序（D2H 必须等 forward 写完），
不是主机阻塞。主机真正阻塞的位置在结果处理开头：`copy_done.synchronize()`。因为那时
forward 已经发起了一整步，同步等待通常只等到"早就跑完"的复制。

图 7-3 把 CPU、GPU、copy 三条 lane 画在同一时间轴上：横轴是时间，条的长度就是占用时长，阴影区是真正重叠的那一段。

![图 7-3 overlap 的一步](img/fig-3-overlap.svg)

图 7-3 overlap 的时间轴：CPU 发起 forward(k) 后立刻返回，处理 result(k-1) 时只在黄线处等一次；组 batch(k+1) 与 forward(k) 在阴影区重叠；copy(k) 排在 forward(k) 之后，供下一轮处理。

### 4.3 为什么 `result_queue` 里最多一项

`pop_and_process` 每步只弹一项、`last_batch` 每步只留一个 batch，所以最多一个 forward 在飞、
最多一个结果在等。例外是 `should_process_last_batch_early`：开
`SGLANG_DISABLE_OVERLAP_AFTER_PREFILL`、或下一步 grammar bitmask 依赖上一步结果时会提前处理。

## 五、调度策略与抢占

### 5.1 策略名与真实入口

策略是 `SchedulePolicy` 的一个枚举字段，默认 `fcfs`（`arg_groups/fields/schedule.py:94-111`）。
枚举本身分两类（`schedule_policy.py:190-207`）：

| 类 | 取值 | 含义 |
|---|---|---|
| cache-aware | `lpm` | 最长前缀匹配优先，尽量填满 radix 命中 |
| | `dfs-weight` | 按树深度优先给权重 |
| | `hrrn` | 最高响应比优先，用已处理 token 数做 aging |
| | `shortest-prefill-first` | 未缓存 token 少的优先 |
| | `uniboost` | 尾部感知的准入加权 |
| cache-agnostic | `fcfs` | 先来先服务（默认） |
| | `lof` | 长输出优先 |
| | `random` | 随机 |
| | `routing-key` | 按 routing key 在 running batch 中的频次 |

入口只有一个：`SchedulePolicy.calc_priority(...)`（`schedule_policy.py:281`），返回排好序的
列表；`get_new_batch_prefill` 把等待队列 `reorder` 成这个顺序后按序准入。优先级是**正交**的
另一维：
`--enable-priority-scheduling` 打开后，`calc_priority` 在 FCFS 排序前先按 `req.priority`
排（`_sort_by_priority_and_fcfs`，`schedule_policy.py:901`），`priority` 的数值方向由
`--schedule-low-priority-values-first` 决定。

### 5.2 抢占：两条完全不同的路径

**路径 A：优先级抢占**，发生在 prefill 准入时。判断式是
`priority_diff > priority_scheduling_preemption_threshold`，阈值默认 **10**
（`arg_groups/fields/schedule.py:159-162`）。方向由"数值大优先还是小优先"决定：默认数值大
优先，所以新请求 priority=25、运行中=10 时差值 15 > 10，会抢占；新请求=15 时差值 5，不抢。
`PrefillAdder.preempt_to_schedule` 把低优先级请求踢出 running batch，腾出 KV 给新请求：

```python
# python/sglang/srt/managers/schedule_policy.py:2568-2587
        # Preempt running requests. Release allocated resources for immediate usage.
        preemptible_reqs = set(preemptible_reqs)
        keep_indices = []
        release_counter = 0
        for i, running_req in enumerate(self.running_batch.reqs):
            if running_req in preemptible_reqs:
                self.memory_budget.total_offset -= (
                    self._get_running_request_total_token_offset(running_req)
                )
                release_counter += 1
                self.running_batch.release_req(
                    i,
                    len(self.running_batch.reqs) - release_counter,
                    self.request_retirer,
                )
            else:
                keep_indices.append(i)
        self.running_batch.filter_batch(keep_indices=keep_indices)
        self.preempt_list.extend(preemptible_reqs)
        return True
```

它默认是关的：`enable_priority_preemption = enable_priority_scheduling and not
disable_priority_preemption and not enable_unified_memory`（`scheduler.py:1636-1640`）。

**路径 B：KV 不足撤回**，发生在 decode 前。`update_running_batch` 发现
`check_decode_mem()` 为假时调用 `retract_decode`。撤回顺序由 `_get_decode_retraction_order`
决定：默认按 `(输出长度, -输入长度)` 排序，输出越短、输入越长的越先撤
（`schedule_batch.py:1520-1559`）；`--retraction-policy priority` 时先按优先级。

`retract_decode` 在循环里一直撤到 `check_decode_mem` 为真为止；如果只剩一个请求还是放不下，
就 abort 它而不是让调度器崩掉（`schedule_batch.py:1487-1505`）。beam group 不能被撤回，
所以直接 abort（同一个循环里的分支）。

### 5.3 回滚：KV 与请求状态各自回到哪

两条路径最终都调到 `release_req`（`schedule_batch.py:227-240`）：它先 `request_retirer.retract`
释放内存，再按"剩余请求数 × `SGLANG_RETRACT_DECODE_STEPS`"从树里额外淘汰一批，让释放出来的
槽位立刻可用。

`request_retirer.retract` 里最关键的一行是 `checkpoint=False`：

```python
# python/sglang/srt/managers/scheduler_components/request_retirer.py:133-139
        # TODO (csy): for preempted requests, we may want to insert into the tree
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
        return resumable
```

回滚的具体状态：

| 对象 | 回滚动作 | 结果 |
|---|---|---|
| KV 槽位 | `release_kv_cache(..., checkpoint=False)` → `tree_cache.free_kv_row(...)` | 槽位可被立即重用；**不**插入 radix tree |
| 请求行 | `ReqToTokenPool.free(req)` | 行回到 `free_slots` |
| `req.prefix_len` | `reset_for_retract()` 置 0 | 重新准入时要重新匹配前缀 |
| `req.extend_end` | 置 `None` | 下一次由 `init_next_round_input` 重新算 |
| 计数 | `retraction_count += 1`、`is_retracted = True`、`retracted_stain = True` | 统计与"曾被撤回"的标记 |
| 队列 | `_add_request_to_queue(req, is_retracted=True)` | 回到等待队列，重新走准入 |

`checkpoint=False` 意味着**被抢占请求已经算过的 KV 不会进前缀缓存**（源码 TODO 也承认），
所以它通常要从头重算 prompt，唯一能省的是"别的请求已经缓存过的前缀"；撤回代价因此与 prompt
长度成正比，而不是与已生成长度成正比。

## 六、一个可算的例子

配置：3 个请求 A/B/C，prompt 长度 3000/1500/500，`max_new_tokens` 2/3/2；
`--chunked-prefill-size 2048`、`--max-running-requests 2`、`page_size=1`、KV 池足够大
（峰值存活 4502，累计分配 5004）、无共享前缀、`--enable-mixed-chunk` 关闭。单卡 `pp_size=1`，
故 `pp_max_micro_batch_size=2`；`--max-prefill-tokens` 默认 16384，不构成约束。

两列必须分开看：**本步分配**是这步新写的 KV；**本步末存活**是该释放的都释放后还占着的量。
`累计分配` 只是各步之和，用来和"三个请求结束时的长度之和"对账，**不是**任何时刻的占用。

| 步 | batch（模式） | 准入 / 切分 | 本步分配 | 累计分配 | 本步末存活 | 请求行 | 输出 |
|---|---|---|---|---|---|---|---|
| S1 | A `[0,2048)`（EXTEND） | A 要 3000 > 2048，切 2048，成为 `chunked_req` | +2048 | 2048 | **2048**（A 2048） | A=1 | 无（中间块） |
| S2 | A `[2048,3000)` + B `[0,1096)`（EXTEND） | A 续 952 收尾；本步剩 1096，B 的 1500 被切到 1096 | +2048 | 4096 | **4096**（A 3000 + B 1096） | A、B=2 | A：a1；B 无 |
| S3 | B `[1096,1500)`（EXTEND） | B 续 404 收尾；C 要新行但 2 行都占着，拒绝；A 本步不 decode | +404 | 4500 | **4500**（A 3000 + B 1500） | A、B=2 | B：b1 |
| S4 | A、B（DECODE） | 无新 prefill | +2 | 4502 | **1501**（A 释放前 4502） | A 完成→释放 1 行，B=1 | A：a2（完成）；B：b2 |
| S5 | C `[0,500)`（EXTEND） | A 的行空出，C 准入（500 一次装下） | +500 | 5002 | **2001**（B 1501 + C 500） | B、C=2 | C：c1；B 本步不 decode |
| S6 | B、C（DECODE） | 无新 prefill | +2 | 5004 | **0**（B、C 释放前 2003） | B、C 完成，全部释放 | B：b3（完成）；C：c2（完成） |
| S7 | 空（idle） | waiting 空 | 0 | 5004 | **0** | 0 | — |

对账：

- **累计分配** 2048 + 2048 + 404 + 2 + 500 + 2 = 5004，等于三个请求结束时的长度之和
  3001 + 1502 + 501 = 5004。两边相等只说明"每步写过的都记账了"，**不代表同时占用**。
- **存活曲线**（步末）2048 → 4096 → 4500 → 1501 → 2001 → 0；峰值出现在 S4 释放前：
  **4502**（A 3001 + B 1501），不是 5004。A 在 S4 完成时把 3001 个槽位交给 radix tree（可被
  淘汰）并放掉请求行，所以从 S5 起 A 不再计入存活；它的 3001 只出现在"累计"与"释放前"两处。
- **切点**：S2 的 1096 不是任何配置值，而是 `2048 - 952`（A 的剩余长度）。换成 A 长 2800，
  S2 就会是 A 752 + B 1296。
- **并发上限与让路**：S4 之前 A、B 各占一行，所以 C 在 S3 被拒；S4 末 A 结束、行释放，C 才能
  在 S5 进场。这就是 `max_running_requests=2` 的全部作用——不是"batch 长度检查"，而是"两行
  都用完了，新请求没有行可占"。S3 里 A 不 decode、S5 里 B 不 decode，是"prefill 优先"的代价：
  每个带 prefill 的步都会让 running 里的 decode 顺延一步。若开 `--enable-mixed-chunk`，
  A 与 B 会作为 decode 行混进那次 extend forward，步数减少但 kernel 形状更复杂。

先读表，再看图 7-4：它把同一组数字画成"每步 2048 的预算条 + 三个请求的请求行占用"。

![图 7-4 chunked prefill 的预算与请求行](img/fig-4-chunking.svg)

图 7-4 每步的 2048 token 预算条与请求行占用（编号 S1-S6 同下表）；灰段是没用掉的预算，红叉是 C 在 S3 因两行都满被拒；右侧"存活"是步末还真实占着的 KV。

准入记账与实际占用也不是一回事：`_prefill_charge` 会把 prompt 剩余长度加上 `max_new_tokens`
记进预算（`schedule_policy.py:2327-2342`），实际槽位却每步按需分配，所以 S4/S6 只 +2。

## 七、边界、并发与错误路径

**KV 不足有两种处理。** prefill 阶段是 fail-loud：`alloc_req_slots` 在行池耗尽时直接抛
`RuntimeError`（`mem_cache/allocation.py:364-372`），因为准入时已经算过预算，走到这里还失败
说明预算逻辑有 bug。decode 阶段则优雅降级：先撤回（`retract_decode`），实在放不下才 abort
最后一个请求。

**准入失败有一个专门的结果 `UNSCHEDULABLE`。** 它的语义不是"等一等"，而是"永远等不到"：
请求需要的 KV 只能靠别人释放，而没有任何持有者会释放。这种请求会被 `_abort_unavailable`
（`scheduler.py:4109`，调用点 `:5043-5050`）abort，不留在队列里制造队头阻塞。

**abort 是延迟生效的。** 正在 chunked prefill 的请求不能立刻拆——上一步 forward 可能还在写
它的 KV。`abort_request` 只记录 `_pending_chunked_abort_req`，下一步
`process_pending_chunked_abort` 才清 `chunked_reqs`（`scheduler.py:4346`）；overlap 下结果晚
一步到，batch 里还带着它，所以这个延迟是必须的。

**overlap 与"完成"的竞态。** 结果晚一步处理，第 k 步发起的 decode 可能包含"这一步结束就该
完成"的请求；`_reqs_finishing_inflight` 在发起前按 `next_output_finishes_by_length` 把它们
筛掉（`scheduler.py:5328-5338`），避免白跑一步、也避免释放后被仍在飞的结果二次引用。

**chunk 与在飞 forward 的写冲突。** overlap 下，下一步开头 stash 上一块 KV 时，上一块的
forward 可能还没跑完；源码用 `read-done` 事件与 `cache_controller` 的 fence stream 把 host
备份排到 forward 之后（`scheduler.py:714-721`），否则第 8 章会误以为 checkpoint 是纯 CPU 操作。

**PP / DP / 分离式。** 各有专用循环（`dispatch_event_loop`，`scheduler.py:7420-7433`）或分支
（`event_loop_pp*`、`dp_attn_adapter`、`disagg_*` 队列），主干不变，只是批的边界与同步点不同。

## 源码坐标

| 文件 | 规模 | 本章用到的内容 |
|---|---|---|
| `python/sglang/srt/managers/scheduler.py` | 7614 行 | `Scheduler`（516）、`init_running_status`（1426）、`init_chunked_prefill`（1476）、两条事件循环（2249/2286）、`get_next_batch_to_run`（4458）、`get_num_allocatable_reqs`（4602）、`_get_new_batch_prefill_raw`（4710）、`update_running_batch`（5340）、`run_batch`（5552）、`_copy_result_to_cpu`（5994） |
| `python/sglang/srt/managers/schedule_batch.py` | 2135 行 | `ScheduleBatch`（389）、`init_new`（606）、`prepare_for_extend`（814）、`prepare_for_decode`（1688）、`check_decode_mem`（1400）、`retract_decode`（1423）、`filter_batch`（1781）、`merge_batch`（1872）、`copy`（1938） |
| `python/sglang/srt/managers/schedule_policy.py` | 2587 行 | `CacheAwarePolicy`/`CacheAgnosticPolicy`（190/200）、`SchedulePolicy`（209）、`calc_priority`（281）、`PrefillAdder`（1105）、`add_one_req`（2142）、`preempt_to_schedule`（2510） |
| `python/sglang/srt/managers/req.py` | 1637 行 | `prefix_len`（495）、`extend_len`（1001）、`get_fill_ids`（1010）、`init_next_round_input`（1033）、`reset_for_retract`（1402） |
| `python/sglang/srt/managers/scheduler_components/batch_result_processor.py` | 1929 行 | `process_batch_result_prefill`（396）、`process_batch_result_decode`（1159）、完成释放（1632-1661） |
| `python/sglang/srt/managers/scheduler_components/request_retirer.py` | 191 行 | `release`（94）、`retract`（117） |
| `python/sglang/srt/managers/tp_worker.py` | 842 行 | `forward_batch_generation`（659）、`ForwardBatch.init_new` 调用点（692） |
| `python/sglang/srt/mem_cache/allocation.py` | 934 行 | `alloc_for_extend`（364）、`alloc_for_decode`（803） |
| `python/sglang/srt/mem_cache/common.py` | — | `checkpoint_kv_cache`（246）、`release_kv_cache`（396） |
| `python/sglang/srt/managers/overlap_utils.py` | 824 行 | `FutureMap`（309）、`resolve_forward_inputs`（127） |

## 常见误读

1. **误读：`max_running_requests` 是循环里的一句 `if len(running) < N`。**
   实际是两条通道：它决定 `ReqToTokenPool` 的行数（`memory_pool.py:491-500`），并作为
   `pp_max_micro_batch_size` 的默认值进入 `get_num_allocatable_reqs`（`scheduler.py:1347-1353`、
   `:4610`）。改小它，最先表现是"新请求没有行可占"，而不是"batch 长度被切断"。

2. **误读：`running_batch` 每步新建。**
   它是常驻对象（`scheduler.py:1441`），`merge_batch` / `filter_batch` 都在原地改；overlap 要
   `batch.copy()`，正是因为原对象下一步还会被改。

3. **误读：`ScheduleBatch` 交给 worker 后变成 `ModelWorkerBatch`。**
   本基线没有这个类；转换是 `forward_batch_generation` 里的 `ForwardBatch.init_new`（`tp_worker.py:692`）。

4. **误读：chunked prefill 把 prompt 平均切成 N 段。**
   切点由"本步剩余预算"决定，预算会被同批其他请求花掉（例子里的 1096）；同一个请求在不同步
   可能拿到完全不同的块长。

5. **误读：prefill 和 decode 总是在一个 batch 里混跑。**
   默认 `--enable-mixed-chunk` 关闭，有 prefill 就整步跑 prefill，decode 顺延；开了才会
   `mix_with_running`，且不能要 logprob、不能有 `input_embeds` 或 beam（`scheduler.py:5139-5148`）。

6. **误读：抢占把请求放回队列就能接着跑，KV 还在。**
   `release_kv_cache(checkpoint=False)` 释放槽位且不入 radix tree；`prefix_len` 归零、
   `extend_end` 置空（`req.reset_for_retract`）。重新准入时只会命中"别的请求已经缓存的前缀"。

## 自测

1. `event_loop_overlap` 的一步里，CPU 依次做了哪三件事？为什么"处理上一步结果"放在"发起本步 forward"之后？
2. `ScheduleBatch` 的 `seq_lens` 在 extend 与 decode 两种模式下分别由谁写、写什么值？
   为什么 `prepare_for_decode` 用 `self.seq_lens = self.seq_lens + 1` 而不是 `+= 1`？
3. 一个 prompt 长 5000、`chunked_prefill_size=2048`、没有其他请求、`page_size=1`，
   需要几个调度步跑完 prefill？每一步的 `extend_len`、`prefix_len`、`extend_end` 是多少？
4. 为什么 `chunked_req` 被 `stash_chunked_request` 之后，`prefix_len` 就等于 `extend_end`？
   如果不做这一步，下一块会从哪个位置开始算？
5. 默认配置下，S3 的 A 为什么没有 decode？要让它在同一步 decode，需要开什么参数、代价是什么？
6. 一个请求被优先级抢占后，哪些状态被清零？为什么它已经算过的 KV 不能从 radix tree 命中？
7. `max_running_requests=2` 时，第 3 个请求被拒的判定发生在哪个函数、依据哪两个数的最小值？

<details>
<summary>参考答案</summary>

1. 组本步 batch、发起 forward 并入 `result_queue`、处理上一步结果（`pop_and_process`）。放在
   后面是为了让 GPU 在 CPU 处理结果时继续跑本步 forward；若先处理，CPU 会在 `copy_done` 上空等。
2. extend 用 `r.extend_end` 一次写定；decode 在分配 1 个槽位后整体 +1。新建张量是因为上一步
   forward 的引用还挂在 `batch_record_buf` 里，原地改会污染正在被 GPU 读的缓冲区。
3. 三步：`[0,2048)`、`[2048,4096)`、`[4096,5000)`；`prefix_len` 0/2048/4096，
   `extend_end` 2048/4096/5000。前两步是中间块，第三步才采样并进入 decode。
4. `checkpoint_kv_cache` 把这段 KV 挂进 radix tree 后顺手把 `req.prefix_len` 推到 `extend_end`
   （`mem_cache/common.py:253-255`）；不推的话下一块会从旧位置重算，槽位也会重复分配。
5. 因为 `new_batch is not None` 时整步跑 prefill（`scheduler.py:4567-4569`）。要同步 decode
   需开 `--enable-mixed-chunk`，代价是 forward 变成 prefill/decode 混合 batch 且不能要 logprob。
6. `prefix_len=0`、`extend_end=None`、`last_node=None`、`is_retracted=True`、
   `retracted_stain=True`，KV 释放且**不**入树；只有别的请求已缓存的前缀能被重新命中。
7. 在 `_get_new_batch_prefill_raw` 的候选循环里（`scheduler.py:4907-4950`），依据
   `len(adder.can_run_list) >= get_num_allocatable_reqs(...)`，即 `pp_max_micro_batch_size -
   running_bs` 与 `req_to_token_pool.available_size()` 的较小值（`:4610-4623`）。

</details>

## 延伸阅读

- `Scheduler.__init__` 的注释把"为什么是这个初始化顺序"写成了可读的约束；
  `schedule_policy.py` 的 `shortest-prefill-first` 排序展示了"策略"与"准入"是两层。
- [第 8 章 RadixAttention 与前缀缓存](../08-radix-cache/README.md)、
  [第 9 章 KV 内存池与分配](../09-kv-memory-pool/README.md)：
  本章只点名了 `checkpoint` / `free_kv_row` / `alloc_for_extend`，它们的内部不变量在那边。
- [第 18 章 分离式 P/D 与 HiCache](../18-disaggregation-hicache/README.md)：
  调度器在 PD 模式下多出的 bootstrap / transfer 队列。
