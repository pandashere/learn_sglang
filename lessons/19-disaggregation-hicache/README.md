# 第 19 章：分离式 P/D 与 HiCache

一个 4k prompt、200 输出的请求，在单实例里走完 prefill 和 decode 只需要一个
`Scheduler`；在 P/D 分离（prefill/decode disaggregation）部署里，它至少要跨两台
机器：一台只做 prefill，一台只做 decode，中间还有一次 KV cache 的跨机搬运。这次
搬运既不是"把张量发过去"这么简单，也不是可以随手关掉的优化——它决定了首 token
延迟、decode 的显存预算、失败时谁来重试，以及缓存能不能跨实例复用。

本章回答六个问题：为什么拆、拆开省了什么又付出什么；请求在 router、prefill、
decode 之间怎么交接，`bootstrap_room` 是什么；`disaggregation/` 里各目录管哪一段，
Mooncake/NIXL/MORI 如何被抽象；HiCache 的三层与 RadixAttention 树是什么关系，节点
落到 host 后怎么回填；传输按什么粒度、如何与 prefill 重叠；最后用 4k+200 的算例把
KV 字节数与两侧耗时算清楚。

不读这一章，你会在四个地方卡住：看到 `--disaggregation-mode prefill` 却不知道
prefill 为什么还要采样一个 token；在 `decode.py` 里找不到"把请求发给 prefill"的
代码（请求是 router 发的）；把 `srt/connector/` 当成 KV connector（它是权重/文件
连接器）；把 HiCache 的 host pool 当成跨机共享的 L2（它是本实例私有的）。

本章与[第 9 章 RadixAttention](../09-radix-cache/README.md)、[第 10 章 KV 内存池](../10-kv-memory-pool/README.md)
的分工：那两章讲单实例里树怎么匹配、页怎么分配；本章只讲**当 KV 需要离开本实例
时**，协议、队列和分层存储各多出了什么。调度循环本身仍在第 7 章。

## 本课定位

### 你将学会

- 用资源特征（算力密集 vs 带宽/容量密集）解释 P/D 为什么要拆，并指出拆开后
  哪些开销是新增的。
- 画出一次 PD 请求的完整时序：router 双发、prefill 计算、decode 预分配、
  metadata 交换、KV 页写入、decode 续写，并指出每一步的源码位置。
- 区分 `srt/disaggregation/` 里的协议层（`base`、`common`）与后端层
  （`mooncake/`、`nixl/`、`mori/`、`ascend/`、`fake/`），说明 `get_kv_class`
  如何按后端名装配五个角色类。
- 解释 `KVArgs` 里 `kv_data_ptrs` / `kv_item_lens` / `state_types` 的含义，以及
  为什么传输的地址空间要由 prefill 和 decode 共同协商。
- 说清 HiCache 的 L1/L2/L3 各自由谁持有、命中如何回填、写回在什么时机发生，
  以及它与 RadixAttention 树节点的对应关系。
- 按页/按 chunk 的传输粒度如何与 chunked prefill 重叠，`last_chunk` 为什么
  单独携带校验和。
- 手算一个 4k prompt 的 KV 字节数与理论传输时间，并判断瓶颈在算力还是网络。

### 前置知识

- [第 7 章 调度器](../07-scheduler/README.md)：`ScheduleBatch`、`get_new_batch_prefill`、
  chunked prefill。
- [第 9 章 RadixAttention](../09-radix-cache/README.md)：树节点、`match`/`insert`、
  lock 引用。
- [第 10 章 KV 内存池](../10-kv-memory-pool/README.md)：`ReqToTokenPool`、
  `token_to_kv_pool_allocator`、page size。
- [第 3 章 请求生命周期](../03-request-lifecycle/README.md)：TokenzierManager 与
  Scheduler 的 ZMQ 边界。
- 知道 RDMA 的基本语义（远端写、注册内存）即可，不需要写过 verbs 程序。

### 本章不深入

- Mooncake/NIXL 内部的 RDMA 连接建立、QP 数与重传，留给各后端的文档；本章只到
  `Transport` 接口。
- Radix tree 的 match/split/evict 细节留给第 9 章；本章只讲 host 层节点的元数据。
- 投机解码在 PD 下的 draft KV 传输，只在 `state_types` 里点名，不展开（见第 16 章）。
- 多机部署的 Kubernetes/Ray 编排不在本章范围。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| P/D 分离 | prefill/decode disaggregation | prefill 与 decode 跑在不同实例，KV 跨机搬一次 | `srt/disaggregation/` |
| 角色 | role | 一个实例是 `null`、`prefill` 还是 `decode` | `DisaggregationMode` |
| 引导 | bootstrap | decode 通过一个注册表找到 prefill 的传输端点 | `common/conn.py`、`bootstrap.py` |
| 房间 | bootstrap room | 一次请求的会合标识，同一个 room 只服务一个请求 | `BootstrapRoom` |
| 发送端 | sender | prefill 侧按页把 KV 写出去的对象 | `BaseKVSender` |
| 接收端 | receiver | decode 侧登记目标地址、轮询完成的对象 | `BaseKVReceiver` |
| 传输后端 | transfer backend | Mooncake/NIXL/MORI/Ascend/fake 的具体实现 | `get_kv_class` |
| 状态池 | state pool | Mamba/SWA/索引器等非主 KV 的随行数据 | `StateType` |
| 分层缓存 | HiCache | GPU(L1)/host(L2)/storage(L3) 三级 KV 缓存 | `mem_cache/hicache_storage.py` |
| 预取 | prefetch | 在 prefill 前把 L3 的页拉到 L2 | `HiCacheController.prefetch` |
| 写回 | write-back | 请求结束后把 L1 的页备份到 L2/L3 | `HiCacheController.write` |
| 页 | page | KV 分配与传输的最小单位，默认若干 token | `page_size` |

## 一、模块总览：它在系统里的位置

### 1.1 为什么拆：两种完全不同的负载

prefill 一次处理整段 prompt，计算量随 prompt 长度线性增长，是**算力密集**的；
decode 每步只处理一个 token，却要读整个 KV cache 与全部权重，是**显存带宽
密集**的：batch 越大，每读一次权重摊到的 token 越多，吞吐才上得去。

放在同一个实例里，两类请求共享同一组 GPU 和同一个 KV 池，会产生两个具体问题
（官方文档 `advanced_features/pd_disaggregation` 的 "Issues with Unified
Scheduling" 一节）：

1. 新到的 prefill 批会打断正在 decode 的批，decode 的 token 间隔出现尖峰；
2. DP attention 下，一个 DP worker 可能在跑 prefill，另一个在跑 decode，两者的
   计算图和耗时对不齐，decode 延迟被拖长。

拆开之后，prefill 实例可以选更偏向算力/互联的并行策略，decode 实例可以选更偏向
容量的策略（更大的 KV 池、更激进的 continuous batching）。代价是每次请求多一次
跨机 KV 传输，而且这次传输处在关键路径上：decode 在 KV 到齐之前不能开始。

### 1.2 部署形态与角色

角色只有三个取值，定义在 `python/sglang/srt/disaggregation/mode.py:8-19`：

```python
class DisaggregationMode(Enum):
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"

    @staticmethod
    def to_engine_type(mode: str) -> str:
        if mode == DisaggregationMode.PREFILL.value:
            return "prefill"
        elif mode == DisaggregationMode.DECODE.value:
            return "decode"
        return "unified"
```

启动参数在 `python/sglang/srt/arg_groups/fields/disagg.py:55-76`：

```python
    disaggregation_mode: A[
        Literal["null", "prefill", "decode"],
        'Only used for PD disaggregation. "prefill" for prefill-only server, and "decode" for decode-only server. If not specified, it is not PD disaggregated',
    ] = "null"
```

传输后端由 `disaggregation_transfer_backend` 选择（默认 `mooncake`），bootstrap
端口由 `disaggregation_bootstrap_port` 指定（默认 8998）。

一个最小的两实例部署是：prefill 实例 `--disaggregation-mode prefill`（默认在
8998 端口起 bootstrap 服务），decode 实例 `--disaggregation-mode decode`，前面
放 `sgl-router`，把两个实例的 URL 一起交给它。router 注册 worker 时拉取每个实例
的 `/server_info`，从 `disaggregation_mode` 与 `disaggregation_bootstrap_port`
判断 role 和 bootstrap 端口（`sgl-router/src/workers/introspect.rs:197-205`、
`421-425`）。请求进来时，router 把同一个请求分别发给 P 和 D，并注入同一组
`bootstrap_host`/`bootstrap_port`/`bootstrap_room`。客户端看到的响应来自 decode，
prefill 的那一份响应只用于失败检测（`sgl-router/src/server/routes/chat/forward.rs:215-235`
与同文件 `856-884`）。

> 常见误解：decode 会把请求转发给 prefill。实际上两边都从 router 收到请求，
> decode 只是通过 bootstrap 找到 prefill 的传输端点，把**目标地址**告诉它。

图 19-1 把两侧实例、会合层与 HiCache 层画在一起。

![图 19-1 P/D 实例、传输层与 HiCache 分层](img/fig-1-arch.svg)

图 19-1 P/D 实例、传输层与 HiCache 分层。

### 1.3 它不负责什么

- 不负责路由策略（选实例是 router 的事），也不做模型权重分片（见第 14 章）。
- 不负责 KV 的数值正确性：那由 attention 后端决定；Adler-32 只校验"搬过来的
  字节和发出去的是否一致"。
- 不负责跨实例缓存一致性：L3 是否共享取决于后端，L2 永远私有。

## 二、关键数据结构

### 2.1 `KVArgs`：一次传输的地址空间清单

`python/sglang/srt/disaggregation/base/conn.py:64-150` 定义了 `KVArgs`。它不是
"一个请求的参数"，而是**本 rank 的 KV 内存布局说明书**，由 prefill 和 decode
各自构造，再通过 bootstrap 交换拓扑后对齐。关键字段：

| 字段 | 谁写 | 谁读 | 含义 |
|---|---|---|---|
| `engine_rank` | 本 rank | 对端 | 传输引擎里的 rank id |
| `kv_data_ptrs` / `kv_data_lens` | 本 rank | 对端 | 每层 KV buffer 的起始地址与字节数 |
| `kv_item_lens` | 本 rank | 对端 | 每层一个 token 的字节数 |
| `kv_layer_ids` | 本 rank | 对端 | PP 切分后本 rank 拥有的层 |
| `host_kv_data_ptrs` | 本 rank | 对端 | host 目标（L2 直达）的地址，可为空 |
| `aux_data_ptrs` / `aux_item_lens` | 本 rank | 对端 | 首 token、logprob 等 metadata |
| `state_types` / `state_data_ptrs` | 本 rank | 对端 | Mamba/SWA/索引器等随行状态 |
| `page_size` | 本 rank | 对端 | 页大小；两侧必须一致 |
| `prefill_start_layer` / `prefill_end_layer` | prefill | decode | PP 下的层区间 |

`kv_data_ptrs` 是**裸地址**（`int`），不是张量。这意味着：接收端必须在自己的进程
里注册好目标 buffer，发送端才能按"远端偏移"写入；地址只在一次连接的生命周期内
有效。`page_size` 和 `kv_layout` 被显式带在参数里，是因为两侧的并行度可以不同
（两边 TP 宽度不同的场景，见 `test/registered/disaggregation/test_disaggregation_different_tp.py`），布局不一致时要么重排，要么拒绝。

### 2.2 `KVPoll`：五态传输状态机

`python/sglang/srt/disaggregation/base/conn.py:153-157`：

```python
class KVPoll:
    Failed = 0
    Bootstrapping = 1
    WaitingForInput = 2
    Transferring = 3
    Success = 4
```

这五个常量是发送端和接收端**共用的词汇**，但两侧的推进方式不同：

- prefill 的 sender 从 `Bootstrapping`（等 decode 的 metadata）到
  `WaitingForInput`（可以发）再到 `Transferring`/`Success`；
- decode 的 receiver 从 `Bootstrapping`（等 prefill 注册）到
  `WaitingForInput`（prefill 已就绪）再到 `Success`/`Failed`。

`KVPoll` 用 `int`：要过 ZMQ、`all_reduce(MIN)` 和 numpy 数组；失败取所有 rank
的最小值，任一 rank 失败则整组失败。

### 2.3 `BootstrapRoom`：一次请求的会合点

`python/sglang/srt/disaggregation/common/bootstrap.py:19-33`：

```python
class BootstrapRoom(msgspec.Struct):
    owner: object | None = None
    endpoints: list[Endpoint] = []
    fan_in: int = 1
    ready: bool = False
    ready_notified: list[Endpoint] = []
    failed: bool = False
    expires_at: float = 0.0
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registrations of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoints: list[Endpoint] = []
    next_fan_in: int = 1
```

不变量：

1. **一个 room 只服务一个请求**。`register` 在房间已有 `fan_in` 个端点时拒绝新
   端点并返回失败，而不是替换（`python/sglang/srt/disaggregation/common/bootstrap.py:82-107`）。room 复用必须等
   `close(success=True)` 之后。
2. **成功要先"落定"再通知**。`conclude` 先把 `concluded=True`，然后才允许
   `close`；这样 decode 收到 Success 后立刻复发的新请求不会挤进旧房间
   （`python/sglang/srt/disaggregation/common/bootstrap.py:117-132`、`149-177`）。
### 2.4 两个队列：prefill 侧与 decode 侧的生命周期

- `PrefillBootstrapQueue`（`python/sglang/srt/disaggregation/prefill.py:276`）：请求先在这里等 decode 的 metadata，
  bootstrap 完成后进 `waiting_queue` 被调度；prefill 算完后再进
  `disagg_prefill_transfer_queue` 等发送完成。
- `DecodePreallocQueue`（`python/sglang/srt/disaggregation/decode.py:487`）：请求先在这里解析 prefill 拓扑、
  预分配目标页、发 metadata；分配成功后进 `disagg_decode_transfer_queue` 等 KV
  到达；到达后进 `waiting_queue` 参与 decode 调度。

`SchedulerReqTimeStats` 的类注释把这两条链路写得很清楚
（`python/sglang/srt/observability/req_time_stats.py:677-684`；第 20 章
[§1.1](../20-observability/README.md) 从指标角度复用了这张图）：

```python
    Unified: wait_queue -> forward -> completion
    Prefill: bootstrap_queue -> wait_queue -> forward -> transfer_queue -> completion
    Decode: prealloc_queue -> transfer_queue -> wait_queue -> forward -> completion
```

## 三、主流程逐步拆解

图 19-2 给出一次请求从 router 到 decode 续写的完整时序；下面按这张图的顺序逐步
展开。

![图 19-2 一次 P/D 请求：从 bootstrap 到 decode 续写](img/fig-2-flow.svg)

图 19-2 一次 P/D 请求：从 bootstrap 到 decode 续写。

### 3.1 入口：同一个 `_add_request_to_queue`，三个分支

请求到达 scheduler 后，`_add_request_to_queue` 按角色决定进哪个队列
（`python/sglang/srt/managers/scheduler.py:4027-4065`）：

```python
    def _add_request_to_queue(
        self,
        req: Req,
        is_retracted: bool = False,
    ):
        # …
        if self.disaggregation_mode == DisaggregationMode.NULL:
            if self._abort_on_queued_limit(req):
                return
            self._prefetch_kvcache(req)
            if self.uocr_runtime is None:
                move([req], self.waiting_queue)
            # …
        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._prefetch_kvcache(req)
            self.disagg_prefill_bootstrap_queue.add(
                req, self.model_config.num_key_value_heads
            )
            req.time_stats.set_prefill_bootstrap_queue_entry_time()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self.disagg_decode_prealloc_queue.add(req, is_retracted=is_retracted)
            if not is_retracted:
                req.time_stats.set_decode_prealloc_queue_entry_time()
```

注意只有 unified 与 prefill 两个分支在入队前调 `_prefetch_kvcache(req)`；decode
分支不调，它的 L3 预取在准入检查通过之后、目标页分配之前，由 decode 的 HiCache mixin 发起
（`python/sglang/srt/disaggregation/decode_hicache_mixin.py:124-160` 的
`_start_hicache_prefetch`）。两边都在真正用到这些页之前发起预取。

### 3.2 prefill：先登记房间，再等 decode 的目标地址

`PrefillBootstrapQueue.add`（`python/sglang/srt/disaggregation/prefill.py:602-626`）做三件事：拒绝非法请求、
处理"上一个请求还没释放房间"的等待者、创建 sender 并入队。

```python
        deferred = self.kv_manager.deferred_bootstrap
        if (
            deferred is not None
            and req.bootstrap_host != FAKE_BOOTSTRAP_HOST
            and deferred.awaits_release(req.bootstrap_room)
        ):
            # Decode heard the previous request's Success from the transfer
            # worker and recomputes before this side released the room.
            move([(req, num_kv_heads)], self.room_waiters)
            return
        if self._check_if_req_exceed_kv_capacity(req):
            return
        self.create_sender(req, num_kv_heads)
        move([req], self.queue)
```

`create_sender` 用 `bootstrap_addr = f"{req.bootstrap_host}:{self.bootstrap_port}"`
构造 sender（`python/sglang/srt/disaggregation/prefill.py:547-568`），sender 向 bootstrap 注册后 `poll()` 返回
`Bootstrapping`，直到 decode 把目标页索引送过来。**prefill 不主动联系 decode**，
它只等。这个"等"可以乐观：`optimistic_prefill_attempts`（默认 0）允许先算几个
forward（`python/sglang/srt/disaggregation/prefill.py:669-681`），这样长 prompt 不必等一个 RTT。

### 3.3 prefill 算完：采样首 token，然后进传输队列

`process_batch_result_disagg_prefill`（`python/sglang/srt/disaggregation/prefill.py:1244`）是 prefill 版的
`process_batch_result_prefill`。它对每个完成的请求：

1. `req.time_stats.set_prefill_finished_time()`；
2. 把本步采到的 `next_token_id` 追加进 `req.output_ids`；
3. 推进 grammar、整理 logprob/metadata；
4. `move([req], self.disagg_prefill_transfer_queue)`。

也就是说，**prefill 实例自己采样第一个输出 token**，写进 metadata buffer 随 KV
一起交给 decode；decode 不重算，只从 metadata 读。这解释了为什么
`max_new_tokens` 为 0/1 且没有 `bootstrap_host` 的请求可以完全不经过 decode。

### 3.4 发送：按页切 chunk，最后一个 chunk 带校验和

`process_disagg_prefill_transfer_queue`（`python/sglang/srt/disaggregation/prefill.py:1506`）在每次调度循环里
poll 所有在传请求，把 `Success`/`Failed` 的请求移出队列；对仍在
`WaitingForInput`/`Transferring` 的请求调用 `send_kv_chunk`。

`send_kv_chunk`（`python/sglang/srt/disaggregation/prefill.py:1927-1952`）只在 `last_chunk=True` 时计算校验和：

```python
        computer: Optional[KvChecksumComputer] = self.kv_checksum_computer
        if last_chunk and computer is not None:
            if is_health_check_req(req):
                digest = signature = 0
            else:
                if end_idx is None:
                    end_idx = min(req.extend_end, len(req.origin_input_ids))
                # Only the pages this prefill sends; decode digests the same
                # range of its row, past the prefix it promised at bootstrap.
                start_idx = req.disagg_decode_prefix_len
                page_indices_gpu = page_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                state_indices = state_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                digest = computer.compute(page_indices_gpu, state_indices)
                signature = self.disagg_prefill_bootstrap_queue.kv_checksum_signature
            self.disagg_metadata_buffers.set_kv_checksum(req, digest, signature)
        self._send_kv_chunk(req, last_chunk=last_chunk, end_idx=end_idx)
```

真正的切分在 `_send_kv_chunk`（`python/sglang/srt/disaggregation/prefill.py:1954-2010`）：

```python
        if not last_chunk:
            end_idx = clamp_kv_send_end(req, self.tree_cache, end_idx=end_idx)
            # if not the last chunk and the last page is partial, delay the last partial page to the next send
            end_idx = end_idx - end_idx % page_size
            if self.enable_staging:
                # Staging identifies chunks positionally against a uniform
                # prefetched grid, so non-last sends must end on a grid
                # boundary; the remainder rides with the next send.
                grid_tokens = staging_grid_tokens(
                    get_schedule().chunked_prefill_size, page_size
                )
                base = req.disagg_decode_prefix_len
                end_idx = base + ((end_idx - base) // grid_tokens) * grid_tokens
```

两条规则值得记住：

1. **非最后一个 chunk 必须页对齐**。`end_idx - end_idx % page_size` 把不足一页
   的尾巴留到下一次发送。decode 的分配器以页为最小单位：`free_segment` 要求
   `start_pos % page_size == 0` 并按 `free_index[::page_size]` 整页归还
   （`python/sglang/srt/mem_cache/allocator/paged.py:378-390`），半页既不能单独
   归还，也不能被下一次分配复用。
2. **staging 模式还必须按 grid 对齐**。开启 `SGLANG_DISAGG_STAGING_BUFFER`
   后，发送端先把页聚到一块 staging buffer，再一次性写给远端；这要求 chunk 的
   位置在预取网格上可预测（`common/staging_buffer.py:388` 起）。

`last_chunk` 的语义不只是"最后一块"：它是**提交点**。校验和、metadata
（`set_buf(req)`）、首 token 都在这一刻写进 buffer，decode 只有看到
`last_chunk` 的完成信号才会认为 KV 完整。

### 3.5 decode：预分配、发 metadata、等完成

decode 侧的入口是 `DecodePreallocQueue.add`（`python/sglang/srt/disaggregation/decode.py:1135-1180`）。它先做
KV 容量检查，再 `_create_receiver_and_enqueue`：

```python
        if is_retracted:
            req.retraction_mb_id = None
            move([req], self.retracted_queue)
        else:
            decode_req = self._create_receiver_and_enqueue(
                req, is_rebootstrap=is_rebootstrap
            )

            # NOTE: fake transfer does not need to resolve prefill dp rank in the pending queue
            if _is_fake_transfer(req):
                decode_req.kv_receiver.init(0)
                return

            # Fast path: cache-only lookup, no network calls
            prefill_dp_rank = self._resolve_prefill_dp_rank(req)
            logger.debug(f"prefill_dp_rank: {prefill_dp_rank}")
            if prefill_dp_rank is not None:
                self._init_receiver(decode_req, prefill_dp_rank)
                return

            decode_req.awaiting_prefill_dp_rank = True
```

`_create_receiver_and_enqueue`（`python/sglang/srt/disaggregation/decode.py:1232-1253`）用 `get_kv_class` 按
`transfer_backend` 取 receiver 类，构造后放进队列。`_resolve_prefill_dp_rank`
优先查本地缓存的 `prefill_info_table`；查不到就异步向 bootstrap 查（慢路径），
所以这里没有阻塞的网络调用。

`move_preallocated`（`python/sglang/srt/disaggregation/decode.py:1674`）是真正分配目标页的地方。它先算出可用
token 预算（要扣掉 running batch、HiCache 预留、in-flight 预留），再逐请求
`_match_prefix_and_lock`、`_pre_alloc`、`_send_kv_metadata`。这中间的容量检查
在 `python/sglang/srt/disaggregation/decode.py:1880-1930`：如果预算不够，就 `break`，把请求留在队列里等下一轮，
而不是硬塞导致 OOM。

`_send_kv_metadata`（`python/sglang/srt/disaggregation/decode.py:2388-2490`）把 `kv_indices`、metadata buffer 下标
和 state indices 发给 prefill。它还处理 overlap：如果当前有 forward 在跑，就用
一个 CUDA event 把发送推迟到 forward 之后，避免 prefill 的 RDMA 写到正在被
forward 复用的页。

### 3.6 完成：Success → commit → 进 decode 队列

decode 的 `DecodeTransferQueue.move_transferred` 每轮 poll receiver：`Success`
分支先 `_commit_transfer_to_req`，再 `end_network_transfer`，然后把请求移进
`waiting_queue`（`python/sglang/srt/disaggregation/decode.py:3782-3800`）：

```python
            elif poll == KVPoll.Success:
                # …
                self._commit_transfer_to_req(decode_req)
                # The peer wrote its last byte.
                end_network_transfer(
                    kv_storage_of(
                        self.tree_cache.req_to_token_pool,
                        self.tree_cache.token_to_kv_pool_allocator,
                    ),
                    decode_req.req,
                )
                indices_to_remove.add(i)
```

`_commit_transfer_to_req`（`python/sglang/srt/disaggregation/decode.py:3428-3530`）从 metadata buffer 读回首 token、
logprob、`bootstrap_room`，校验 room 后追加到 `req.output_ids`；`is_rebootstrap`
时丢弃 prefill 采的 token。之后请求成为普通 decode 请求，
`process_batch_result_prebuilt`（`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:194-215`）决定首 token
的流式时机：`admission` 立刻发，`first_decode` 等第一次 decode 输出一起发——差别
只是 TTFT/TPOT 的记账位置（见第 20 章）。

### 3.7 失败路径

传输失败有三种典型来源，处理方式不同：

1. **握手失败**。`_update_handshake_waiters`（`python/sglang/srt/disaggregation/decode.py:1468-1519`）在
   `KVPoll.Failed` 时调用 `failure_exception()`，拼进 `prepare_abort(...)`，并给
   `num_bootstrap_failed_reqs_total` 加一；来自其它 rank 的异常标
   `is_from_another_rank`，只记 debug，避免刷屏。
2. **超时**。`SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` 与
   `SGLANG_DISAGGREGATION_WAITING_TIMEOUT`（默认都 300 秒）分别管 bootstrap 和
   decode 等待；`KVTransferError`（`python/sglang/srt/disaggregation/common/conn.py:113-128`）带 room 与原因。
3. **内容不对**。开了 `--disaggregation-enable-kv-checksum` 后，decode 在进入
   batch 前重算 Adler-32，见 3.8。

### 3.8 校验和：只在能比较的时候比较

`_verify_kv_checksums`（`python/sglang/srt/disaggregation/decode.py:4319-4395`）的关键不是算，而是**跳过条件**：

```python
        for i, req in enumerate(batch.reqs):
            expected = req.expected_kv_checksum
            if (
                expected == 0
                or is_health_check_req(req)
                or not kv_manager.should_verify_kv_checksum(_bootstrap_addr(req))
            ):
                continue
            # Verified once. A retraction restores the row after decode has
            # written its own tokens into the last page, so the handoff digest
            # no longer describes it.
            req.expected_kv_checksum = 0
            seq_len = len(req.origin_input_ids)
            # The tree cache owns [0, cache_protected_len): the prefix this
            # decode promised at bootstrap, so prefill sent and digested only
            # what follows it.
            start_idx = req.kv.cache_protected_len
            page_indices_gpu = page_indices_for_request(self, req, seq_len, start_idx=start_idx)
            state_indices = state_indices_for_request(self, req, seq_len, start_idx=start_idx)
            actual = computer.compute(page_indices_gpu, state_indices)
```

三个细节：

- `expected == 0` 表示"没有可比较的摘要"（prefill 没算，或布局签名不一致）。
  `should_verify_kv_checksum` 在基类返回 `True`，后端可以覆盖：TP 宽度不同时
  decode 只收到切片，摘要天然不可比。
- 只对 `[cache_protected_len, seq_len)` 计算。decode 如果开了 radix cache，它
  在 bootstrap 时已经承诺了一段前缀，prefill 不会再发那段；两边的摘要范围必须
  对齐。
- 损坏是 per-rank 的，所以先 `all_reduce_flags(..., ReduceOp.MAX)` 统一"哪些
  请求要丢"，再 `filter_batch`。否则各 rank 的 batch 不一致，下一个 collective
  会挂死。

校验失败在 CI 里直接 `raise RuntimeError`，在线服务里只 abort 这一个请求
（`python/sglang/srt/disaggregation/decode.py:4387-4410`）。这个选择是刻意的：单个请求损坏说明硬件/传输有问题，
但不应让整个引擎崩掉。

## 四、模块划分与抽象

### 4.1 目录结构：协议、后端、随行数据

`disaggregation/` 的 51 个文件可以按职责分成四层：

| 层 | 文件 | 职责 |
|---|---|---|
| 协议基类 | `base/conn.py` | `KVArgs`、`KVPoll`、`BaseKVManager/Sender/Receiver/BootstrapServer` |
| 公共协议 | `common/conn.py`、`common/bootstrap.py` | 拓扑解析、metadata buffer、状态机、abort/ack、PP 一致性 |
| 角色逻辑 | `prefill.py`、`decode.py`、`role_switch.py` | 两条队列、调度循环接入、运行时角色切换 |
| 传输后端 | `mooncake/`、`nixl/`、`mori/`、`ascend/`、`fake/` | 具体 RDMA/UCX 实现 |
| 辅助 | `checksum.py`、`utils.py`、`staging_buffer.py` | 校验、类装配、暂存缓冲 |
| 编码器分离 | `encoder/` | 多模态 encoder 的独立部署（EPD） |

`get_kv_class`（`python/sglang/srt/disaggregation/utils.py:1106-1226`）是唯一的装配点：给定 `TransferBackend` 和
`KVClassType`（manager/sender/receiver/bootstrap_server/kvargs）返回对应类。加
新后端只需实现这五个角色并在枚举里加一项，`prefill.py`/`decode.py` 不用改。

### 4.2 协议与传输分离

`python/sglang/srt/disaggregation/transport/base.py:1-9` 的模块注释把边界写死了：

```
The protocol (KVManager / KVSender / KVReceiver) decides which bytes move where
and when; a Transport copies bytes between registered buffers and reports
transfer status. Only the KVManager holds and calls it. Request identity,
topology, state types, protocol timeout and retry policy, staging lifecycle and
decode completion signaling stay in the protocol.
```

`Transport` 的接口只有 `register`、`deregister`、`write`、`status`、`close`，
`write` 接收 `(remote, src, dst, ranges)`：`remote` 是对端注册时拿到的句柄，
`ranges` 是 `(src_offset, dst_offset, length)` 的二维数组（`python/sglang/srt/disaggregation/transport/base.py:66-88`）。`Status` 只有
`PENDING`/`DONE`/`FAILED`，且 `DONE` 的语义是"所有字节都已落盘且没有在途"，
`FAILED` 的语义是"在 T_err 内不再碰内存"。这两个界是上层做内存复用/释放的
依据——不是"大概完成了"。

### 4.3 后端差异

| 后端 | 典型传输 | 适用 | 代码 |
|---|---|---|---|
| Mooncake | RDMA / TCP | 生产默认，支持多网卡、EFA | `disaggregation/mooncake/` |
| NIXL | UCX/libfabric | 需要统一访问多种存储/网络插件 | `disaggregation/nixl/` |
| MORI | RDMA | AMD 生态 | `disaggregation/mori/` |
| Ascend | HCCL/HDC | NPU | `disaggregation/ascend/` |
| fake | 不传 | 单元测试、CI 的快速通路 | `disaggregation/fake/` |

`fake` 后端（`FAKE_BOOTSTRAP_HOST = "2.2.2.2"`，`python/sglang/srt/disaggregation/mode.py:5`）
让 `test/registered/disaggregation/` 的协议测试在没有 RDMA 的机器上也能跑，是测试替身。

### 4.4 `srt/connector/` 是另一件事

`srt/connector/` 只有 10 个文件、718 行（`find … -type f | xargs wc -l`），抽象的是**模型权重/文件的来源**：
`BaseConnector` 提供 `pull_files`/`get_local_dir`，`BaseFileConnector` 提供
`glob`，`BaseKVConnector` 提供 `get/set/list`（`python/sglang/srt/connector/base_connector.py:13-97`），
实现有 HF、S3、Azure、Redis、remote instance。它和 PD 的 KV 传输没有调用关系。

两者都叫 "connector"，但 `srt/connector/` 是**加载期**的权重连接器；KV 传输的
抽象在 `disaggregation/base/conn.py` 与 `get_kv_class`。看 import 就能分辨。

## 五、HiCache：把 RadixAttention 延伸到 host 与 disk

### 5.1 三层与所有权

HiCache 把 KV 分成三层（官方文档 `advanced_features/hicache_design`）：

| 层 | 介质 | 作用域 | 谁持有 |
|---|---|---|---|
| L1 | GPU HBM | 单实例 | `RadixCache` + `MHATokenToKVPool` |
| L2 | host DRAM | 单实例、本节点 | `HostKVCache`（`mem_cache/pool_host/`） |
| L3 | 分布式存储 | 取决于后端配置 | `HiCacheStorage` 实现 |

关键结论：**L2 不跨实例共享**。`--hicache-ratio`/`--hicache-size` 只增大本实例
私有 L2；跨实例复用必须走 L3，且后端要指向同一命名空间。

### 5.2 树节点与三层元数据

RadixAttention 的每个树节点对应一段连续 token 的 KV。HiCache 扩展的是节点的
**位置信息**：这段 KV 现在在 L1、L2、L3，还是同时在几层。`HostKVCache` 用
`host_indices` 表示 L2 中的页，`HiCacheController` 负责 L1↔L2 的拷贝（`write` 函数体）：

`python/sglang/srt/managers/cache_controller.py:1092-1113`：

```python
        host_indices = self.mem_pool_host.alloc(len(device_indices))
        if host_indices is None:
            return None
        self.write_queue.append(
            CacheOperation(host_indices, device_indices, node_id, priority)
        )
        self.start_writing()
        return host_indices
```

`alloc` 失败返回 `None`，上层据此淘汰或放弃；`start_writing` 合并队列
（`merge_ops`），用 `l2_transfer_engine` 的 device→host stream 异步拷贝，并把
`HiCacheAck` 推进 `ack_write_queue`（`python/sglang/srt/managers/cache_controller.py:1113-1148`）。**write
返回时数据还没到 host**：返回的是 host 页索引，完成由 ack 队列报告。

### 5.3 备份的调用点：请求结束后，按节点粒度

`python/sglang/srt/mem_cache/unified_radix_cache.py:2373-2400` 的 `_execute_kv_backup` 是备份入口：

```python
    def _execute_kv_backup(self, node_id, device_value, comp_xfers, sidecar_xfers):
        """Execute Backup action."""
        kv_tokens = len(device_value)
        # …
        host_avail = self.cache_controller.mem_pool_host.available_size()
        if host_avail < kv_tokens:
            needed = kv_tokens - host_avail
            if self.evict_host(needed) < needed:
                return None
        # …
        return self.cache_controller.write(
            device_value,
            node_id=node_id,
            extra_pools=aux_xfers or None,
            flush=False,
            **shard_kwargs,
        )
```

这里有两个不变量：host 空间不足时**先淘汰 host 上最冷的页**，淘汰不够就放弃
这次备份（返回 `None`），绝不覆盖仍被引用的页；`node_id` 把 host 页反向绑定到
树节点，回填时才能把页挂回正确的位置。

### 5.4 L3：`HiCacheStorage` 的接口

`python/sglang/srt/mem_cache/hicache_storage.py:397-450` 的 `HiCacheStorage` 是 L3 的唯一接口。旧接口是
`get/set/exists/batch_*`，新接口是 `batch_get_v2/batch_set_v2/batch_exists_v2`，
用 `PoolTransfer` 描述"哪个池的哪些页"：

```python
    def register_mem_pool_host(self, mem_pool_host: HostKVCache):
        self.mem_pool_host = mem_pool_host
```

注册顺序是有语义的：先 `register_mem_pool_host`（锚点池），再对每个子池调
`register_mem_host_pool_v2`，全部注册完调一次 `on_host_pools_registered`。
需要一次性知道完整池集合的后端（例如远端 cache manager）必须在这个回调里
finalize，否则会拿到不完整的规格（`python/sglang/srt/mem_cache/hicache_storage.py:442-450`）。

### 5.5 文件后端：原子发布与部分页

`HiCacheFile` 是理解 L3 语义的最好样本。`set`（`python/sglang/srt/mem_cache/hicache_storage.py:1153-1166`）
在 unified 布局下逐 chunk 写，最后 `exists(key)` 确认整页齐全；`_set_file`
（`1169-1206`）用"临时文件 + `os.replace`"保证读者永远看不到半个对象：

```python
            # …
            tmp_path = os.path.join(self.file_path, f".{uuid.uuid4().hex}.tmp")
            value.contiguous().view(dtype=torch.uint8).numpy().tofile(tmp_path)
            os.replace(tmp_path, tensor_path)
            self._evictor.commit(suffixed)
```

`get`（`1101-1117`）先把整页读进 `scratch`，任何一个 chunk 缺失就返回 `None`，
避免把"部分恢复"的页交给上层：

```python
        # …
        scratch = torch.empty_like(target_location)
        for suffixed, chunk in self._page_chunks(key, scratch):
            if self._get_file(suffixed, chunk) is None:
                return None
        target_location.copy_(scratch)
        return target_location
```

这两段定义了 L3 的**页原子性**：一页要么完整可见，要么不存在；上层因此可以按页
做命中计数，不必处理半页。

### 5.6 预取：L3 → L2，再按层回填 L1

`HiCacheController.prefetch`（`python/sglang/srt/managers/cache_controller.py:1312-1327`）只是把
`PrefetchOperation` 放进 `prefetch_queue`，真正的 I/O 在
`prefetch_io_aux_func`/`prefetch_thread_func`。调度器在请求进入等待队列时调用
`prefetch_from_storage`（`python/sglang/srt/mem_cache/unified_radix_cache.py:2785`）：先判断本地 L1/L2 命中
到哪、L3 还差多少页，超过 `prefetch_threshold` 才发起。

回填到 L1 按层进行：`HostKVCache.load_to_device_per_layer`（`python/sglang/srt/mem_cache/pool_host/base.py:688-703`）
由 attention 层在 forward 到第 N 层时调用，`LayerLoadingEvent`/`LayerDoneCounter`
（`python/sglang/srt/managers/cache_controller.py:83-127`）保证第 N 层数据到齐才计算该层，把拷贝藏在上层
计算后面——这就是 compute-transfer overlap。

### 5.7 与 PD 的组合

prefill 和 decode 都可以开 HiCache：prefill 侧命中可直接省掉计算，算完还能把
新 KV 写回 L3；decode 侧命中可避免重复传输，输出也能写回 L3。但两者不是正交的：
`prefill_complete` 分配策略明确不支持 decode HiCache（`pd_disaggregation.mdx`
的限制列表）。读配置时要按限制矩阵核对，不能假设"两个开关都打开就一定更快"。

## 六、端到端算例：4k prompt + 200 输出

### 6.1 KV 字节数

以 Llama-3-8B 为例（假设：32 层、8 个 KV head、head_dim=128、FP16）：

$$
\text{bytes/token} = 2 \times L \times H_{kv} \times D \times \text{dtype}
= 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072 \text{ B} = 128 \text{ KiB}
$$

- prompt 4,096 token：`4096 × 128 KiB = 512 MiB`
- 生成 200 token 后总序列 4,296 token：`4296 × 128 KiB ≈ 537 MiB`
- 每次 decode 步要读的 KV：约 `4296 × 128 KiB ≈ 537 MiB`（每步读全序列）

实现里这个数就是 host pool 的 `item_bytes`/`size_per_token`
（`python/sglang/srt/mem_cache/memory_pool_host.py:274`、`:289`）；`_transfer_num_bytes` 也直接用它
（`python/sglang/srt/managers/cache_controller.py:1150-1152`）：

```python
    def _transfer_num_bytes(self, op: CacheOperation) -> int:
        return len(op.device_indices) * self.mem_pool_host.size_per_token
```

### 6.2 传输时间

图 19-2 里那条 "RDMA 写入目标页" 的箭头，传的就是下面这个数：4k token =
512 MiB = 4,294,967,296 bit。不同链路的理论下界：

| 链路 | 有效带宽 | 512 MiB 传输时间 |
|---|---|---|
| 25 GbE | 3.1 GB/s | ≈ 173 ms |
| 100 GbE | 12.5 GB/s | ≈ 43 ms |
| 200 Gbps RDMA | 25 GB/s | ≈ 21 ms |
| 400 Gbps RDMA | 50 GB/s | ≈ 10.7 ms |

公式：`t = bytes × 8 / bandwidth_bps`。实际还要加建链、注册内存、协议头与重传，
真实值通常比表里大 20%–100%。这也是 PD 通常要求 RDMA 的原因：25 GbE 下 173 ms
已与 prefill 的 218 ms 同量级，而 400 Gbps 下只有 10.7 ms。

### 6.3 两侧耗时（数量级估算）

prefill 的计算量近似 `2 × N_params × T_prompt`（忽略 attention 的二次项）：

$$
2 \times 8\times10^9 \times 4096 \approx 6.55\times10^{13} \text{ FLOP}
= 65.5 \text{ TFLOP}
$$

按单卡有效 300 TFLOPS（FP16，含利用率损失）算约 **218 ms**；加 attention 的
`O(T²)` 项和 kernel 启动，实测通常在 250–400 ms。

decode 每 token 的计算量约 `2 × N_params = 16 GFLOP`，但瓶颈是显存带宽：
每步要读约 16 GB 权重 + 537 MiB KV。按 3 TB/s HBM 算：

- 权重：`16 GB / 3 TB/s ≈ 5.3 ms`
- KV：`0.537 GB / 3 TB/s ≈ 0.18 ms`
- 单请求单步约 **5.5 ms**（batch 内多个请求摊薄权重读取）

200 个 token ≈ **1.1 s**（单请求、无 batch 摊薄；实际服务中 batch 会把权重
读取摊到多个请求上，TPOT 显著低于这个数）。

### 6.4 拆与不拆的账

- 不拆：prefill 的 218 ms 挤占 decode，TPOT 出现尖峰；但省掉 512 MiB 传输。
- 拆：218 ms + 10–43 ms + 1.1 s。400 Gbps 下额外约 10 ms（占 1.3 s 的 1%）；
  25 GbE 下额外 173 ms，不可忽略。

所以 PD 的收益取决于 prompt/输出长度、batch 摊薄与互联带宽；长 prompt + 短输出
（RAG、摘要）受益最大，短 prompt + 长输出要谨慎。

## 七、边界、并发与错误路径

### 7.1 超时与重试

- `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`（默认 300 s）：prefill 等 decode
  metadata 的上限。
- `SGLANG_DISAGGREGATION_WAITING_TIMEOUT`（默认 300 s）：decode 等 prefill 完成
  的上限；`prefill_complete` 下 admission 与发送目标地址各自重新计时。
- `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT`（默认 30 s）：abort
  后等对端停止写入的上限。

超时后请求被 abort，客户端收到 5xx；decode 用 `HTTPStatus.INTERNAL_SERVER_ERROR`，
prefill 的容量检查用 `BAD_REQUEST`。

### 7.2 Host 内存不足

HiCache 备份在 host 不足时先淘汰再放弃（5.3 节），不会 OOM。PD decode 若开了
host receive（`--disaggregation-decode-host-receive-threshold` < 1），
`_pre_alloc_host`（`python/sglang/srt/disaggregation/decode.py:2491`）会预留 `host_reserved_tokens`，失败则退回
device 或等待。该阈值默认 1.0，即**默认不启用**。

### 7.3 并发与顺序

- 一个 room 同时只能有一个请求（2.3 节）；room 复用必须等 `close`。
- decode 的 metadata buffer 下标是有限资源（`ReqToMetadataIdxAllocator`）；
  泄漏会让后续请求永远等不到 buffer。
- PP > 1 时 `poll_and_all_reduce_prefill_pp`（`python/sglang/srt/disaggregation/utils.py:126-186`）
  按 MIN 合并各 stage；decode 侧靠 `pp_good_rids`/`pp_bad_rids` 共识
  （`python/sglang/srt/disaggregation/decode.py:1468-1519`）。
- 角色切换要求后端实现 `teardown()` 且 `supports_role_switch=True`（`python/sglang/srt/disaggregation/base/conn.py:188-200`）。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/disaggregation/base/conn.py` | 352 行 | `KVArgs`、`KVPoll`、四个基类 |
| `python/sglang/srt/disaggregation/common/conn.py` | 3812 行 | 拓扑、metadata、状态机、abort/ack |
| `python/sglang/srt/disaggregation/prefill.py` | 2341 行 | bootstrap 队列、发送、失败处理 |
| `python/sglang/srt/disaggregation/decode.py` | 4623 行 | 预分配、接收、commit、校验 |
| `python/sglang/srt/mem_cache/hicache_storage.py` | 1445 行 | L3 接口与文件后端 |
| `sgl-router/src/server/routes/chat/forward.rs` | 1341 行 | P/D 双发与 bootstrap 注入 |

## 常见误读

**误读 1：decode 会把请求转发给 prefill。**
实际是 router 把同一个请求分别发给 P 和 D，并注入同一个 `bootstrap_room`；
decode 只通过 bootstrap 找到 prefill 的传输端点（`sgl-router/src/server/routes/chat/forward.rs:215-235`）。

**误读 2：`srt/connector/` 是 KV connector。**
它是模型权重/文件连接器（HF/S3/Azure/Redis）；KV 传输抽象在
`disaggregation/base/conn.py` 与 `get_kv_class`。

**误读 3：HiCache 的 host pool 是跨机共享的 L2。**
L2 是单实例私有的 host 内存；跨实例共享只能通过 L3，且后端要配置同一命名空间。

**误读 4：`--disaggregation-enable-kv-checksum` 打开就一定校验。**
TP 宽度/布局不同、摘要为 0、健康检查、重试恢复的请求都会被跳过。校验只覆盖
prefill 实际发送的那段页。

## 自测

1. 为什么 prefill 实例要自己采样第一个 token，而不是让 decode 采样？
2. `bootstrap_room` 和 `rid` 的区别是什么？为什么 room 不能跨请求复用？
3. `_send_kv_chunk` 为什么要把非最后一个 chunk 截到页边界？staging 模式下为什么
   还要按 grid 对齐？
4. 校验和为什么只覆盖 `[cache_protected_len, seq_len)`？什么情况下会跳过？
5. HiCache 的 `write` 返回时数据在哪？谁负责报告完成？
6. 4k prompt、Llama-3-8B、FP16 的 KV 是多少字节？400 Gbps RDMA 下传输下界是
   多少？
7. 如果 decode 的 `move_preallocated` 预算不够，请求会怎样？为什么不能硬塞？

<details>
<summary>参考答案</summary>

1. prefill 已经算出最后一个 prompt token 的 logits，采样成本可忽略；decode 重算
   会多一次 forward，且它在 KV 到齐前无法开始。首 token 走 metadata buffer。
2. `rid` 是请求标识，两侧可以不同；`room` 是传输层的会合键，由 router 生成，
   一个 room 只服务一个请求，复用会让迟到的端点/写操作落到错误的请求上。
3. 截到页边界避免 decode 收到无法释放/复用的半页；staging 模式还要让 chunk 落在
   预取网格上才能被对端按位置识别，余数留到下一次发送。
4. decode 可能已有 radix cache 的前缀，prefill 不发那段，只对实际发送的页计算才
   能比较；`expected == 0`、健康检查、签名不匹配、重试恢复都会跳过。
5. 数据还在 device→host 的异步拷贝队列里；返回的是 host 页索引，完成由
   `HiCacheAck`（`ack_write_queue`）报告。
6. `2 × 32 × 8 × 128 × 2 = 131072 B = 128 KiB/token`；4096 token = 512 MiB；
   400 Gbps = 50 GB/s，下界 `512 MiB / 50 GB/s ≈ 10.7 ms`。
7. 请求留在队列里等下一轮（`break`），不能硬塞，否则 running batch 可能在
   decode 中 OOM，而 in-flight 请求又不可 retract。

</details>

## 延伸阅读

- `advanced_features/pd_disaggregation`（docs 站）：部署、Mooncake/NIXL、
  `prefill_complete` 分配策略、单 token 请求的特殊路径。
- `advanced_features/hicache_design`：三层结构、预取策略、写回
  策略、MLA 写回优化、L3 后端清单。
- `advanced_features/hicache_best_practices`：容量与页大小的调参。
- `advanced_features/epd_disaggregation`：多模态 encoder 的分离。
- 第 9 章与第 10 章：树与内存池的内部结构。
- 第 20 章：PD 各阶段的指标（`prefill_transfer_kv_cache`、`decode_waiting` 等）。
