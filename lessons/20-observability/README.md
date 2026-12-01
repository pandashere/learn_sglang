# 第 20 章：可观测性与性能

一个服务"变慢了"，可能慢在六个完全不同的地方：请求在网关排了 80 ms；tokenize
花了 5 ms；scheduler 的等待队列太长；prefill 的 chunk 太小；decode 的 KV 池快满导致
频繁抢占；或者 GPU 根本没吃饱、CPU 在两次 forward 之间空转。只看一个端到端
P99 数字，这六种原因长得一模一样。

SGLang 的可观测性就是为"把它们分开"而建的：请求在进程边界上被打了十来个时间戳，
scheduler 每 40 个 decode step 打一行 stats，Prometheus 暴露 gauge/histogram，
benchmark 脚本再在客户端侧独立测一遍。本章回答：这些指标各自的**定义与口径**
是什么、时间戳在哪个进程打、一行 stats 里的每个字段怎么读、`/metrics` 与日志为
什么会对不上、`benchmark/` 的四个工具分别在量什么，以及拿到一条异常曲线后怎么
按"证据 → 结论 → 处置"排查。

不读这一章，你会在三个地方卡住：把 TTFT 当成"prefill 耗时"（它包含排队和
tokenize）；拿两次不同参数的 benchmark 数字直接比较；看到 `/metrics` 的
`cache_hit_rate` 和日志里的 `#cached-token` 对不上就以为有 bug。

本章与[第 3 章 请求生命周期](../03-request-lifecycle/README.md)、[第 7 章 调度器](../07-scheduler/README.md)
的分工：那两章讲请求怎么走、batch 怎么排；本章只讲**这条路径上哪里打了点、
点与点之间怎么算**，以及怎么用这些数定位瓶颈。profiler 的火焰图分析不在本章
展开，只给入口。

## 本课定位

### 你将学会

- 用公式定义 TTFT、TPOT、ITL、E2E、queue time、prefill latency、cache hit rate，
  并指出每个量的起止时间戳与源码坐标。
- 区分 `APIServerReqTimeStats` 与 `SchedulerReqTimeStats`：谁在哪个进程、哪些
  字段能跨进程比较、为什么 PD 的两条链路不一样。
- 读懂 `Decode batch, #running-req: ...` 与 `Prefill batch, #new-seq: ...` 两行
  日志的每个字段。
- 解释 `/metrics` 的 gauge 与日志的区间统计为什么口径不同（per-report vs
  cumulative/window），以及 `cache_hit_rate` 的双重语义。
- 用 `sglang.benchmark.serving`/`offline_throughput`/`one_batch` 做三类基准，并
  说明为什么它们的数字不可直接比。
- 按排查表把"吞吐低/TTFT 高/TPOT 抖动/命中低/KV 不足/CPU 瓶颈"落到具体指标与
  处置动作。
- 手算一次请求的时间切片，并逐项对上 TTFT 分解。

### 前置知识

- [第 3 章 请求生命周期](../03-request-lifecycle/README.md)：HTTP → TokenizerManager
  → Scheduler → Worker → Detokenizer 的进程边界。
- [第 7 章 调度器](../07-scheduler/README.md)：`event_loop_overlap`、prefill/decode
  批、chunked prefill。
- [第 10 章 KV 内存池](../10-kv-memory-pool/README.md)：`token_usage`、
  `kv_available_tokens` 的含义。
- 知道 Prometheus 的 counter/gauge/histogram 与分位数（p50/p99）的区别即可。

### 本章不深入

- OpenTelemetry trace 的 span 树与 OTLP 导出，只提入口，不展开。
- 各模型的 MFU 估算公式（`enable_mfu_metrics`），只在日志字段里点名。
- 性能回归的 CI 判定（`test/registered/perf/`）留给第 21 章。
- profiler 的 kernel 级分析见 `docs/docs/developer_guide/benchmark_and_profiling`。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 首 token 延迟 | TTFT | 请求进入到第一个输出 token 到达客户端 | `get_first_token_latency` |
| 每输出 token 时间 | TPOT | 首 token 之后平均每个 token 的耗时 | `get_time_per_output_token` |
| token 间隔 | ITL | 相邻两个输出 chunk 的间隔 | `observe_inter_token_latency` |
| 端到端 | E2E | 请求进入到最后一个 token 发出 | `get_e2e_latency` |
| 排队时间 | queue time | 进入等待队列到被调度执行 | `wait_queue_entry_time` |
| 预填充延迟 | prefill latency | 进入 forward 到 prefill 完成 | `prefill_finished_time` |
| 命中率 | cache hit rate | 命中前缀 token / 总输入 token | `cache_hit_rate` |
| 运行/等待队列 | running / waiting | 正在 decode 的请求数 / 排队请求数 | `SchedulerStats` |
| 抢占 | retract / preempt | KV 不足时把运行中的请求退回等待 | `num_retracted_reqs` |
| 中止 | abort | 请求因错误/取消提前结束 | `num_aborted_requests_total` |
| 采集器 | collector | 把 stats 写成 Prometheus 指标的类 | `SchedulerMetricsCollector` |
| 直方图 | histogram | 按 bucket 累计的分布，用于算分位数 | `sglang:time_to_first_token_seconds` |

## 一、指标的定义与采集点

### 1.1 指标不是"一个数"，是一组时间戳的差

SGLang 的请求计时分两套结构，分别在两个进程：

- `APIServerReqTimeStats`（`python/sglang/srt/observability/req_time_stats.py:410-417`）
  在 TokenizerManager 进程，记录客户端视角的时间：

  ```python
  class APIServerReqTimeStats(ReqTimeStatsBase):
      # get by time.perf_counter()
      created_time: float = 0.0
      finished_time: float = 0.0
      first_token_time: float = 0.0
      last_time: float = 0.0
      tokenize_finish_time: float = 0.0
      api_server_dispatch_time: float = 0.0
      api_server_dispatch_finish_time: float = 0.0
      response_sent_to_client_time: float = 0.0
  ```

- `SchedulerReqTimeStats`（同文件 `677-730`）在 Scheduler 进程，记录引擎内部
  各阶段。它的类注释就是本章的骨架：

  ```python
  Unified: wait_queue -> forward -> completion
  Prefill: bootstrap_queue -> wait_queue -> forward -> transfer_queue -> completion
  Decode: prealloc_queue -> transfer_queue -> wait_queue -> forward -> completion
  ```

  PD 下这两条链怎么被拆开、各自有哪些队列，见[第 19 章 §2.4](../19-disaggregation-hicache/README.md)。

**为什么不能合并成一套**：两个进程的 `perf_counter()` 起点不同，绝对值不可比；
跨进程只传**派生量**（`SchedulerOutputTimeStats` 里的 `queue_time`、
`forward_entry_time` 转成 realtime、`prefill_finished_time`），由 API 侧拼进
`meta_info` 的 TTFT 分解（`python/sglang/srt/observability/req_time_stats.py:547-576`）。

图 20-1 把一次请求的时间戳、聚合器与导出点画在一起。

![图 20-1 指标采集点：时间戳、聚合器与导出](img/fig-1-arch.svg)

图 20-1 指标采集点：时间戳、聚合器与导出。

### 1.2 六个核心量的公式

| 指标 | 公式 | 源码 |
|---|---|---|
| TTFT | `first_token_time - created_time` | `get_first_token_latency`（`python/sglang/srt/observability/req_time_stats.py:499-501`） |
| E2E | `finished_time - created_time` | `get_e2e_latency`（`503-505`） |
| TPOT | `(finished_time - first_token_time) / (completion_tokens - 1)` | `get_time_per_output_token`（508-517） |
| ITL | 本次 chunk 到达时间 − `last_time`，再除以本 chunk 的新 token 数 | `observe_inter_token_latency` |
| queue time | `forward_entry_time - wait_queue_entry_time` | `get_queueing_time`（1139） |
| cache hit | 命中 token / 总输入 token（每次 prefill 报告） | `python/sglang/srt/managers/scheduler_components/metrics_reporter.py:841-849` |

TPOT 的实现有三个守卫（`python/sglang/srt/observability/req_time_stats.py:508-517`）：`first_token_time <= 0`
（还没出首 token）、`completion_tokens <= 1`（只有首 token）、`decode_latency <= 0`
都返回 `None`。这解释了为什么"只生成 1 个 token"的请求没有 TPOT 指标——分母是 0。

ITL 的实现要注意"一个 chunk 可能含多个 token"：投机解码一次可能吐出 k 个 token，
`observe_inter_token_latency` 先做 `internval / num_new_tokens`，再按 token 数累加
bucket（`python/sglang/srt/observability/metrics_collector.py:2290-2312`）。如果直接拿 chunk 间隔当 ITL，会把
投机解码的收益算没。

图 20-2 把一次请求的时间切片与指标映射画成时序：哪些点进 TTFT、哪些点进 ITL、
哪一段是 TPOT 的分子。

![图 20-2 一次请求的时间切片与指标映射](img/fig-2-flow.svg)

图 20-2 一次请求的时间切片与指标映射。

### 1.3 采集点在哪

具体的"打点"位置：

| 时间戳 | 谁写 | 源码 |
|---|---|---|
| `created_time` | TokenizerManager 建 `APIServerReqTimeStats` 时 | `python/sglang/srt/managers/tokenizer_manager.py:4752` |
| `tokenize_finish_time` | tokenize 完成 | `python/sglang/srt/managers/tokenizer_manager.py:2009` |
| `api_server_dispatch_finish_time` | 请求写入 ZMQ 之后 | `python/sglang/srt/managers/tokenizer_manager.py:2216`、`2433` |
| `scheduler_recv_time` | Scheduler 收到 ZMQ | `python/sglang/srt/observability/req_time_stats.py:754-758` |
| `wait_queue_entry_time` | 进入 `waiting_queue` | `python/sglang/srt/observability/req_time_stats.py:819-844` |
| `forward_entry_time` | 即将执行 batch | `python/sglang/srt/observability/req_time_stats.py:845-884` |
| `prefill_finished_time` | prefill 结果处理 | `python/sglang/srt/observability/req_time_stats.py:897-939` |
| `completion_time` | 请求结束 | `python/sglang/srt/observability/req_time_stats.py:990-996` |
| `first_token_time` | 第一个输出 chunk 到达 API 层 | `python/sglang/srt/observability/req_time_stats.py:448-451` |
| `finished_time` | 最后一个 chunk | `python/sglang/srt/observability/req_time_stats.py:435-446` |

这些 setter 不是分散的"随手打点"：每个 setter 里同时做三件事——写字段、
维护 trace span、在需要时向 collector 上报阶段耗时。例如
`set_prefill_finished_time`（`python/sglang/srt/observability/req_time_stats.py:897`）会在 `metrics_is_observed`
为真的阶段上调用 `observe_per_stage_req_latency`。

### 1.4 阶段枚举：哪些阶段会被上报

`RequestStage`（`python/sglang/srt/observability/req_time_stats.py:155-265`）把请求生命周期切成可上报的阶段，
每个阶段带 `level`（trace 层级）和 `metrics_is_observed`（是否上报延迟直方图）：

```python
class RequestStage:
    # Tokenizer/gRPC Server
    TOKENIZE = RequestStageConfig(
        "tokenize",
        level=1,
    )
    API_SERVER_DISPATCH = RequestStageConfig(
        "api_server_dispatch",
        level=2,
    )
    # …
    PREFILL_WAITING = RequestStageConfig(
        "prefill_waiting",
        level=1,
        # equal to "observe_queue_time"
        metrics_is_observed=False,
    )
    # …
    # disaggregation prefill
    PREFILL_BOOTSTRAP = RequestStageConfig(
        "prefill_bootstrap",
        level=1,
        metrics_is_observed=True,
    )
    PREFILL_TRANSFER_KV_CACHE = RequestStageConfig(
        "prefill_transfer_kv_cache",
        level=1,
        metrics_is_observed=True,
    )
```

`PREFILL_WAITING` 的 `metrics_is_observed=False` 是一个刻意的选择：排队时间单独
走 `observe_queue_time`，避免和"prefill forward"混在同一个直方图里，否则
"prefill 慢"和"排队久"就分不开了。PD 的五个阶段
（`prefill_bootstrap`、`prefill_transfer_kv_cache`、`decode_prepare`、
`decode_waiting`、`decode_transferred`）同理，各自独立上报；`decode_bootstrap`
是 `decode_prepare` 之后的握手子阶段，单独计时。

### 1.5 queue 与 prefill 的分解

`compute_ttft_breakdown`（`python/sglang/srt/observability/req_time_stats.py:87-137`）把 TTFT 拆成四段：

```python
    if measured(prefetch_wait) and prefetch_wait >= 0:
        phases["storage_prefetch_wait"] = prefetch_wait
        if measured(queue_time) and queue_time >= prefetch_wait:
            phases["other_queue"] = queue_time - prefetch_wait
    if (
        measured(forward_entry)
        and measured(prefill_finished)
        and prefill_finished >= forward_entry
    ):
        phases["prefill_latency"] = prefill_finished - forward_entry
    if (
        num_retractions == 0
        and "prefill_latency" in phases
        and measured(received)
        and measured(queue_time)
        and queue_time >= 0
        and measured(ttft)
    ):
        before_queue = forward_entry - received - queue_time
        after_prefill = ttft - (prefill_finished - received)
        if before_queue >= 0 and after_prefill >= 0:
            phases["before_queue"] = before_queue
            phases["after_prefill"] = after_prefill
```

四段是：`before_queue`（tokenize + 网络 + 调度前的处理）、`other_queue`（除 L3
预取外的排队）、`prefill_latency`（forward 本身）、`after_prefill`（prefill 完成
到首 token 被 API 层看到，包含传输/组包/流式首包）。`num_retractions == 0` 是
必要守卫：被抢占/重试过的请求时间戳会重写，直接相减可能得到负值；函数宁可
不输出这两段，也不给出一个错误的分解。

## 二、`observability/` 的三个组件

### 2.1 `metrics_collector.py`：指标的注册与写值

`SchedulerMetricsCollector`（`python/sglang/srt/observability/metrics_collector.py:351`）在构造时创建全部
Prometheus 对象，在 `log_stats` 里把 `SchedulerStats` 的字段逐个写进 gauge
（`python/sglang/srt/observability/metrics_collector.py:1745-1890`）。`SchedulerStats`（`77-205`）是这条链路的
唯一数据契约，字段按主题分组：basics、内存池、投机、retract、PD、utilization、
LoRA、HiCache、routing key。

```python
@dataclass
class SchedulerStats:
    # Basics
    num_running_reqs: QueueCount = field(default_factory=QueueCount)
    num_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_grammar_queue_reqs: int = 0
    gen_throughput: float = 0.0
    cache_hit_rate: float = 0.0
    decode_sum_seq_lens: int = 0
    # …
    # PD disaggregation
    num_prefill_bootstrap_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_prefill_inflight_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_decode_prealloc_queue_reqs: QueueCount = field(default_factory=QueueCount)
    num_decode_transfer_queue_reqs: QueueCount = field(default_factory=QueueCount)
    kv_transfer_speed_gb_s: float = 0.0
    kv_transfer_latency_ms: float = 0.0
```

`QueueCount`（`57-75`）同时保存总数和按 priority 的分解；`_log_gauge_queue_count`
（`1508-1521`）会在启用优先级调度时展开成多个 label。这是为什么
`num_running_reqs` 的 Prometheus 序列可能带 `priority` label，而日志里只有一个
总数。

### 2.2 `req_time_stats.py`：请求级计时

这个文件有三个类：`APIServerReqTimeStats`、`SchedulerReqTimeStats`、
`EncoderReqTimeStats`（多模态 encoder 用）。它们共享 `ReqTimeStatsBase`
（`266-408`）的 trace 上下文与序列化逻辑。请求对象 `Req` 在 scheduler 侧持有
`SchedulerReqTimeStats`，在 tokenizer 侧持有 `APIServerReqTimeStats`，两者通过
`BatchStrOutput` 里的 `time_stats` 字段传递派生量。

`ReqTimeStatsBase.encode_json`/`decode_json`（`402-409`）让时间戳能跨进程/
跨 Ray 传输；`__getstate__`/`__setstate__`（`366-401`）处理 pickle 时 trace
上下文的恢复。这两个方法是"为什么时间统计不会在 IPC 后丢"的答案。

### 2.3 `func_timer.py`：函数级延迟

`func_timer.py` 只有 101 行，提供一个装饰器：

```python
def enable_func_timer():
    # We need to import prometheus_client after setting the env variable `PROMETHEUS_MULTIPROC_DIR`
    from prometheus_client import Histogram

    global enable_metrics, FUNC_LATENCY
    enable_metrics = True
    FUNC_LATENCY = Histogram(
        "sglang:func_latency_seconds",
        "Function latency in seconds",
        # captures latency in range [50ms - ~50s]
        buckets=exponential_buckets(start=0.05, width=1.5, length=18),
        labelnames=["name"],
    )
```

它只在 `--enable-metrics` 打开时启用，给少数关键函数（如 tokenize、HTTP 处理）
包一层耗时直方图。注意它的注释：async 版本多了一次 `await`，在高负载下测到的
是"含调度延迟的墙钟时间"，不是纯函数执行时间。

## 三、指标如何暴露：Prometheus 与日志

### 3.1 `/metrics` 的挂载

只有 `--enable-metrics`（默认 False）打开时，HTTP server 才挂载 `/metrics` 并
初始化 HTTP 中间件（`python/sglang/srt/entrypoints/http_server.py:328-333`）：

```python
    # Add prometheus middleware
    if get_observability().enable_metrics:
        add_prometheus_middleware(app)
        enable_func_timer()
        init_http_request_metrics()
```

挂载实现用 multiprocess collector（`python/sglang/srt/entrypoints/server_utils.py:59-69`）：

```python
def add_prometheus_middleware(app):
    # We need to import prometheus_client after setting the env variable `PROMETHEUS_MULTIPROC_DIR`
    from prometheus_client import CollectorRegistry, make_asgi_app, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    metrics_route = Mount("/metrics", make_asgi_app(registry=registry))
    # Workaround for 307 Redirect for /metrics
    metrics_route.path_regex = re.compile("^/metrics(?P<path>.*)$")
    app.routes.append(metrics_route)
```

`PROMETHEUS_MULTIPROC_DIR` 必须在 import `prometheus_client` **之前**设置，
否则多进程的计数器会各写各的、聚合不到一起。`server_utils.set_prometheus_multiproc_dir`
（`40-58`）在用户没设时创建临时目录，设了就沿用。

### 3.2 指标名与语义

常用的几组（全部以 `sglang:` 前缀）：

| 指标 | 类型 | 含义 |
|---|---|---|
| `time_to_first_token_seconds` | histogram | TTFT 分布 |
| `inter_token_latency_seconds` | histogram | ITL 分布 |
| `request_time_per_output_token_seconds` | histogram | TPOT 分布 |
| `e2e_request_latency_seconds` | histogram | E2E 分布 |
| `num_running_reqs` / `num_queue_reqs` | gauge | 运行/排队请求数 |
| `token_usage` / `kv_available_tokens` | gauge | KV 池使用率/可用量 |
| `cache_hit_rate` | gauge | 命中率（每次 prefill 报告） |
| `gen_throughput` | gauge | decode 吞吐（token/s） |
| `fwd_occupancy` | gauge | forward 的 GPU 时间占墙钟的百分比（0–100），判断 CPU 是否把 GPU 饿着 |
| `num_retracted_reqs` | gauge | 本报告区间内的抢占数 |
| `num_aborted_requests_total` | counter | 累计 abort 数 |
| `num_bootstrap_failed_reqs_total` / `num_transfer_failed_reqs_total` | counter | PD 失败计数 |
| `kv_transfer_speed_gb_s` / `kv_transfer_latency_ms` | gauge | PD 传输速度/延迟 |
| `scheduler_stage_seconds_total` | counter | scheduler 各阶段累计 CPU 时间 |
| `process_cpu_seconds_total` | counter | 进程 CPU 时间 |

直方图的 bucket 是固定的：TTFT 0.1–400 s、ITL/TPOT 2 ms–8 s、E2E 0.1–2400 s
（`python/sglang/srt/observability/metrics_collector.py:2094-2160`）。超过最大
bucket 的观测只落进 `+Inf`，所以 P99 不可能高于这些上界——看到 400 s 的 TTFT
先怀疑是不是全部堆在 `+Inf`。

最后两个是定位"CPU 瓶颈"的关键：`scheduler_stage_seconds_total` 按
`recv_requests`/`get_next_batch_to_run`/`run_batch`/`process_batch_result` 等
阶段打标签（`python/sglang/srt/observability/scheduler_stage_metrics.py:31-45`），`process_cpu_seconds_total`
由 `cpu_monitor.py` 每 5 秒采样。两者一起看，能区分"GPU 慢"和"CPU 把 GPU 饿着"。

### 3.3 请求级指标的写入点

TTFT/ITL 由 TokenizerManager 的 `collect_metrics` 写（`python/sglang/srt/managers/tokenizer_manager.py:3914-3995`）：

```python
        if not state.ttft_observed:
            # PD prefill workers never observe TTFT, so they never reach ITL.
            if (
                finish_type != "abort"
                and self.disaggregation_mode != DisaggregationMode.PREFILL
            ):
                state.ttft_observed = True
                state.last_completion_tokens = completion_tokens
                self.metrics_collector.observe_time_to_first_token(
                    labels,
                    state.time_stats.get_first_token_latency(),
                    stream=getattr(state.obj, "stream", False),
                )
        else:
            num_new_tokens = completion_tokens - state.last_completion_tokens
            self.metrics_collector.observe_inter_token_latency(
                labels,
                state.time_stats.get_interval(),
                num_new_tokens,
            )
```

三个细节：

- **PD prefill 角色不报 TTFT**，因为它的响应不是客户端可见的；首 token 的延迟
  由 decode 侧报。
- **abort 不报 TTFT**：被取消的请求没有"首 token 延迟"的语义。
- ITL 用 `get_interval()`（`perf_counter() - last_time`），`set_last_time()` 在
  每次上报后重置基线；如果 completion_tokens 回退（例如重试），collector 会
  丢掉负增量并重置基线。

请求结束时 `observe_one_finished_request`（`python/sglang/srt/observability/metrics_collector.py:2221-2281`）
一次性写 prompt/generation/cached token、E2E、TPOT、以及按 `cache_source`
（device/host/storage）拆分的命中 token。这是 `/metrics` 能区分"命中来自 L1 还是
L3"的原因。

### 3.4 日志：一行 stats 的来历

Scheduler 每 `--decode-log-interval`（默认 40）个 decode step 打一行
（`scheduler_components/metrics_reporter.py:902-1090`）。Prefill 侧每轮 prefill
也打一行（同文件 `730-900`）。这两行不是"把 stats 对象打印出来"，而是手工拼的
字符串，字段顺序固定，便于 grep 和日志系统解析。

## 四、日志字段逐项读

### 4.1 Prefill 行

`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:764-790`：

```python
        msg = (
            f"Prefill batch{iter_msg}, "
            f"#new-seq: {prefill_stats.num_new_seqs}, "
            f"#new-token: {prefill_stats.log_input_tokens}, "
            f"#cached-token: {prefill_stats.log_hit_tokens}, "
            f"{token_usage_msg}"
            f"#running-req: {prefill_stats.num_running_reqs.total}, "
            f"#queue-req: {len(self.scheduler.waiting_queue)}, "
            f"#pending-token: {prefill_stats.num_pending_tokens}, "
        )
        # …
        if self.scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
            msg += f"#bootstrap-req: {len(self.scheduler.disagg_prefill_bootstrap_queue.queue)}, "
            msg += f"#inflight-req: {len(self.scheduler.disagg_prefill_transfer_queue)}, "
```

字段含义：

| 字段 | 含义 | 对应指标 |
|---|---|---|
| `#new-seq` | 本批新加入的请求数 | 无直接 gauge |
| `#new-token` | 本批实际计算的输入 token（不含命中） | `prompt_tokens_total` 的增量 |
| `#cached-token` | 本批命中前缀的 token 数 | `cache_hit_rate` 的分子 |
| `#running-req` | 运行中请求数 | `num_running_reqs` |
| `#queue-req` | waiting queue 长度 | `num_queue_reqs` |
| `#pending-token` | 已准入但还没 prefill 的 token 数 | 无直接 gauge |
| `#bootstrap-req` / `#inflight-req` | PD prefill 的 bootstrap/传输队列 | 两个 PD gauge |

### 4.2 Decode 行

`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:964-1050`：

```python
        msg = f"Decode batch{iter_msg}, #running-req: {num_running_reqs}, {token_usage_msg}"
        # …
        msg += (
            f"{self._graph_backend_label}: {can_run_cuda_graph}, "
            f"gen throughput (token/s): {self.last_gen_throughput:.2f}, "
            f"#queue-req: {len(self.scheduler.waiting_queue)}"
        )
```

PD decode 还会追加（`1020-1030`）：

```python
            msg += f"pre-allocated usage: {self.scheduler.disagg_decode_prealloc_queue.num_tokens_pre_allocated / self.scheduler.max_total_num_tokens:.2f}, "
            msg += f"#prealloc-req: {len(self.scheduler.disagg_decode_prealloc_queue.queue)}, "
            msg += f"#transfer-req: {len(self.scheduler.disagg_decode_transfer_queue.queue)}, "
            # …
            msg += f"#retracted-req: {len(self.scheduler.disagg_decode_prealloc_queue.retracted_queue)}, "
```

一条真实输出大致长这样（字段顺序与上面两段拼接一致，数值是示意）：

```text
Prefill batch, #new-seq: 4, #new-token: 3072, #cached-token: 1024, token usage: 0.31, #running-req: 4, #queue-req: 7, #pending-token: 8192, cuda graph: True, input throughput (token/s): 12480.33
Decode batch, #running-req: 16, token usage: 0.62, cuda graph: True, gen throughput (token/s): 812.45, #queue-req: 3
```

`gen throughput` 是**区间吞吐**：`num_generated_tokens / gap_latency`，其中
`gap_latency` 是距离上一次日志的墙钟时间，`num_generated_tokens` 每轮清零
（`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:941-947`）。它不是"过去 40 步的平均 TPOT 的倒数"，两者
只在稳定状态下接近。

### 4.3 日志与 `/metrics` 的口径差异

这是最容易误判的地方。至少四类差异：

1. **区间 vs 瞬时**。`num_retracted_reqs` 在每次报告后被清零
   （`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:882-884`），所以 `/metrics` 上的值读作"上一个报告区间内
   的抢占数"，不是累计值。日志里的 `#retracted-req` 是队列当前长度，又是另一个
   概念。
2. **per-report vs window**。`cache_hit_rate` 的 gauge 是**本次 prefill 报告**的
   命中率（`effective_hit_tokens / total_tokens`，`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:841-849`）；
   另有一个 `cache_hit_rate_window`（`270-273`、`848-853`），但它只用于等待队列
   的负载估计，**不**平滑导出的 gauge。如果 prefill 和 decode 交替报告，decode 的
   tick 不会覆盖这个 gauge
   （`1082-1084` 的注释明确说明），所以你看到的可能是几分钟前某次 prefill 的
   快照。
3. **去重后的 token**。`cache_hit_rate` 用的是 `effective_input_tokens`/
   `effective_hit_tokens`，已扣掉 `reprocessed_*`（重算的 token），而日志的
   `#cached-token` 是原始 `log_hit_tokens`。有 retraction/重算时两者不等。
4. **标签维度**。`/metrics` 的 `num_running_reqs` 在启用优先级调度时按 priority
   展开成多条序列，日志只打总数。用 `sum()` 才对得上。

### 4.4 一个真实的对照

假设某次 prefill 报告：`#new-token: 3000`、`#cached-token: 1000`。则
`cache_hit_rate = 1000 / (3000 + 1000) = 0.25`。如果下一次报告是 `#new-token:
1000`、`#cached-token: 1000`，gauge 变成 `1000 / (1000 + 1000) = 0.5`；但日志的
`#cached-token` 仍是 1000，看起来"没变"。

两次读数之间如果不看 `#new-token`，就会误以为命中率没动。

## 五、`benchmark/` 的用法

### 5.1 四个工具，四个层次

官方开发者文档把基准工具分成四层（`docs/docs/developer_guide/benchmark_and_profiling`）：

| 工具 | 经过 HTTP | 经过 Scheduler | 用途 | 模块 |
|---|---|---|---|---|
| `bench_serving` | 是 | 是（间接） | 在线服务，TTFT/TPOT/ITL | `sglang.benchmark.serving` |
| `bench_one_batch_server` | 是 | 是（间接） | 单批端到端，含 HTTP 开销 | `sglang.benchmark.one_batch_server` |
| `bench_offline_throughput` | 否 | 是（进程内 `Engine`） | 最大吞吐，无网络开销 | `sglang.benchmark.offline_throughput` |
| `bench_one_batch` | 否 | 否（直接 `ModelRunner`） | 单批 kernel 级延迟 | `sglang.benchmark.one_batch` |

仓库根目录的 `benchmark/` 还有按主题拆的脚本（`disaggregation/`、`hicache/`、
`prefill_only/` 等），它们大多是对上述四个工具的薄封装或特定场景的驱动。

### 5.2 `bench_serving` 的关键参数

```bash
python3 -m sglang.benchmark.serving --backend sglang \
  --dataset-name random --num-prompts 3000 \
  --random-input-len 1024 --random-output-len 1024 \
  --random-range-ratio 0.5 --request-rate 8 --max-concurrency 32
```

- `--request-rate`（默认 `inf`）：每秒请求数。`inf` 表示所有请求在 t=0 同时发；
  有限值用泊松过程生成到达时间（`python/sglang/benchmark/serving.py:2480-2490`）。**它控制的是"发起
  速率"，不是"并发上限"**。
- `--max-concurrency`：同时在飞的请求上限。和 `--request-rate` 一起用时，实际
  速率可能低于设定值——服务端处理不过来时，客户端会压着不发。
- `--random-input-len`/`--random-output-len`/`--random-range-ratio`：输入/输出
  长度分布。`range-ratio=0` 是定长，0.5 表示在 `[0.5×len, 1.5×len]` 均匀采样。
- `--dataset-name`：`random`/`sharegpt`/`generated-shared-prefix`/`mooncake` 等，
  决定前缀共享程度。**前缀共享程度直接决定 cache hit rate，从而决定 TTFT**。

官方建议 `num-prompts >= 5 × max-concurrency`，否则测到的是启动瞬态而不是稳态。

### 5.3 指标怎么算出来

`calculate_metrics`（`python/sglang/benchmark/serving.py:1135-1317`）在客户端侧独立计算：

```python
            if output_len > 1:
                tpots.append((outputs[i].latency - outputs[i].ttft) / (output_len - 1))
            if use_retokenized_itl:
                for k, itl in enumerate(outputs[i].itl):
                    num_tokens = len(
                        tokenizer.encode(
                            outputs[i].text_chunks[k], add_special_tokens=False
                        )
                    )
                    adjusted_itl = itl / num_tokens
                    retokenized_itls.extend([adjusted_itl] * num_tokens)
            else:
                itls += outputs[i].itl
            ttfts.append(outputs[i].ttft)

            e2e_latencies.append(outputs[i].latency)
```

`outputs[i].ttft` 是"发出请求到收到第一个流式 chunk"的时间，`latency` 是到流结束。
服务端 TTFT 的终点在流式/非流式下不同：流式取首个输出 chunk 到达，非流式取
`SchedulerReqTimeStats.prefill_finished_time` 换算成 realtime
（`python/sglang/srt/managers/tokenizer_manager.py:3440-3452`、`3508-3520`）。
所以 TPOT 的分母是 `output_len - 1`：首 token 的时间已经算在 TTFT 里，不重复计入。
`use_retokenized_itl` 在调用方传入 `accept_length > 0`（投机解码）且后端为
`sglang-oai` 系时启用：服务端一次返回多个 token 时，客户端
按重新 tokenize 的 token 数摊薄间隔，避免把"一次 chunk"误当成"一个 token"。

### 5.4 为什么不同 benchmark 的数字不可直接比

至少六个变量会让两个数字失去可比性：

1. **是否经过 HTTP**。`offline_throughput` 直接调 `Engine.generate()`，省掉
   tokenize/网络/SSE；同样配置下它的吞吐通常显著高于 `bench_serving`。
2. **请求到达模式**。`--request-rate inf` 是"冲击式"负载，队列瞬间打满；
   有限速率是稳态负载。两者的 TTFT 分位数没有可比性。
3. **输入/输出长度分布**。定长 1024/1024 与 sharegpt 的真实分布，prefill/decode
   占比完全不同。
4. **前缀共享**。`generated-shared-prefix` 数据集会让 cache hit rate 很高，
   TTFT 大幅下降；`random` 几乎没有共享。
5. **服务端开关**。TP/DP、chunked prefill size、`--max-running-requests`、
   CUDA Graph、投机解码、HiCache 都会改变数值。
6. **token 计数口径**。客户端用 tokenizer 重新 encode 的 token 数可能和服务端
   的 token 数不同（特殊 token、chat template），吞吐的分母就不同。

所以比较两个 benchmark 结果前，先对齐这六项；对不齐就只比较"同一配置下的相对
变化"，不要比较绝对值。

### 5.5 一次请求的数字化时间切片

假设一次请求：prompt 1024 token、输出 64 token，单请求、无排队干扰。时间戳
（`perf_counter`，单位 ms，t0=0）：

| 时刻 | 事件 | 字段 |
|---|---|---|
| t0 = 0 | 请求到达 API | `created_time` |
| t1 = 6 | tokenize 完成 | `tokenize_finish_time` |
| t2 = 7 | 投递给 Scheduler | `api_server_dispatch_finish_time` |
| t3 = 9 | 进入 waiting queue | `wait_queue_entry_time` |
| t4 = 61 | 开始 forward | `forward_entry_time` |
| t5 = 214 | prefill 完成 | `prefill_finished_time` |
| t6 = 219 | 首 token 到达客户端 | `first_token_time` |
| t7 ≈ 237 | 第二个 token（第一次 decode 输出） | `last_time` 更新 |
| t8 ≈ 1353−18 | 倒数第二个 token | `last_time` 更新 |
| t9 = 1353 | 最后一个 token | `finished_time` |

逐项代入：

- 排队：`t4 − t3 = 52 ms`
- prefill：`t5 − t4 = 153 ms`
- TTFT：`t6 − t0 = 219 ms`
- `before_queue`：`t4 − t0 − 52 = 61 − 52 = 9 ms`
- `after_prefill`：`t6 − t5 = 5 ms`
- 校验：`9 + 52 + 153 + 5 = 219`，与 TTFT 一致
- E2E：`t9 − t0 = 1353 ms`
- decode 段：`t9 − t6 = 1134 ms`，63 个间隔 → TPOT = `1134 / 63 = 18.0 ms`
- 单请求吞吐：`64 / 1.353 s ≈ 47.3 token/s`

如果这是 32 并发中的一个请求，聚合吞吐不是 `32 × 47.3`：decode 的权重读取被
batch 摊薄，单请求 TPOT 会下降，聚合吞吐上升；但同时 prefill 会互相排队，TTFT
上升。这就是为什么"单请求延迟"和"系统吞吐"必须分开测。

## 六、排查表

下表每行是"证据 → 结论 → 处置"。证据都来自 `/metrics` 或日志里的真实字段。

| 现象 | 证据 | 结论 | 处置 |
|---|---|---|---|
| 吞吐低 | `gen_throughput` 低、`num_running_reqs` 远小于 `--max-running-requests`、`num_queue_reqs` 不为 0 | 调度没把 batch 填满：可能是 KV 不足、抢占，或 prefill 占住了 scheduler | 看 `token_usage` 是否接近 1、`num_retracted_reqs` 是否 >0；降低单请求 `max_new_tokens` 或加 KV/加实例 |
| TTFT 高 | `#pending-token` 大、`#queue-req` 持续增长、`prefill_latency` 正常但 `other_queue` 大 | 排队久，不是算得慢 | 加 prefill 实例、调大 `--chunked-prefill-size`（减少 chunk 数）、提高 `--max-running-requests` 让 prefill 批更大 |
| TTFT 高（另一类） | `cache_hit_rate` 低、`#cached-token` 占比低 | 前缀没命中，每次都在算全量 prompt | 检查路由是否按前缀、page size 是否过大、L3 是否命中；用 `generated-shared-prefix` 复现 |
| TPOT 抖动 | `Mean ITL` 正常但 `P99/Max ITL` 很大，`#retracted-req` > 0 | 抢占/重算打断 decode | 降低 `--max-running-requests` 或加 KV；避免长请求挤占；开 PD 把 prefill 挪走 |
| TPOT 抖动（另一类） | `fwd_occupancy` 低、`scheduler_stage_seconds_total{stage="run_batch"}` 占比高但 GPU 利用率低 | CPU/调度是瓶颈，GPU 在等 | 开 overlap scheduling、减少日志、加 TP、检查 detokenize 是否成瓶颈 |
| cache 命中低 | `cache_hit_rate` 低、`kv_evictable_tokens` 很小、radix 淘汰计数高 | 缓存被挤掉或前缀不共享 | 增大 KV 池、调小 page size、按前缀路由、开 HiCache L2/L3 |
| KV 不足 | `token_usage` ≈ 1、`kv_available_tokens` ≈ 0、`num_retracted_reqs` > 0、`#queue-req` 增长 | 显存装不下当前并发 | 降 `--max-running-requests`、开 PD/HiCache、缩短上下文、加卡 |
| CPU 瓶颈 | `process_cpu_seconds_total` 斜率接近核数、`scheduler_stage_seconds_total` 的 `process_input_requests` 高 | 调度/输入处理占满 CPU | 减少请求数/批数、关掉逐请求日志、用 `--enable-metrics-for-all-schedulers` 前先确认采样成本 |

两条使用建议：

1. **先看队列，再看延迟**。`num_running_reqs`、`num_queue_reqs`、`token_usage`
   三个 gauge 能在一分钟内区分"没活干"和"干不完"。
2. **分位数比均值有用**。TTFT 的 P99 高但 P50 正常，通常是排队/抢占的尾延迟；
   均值和 P50 都高才是系统性变慢。

## 七、边界与常见陷阱

### 7.1 观测本身的开销

- `--enable-metrics` 打开后，每次请求会多几次 histogram `observe` 和 label
  查找；开销随请求数线性增长，是否值得要按实测的 P99 变化决定。
  `--enable-metrics-for-all-schedulers` 会让每个
  TP rank 都记录，成本再乘 TP。
- `--log-requests` 会序列化输入/输出，长 prompt 下日志量很大；`crash_dump_folder`
  还会保留最近 5 分钟的请求。
- `--decode-log-interval` 调小会让 stats 更实时，但日志量线性上升。

### 7.2 多进程/多 rank 的聚合

- Prometheus 用 multiprocess 模式：每个进程写自己的 mmap 文件，`/metrics` 时
  聚合。counter 是求和，gauge 取决于 `multiprocess_mode`（`livesum` 等）。
- `cache_hit_rate` 是 gauge，多 rank 下每个 rank 各报各的；如果只看一个 rank 的
  值，可能和全局不一致。
- DP attention 下，TP0 的请求指标不代表所有 DP rank；需要
  `--enable-metrics-for-all-schedulers` 才能看到每个 rank 的请求指标。

### 7.3 时钟与时钟漂移

`req_time_stats` 用 `perf_counter()`，并用
`global_diff_realtime_monotonic`（`58-75`）在需要 realtime 时换算。NTP 调整会
让 `time.time()` 跳变，所以代码定期 `calibrate_time_diff()`；单个请求的延迟
计算只用单调钟，不受影响。跨进程比较时间戳时，必须用
`convert_time_to_realtime` 转成同一时钟，不能直接减。

### 7.4 trace 与 metrics 的分工

`--enable-trace` 打开后，每个 `RequestStage` 会变成一个 span，TTFT 分解作为
span attributes（`convert_to_gen_ai_span_attrs`，`579-607`）。trace 适合看
"单个请求到底慢在哪一段"，metrics 适合看"整体分布和趋势"；两者不能互相替代。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/observability/metrics_collector.py` | 3218 行 | 指标注册、`SchedulerStats`、`log_stats` |
| `python/sglang/srt/observability/req_time_stats.py` | 1350 行 | 请求计时、阶段枚举、TTFT 分解 |
| `python/sglang/srt/observability/func_timer.py` | 101 行 | 函数级延迟装饰器 |
| `python/sglang/srt/observability/http_request_metrics.py` | 119 行 | HTTP 中间件与请求计数 |
| `python/sglang/srt/observability/cpu_monitor.py` | 35 行 | 进程 CPU 时间采样 |
| `python/sglang/srt/observability/scheduler_stage_metrics.py` | 197 行 | scheduler 阶段计时 |
| `python/sglang/srt/managers/scheduler_components/metrics_reporter.py` | 1587 行 | 日志行拼接与 stats 汇总 |
| `python/sglang/srt/managers/tokenizer_manager.py` | 5027 行 | TTFT/ITL 写入点 |
| `python/sglang/srt/entrypoints/server_utils.py` | 200+ 行 | `/metrics` 挂载 |
| `python/sglang/benchmark/serving.py` | 2915 行 | 在线基准与指标计算 |
| `python/sglang/benchmark/offline_throughput.py` | 592 行 | 离线吞吐 |
| `python/sglang/benchmark/one_batch.py` | 1128 行 | 单批 kernel 级 |
| `python/sglang/srt/arg_groups/fields/observability.py` | 200+ 行 | `--enable-metrics`、`--decode-log-interval` |

## 常见误读

**误读 1：TTFT 就是 prefill 的耗时。**
TTFT 包含 tokenize、排队、prefill、KV 传输（PD）、首包组包。`prefill_latency`
只是其中一段，用 `compute_ttft_breakdown` 拆开看。

**误读 2：日志里的 `gen throughput` 等于 `1 / TPOT`。**
日志是区间吞吐（token 数 / 墙钟间隔），TPOT 是单请求的每 token 时间；批量下
两者关系取决于 batch 大小和抢占。

**误读 3：`/metrics` 的 `cache_hit_rate` 是全局累计命中率。**
它是**最近一次 prefill 报告**的比值，decode tick 不覆盖；还有 window 版本用于
平滑。要和 `#new-token`/`#cached-token` 一起读。

**误读 4：`num_retracted_reqs` 是累计值。**
每次报告后清零，读作"上个区间的抢占数"；累计值看 counter（如
`num_retracted_requests_total`）。

**误读 5：benchmark 的吞吐可以直接和别人比。**
请求速率、长度分布、前缀共享、服务端开关、是否走 HTTP 都会改变数字；只比较
同配置下的变化。

**误读 6：开了 metrics 就能看到所有 rank 的请求指标。**
需要 `--enable-metrics-for-all-schedulers`；否则只有 TP0 记录请求级指标。

**误读 7：`Mean ITL` 低就说明 decode 稳定。**
要看 P99/Max ITL 和 `#retracted-req`；均值会被大量正常 token 拉低，尾延迟才是
用户体验。

## 自测

1. 写出 TTFT、TPOT、ITL 的公式，并指出各自的分母为什么是那个数。
2. `APIServerReqTimeStats` 和 `SchedulerReqTimeStats` 为什么不能合并成一套？
3. `compute_ttft_breakdown` 的四段分别是什么？`num_retractions == 0` 的守卫
   防的是什么？
4. 日志里的 `#cached-token` 和 `/metrics` 的 `cache_hit_rate` 为什么可能对不上？
5. `bench_offline_throughput` 和 `bench_serving` 的数字为什么不可直接比？至少
   说三点。
6. 给定 t0=0、t3=9、t4=61、t5=214、t6=219、t9=1353（ms），算 queue、
   prefill、TTFT、TPOT、E2E。
7. 一个服务 `gen_throughput` 低、`num_running_reqs` 低、`num_queue_reqs` 高，
   最可能是什么问题？先看哪个指标？

<details>
<summary>参考答案</summary>

1. TTFT = first_token − created；TPOT = (finished − first_token)/(n−1)；
   ITL = 本次 chunk 时间 − last_time，再除以本 chunk 的 token 数。TPOT 分母
   是 n−1，因为首 token 的时间已在 TTFT 里；ITL 除以 token 数是为了让投机解码
   的多 token chunk 不虚高。
2. 两者在不同进程，`perf_counter()` 起点不同，绝对值不可比；只能传派生量
   （queue_time、realtime 化后的 forward_entry 等）。合并会让跨进程减法失去意义。
3. `before_queue`、`other_queue`、`prefill_latency`、`after_prefill`。
   `num_retractions == 0` 防空：被抢占的请求 forward_entry 会重置，减出来可能为
   负，函数此时不输出这两段。
4. 日志是原始 `log_hit_tokens`，`cache_hit_rate` 用扣掉 `reprocessed_*` 的
   effective 值；且 gauge 是"最近一次 prefill 报告"的快照，decode tick 不覆盖。
5. 是否走 HTTP、请求到达模式、输入/输出长度分布、前缀共享、服务端开关、token
   计数口径，任一项不同都不可比。
6. queue = 61−9 = 52；prefill = 214−61 = 153；TTFT = 219；
   TPOT = (1353−219)/63 = 18.0；E2E = 1353。
7. `num_queue_reqs` 高而 running 低，说明请求进不来/填不满 batch：先看
   `token_usage` 是否接近 1（KV 不足）和 `num_retracted_reqs` 是否 >0（抢占），
   再看 `scheduler_stage_seconds_total` 是否 CPU 卡住调度。

</details>

## 延伸阅读

- `docs/docs/developer_guide/benchmark_and_profiling`：四个基准工具、PyTorch
  Profiler、Nsight、PD 模式下的分别 profiling。
- `docs/docs/developer_guide/bench_serving`：`bench_serving` 的完整参数与数据集。
- `docs/docs/advanced_features/hicache_best_practices`：命中率与容量的关系。
- [第 7 章 调度器](../07-scheduler/README.md)：`ScheduleBatch` 与 overlap 的执行模型。
- [第 19 章 P/D 与 HiCache](../19-disaggregation-hicache/README.md)：PD 各阶段
  （bootstrap/transfer/prepare/waiting）的语义。
- [第 21 章 工程实践](../21-engineering/README.md)：性能回归测试与 CI 分层。
