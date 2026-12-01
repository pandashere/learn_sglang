# 第 11 章：模型执行：ModelRunner 与 ForwardBatch

第 7 章把一批请求交给了 worker，第 10 章把 KV cache 池建好了。这一章回答中间那个
问题：**一堆 `Req` 对象和一张 KV 池，怎么变成一次 GPU 上的 `model.forward`？**

答案由两个东西拼起来。**`ForwardBatch`** 把 `ScheduleBatch`（CPU 侧调度视图）翻译成
模型能吃的张量集合——`input_ids` 摊平、`positions` 补好、`out_cache_loc` 按本轮要写的
槽位排好；**`ModelRunner`** 持有模型、KV 池、attention 后端与三个"执行体"
（eager / prefill graph / decode graph），在 `forward()` 里决定这次走哪条路。

读这一章最大的障碍不是代码量（`python/sglang/srt/model_executor/model_runner.py` 有 2,917 行），而是**它不像教科书
里的引擎那样有一个大 `__init__`**：初始化被切成四个阶段，由 `Scheduler` 按顺序驱动
——权重与采样器 → KV 池 → attention 后端 → CUDA graph。顺序是硬依赖：池容量要按
权重加载前的空闲显存算，图捕获要先有后端才有 metadata 可捕获。搞错顺序不会报错，
只会静默地捕获一张用错 workspace 的图。

还有一个容易踩的坑：**采样不在 `ModelRunner.forward` 里**。`forward` 只把
`hidden_states` 变成 `LogitsProcessorOutput`，采样是紧接着的 `ModelRunner.sample`，
由 `TpModelWorker` 在同一个调度步里调；第 13 章整章都在讲这条边界之后的事。

![图 11-1 一次 forward 的数据流](img/fig-1-forward-flow.svg)

图 11-1 是本章的主线，三处刻意画了：第 2 步执行体分叉（extend→prefill graph、
decode→decode graph、条件不满足→eager）、第 5 步 KV 写入（`out_cache_loc` 槽）、
最后那条虚线回边写着 "returned by `ModelRunner.sample()`, NOT by `forward()`"。

## 本课定位

### 你将学会

- 按**四个阶段**复述 `ModelRunner` 的构建顺序，并说出每个阶段的产物与失败后果。
- 读懂 `ForwardBatch` 的字段分组：哪些是从 `ScheduleBatch` 借来的、哪些是
  `init_new` 在 forward stream 上派生的、哪些是执行期才填的。
- 区分 `ForwardMode` 的 8 个取值，以及为什么 `is_extend()` 把 `TARGET_VERIFY`
  也算进去。
- 按行号区间拆开 `ModelRunner.forward` → `_forward_raw` → `runner.execute` →
  `model.forward` 四层，指出 CUDA graph 重放与 eager 回退的分叉点。
- 用图 11-3 说清 prefill/extend、decode、mixed 三种 mode 在**张量形状**上的差别，
  以及它们为什么落到不同执行体。
- 说清 decode CUDA graph 捕获哪些 batch size、padding 的成本记在谁头上、
  什么情况下回退 eager。
- 指出 TP 下 5 个通信点各在哪几层，以及为什么第 5 个默认关闭。
- 用 `batch=3, seq_lens=[5,2,2]` 手算出 `input_ids` / `positions` / `out_cache_loc`
  / logits 的具体形状。

### 前置知识

- [第 7 章 调度器](../07-scheduler/README.md)：`ScheduleBatch` 怎么来、prefill 与
  decode 怎么混排、overlap 是什么。
- [第 10 章 KV 内存池](../10-kv-memory-pool/README.md)：`req_to_token_pool` 与
  `token_to_kv_pool` 的布局，`out_cache_loc` 里放的是什么。
- 知道 `torch.cuda.CUDAGraph` 的 `capture()` / `replay()` 语义即可，不需要用过。
  本章后面用到它的两条硬前提，先记住：**录进去的操作不能含 host 同步**
  （`.item()` / `.cpu()` 会让捕获失败），**形状必须固定**（图按固定 shape 重放，
  所以才有第 4 节的"分桶"）。

### 本章不深入

- attention 后端内部（`init_forward_metadata` 有哪些字段、FlashInfer 怎么建 page
  table）→ [第 12 章](../12-attention-backends/README.md)。
- top-k/top-p/penalty 的具体顺序与 detokenize → [第 13 章](../13-sampling/README.md)。
- TP/PP/DP/EP 的通信组构造、all-reduce 的算法 → [第 14 章](../14-distributed/README.md)。
- 模型层怎么搭、量化怎么分派 → [第 15 章](../15-model-layers/README.md)。
- DP attention 的 MLP sync padding（`prepare_mlp_sync_batch` 把 batch 补齐到全局
  行数）只提名字，机制在第 [7](../07-scheduler/README.md)/
  [13](../14-distributed/README.md) 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| model runner | model runner | 持有模型与 KV 池、执行一次 forward 的对象，每个 `(pp_rank, tp_rank)` 一个 | `python/sglang/srt/model_executor/model_runner.py:349` |
| forward batch | ForwardBatch | 一次 forward 的全部输入，从 `ScheduleBatch` 派生 | `python/sglang/srt/model_executor/forward_batch_info.py:453` |
| forward mode | ForwardMode | 这次 forward 是 extend / decode / mixed / verify… | `python/sglang/srt/model_executor/forward_mode.py:20` |
| 槽位 | slot | KV 池里的一行，`out_cache_loc` 的值就是槽号 | `python/sglang/srt/managers/schedule_batch.py:486` |
| 执行体 | runner | 真正调 `model.forward` 的对象：eager / prefill graph / decode graph | `python/sglang/srt/model_executor/runner/` |
| 图捕获 | graph capture | 把一段 GPU 工作录成 `CUDAGraph`，之后按 shape 重放 | `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` |
| 分桶 | bucket | 捕获时选定的固定 shape；重放时把真实 batch 填到最近一桶 | `python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:189` |
| logits | logits | 最后一层 hidden 过 lm_head 得到的 `[#seq, vocab]` | `python/sglang/srt/layers/logits_processor.py:229` |
| 采样 | sampling | 从 logits 选下一个 token，独立于 `forward` | `python/sglang/srt/layers/sampler.py:119` |

## 一、模块总览：它在系统里的位置

`ModelRunner` 的调用者只有一个：`TpModelWorker`（被 `Scheduler.run_batch` 调）。
每一段都有自己的边界：

| 层 | 输入 | 输出 | 谁负责 |
|---|---|---|---|
| `Scheduler.run_batch` | `ScheduleBatch` | `GenerationBatchResult` | 决定这一轮算什么 |
| `TpModelWorker.forward_batch_generation` | `ScheduleBatch` | 同样的 result，含 `next_token_ids` | 组 batch、调 forward、调 sample |
| `ForwardBatch.init_new` | `ScheduleBatch` | `ForwardBatch` | 把调度视图翻成张量视图 |
| `ModelRunner.forward` | `ForwardBatch` | `ModelRunnerOutput` | 选执行体、跑模型、出 logits |
| `ModelRunner.sample`（同一步、另一次调用） | `LogitsProcessorOutput` | `next_token_ids` | 采样（第 13 章） |

`TpModelWorker` 里这三步是挨着的，读一遍就能看清 `forward` 和 `sample` 的边界：

```python
# python/sglang/srt/managers/tp_worker.py:724-728
            out = self.model_runner.forward(
                forward_batch,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph
```

```python
# python/sglang/srt/managers/tp_worker.py:804-806
                batch_result.next_token_ids = self.model_runner.sample(
                    logits_output, forward_batch
                )
```

中间隔了十几行：`out` 被拆成 `logits_output` 与 `can_run_cuda_graph`。后者是
"这一轮走了图还是走了 eager"的标记，主要消费者是投机 worker（`ngram_worker.py:459`、
`dspark_verify.py:512` 用它决定 verify 的收尾能否走图路径），调度器只把它存在
`batch_result` 上。要**在运行时观察**图有没有生效，看两个地方：
启动日志里 `Disable prefill CUDA graph because ...` 这类 INFO（只在关图时打），
以及 `/get_server_info` 里的 `graph_memory_usage_gb`
（`python/sglang/srt/managers/scheduler.py:1400-1405`）——它按 phase 列出捕获占用，
为空即该 phase 没捕获。

![图 11-2 ModelRunner 的内部组件与构建顺序](img/fig-2-components.svg)

图 11-2 的四行就是四个阶段，自上而下；箭头表示**阶段之间的依赖**：`sampler` 被
包装成 `sampling_pipeline`，每个后端构造时要拿到 `token_to_kv_pool`（`kv_layers`），
而图捕获依赖后端提供的可捕获 metadata。每一格都是 `ModelRunner` 上的真实属性名，
可以直接 `grep`。

## 二、关键数据结构

### 2.1 ForwardMode：8 个取值，两套谓词

`ForwardMode` 放在一个刻意不 import 重依赖的模块里（注释说得很直白：
"kept free of heavy imports for request and IPC code"），因为调度器、IPC 结构、
模型层都要用它。

```python
# python/sglang/srt/model_executor/forward_mode.py:20-41
class ForwardMode(IntEnum):
    # Extend a sequence. The KV cache of the beginning part of the sequence is already computed (e.g., system prompt).
    # It is also called "prefill" in common terminology.
    EXTEND = auto()
    # Decode one token.
    DECODE = auto()
    # Contains both EXTEND and DECODE when doing chunked prefill.
    MIXED = auto()
    # No sequence to forward. For data parallel attention, some workers will be IDLE if no sequence are allocated.
    IDLE = auto()

    # Used in speculative decoding: verify a batch in the target model.
    TARGET_VERIFY = auto()
    # Used in speculative decoding: extend a batch in the draft model.
    DRAFT_EXTEND_V2 = auto()

    # Used in disaggregated decode worker
    # Represent a batch of requests having their KV cache ready to start decoding
    PREBUILT = auto()

    # Used in dLLM
    DLLM_EXTEND = auto()
```

枚举后面挂着两组互相独立的谓词，混淆它们是读源码时最常见的错误来源：**形状谓词**
`is_extend()` 把 `EXTEND`/`MIXED`/`TARGET_VERIFY`/`DLLM_EXTEND` 都算作 extend 形态
（共同点是"一条序列这一轮吃多个 token"，所以 `positions`/`extend_seq_lens` 有意义）；
**图谓词** `is_cuda_graph()`（`python/sglang/srt/model_executor/forward_mode.py:92-98`）
只认 `DECODE`/`TARGET_VERIFY`/`IDLE`/`DLLM_EXTEND`。`MIXED` 不在图谓词里，但
`TARGET_VERIFY` 在——这就是投机 verify 能复用 decode 图的原因（第 16 章）。

| mode | 谁产生 | 一轮 token 数 | 走哪个执行体 | 关键字段 |
|---|---|---|---|---|
| `EXTEND` | prefill / chunked prefill | `extend_num_tokens` | prefill graph 或 eager | `extend_seq_lens/prefix_lens/start_loc` |
| `DECODE` | `ScheduleBatch.prepare_for_decode` | batch size（每请求 1 个） | decode graph 或 eager | `out_cache_loc` 长度 = bs |
| `MIXED` | chunked prefill 混排 | 两者之和 | eager（MLU/NPU 有专用核） | 两组字段都在 |
| `TARGET_VERIFY` | EAGLE verify | `bs × num_draft_tokens` | decode graph | `spec_info` |
| `IDLE` | DP attention 的空 rank | 0 | decode graph | `positions` 为空 |
| 其余 | `DRAFT_EXTEND_V2`（EAGLE draft，走 prefill graph）、`PREBUILT`（分离式，KV 已就绪）、`DLLM_EXTEND`（扩散模型，带 `dllm_prompt_mask`） | | | |

同样三种主模式换成"形状视角"就是图 11-3：一行一条 mode，从左到右是 `input_ids`
形状 → 关键字段 → `out_cache_loc` 长度 → 执行体 → logits 形状。

![图 11-3 三种 ForwardMode 的形状、字段与执行体](img/fig-3-modes.svg)

图 11-3 说明"同一个 forward 入口，靠形状与字段区分"：extend 的 `input_ids` 长度是
`Σ extend_seq_lens`，decode 是 `bs`，mixed 是两者相加；而**无论哪种 mode，logits 的
行数都是 `#seq`，不是 token 数**。

### 2.2 ForwardBatch：一个 dataclass，三种字段来源

`python/sglang/srt/model_executor/forward_batch_info.py` 有 2,488 行，但开头 40 行就把骨架讲完了：

```python
# python/sglang/srt/model_executor/forward_batch_info.py:453-471
@dataclass
class ForwardBatch(ForwardBatchDeepSeekMHAMixin):
    """Store all inputs of a forward pass."""

    # === Required core inputs (no default; input_ids / req_pool_indices / seq_lens / out_cache_loc are borrowed from ScheduleBatch) ===
    # The forward mode
    forward_mode: ForwardMode
    # The batch size
    batch_size: int
    # The input ids
    input_ids: torch.Tensor
    # The indices of requests in the req_to_token_pool
    req_pool_indices: torch.Tensor
    # The sequence length
    seq_lens: torch.Tensor
    # The indices of output tokens in the token_to_kv_pool
    out_cache_loc: torch.Tensor
    # The sum of all sequence lengths
    seq_lens_sum: int
```

源码用注释把字段分了组，照着这个分组读比按字母序读有效得多：

| 分组 | 代表字段 | 行号 | 谁写 | 谁读 |
|---|---|---|---|---|
| 必需核心（借用） | `input_ids`、`req_pool_indices`、`seq_lens`、`out_cache_loc`、`seq_lens_sum` | 458-470 | `ScheduleBatch` 赋值，`init_new` 只搬引用 | 模型 forward、attention 后端 |
| 借用的 GPU 张量 | `orig_seq_lens`、`iteration_ids`、`out_cache_loc_virtual`、mamba 追踪字段 | 473-513 | `ScheduleBatch` / `RunnerIds` | 分配器、mamba 层 |
| 借用的配置与主机元数据 | `return_logprob`、`seq_lens_cpu`、`lora_ids`、`sampling_info`、`spec_info` | 525-596 | `ScheduleBatch` 按值传 | logits / 采样 / LoRA |
| forward 期派生 | `positions`、`extend_seq_lens`、`extend_prefix_lens`、`extend_start_loc`、`extend_num_tokens` | 629-643 | `init_new` 在 forward stream 上算 | 模型层、后端 |
| 运行期填充 | `next_token_logits_buffer`、`temperature`、`top_p`、`attn_cp_metadata`、`forward_metadata_ready` | 711-796 | runner / 后端 / 采样器 | 采样、图重放 |

三条不变量：① **`out_cache_loc` 的长度 = 本轮要写的 token 数**，不是 batch size
（decode 每请求 1 槽，extend 等于 `extend_num_tokens`）；② **decode 的 `seq_lens` 已经
加过 1**，是"写完之后"的 KV 长度；③ **`seq_lens_sum` 可以是 `None`**，`init_new` 从
`seq_lens_cpu` 补（backfill 的 TODO 见 `python/sglang/srt/model_executor/forward_batch_info.py:1009-1011`）。

### 2.3 ModelRunnerOutput：执行回执

```python
# python/sglang/srt/model_executor/model_runner.py:322-331
@dataclass
class ModelRunnerOutput:
    logits_output: Union[LogitsProcessorOutput, PPProxyTensors]
    can_run_graph: bool
    expert_distribution_metrics: Optional[ExpertDistributionMetrics] = None
    routed_experts_output: Optional[TopkCaptureOutput] = None
    indexer_topk_output: Optional[TopkCaptureOutput] = None
    kv_weight_version_record: Optional[KvWeightVersionRecord] = None
```

`logits_output` 是联合体：PP > 1 时非最后 rank 拿到的是 `PPProxyTensors`
（要往下一 stage 传的中间张量），不是 logits。其余四个字段都是旁路观测（MoE 专家
分布、路由到的专家 id、稀疏 attention 的 topk、KV 权重版本），不开开关就是 `None`
——字段常驻、内容按需，是 SGLang 把可观测性塞进热路径的方式。

## 三、主流程逐步拆解

### 3.1 启动：四个阶段，顺序即依赖

**阶段 ①：`ModelRunner.__init__` → `initialize()`**

`__init__` 本身（`python/sglang/srt/model_executor/model_runner.py:398-583`）大半在"把
`ServerArgs` 拆成属性"（设备、`page_size`、`use_mla_backend`、投机算法、各种开关），
外加初始化 distributed、建 forward stream。真正做事的只有最后两步：`self.initialize()`
与 `check_quantized_moe_compatibility()`。

```python
# python/sglang/srt/model_executor/model_runner.py:817-833
    def initialize(self):
        # …（memory saver、EPLB、弹性 EP 等开关，见第 14 章）
        self.init_token_oracle()
        self.sampler = create_sampler()
        self.load_model()
        if self.model_config.is_layer_types_hybrid_swa:
            check_layer_types_hybrid_swa_split(
                model=self.model, model_config=self.model_config
            )
        prepare_moe_topk(model=self.model, model_config=self.model_config)
        self.maybe_warmup_bf16_gemms()
```

前七行 `maybe_init_*` 都是"按开关决定要不要装某个子系统"（memory saver、远端权重
传输、专家分布记录、弹性 EP…），与本章主线无关，只在第 14 章展开。

顺序上有个细节：`create_sampler()` 在 `load_model()` **之前**。不需要权重吗？
不需要：`Sampler` 只持有通信组和几个开关（`python/sglang/srt/layers/sampler.py:120-140`），权重在 lm_head
上、由 logits processor 用。先建它的好处是 `load_model()` 里可能提前用到采样参数
结构。

`load_model()`（`python/sglang/srt/model_executor/model_runner.py:1443-1590`）做三件事：按 `--load-format` 建
`LoadConfig` → 调 `load_model_with_memory_saver` 真正搬权重 → 加载后处理（`post_load_model`、
预编译 kernel、装 megakernel/monokernel 之类的 forward 替换件）。阶段 ② 要用的
`pre_model_load_memory` 不在这里测，而在更早的 `init_torch_distributed`
（`python/sglang/srt/model_executor/model_runner.py:1422-1425`）——它必须在权重占显存**之前**取数。

**阶段 ②：`alloc_memory_pool()`（KV 池）**

```python
# python/sglang/srt/model_executor/model_runner.py:1116-1127
        result = self.kv_cache_configurator.configure(
            pre_model_load_memory=self.pre_model_load_memory
        )
        # …（省略 expert_slots / hybrid SWA 两个分支）
        self.max_total_num_tokens = result.max_total_num_tokens
        self.max_running_requests = result.max_running_requests
        self.req_to_token_pool = result.req_to_token_pool
        self.sampling_params_pool = result.sampling_params_pool
        self.token_to_kv_pool = result.token_to_kv_pool
        self.token_to_kv_pool_allocator = result.token_to_kv_pool_allocator
```

这个函数只做一件事：算容量、建池，然后把池的引用挂到 runner 上。它**不**建后端、
**不**捕获图——`alloc_memory_pool` 的 docstring 第一行就是这个契约
（`python/sglang/srt/model_executor/model_runner.py:1101`）。输入 `pre_model_load_memory` 是加载权重**之前**测到的
可用显存，配 `mem_fraction_static` 才能算出能留多少给 KV。池的内部布局见第 10 章。

阶段 ② 的尾巴在 `_init_post_memory_pool_components()`（`python/sglang/srt/model_executor/model_runner.py:1134-1163`）
里：`init_runner_ids()`、canary、ngram embedding、watermark，最后
`init_sampling_pipeline()` 把阶段 ① 的 `sampler` 包成 `SamplingPipeline`。这一步
必须在池之后，因为采样要写 `sampling_params_pool`。

**阶段 ③：`init_attention_backends()`**

```python
# python/sglang/srt/model_executor/model_runner.py:1252-1259
        # Resolve before building: backends read the pair off the runner while
        # they construct (the FlashInfer KV-access check).
        resolved = resolve_attention_backend_strs(model_runner=self)
        self.prefill_attention_backend_str = resolved.prefill
        self.decode_attention_backend_str = resolved.decode
        backends = build_attention_backends(model_runner=self)
        self.attn_backend = backends.attn_backend
        self.runner_ids.bind_and_verify_backends([self.attn_backend])
```

函数的开头（`python/sglang/srt/model_executor/model_runner.py:1242-1251`）先调 `configure_aux_hidden_state_capture`，
注释说明了原因：aux hidden state 的捕获配置必须在图捕获之前完成，否则捕获出来的
图里没有那条输出路径。接着的两个隐式依赖是：后端字符串（prefill/decode 可能是
两个）必须先落到 runner 上，因为后端的构造函数要读它；`runner_ids` 要在后端建好
之后才 `bind_and_verify_backends`，把每个后端的 KV 写入路径和 runner 的 id 翻译表
对齐。后端的选型逻辑是第 12 章的主题。

**阶段 ④：`init_cuda_graphs()`**

```python
# python/sglang/srt/model_executor/model_runner.py:1351-1361
        capture = capture_cuda_graphs(
            model_runner=self,
            capture_decode_cuda_graph=(
                capture_decode_cuda_graph and not defer_decode_capture
            ),
            # …（finalize / defer_distributed_setup，弹性 EP 用）
        )
        self.eager_runner = capture.eager_runner
        self.prefill_cuda_graph_runner = capture.prefill.runner
        self.decode_cuda_graph_runner = capture.decode.runner
```

一次调用产出三个执行体，之后 `forward` 就在这三者间选。`eager_runner` **总是**
存在——它是图与 eager 共用的输入缓冲层，不是"图关了才用"的兜底。

四个阶段谁来串？`Scheduler.init_model_worker`：

```python
# python/sglang/srt/managers/scheduler.py:1231-1246
    def init_model_worker(self):
        # Load model weights.
        self.init_tp_model_worker()
        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.start_startup_weight_load()
        self.maybe_init_draft_worker()

        # Prepare KV cache pools for all workers
        tic = time.perf_counter()
        self.init_memory_pools()
        self.kv_cache_allocation_time = time.perf_counter() - tic
        # …
        self.init_all_attention_backends()
        self.init_all_cuda_graphs()
```

其中 `# …` 处省略了 unified-memory 的 prewarm 分支（原文 `python/sglang/srt/managers/scheduler.py:1240-1244`）。

所以"`ModelRunner.__init__` 里做了模型加载、KV 池、CUDA graph、采样器"这句话
**在本快照里是不准确的**：`__init__` 只做了采样器和模型加载，另外三件事由
Scheduler 分三次调进来。这个拆分是为了给投机解码的 draft worker 复用：draft 要
用自己的池配置、自己的后端、自己的图，但复用 target 的 `req_to_token_pool`
（见 `python/sglang/srt/managers/tp_worker.py:409-446` 的 `alloc_memory_pool`）。

### 3.2 `forward`：四层结构（三层分派 + 一层计算）

`ModelRunner.forward` 只有开头十几行是"自己的"逻辑，剩下全是上下文管理：

```python
# python/sglang/srt/model_executor/model_runner.py:1990-2003
    def forward(
        self,
        forward_batch: ForwardBatch,
        skip_attn_backend_init: Optional[bool] = None,  # deprecated
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> ModelRunnerOutput:
        # Deprecated kwarg: pre-planners mark the batch themselves now.
        forward_batch.apply_deprecated_skip_attn_backend_init(skip_attn_backend_init)

        self.forward_pass_id += 1

        # On the forward stream, outside every CUDA graph: orders a reused row's
        # reset after its previous request's last forward.
        self._reset_new_request_rows()
```

`forward_pass_id` 是全程单调递增的计数器，图捕获、专家分布记录、canary 都用它
做"这是第几次 forward"的锚。`_reset_new_request_rows()` 处理另一个反直觉的需求：
请求槽会被复用，复用行上的**请求级 state** 必须先重置，否则新请求会读到上一个请求
留下的状态。它只调一行 `kv_storage_of(...).reset_new_rows()`
（`python/sglang/srt/model_executor/model_runner.py:2106-2111`）：在静态池上它
应用 `RowResets`，在普通池上是 no-op（行绑定时已清零）。而且这件事必须在 forward
stream 上、在任何图之外做，否则重置的 kernel 会被录进图、重放时清错行。

真正的逻辑在 `_forward_raw`（`python/sglang/srt/model_executor/model_runner.py:2176-2285`）：

```python
# python/sglang/srt/model_executor/model_runner.py:2193-2229
        with (
            get_model().override(shared_experts=self.model.shared_experts_config),
            ctx_mgr,
        ):
            mode_check = (
                forward_batch.forward_mode.is_cpu_graph
                if self.device == "cpu"
                else forward_batch.forward_mode.is_cuda_graph
            )
            can_run_graph = bool(
                mode_check()
                and self.decode_cuda_graph_runner
                and self.decode_cuda_graph_runner.can_run_graph(forward_batch)
            )
            # …（省略 hisparse / uocr 两段前置处理）
            # Replay cuda graph if applicable
            if can_run_graph:
                ret = self.decode_cuda_graph_runner.execute(
                    forward_batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)
```

三个条件与一条短路，构成 forward 的第一个分叉：

1. `mode_check()`：这个 mode 允许图吗（`DECODE`/`TARGET_VERIFY`/`IDLE`/`DLLM_EXTEND`）。
2. `decode_cuda_graph_runner` 非空：捕获阶段成功了吗。
3. `can_run_graph(forward_batch)`：这个 batch 的 shape 落在某个已捕获的桶里吗。

三条同时成立就直接重放并 `return`——这是 decode 的常态路径，整条 Python 路径
除了搬输入几乎不剩什么。不成立则继续往下走，进入 eager/预填充图的分支：

```python
# python/sglang/srt/model_executor/model_runner.py:2247-2256
            if (
                forward_batch.forward_mode.is_extend(include_draft_extend_v2=True)
                and not isinstance(self.prefill_cuda_graph_runner, EagerRunner)
                and self.prefill_cuda_graph_runner is not None
                and self.prefill_cuda_graph_runner.can_run_graph(forward_batch)
                and forward_batch.token_indices_to_pool is None
                and _prefill_cuda_graph_allows_context_parallel(
                    self.prefill_cuda_graph_runner, forward_batch
                )
            ):
```

这里多了一个 `not isinstance(..., EagerRunner)` 判断：prefill 的图默认是
`BREAKABLE`，但很多配置下会被关掉（`python/sglang/srt/model_executor/cuda_graph_config.py:119-123` 的
`default_prefill_backend()` 在非 CUDA 平台返回 `DISABLED`）。关掉时
`capture_prefill_graph` 直接把 `eager_runner` 当结果返回，注释写明了原因：
"its `can_run_graph` returns False, so `_forward_raw`'s extend branch falls
through to the eager path"（`python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py:540-550`）。
用类型判断比用开关判断更难写错。`token_indices_to_pool` 与 context parallel 两个额外条件都是"这个
batch 里有图表达不了的东西"。

最后一个 `else` 落到 `self.eager_runner.execute(...)`，里面有 mode 分派：

```python
# python/sglang/srt/model_executor/runner/eager_runner.py:217-225
            if mode.is_decode():
                return self._execute_decode(forward_batch, pp_proxy_tensors)
            if mode.is_idle():
                return self._execute_idle(forward_batch, pp_proxy_tensors)
            if mode.is_extend(include_draft_extend_v2=True):
                return self._execute_extend(
                    forward_batch, pp_proxy_tensors, mixed_as_extend=mixed_as_extend
                )
            raise ValueError(f"Invalid forward mode for eager runner: {mode}")
```

`_execute_decode` 里只有三步：`load_batch`（把活 batch 拷进固定形状的静态缓冲）→
`attn_backend.init_forward_metadata(fb)` → `model.forward(input_ids, positions, fb)`。
eager 路径没有图，但**仍然用静态缓冲**，这样图与 eager 之间切换时锚点一致。

于是完整的 forward 是**四层**：`forward`（上下文 + 计数器）→ `_forward_raw`（选执行体）
→ `runner.execute`（mode 分派 + 元数据准备）→ `model.forward`（真正的计算图）。
前三层都只是分派与簿记，只有第四层在 GPU 上做计算——这也是它们能便宜到"每个
token 都走一遍"的原因。

### 3.3 取 logits：只留每序列最后一行

模型 forward 出来的 hidden 形状随 mode 变：extend 是 `[num_tokens, hidden]`
（`num_tokens = Σ extend_seq_lens`），decode 是 `[bs, hidden]`（每请求已经只有
1 个 token）。采样只要每条序列的**最后一个位置**，所以 extend 要裁、decode 直接
透传。裁剪在 `LogitsProcessor._get_pruned_states` 里：

```python
# python/sglang/srt/layers/logits_processor.py:962-968
        elif (
            logits_metadata.forward_mode.is_extend()
            and not logits_metadata.extend_return_logprob
        ):
            # Prefill without input logprobs.
            last_index = torch.cumsum(logits_metadata.extend_seq_lens, dim=0) - 1
            pruned_states = hidden_states[last_index]
```

decode 分支更简单：`hidden_states` 本身就是 `[bs, hidden]`（因为每个请求只有
一个 token），直接透传（`python/sglang/srt/layers/logits_processor.py:940-942`）。之后
`_compute_lm_head` 过一次 vocab-parallel 的 lm_head，得到 `[#seq, vocab]`，
再按需 all-gather 成全 vocab（`python/sglang/srt/layers/logits_processor.py:1239-1248` 与 `1272-1277`）。

`next_token_logits_buffer` 是这里的性能关键：在 CUDA graph 里输出 shape 必须
固定，所以 logits 的落地缓冲由 runner 预先分配好、每轮复用，而不是
`torch.empty` 新建。这也是 `LogitsProcessorOutput` 里字段注释强调
"Part 1 / Part 2 / Part 3 分别由谁赋值"的原因——缓冲区在多轮之间是同一块内存。

### 3.4 采样：独立的一步

```python
# python/sglang/srt/model_executor/model_runner.py:2286-2307
    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        # …（省略 docstring）
        logits_output.auxiliary_device_output = None
        next_token_ids = self.sampling_pipeline.sample(
            logits_output,
            forward_batch,
            observer=self.sampling_observer,
```

第一行 `auxiliary_device_output = None` 是个防御：`LogitsProcessorOutput` 本该
是"一次调用一个"的对象，但 CUDA graph runner 会复用底层缓冲，于是上一轮的
辅助输出可能残留在对象上。这行清空的是"对象字段"，不是"显存"。

`sampling_pipeline.sample` 之后是 `_sync_token_ids_across_tp`
（`python/sglang/srt/layers/sampler.py:733-750`，见第五节）。采样本身的顺序、温度、top-k/top-p、
grammar mask 全部在 [第 13 章](../13-sampling/README.md)。

五步的代表行（都在上文出现过）：`ForwardBatch.init_new` → `_forward_raw`
（`python/sglang/srt/model_executor/model_runner.py:2176`）→ `EagerRunner._execute_extend`
（`python/sglang/srt/model_executor/runner/eager_runner.py:256`）→ `LogitsProcessor.forward`
（`python/sglang/srt/layers/logits_processor.py:690`）→ `Sampler.forward`
（`python/sglang/srt/layers/sampler.py:142`）。

## 四、CUDA Graph Runner 这一层

### 4.1 捕获什么尺寸

decode 图按 **batch size** 分桶。桶表不是手写的，而是按 `max_bs` 生成的：

```python
# python/sglang/srt/arg_groups/cuda_graph_hook.py:598-613
def generate_decode_cuda_graph_batch_sizes(server_args: Any, max_bs: int):
    """
    Generate the list of batch sizes for CUDA graph capture based on max_bs.
    This integrates the logic from cuda_graph_runner.py.
    """
    cfg = resolving_view(server_args)
    # Handle disable_cuda_graph_padding as the first condition for both spec and non-spec
    if cfg.disable_cuda_graph_padding:
        capture_bs = list(range(1, max_bs + 1))
    elif cfg.speculative_algorithm is None:
        # Normal case:
        capture_bs = (
            [1, 2, 4, 8, 12]
            + list(range(16, 257, 8))
            # …（大 batch 段更稀：272..512 步 16、512..max_bs 步 32）
        )
```

三个特征：**小 batch 密、大 batch 疏**（1/2/4/8/12 逐个，16-256 步长 8，512 以上
步长 32——decode 对弱 batch 的浪费最敏感）；**`--disable-cuda-graph-padding`
改成 1..max_bs 全捕**，用显存换零浪费；`max_bs` 默认 160
（`python/sglang/srt/arg_groups/memory_hook.py:206-210`），开 DP 时取 `max_running_requests //
attn_dp_size`，保证每个 rank 都被覆盖。每个桶捕获的是这次 forward 的**全部** GPU
工作（embedding、N 层、lm_head），所以重放时 CPU 侧只剩 `copy_` 输入 +
`graph.replay()`。

### 4.2 padding 的成本记在谁头上

真实 batch 几乎不会正好等于某个桶，于是往上取整：

```python
# python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:188-203
    @staticmethod
    def _pad_to_bucket(raw_size: int, buckets: Sequence[int]) -> int:
        """Return the smallest buckets[i] >= raw_size.

        Caller's can_run_graph must reject raw_size > max(buckets) before
        reaching load_batch; this assertion makes the contract
        explicit (bisect_left returns len(buckets) when the value
        exceeds all buckets, which would otherwise IndexError below
        with no diagnostic).
        """
        assert raw_size <= buckets[-1], (
            f"size {raw_size} exceeds max captured bucket {buckets[-1]}; "
            f"can_run_graph should have rejected this batch"
        )
        index = bisect.bisect_left(buckets, raw_size)
        return buckets[index]
```

成本是重放时多算 `桶大小 - 真实 batch` 行：这些行的 `input_ids` 是填充值、
`seq_lens` 是 1（`get_cuda_graph_seq_len_fill_value()`），但它们**真的会过完整
的 N 层网络**。按上面的桶表算三笔账（分母都是**填到的桶大小**）：

| 真实 bs | 填到 | 多算的行 | 占这一轮算力 |
|---|---|---|---|
| 3 | 4 | 1 | 1/4 = 25% |
| 18 | 24 | 7 | 7/24 ≈ 29% |
| 98 | 104 | 7 | 7/104 ≈ 6.7% |

所以小 batch 的桶要密（1/2/4/8/12 逐个），桶越稀"填到下一桶"的相对浪费越大。
填充行不进结果：重放时记 `num_padding=bs - raw_bs`
（`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:236`），
采样与 logits 只取前 `raw_bs` 行。

### 4.3 什么时候回退 eager

回退不是异常处理，而是**捕获前就确定**的一套谓词。`can_run_graph` 逐条否决：

```python
# python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:1034-1043
        is_bs_supported = (
            self.backend.can_run(forward_batch, graph_key)
            if self.disable_padding
            else cuda_graph_bs <= self.max_bs
        )

        if self.require_mlp_sync:
            is_bs_supported = (
                is_bs_supported and forward_batch.can_run_decode_cuda_graph
            )
```

往前（`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:983-1032`）还有一串否决条件，按类别归一下。表里出现的
**TBO**（two-batch overlap，两批重叠）是第 7 章讲的一种重叠调度：把一个调度步拆成
两个微批，让前一批的尾部 kernel 与后一批的开头重叠，代价是 batch 形状被拆开——
所以它会成为图的一个否决条件（`can_run_tbo`）：

| 类别 | 条件 | 原因 |
|---|---|---|
| 模型级 | `megakernel_can_run_graph` 为假 | 插件 kernel 只覆盖部分步骤 |
| 输入动态 | `replace_embeds is not None` | 每请求的 embedding 覆盖无法静态化 |
| 投机形状 | `spec_info.num_tokens_per_req != captured_req_width` | 图按固定 per-request 宽度捕获 |
| beam | `beam is not None` 且没有匹配的 beam 图 | 梁搜索的 trie 在图外 |
| batch 大小 | `bs > max_bs` | 超出最大桶 |
| DP 同步 | `can_run_decode_cuda_graph` 为假 | MLP sync 的全局行数对不上 |
| 编码器 / TBO / ngram | `encoder_lens` 含 0、`can_run_tbo` 为假、ngram 的 token 数与宽度不匹配 | mask 形态、两批拆分、ngram 表都按形状分叉 |

prefill 侧是另一套（`python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`，默认
`BREAKABLE`，关掉时 runner 被换成 `EagerRunner`）：按 **token 数**分桶。桶表由
`generate_prefill_cuda_graph_batch_sizes`（`python/sglang/srt/arg_groups/cuda_graph_hook.py:578-595`）
生成，一共六段、逐段变稀：`4..32 步 4`、`48..256 步 16`、`288..512 步 32`、
`576..1024 步 64`、`1280..4096 步 256`、`4608..max_bs 步 512`。另外要求"最长序列不
超过 `max_seq_len`"。这一层较新，注释也承认 "padding waste is the operator's call"
（`python/sglang/srt/model_executor/cuda_graph_config.py:46-49`）。

## 五、TP 下的通信点：只讲位置

TP 的细节在 [第 14 章](../14-distributed/README.md)；这里只标位置，因为读
`python/sglang/srt/model_executor/model_runner.py` 时最容易漏掉"这里其实有一次 all-reduce"。

| # | 位置 | 代码 | 通信 | 频次 |
|---|---|---|---|---|
| 1 | embedding 输出 | `python/sglang/srt/layers/vocab_parallel_embedding.py:510-529` | all-reduce | 1 次/forward |
| 2 | 每层 attention 的 o_proj | `python/sglang/srt/layers/linear.py:1799-1820` | all-reduce | N 次/forward |
| 3 | 每层 MLP 的 down_proj | 同上（`RowParallelLinear`） | all-reduce | N 次/forward |
| 4 | lm_head | `python/sglang/srt/layers/logits_processor.py:1272-1277` | all-gather（vocab 维） | 1 次/forward |
| 5 | 采样后 token 同步 | `python/sglang/srt/layers/sampler.py:736-750` | all-reduce(MIN) | 默认关闭 |

第 2、3 项共用一个实现，因为它们是同一个类：

```python
# python/sglang/srt/layers/linear.py:1799-1820
        if (
            ((self.reduce_results and tp_size > 1) or self.use_decode_attn_tp)
            and not skip_all_reduce
            and not should_skip_mlp_all_reduce()
        ):
            if self.use_dp_attention_reduce:
                output = get_parallel().attn_tp_group.all_reduce(output_parallel)
            else:
                quantize_communications = (
                    (not forward_batch.forward_mode.is_decode_or_idle()
                     and get_exec().comm.enable_quant_communications)
                    if forward_batch is not None else False
                )
                if quantize_communications:
                    output = tensor_model_parallel_quant_all_reduce(output_parallel)
                elif self.parallel_group == "tp":
                    output = get_parallel().tp_group.all_reduce(output_parallel)
```

读到这段要抓住三点：**通信组可选**（DP attention 时用 `attn_tp_group` 而不是
`tp_group`）、**prefill 可以量化通信而 decode 不行**（decode 是延迟敏感的单
token，量化开销压过收益）、**可以整体跳过**（`should_skip_mlp_all_reduce()`，
用于 reduce-scatter 融合路径）。所以"每层两次 all-reduce"是默认形态，不是铁律。

第 5 项默认关着，理由是注释里写得很清楚的：

```python
# python/sglang/srt/layers/sampler.py:736-750
        if SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars:
            # Off by default to save an all-reduce; correct only while the last all-reduce,
            # the lm_head matmul and every sampling kernel agree across ranks
            # …
            if dist.get_world_size(self.tp_sync_group) > 1:
                torch.distributed.all_reduce(
                    batch_next_token_ids,
                    op=dist.ReduceOp.MIN,
                    group=self.tp_sync_group,
                )
```

也就是说：`lm_head` 的 all-gather 之后各 rank 的 logits 理论上一模一样，采样
kernel 只要确定性就选出同一个 token，不必再同步。一旦某个 kernel 不确定
（或者开了 grammar，xgrammar 的路径容易分叉），就需要这一次 `MIN` all-reduce
把各 rank 拉回同一个 id。

## 六、一个具体形状算例：batch=3，seq_lens=[5,2,2]

光看字段表记不住形状，算一遍最有效。decode 场景：3 个请求，本轮写之前分别已有
4、1、1 个 token 的 KV（最少也是 1——能有 KV 才处在 decode 状态），各生成第
5、2、2 个 token。

**先看 `seq_lens` 是怎么变成 `[5,2,2]` 的。** `decode` 的分配发生在
`ScheduleBatch.prepare_for_decode`：

```python
# python/sglang/srt/managers/schedule_batch.py:1725-1732
        self.out_cache_loc = alloc_for_decode(self, token_per_req=1)

        for req in self.reqs:
            req.decode_batch_idx += 1

        # New-tensor avoids racing model_worker_batch refs queued for
        # overlap forward.
        self.seq_lens = self.seq_lens + 1
```

分配在前、`+1` 在后。`alloc_for_decode(..., token_per_req=1)` 给每个请求分配
**1 个**槽（`bs * token_per_req = 3`），然后 `seq_lens` 从 `[4,1,1]` 变成
`[5,2,2]`。于是 `seq_lens` 的语义是"写完这一轮之后的 KV 长度"。

**再看 `positions`。** decode 分支只有一行：

```python
# python/sglang/srt/model_executor/forward_batch_info.py:1219-1222
        # Init position information
        if ret.forward_mode.is_decode() or ret.forward_mode.is_target_verify():
            if ret.positions is None and not ret.input_ids_from_graph:
                ret.positions = clamp_position(batch.seq_lens)
```

`clamp_position` 的定义是 `clamp(seq_lens - 1, min=0)`
（`python/sglang/kernels/ops/attention/clamp_position.py:35-36` 的 `forward_native`），
所以 `positions = [4,1,1]`——正是"要写入的那个 token 的绝对位置"（三个请求各自的
下一个位置）。

汇总成表：

| 张量 | 形状 | 值 / 说明 |
|---|---|---|
| `input_ids` | `[3]` int64 | 三个请求各自最后一个 token 的 id |
| `seq_lens` | `[3]` int32 | `[5, 2, 2]`（写完后的 KV 长度） |
| `seq_lens_sum` | 标量 | `9` |
| `positions` | `[3]` int64 | `[4, 1, 1]` |
| `req_pool_indices` | `[3]` int32 | 三个请求在 `req_to_token_pool` 里的行号 |
| `out_cache_loc` | `[3]` 整数 | 本轮要写的 3 个 KV 槽号 |
| `extend_seq_lens` / `extend_num_tokens` | `None` | decode 没有这个概念 |
| `hidden_states` | `[3, H]` | 每请求 1 行 |
| `next_token_logits` | `[3, V]` | `V` = vocab_size；TP 下可能先只有 `V/tp` |
| `next_token_ids` | `[3]` int32 | 采样结果 |

**对照 extend。** 同样三个请求如果处在 extend（prefill 或 chunk），
`extend_seq_lens=[5,2,2]`、`extend_prefix_lens=[0,0,0]`（没有命中前缀），那么：

| 张量 | 形状 | 值 |
|---|---|---|
| `input_ids` | `[9]` | 9 个 token 摊平 |
| `positions` | `[9]` | `[0,1,2,3,4, 0,1, 0,1]` |
| `extend_start_loc` | `[3]` | `[0, 5, 7]` |
| `out_cache_loc` | `[9]` | 9 个槽 |
| `next_token_logits` | `[3, V]` | 只留 3 行 |

`positions` 与 `extend_start_loc` 都是算出来的，不是搬来的：

```python
# python/sglang/srt/model_executor/forward_batch_info.py:2457-2470
def compute_position_torch(
    extend_prefix_lens: torch.Tensor, extend_seq_lens: torch.Tensor
):
    positions = torch.cat(
        [
            torch.arange(
                prefix_len, prefix_len + extend_len, device=extend_prefix_lens.device
            )
            for prefix_len, extend_len in zip(extend_prefix_lens, extend_seq_lens)
        ],
        axis=0,
    )
    extend_start_loc = torch.zeros_like(extend_seq_lens)
    extend_start_loc[1:] = torch.cumsum(extend_seq_lens[:-1], dim=0)
    return positions.to(torch.int64), extend_start_loc
```

注意 `extend_start_loc` 是"每段起点的偏移"，而 trim 用的是
`cumsum(extend_seq_lens) - 1`（见 3.3 节）——同一个数组的两种用法，一个给
attention 的变长 kernel 当下标，一个给 logits 挑最后一行。

一处容易错：**page_size > 1** 时槽号按页分配（`python/sglang/srt/mem_cache/allocation.py:699-715`），
返回的仍是本轮新 token 的槽号序列，但底层属于刚分配或上次留下的页（第 10 章）。

## 七、边界、并发与错误路径

**KV 不足与 OOM。** `ModelRunner` 不做准入、不做抢占：池容量在阶段 ② 定死
（`max_total_num_tokens`、`max_running_requests`），放不下由调度器 retract（第 7 章），
runner 只会因"池是 None"或"形状对不上"断言失败。权重加载期 OOM 直接抛出；图捕获期
OOM 更隐蔽——捕获峰值比常驻高，每张图的量记进 `graph_memory_usage` 供审计。

这里要纠正一个常见预期：**主图捕获没有 try/except 兜底**，捕获失败（如 OOM）会向上
抛、进程退出。会退化成 `EagerRunner` 的是**配置层面关掉图**（`Backend.DISABLED`），
那条路径是正常分支（`python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py:540-550`），
不是失败兜底。只有少数辅助图（metadata glue graph）才有 "capture failed … falling
back" 的软失败处理（`python/sglang/srt/model_executor/runner/metadata_glue_graph.py:136`）。

**overlap 的流安全。** 开了 overlap schedule（第 7 章）后调度与执行在不同 stream 上
并发。`ModelRunner` 建了 `self.forward_stream`（`python/sglang/srt/model_executor/model_runner.py:519-523`），
`_reset_new_request_rows` 的注释强调 "on the forward stream, outside every CUDA
graph"：重置必须排上一轮 forward 之后、本轮之前，换 stream 会读到旧值。

**IDLE batch。** DP attention 下没分到请求的 rank 也要参与集合通信，否则别的 rank
会挂住。所以 `IDLE` 是一次真实的 forward：`positions` 是空张量
（`python/sglang/srt/model_executor/forward_batch_info.py:1171`），且走 CUDA graph（`is_cuda_graph()` 认 `IDLE`），
空跑的开销只是一张图的 replay。`ModelRunnerOutput` 那三个观测字段默认都是 `None`，
开了 `--enable-return-routed-experts` 才在 forward 末尾插一段 D2H 拷贝（异步做，口径见第 20 章）。


## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/model_executor/model_runner.py` | 2,917 行 | `ModelRunner`：初始化四阶段、`forward`、`_forward_raw`、`sample` |
| `python/sglang/srt/model_executor/forward_batch_info.py` | 2,488 行 | `ForwardBatch` 及 `init_new`、`compute_position`、MLP sync padding |
| `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` | 2,341 行 | decode 图的捕获、`can_run_graph`、重放 |
| `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` | 2,676 行 | prefill 图（breakable / full） |
| `python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py` | 219 行 | 分桶、pad、GC 冻结等共用逻辑 |
| `python/sglang/srt/model_executor/runner/eager_runner.py` | 466 行 | eager 执行体，按 mode 分派 |
| `python/sglang/srt/layers/logits_processor.py` | 2,109 行 | `LogitsProcessorOutput`、取行、lm_head、gather |
| `python/sglang/srt/managers/scheduler.py` | 5,000+ 行 | `init_model_worker` 串起四个阶段 |

## 常见误读

**误读 1："`ModelRunner.__init__` 里建好了 KV 池和 CUDA graph。"**
实际是四阶段分离，`__init__` 只做采样器与权重；池在 `alloc_memory_pool`、图在
`init_cuda_graphs`，由 `Scheduler.init_model_worker` 依次调——为了投机解码的
draft worker 能复用 target 的池、却有自己的图。

**误读 2："`forward` 返回 token。"**
`ModelRunnerOutput` 只有 logits 和几个观测字段；token 由 `ModelRunner.sample`
产出，调用方是 `TpModelWorker`（`python/sglang/srt/managers/tp_worker.py:724` 与 `804`）。

**误读 3："decode 的 `seq_lens` 是写之前的长度。"**
`prepare_for_decode` 先分配 `out_cache_loc` 再 `seq_lens += 1`
（`python/sglang/srt/managers/schedule_batch.py:1725-1732`）；`positions = seq_lens - 1` 才是新 token 的位置。

**误读 4："CUDA graph 只在 batch size 完全匹配时可用，回退 eager 是异常路径。"**
`_pad_to_bucket` 会往上取整到最近的桶（`python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:189-203`），
代价是填充行白算；只有 `--disable-cuda-graph-padding` 才逐 size 精确匹配。回退 eager
也不是异常：条件全在 `can_run_graph` 里提前判定，`EagerRunner` 还为图路径准备静态缓冲。

**误读 5："`is_extend()` 就是 prefill。"**
它还包含 `TARGET_VERIFY` 与 `DLLM_EXTEND`（`python/sglang/srt/model_executor/forward_mode.py:46-53`）：投机 verify
吃"多 token 的序列"这件事与 prefill 同形，因此共用 `extend_seq_lens` 那套字段。

**误读 6："TP 下每层固定两次 all-reduce。"**
`RowParallelLinear` 的 all-reduce 有开关：可换通信组（DP attention）、可量化
（仅 prefill）、可整体跳过（reduce-scatter 融合）。默认两次/层，但不是契约。


## 自测

1. `ModelRunner` 的构建分哪四个阶段？每个阶段的产物是什么？
2. 为什么 `create_sampler()` 可以在 `load_model()` 之前调用？
3. `ForwardMode` 里哪些值被 `is_extend()` 认作 extend？哪些被 `is_cuda_graph()` 认作可捕获？
4. 一次 decode 的 `seq_lens=[5,2,2]`，`positions`、`out_cache_loc`、`next_token_logits` 各是什么形状/值？
5. decode CUDA graph 的桶表怎么生成？bs=97 的批会被填到哪个桶、多算几行（占多少）？
6. 列出至少四条让 decode 批回退 eager 的条件。
7. TP 下 5 个通信点分别在哪？哪个默认关闭、为什么？
8. `_reset_new_request_rows()` 为什么必须在 forward stream 上、且在图之外执行？

<details>
<summary>参考答案</summary>

1. ① `initialize()`：`sampler` 与权重；② `alloc_memory_pool`：两个池 + 分配器 + 容量，
   并建 `sampling_pipeline`；③ `init_attention_backends`：`attn_backend` 与两个字符串；
   ④ `init_cuda_graphs`：`eager_runner` + 两个图 runner。

2. `Sampler` 构造只用通信组与开关（`python/sglang/srt/layers/sampler.py:120-140`），不碰
   权重（lm_head 属于 logits processor）；需要池的 `sampling_pipeline` 才在阶段 ② 建。

3. `is_extend()`：`EXTEND`、`MIXED`、`TARGET_VERIFY`、`DLLM_EXTEND`（以及
   `include_draft_extend_v2=True` 时的 `DRAFT_EXTEND_V2`）。`is_cuda_graph()`：
   `DECODE`、`TARGET_VERIFY`、`IDLE`、`DLLM_EXTEND`。

4. `positions=[4,1,1]`（`clamp(seq_lens-1)`）；`out_cache_loc` 形状 `[3]`（3 个槽号）；
   `next_token_logits` 形状 `[3, vocab_size]`（TP 下可能先只有 `vocab/tp`）。

5. 由 `generate_decode_cuda_graph_batch_sizes` 按 `max_bs` 生成：
   `[1,2,4,8,12] + range(16,257,8) + range(272,512,16) + range(512,max_bs+1,32)`；
   `--disable-cuda-graph-padding` 时退化为 1..max_bs 全捕。bs=97 落进 104 桶，
   多算 7 行，占这一轮算力的 7/104 ≈ 6.7%（分母是桶大小，不是 97）。

6. 任四条即可：`bs > max_bs`；`replace_embeds` 非空；投机 per-request 宽度不符；beam
   且无匹配图；DP 的 `can_run_decode_cuda_graph` 为假；混合 encoder batch；TBO 不可用；
   ngram token 数不匹配；megakernel 不覆盖。

7. ① embedding 输出；② 每层 attention o_proj；③ 每层 MLP down_proj（①②③ 都是
   all-reduce）；④ lm_head 的 vocab all-gather；⑤ 采样后 token 的 `all_reduce(MIN)`。
   第⑤个默认关闭：logits 在各 rank 一致、采样 kernel 确定性时结果本就相同；开
   grammar 或 kernel 不确定时才需要。

8. 新请求复用请求槽，槽上的请求级 state 必须先 `reset_new_rows()` 重置，否则读到
   上一个请求的状态。放另一条 stream 会与执行并发；录进图后重放清的是捕获时的
   行号，与当前复用的行对不上。

</details>

## 延伸阅读

- [第 7 章 调度器](../07-scheduler/README.md)：`ScheduleBatch` 怎么产生、overlap 如何重叠。
- [第 10 章 KV 内存池](../10-kv-memory-pool/README.md)：`out_cache_loc` 指向的池怎么
  布局，page_size 如何改变分配粒度。
- [第 12 章 Attention 后端与算子层](../12-attention-backends/README.md)：`init_forward_metadata`
  往 `ForwardBatch` 上挂了什么；[第 15 章](../15-model-layers/README.md)：一层的内部结构。
- [第 13 章 采样与输出](../13-sampling/README.md)：本章边界之后的顺序与语义。
- 官方文档的 "CUDA graph" 与 "PD disagg" 小节，以及 `test/registered/` 下针对
  `model_runner` 与 CUDA graph 的回归用例。
