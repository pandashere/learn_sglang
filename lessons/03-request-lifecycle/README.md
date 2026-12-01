# 第 3 章：一次请求的完整旅程（端到端时序）

`curl` 一条 `POST /v1/chat/completions`，几百毫秒后你收到 64 个 `data:` 帧和一个
`data: [DONE]`。这中间 SGLang 换过 6 种请求对象、跨过 3 次进程边界、调过 64 次
GPU forward。这一章只做一件事：把这条线按顺序走一遍，每个站点给出真实的
`文件:行`，并说清"到这里为止，请求变成什么样了"。

不读这一章会卡在哪里？三个地方。第一，后面每一章（调度、KV 池、model runner、
采样）讲的都是这条线上的**一段**，不知道自己在哪一段，就容易把 `ScheduleBatch`
当成"请求"来读。第二，SGLang 把一件事拆给三个进程，很多"为什么这里要 await"
只有站在整条线上才看得懂。第三，日志分属不同进程（`http_server`、`scheduler`、
`detokenizer`），没有时序图，顺序对不上。

与其它章的分工：第 2 章讲"为什么这么拆"（三段式运行时的设计动机），本章讲
"拆开之后一次请求具体怎么走"，第 4 章讲"HTTP 层本身怎么启动、怎么演变、
怎么报错"。因此本章对协议字段只做够用的交代，协议细节、路由清单、错误码
映射全部留给 [第 4 章](../04-openai-server/README.md)。

本章有一个反直觉的结论要先说：**HTTP 请求不经过 `Engine.generate`**。
`Engine` 是离线 Python API（`sgl.Engine(...).generate(...)`），它和 HTTP server
是同一个 `TokenizerManager` 的两个入口，而不是上下级。这一点在
"常见误读"里还会再出现一次，因为它直接影响你读代码时从哪个文件开始找。

## 本课定位

### 你将学会

- 沿着 `POST /v1/chat/completions` → SSE 的 11 个站点复述一次请求，并说出每个
  站点的函数名与文件位置。
- 说清请求对象的 6 种形态（`GenerateReqInput`、`TokenizedGenerateReqInput`、
  `Req`、`ScheduleBatch`、`BatchTokenIDOutput`、`BatchStrOutput`）各自在哪一侧
  存在、新增了什么、丢掉了什么。
- 从 `stream` / `stream_interval` 推出一次请求会产生多少个输出消息与多少个
  SSE 帧，而不是凭印象说"每步一帧"。
- 对一个具体规模（prompt 512 + 输出 64）算出调度步数、跨 ZMQ 消息数、
  跨进程搬运的字节量级。
- 指出首 token 路径与后续 token 路径的差别，并解释 TTFT 由哪几段组成。
- 走通客户端断连后的 abort 路径：谁先发现、`AbortReq` 怎么到调度器、
  为什么 HTTP 层不返回 400。
- 在 `http_server` / `scheduler` / `detokenizer` 三份日志里对齐同一条请求。

### 前置知识

- [第 2 章 架构亮点](../02-architecture-highlights/README.md)：三段式运行时、
  overlap scheduling 的动机。本章默认你知道"为什么要有 TokenizerManager"。
- [第 1 章 项目全景](../01-project-map/README.md)：`python/sglang/srt/` 下各子包的
  位置。
- 概念上懂 KV cache、prefill/decode；不需要懂 RadixAttention 的实现。

### 本章不深入

| 内容 | 去哪一章 |
|---|---|
| `GenerateReqInput` 全字段、多模态 processor | [第 6 章 输入处理](../06-input-processing/README.md) |
| `get_next_batch_to_run`、抢占、chunked prefill 的策略细节 | [第 7 章 调度器](../07-scheduler/README.md) |
| 前缀缓存命中如何改变 prefill 长度 | [第 8 章 RadixAttention](../08-radix-cache/README.md) |
| `ForwardBatch` 与 CUDA Graph | [第 10 章 模型执行](../10-model-runner/README.md) |
| 采样算子、logits 处理顺序、stop 判定 | [第 12 章 采样与输出](../12-sampling/README.md) |
| 路由清单、错误码、鉴权、其它协议 | [第 4 章 服务与入口层](../04-openai-server/README.md) |
| TP/DP 下的广播与 all-reduce | [第 13 章 分布式并行](../13-distributed/README.md) |

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| 请求对象 | `GenerateReqInput` | 协议层与引擎之间的"用户意图"：文本或 token、采样参数、是否流式 | `python/sglang/srt/managers/io_struct.py:220` |
| 已分词请求 | `TokenizedGenerateReqInput` | 加上 `input_ids`、已校验的 `SamplingParams`，准备跨进程 | `python/sglang/srt/managers/io_struct.py:1207` |
| 调度器请求 | `Req` | 调度器视角的请求：prompt + 已生成 token + KV 账本 + 结束状态 | `python/sglang/srt/managers/req.py:296` |
| 调度批 | `ScheduleBatch` | 一次 forward 的请求集合，加上拼好的 GPU 张量 | `python/sglang/srt/managers/schedule_batch.py:389` |
| token 输出批 | `BatchTokenIDOutput` | 调度器 → detokenizer 的增量 token id | `python/sglang/srt/managers/io_struct.py:1836` |
| 文本输出批 | `BatchStrOutput` | detokenizer → tokenizer 的增量文本 | `python/sglang/srt/managers/io_struct.py:1946` |
| 分词管理器 | `TokenizerManager` | 主进程里的请求入口：分词、记账、收结果、拼 SSE | `python/sglang/srt/managers/tokenizer_manager.py:628` |
| 调度器 | `Scheduler` | 子进程，每个 `(pp_rank, tp_rank)` 一个，负责排队、组批、执行、回传 | `python/sglang/srt/managers/scheduler.py:516` |
| 反分词管理器 | `DetokenizerManager` | 子进程，把增量 token id 变成增量文本 | `python/sglang/srt/managers/detokenizer_manager.py:80` |
| 流式间隔 | `stream_interval` | 攒够多少个未发送 token 才发一批 | `python/sglang/srt/sampling/sampling_params.py:195` |
| 进程间通道 | ZMQ | 进程间 socket；SGLang 用 `PUSH`/`PULL` 单向管道，发送端不阻塞也不确认，丢了只能靠回传通道发现 | `python/sglang/srt/managers/tokenizer_manager.py:860` |
| 服务端推送事件 | SSE（Server-Sent Events） | 一个长连接上按 `data: <json>` + 空行分帧的文本流，以 `data: [DONE]` 收尾 | `python/sglang/srt/entrypoints/http_server.py:973-993` |
| 首 token 时延 | TTFT | 从收到请求到第一个带内容的帧 | 本章第四节 |
| 中止 | abort | 客户端走了或超时，请求被回收但不算错误 | `python/sglang/srt/managers/io_struct.py:2557` |

## 一、模块总览：它在系统里的位置

SGLang 的在线服务由三类常驻角色加每 rank 一个执行进程组成。一次在线请求只会
经过其中四个角色，顺序固定：

HTTP server（主进程）→ TokenizerManager（主进程）→ Scheduler（子进程，
rank 0）→ TpModelWorker（Scheduler 进程内）→ 回到 Scheduler → DetokenizerManager
（子进程）→ 回到 TokenizerManager → HTTP server 写 SSE。

图 3-1 是这条线的完整时序，圆点沿箭头移动的方向就是数据流动的方向。

![图 3-1 一次 chat 请求的数据流](img/fig-1-flow.svg)

图 3-1 一次 chat 请求的数据流：12 段箭头是这张图的粒度，其中 3 段跨进程。与正文第三节的
11 步对照：第 4—5 段（`tokenize`、`ZMQ PUSH → PULL`）对应正文第 3—4 步，第 11—12 段
（`out dict`、`SSE`）对应正文第 11 步，其余一一对应。

看图时注意三件事：

1. `TpModelWorker` 与 `Scheduler` 之间**没有箭头跨进程**——`TpModelWorker` 是
   Scheduler 进程内的对象（`python/sglang/srt/managers/scheduler.py` 里通过 `self.model_worker`
   持有），Ray 模式除外。所以"调度器调 worker"是一次普通函数调用，不是 IPC。
2. `DetokenizerManager` 是**单向旁路**：Scheduler 只往它推，它只往 TokenizerManager
   推。它不参与调度，也不持有请求状态机（状态在 `Req` 与 `ReqState` 里）。
3. 最后两段（`out dict`、`SSE data:`）都在主进程内完成，没有 IPC。也就是说
   一个 64 token 的流式请求，跨进程的消息数由中间三段决定，不由帧数决定。

为什么只让一个调度器收请求？`python/sglang/srt/managers/scheduler_components/request_receiver.py:141-152`
显示只有 `pp_rank == 0 && attn_tp_rank == 0 && attn_cp_rank == 0` 的那个调度器持有
`PULL` socket 从 ZMQ 拉取（`attn_cp` 是上下文并行（context parallel）：把一条长序列
切到多卡，`attn_cp_rank == 0` 是这一组里的收件人）。其余 rank 通过
`_broadcast_reqs_across_ranks`（同文件 `183` 起）从通信组拿同一份请求，这样
"谁收到请求"只有一个答案，避免 N 个 rank 各自排队导致 batch 不一致。

## 二、关键数据结构

### 2.1 六种形态一览

请求在这条线上换了 6 次形态。图 3-2 把它们按进程边界排开。

![图 3-2 请求对象在进程边界上的变形](img/fig-2-objects.svg)

图 3-2 六种形态：前两种是"用户意图"，中间两种是"调度器状态"，后两种是"回包增量"。

逐段说明新增与丢弃的字段（字段名均来自源码，可在对应行核对）：

| 形态 | 谁创建 | 新增了什么 | 丢掉了什么 | 为什么可以丢 |
|---|---|---|---|---|
| `GenerateReqInput` | 协议层 `_convert_to_internal_request`，或 `Engine.generate` | `text` / `input_ids` / `input_embeds` 三选一；`image_data` 等媒体；`sampling_params`（**dict**）；`stream`；`rid`；`return_logprob` 等返回项 | 整段 OpenAI 报文（`messages`、`tools`、`response_format`）在这里就被消化掉了 | 模板渲染已完成，`messages` 变成了一个字符串或一段 token |
| `TokenizedGenerateReqInput` | `TokenizerManager._tokenize_one_request` | `input_ids`（`array("q")`）；`sampling_params`（**`SamplingParams` 对象**，已 `normalize` + `verify`）；`mm_inputs`（processor 输出）；`lora_id`；`time_stats` | 原始 `image_data` 原始字节；`watermark` / `max_thinking_tokens` 等被折叠进 `sampling_params` | 媒体已经过 processor，重传原始字节没有意义；采样参数已经合并成一份 |
| `Req` | `Scheduler.handle_generate_request` | `origin_input_ids`、`output_ids`、`kv`（KV 账本）、`finished_reason`、`send_token_offset`、`extend_batch_idx` | 除 `http_worker_ipc` 外的 HTTP 侧信息；`input_text` 只留作多模态与日志 | 调度器只关心 token 与 KV，不关心 HTTP |
| `ScheduleBatch` | `get_next_batch_to_run` | `reqs`（列表）、`req_pool_indices`、`input_ids`（GPU 张量）、`seq_lens`、`forward_mode` | 单个请求的边界（被压成 batch 维度） | 一次 forward 只认张量 |
| `BatchTokenIDOutput` | `SchedulerOutputStreamer` | `output_ids_flat` + `output_ids_offsets`（**增量**）、`finished_reasons`、`completion_tokens` | KV、`ScheduleBatch`、logits | detokenizer 只需要新 token 与是否结束 |
| `BatchStrOutput` | `DetokenizerManager`（`python/sglang/srt/managers/detokenizer_manager.py:428` 的 `return BatchStrOutput(...)`） | `output_strs`（**增量文本**）、透传的 token id | `mm_inputs`、prompt 侧信息（prompt_tokens 走 `request_stats`） | 上层已经知道 prompt 是什么 |

两个细节值得单独记：`input_ids` 在跨进程前被转成 `array("q")`（8 字节整数），
不是 Python `list[int]`——512 个 token 从 512 个对象变成 4 KiB 连续内存：

`python/sglang/srt/managers/tokenizer_manager.py:1866-1868`

```python
        input_ids_arr: Optional[array[int]] = (
            array("q", input_ids) if input_ids is not None else None
        )
```

而输出侧用的是"扁平数组 + 偏移"而不是"每行一个 list"，理由在字段注释里写着：
`output_ids_flat` 是所有行拼起来的连续数组，行 i 的切片由 `output_ids_offsets`
给出，取值函数是 `row_output_ids`（`python/sglang/srt/managers/io_struct.py:2036-2040`）。
一个 batch 里 N 个请求各发 1 个 token 时，msgpack 只需要序列化一个 N 元素数组
而不是 N 个单元素列表。

### 2.2 `GenerateReqInput`：两个入口共用的一种形态

`GenerateReqInput` 是 `@dataclass`（`python/sglang/srt/managers/io_struct.py:219-220`），
`text`、`input_ids`、`input_embeds` 三者可以给一个，`sampling_params` 是一份
**字典**而不是对象——校验发生在 tokenizer 侧，不在这里。

在线路径由协议层构造它，位置在 `_convert_to_internal_request` 的尾部：

`python/sglang/srt/entrypoints/openai/serving_chat.py:1312-1322`

```python
        adapted_request = GenerateReqInput(
            **prompt_kwargs,
            image_data=processed_messages.image_data,
            video_data=processed_messages.video_data,
            audio_data=processed_messages.audio_data,
            sampling_params=sampling_params,
            return_logprob=request.logprobs,
            logprob_start_len=-1,
            top_logprobs_num=request.top_logprobs or 0,
            return_sampling_mask=request.return_sampling_mask,
            sampling_logprobs_mode=request.sampling_logprobs_mode,
```

`prompt_kwargs` 是 `{"input_ids": ...}` 或 `{"text": ...}` 之一，取决于模板渲染
结果能否直接复用 token（`_can_reuse_text_only_prompt_ids`）。也就是说"发文本还是
发 token"不是调用方决定的，是服务端按能否复用 prompt token 自己选的。

离线路径则由 `Engine.generate` 构造同一个类：

`python/sglang/srt/entrypoints/engine.py:484-530`

```python
        obj = GenerateReqInput(
            text=prompt,
            input_ids=input_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            # …
        )
        generator = self.tokenizer_manager.generate_request(obj, None)

        if stream:

            def generator_wrapper():
                while True:
                    try:
                        chunk = self.loop.run_until_complete(generator.__anext__())
                        yield chunk
                    except StopAsyncIteration:
                        break

            return generator_wrapper()
        else:
            ret = self.loop.run_until_complete(generator.__anext__())
```

注意第 518 行的 `self.tokenizer_manager.generate_request(obj, None)`：HTTP 路由
最终也是调这个方法（第二个参数传 `raw_request` 而不是 `None`）。两个入口在这里
汇合，之后完全同路。`Engine` 与 HTTP server 的关系（谁创建谁、谁持有谁）是
[第 4 章](../04-openai-server/README.md)的内容。

### 2.3 `TokenizedGenerateReqInput`：跨进程的那一份

它是 `msgspec` 的 `Struct`（`python/sglang/srt/managers/io_struct.py:1207`）——可以理解成
"dataclass 的零拷贝版本"：跨进程时直接用 msgpack 编码字段，不需要先建 Python 对象、
也不走 pickle 的 `__reduce__`，所以比 pickle 快，而且 C 扩展能直接按 schema 校验类型。字段在
`python/sglang/srt/managers/tokenizer_manager.py:1923` 起逐个填。挑几个必须理解的：

- `input_ids: Optional[array]`——上面说的 `array("q")`。
- `sampling_params: SamplingParams`——注意类型变了，字典在这里变成了对象，
  并且已经跑过 `normalize()`（把 `stop` 展开成 `stop_strs` 等）与 `verify()`
  （对照 vocab size 检查 token id）。所以调度器侧不再做参数校验。
- `mm_inputs`——多模态 processor 的输出（embedding、图像 token 的占位长度），
  详见 [第 6 章](../06-input-processing/README.md)。
- `time_stats`——请求计时对象。它被显式地"绕开"了序列化：发送前后分别
  `set_api_server_dispatch_time()` / `set_api_server_dispatch_finish_time()`
  （`python/sglang/srt/managers/tokenizer_manager.py:2203`、`2216`），因为计时是进程本地的。

### 2.4 `Req` 与 `ScheduleBatch`：调度器的两个世界

`Req` 是"一个请求的一生"，`ScheduleBatch` 是"一次 forward 的一瞬"。二者的字段
分工很明确：`Req` 里有 `output_ids`（只增）、`kv`（KV 账本）、`finished_reason`
（终态）、`send_token_offset`（已经发到哪了，用于算增量）；`ScheduleBatch` 里
只有张量和对池子的引用：

`python/sglang/srt/managers/schedule_batch.py:388-400`

```python
@dataclasses.dataclass
class ScheduleBatch(ScheduleBatchDisaggregationDecodeMixin):
    """Store all information of a batch on the scheduler."""

    # === Core: request list (ForwardBatch derives lora_ids / rids / positions from it) ===
    reqs: List[Req]

    # === Global config and shared resources (engine-lifetime; identical across batches) ===
    # Memory pool and cache
    req_to_token_pool: ReqToTokenPool = None
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator = None
    tree_cache: BasePrefixCache = None
```

`reqs` 是唯一的信息源，`ForwardBatch` 从它派生 `rids`、`positions`、`lora_ids`
（第 4 行的注释就是这个意思）。这带来一个不变量：**`ScheduleBatch` 不拥有请求的
生命周期**，请求结束与否看 `Req.finished()`（`python/sglang/srt/managers/req.py:982`），而
batch 每步都可能重组。第 7 章会反复用到这一点。

`ScheduleBatch` 的 GPU 张量字段（`input_ids`、`input_embeds`、`seq_lens` 等）在
`python/sglang/srt/managers/schedule_batch.py:458` 之后，标注为"GPU tensors crossing to ForwardBatch"。
它们的存在只为一次 forward，forward 结束就可能被下一批覆写。

## 三、主流程逐步拆解

下面是 11 步。每步给输入、输出、以及失败时走哪条路。

### 第 1 步：路由接住请求

`python/sglang/srt/entrypoints/http_server.py:1889-1898`

```python
@app.post("/v1/chat/completions", dependencies=[Depends(validate_json_request)])
async def openai_v1_chat_completions(
    request: ChatCompletionRequest, raw_request: Request
):
    """OpenAI-compatible chat completion endpoint."""
    return model_json_response(
        await raw_request.app.state.openai_serving_chat.handle_request(
            request, raw_request
        )
    )
```

输入是 HTTP 报文；`dependencies=[Depends(validate_json_request)]` 先检查
`content-type: application/json`（`python/sglang/srt/entrypoints/http_server.py:724`），不合法就抛
`RequestValidationError`，由全局 handler 变成 400。`ChatCompletionRequest` 是
pydantic 模型，字段不合法在这一层就被拒（也是 400，见第 4 章）。

注意 `raw_request.app.state.openai_serving_chat`——服务对象不在模块全局变量里，
而是挂在 FastAPI app 的 `state` 上，由 `lifespan`（`python/sglang/srt/entrypoints/http_server.py:313-314`）创建，
赋值发生在同函数 `344` 起。
这带来一个可测性上的后果：单元测试可以塞一个假 `state` 而不启动引擎。

### 第 2 步：服务基类做派发

`python/sglang/srt/entrypoints/openai/serving_base.py:88-118`

```python
        try:
            # Validate request
            error_msg = self._validate_request(request)
            if error_msg:
                return self.create_error_response(error_msg)

            # Log the raw OpenAI request payload before conversion to tokenized form.
            request_logger = self.tokenizer_manager.request_logger
            if request_logger.log_requests and request_logger.log_requests_level >= 2:
                request_logger.log_openai_received_request(request, request=raw_request)

            # Convert off-loop: jinja render + full-prompt tokenization blocks
            # the loop on long prompts, and the rust tokenizer releases the GIL.
            loop = asyncio.get_running_loop()
            adapted_request, processed_request = await loop.run_in_executor(
                None, self._convert_to_internal_request, request, raw_request
            )

            if isinstance(adapted_request, (GenerateReqInput, EmbeddingReqInput)):
                # Only set timing fields if adapted_request supports them
                adapted_request.received_time = received_time

            # Note(Xinyuan): raw_request below is only used for detecting the connection of the client
            if hasattr(request, "stream") and request.stream:
                return await self._handle_streaming_request(
                    adapted_request, processed_request, raw_request
                )
            else:
                return await self._handle_non_streaming_request(
                    adapted_request, processed_request, raw_request
                )
```

三件事按顺序发生：校验（`_validate_request`，含 n/stop/tool 等组合规则）、
转换（在**线程池**里做，因为 jinja 模板渲染会阻塞事件循环）、分叉
（`request.stream` 决定走流式还是非流式）。

`adopted_request.received_time = received_time` 是计时起点：TTFT 的计时从
这一行之前的 `monotonic_time()`（`python/sglang/srt/entrypoints/openai/serving_base.py:86`）开始，而不是从引擎
收到请求开始。这解释了一个常见困惑——客户端量到的 TTFT 总比
`meta_info.e2e_latency` 大一点点。

### 第 3 步：TokenizerManager 接管

`python/sglang/srt/managers/tokenizer_manager.py:1148-1163`

```python
                # Tokenize the request and send it to the scheduler
                if obj.is_single:
                    tokenized_obj = await self._tokenize_one_request(obj)
                    state = self.rid_to_state[obj.rid]
                    if obj.return_prompt_token_ids:
                        state.prompt_token_ids = list(tokenized_obj.input_ids)
                    await self._send_with_disconnect_monitor(
                        self._send_one_request(tokenized_obj), obj, request
                    )
                    if obj.input_ids is not None and not self._reads_input_ids_late():
                        obj.input_ids = None
                        state.prompt_released = True
                    async for response in self._wait_one_response(
                        obj, request, state=state
                    ):
                        yield response
```

这个函数（`generate_request`，`python/sglang/srt/managers/tokenizer_manager.py:1100`）是一个
**async generator**：它先做完分词与投递，然后 `async for` 等着产出。上层拿到的
不是一个 future，而是一个可以逐帧消费的迭代器——这就是 SSE 的源头。

三处值得注意：

1. `_init_req_state`（在 `python/sglang/srt/managers/tokenizer_manager.py:1122` 被调用）为每个 rid 建一个 `ReqState`，
   里面有 `event`（`asyncio.Event`）、`out_list`、`finished`。**结果到了不直接
   yield，而是 append 到 `out_list` 并 `event.set()`**，由等待方在这一层做
   去重与合并（`_stream_one_response`，`2551` 起；等待与超时检查在
   `_wait_one_response`，`2530` 起）。这是单进程内多协程的解耦点。
2. `obj.input_ids = None`（第 1158 行）是内存优化：分词结果已经交给调度器，
   主进程不再持有那份 prompt token，`state.prompt_released = True` 记账。
3. 若在分词阶段就失败（例如超过上下文长度），异常在 `except BaseException`
   （第 1169 行）里被处理：未投递的 `rid_to_state` 条目被释放，异常继续上抛
   成 `ValueError`，最终在 HTTP 层变成 400。

分词本体在 `_tokenize_one_request`（`python/sglang/srt/managers/tokenizer_manager.py:1307`），输入是
`GenerateReqInput`，输出是 `TokenizedGenerateReqInput`。它也负责多模态
processor 的调用与采样参数校验（`sampling_params.verify(...)`，
`python/sglang/srt/managers/tokenizer_manager.py:1889-1890`）。

### 第 4 步：ZMQ 投递

`_send_one_request`（`python/sglang/srt/managers/tokenizer_manager.py:2176`）做三件与本章相关的事：把
多模态特征换成共享内存句柄（`wrap_shm_features`）、把不可直接序列化的字段
打包（`wrap_pickle_fields`）、然后 `_dispatch_to_scheduler`。socket 的极性在
`init_ipc_channels`（`python/sglang/srt/managers/tokenizer_manager.py:860`）里定死：TokenzierManager 用
`PUSH`，Scheduler rank 0 用 `PULL`，单向、无应答。可以把它想成只写不读的管道：
写完就忘，**投递完拿不到"回执"**，所以后面所有的失败都必须靠输出流或 abort 消息回报。

### 第 5 步：Scheduler 收到并变成 `Req`

Scheduler 的每条循环都以接收开始，接收后逐个派发：

`python/sglang/srt/managers/scheduler.py:2461-2463`

```python
            output = self._request_dispatcher(recv_req)
            if output is None:
                output = self._rust_control_ack(recv_req)
```

`_request_dispatcher` 是一张 `TypeBasedDispatcher` 表，第一项就是
`(TokenizedGenerateReqInput, self.handle_generate_request)`（`python/sglang/srt/managers/scheduler.py:2030`），
`AbortReq` 也在这张表里（`python/sglang/srt/managers/scheduler.py:2039`）——两类消息走同一个 socket。

`handle_generate_request`（`python/sglang/srt/managers/scheduler.py:3449`）把 tokenized 对象变成 `Req`：

`python/sglang/srt/managers/scheduler.py:4245-4250`

```python
        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids,
            recv_req.sampling_params,
            positional_embed_overrides=recv_req.positional_embed_overrides,
```

之后还有几项校验：多模态输入能否展开、prompt 长度是否超限
（`validate_input_length`）。任何一项失败都不会抛异常，而是
`req.set_finish_with_abort(...)` 然后照样 `_add_request_to_queue(req)`
（`python/sglang/srt/managers/scheduler.py:4313-4316`）——**让请求带着"已失败"的状态进入等待队列**，
这样它会被正常的结束流程清理掉。这是 SGLang 处理错误的一贯做法：不制造
旁路，把错误也变成一种结束原因。

### 第 6 步：组批

`get_next_batch_to_run`（`python/sglang/srt/managers/scheduler.py:4458`）从 `waiting_queue` 里取请求组成
prefill 批（`ForwardMode.EXTEND`），或者把 `running_batch` 作为 decode 批。
这一步先做**准入**（admission）：判断这个请求现在能不能进批——显存够不够放它的
prompt KV、`max_running_requests` 还有没有空位；进不去的留在队列里等下一轮。
这一步的输入是若干 `Req`，输出是一个 `ScheduleBatch`。策略（优先级、chunked
prefill 切块、抢占）全在 [第 7 章](../07-scheduler/README.md)。

### 第 7 步：forward 与采样

`run_batch`（`python/sglang/srt/managers/scheduler.py:5552`）→ `TpModelWorker.forward_batch_generation`
（`python/sglang/srt/managers/tp_worker.py:659`）→ `ForwardBatch.init_new` →
`ModelRunner.forward`（`python/sglang/srt/model_executor/model_runner.py:1990`）。
forward 返回 logits 后，worker 调用采样：

`python/sglang/srt/managers/tp_worker.py:802-810`

```python
            if not forward_batch.is_prefill_only:
                # For normal requests, sample the next token ids.
                batch_result.next_token_ids = self.model_runner.sample(
                    logits_output, forward_batch
                )
            else:
                # For prefill-only requests, create dummy token IDs on CPU
                # The size should match the batch size (number of sequences), not total tokens
                batch_result.next_token_ids = torch.zeros(
```

`ModelRunner.sample`（`python/sglang/srt/model_executor/model_runner.py:2286`）再调
`SamplingPipeline.sample`（`python/sglang/srt/sampling/sampling_pipeline.py:87`），最终进
`Sampler.forward`（`python/sglang/srt/layers/sampler.py:142`），也就是采样参数真正生效的地方
（第 12 章）。

`is_prefill_only` 这个分支很关键：分块预填充（chunked prefill）的**中间块**不采样，
只返回全 0 占位。所以一块 prefill 不产生 token，只有最后一块产生第一个 token。

### 第 8 步：结果处理与增量输出

forward 的结果不会立刻变成 SSE。先经过 `process_batch_result`
（`python/sglang/srt/managers/scheduler.py:6051`）→ `process_batch_result_decode`
（`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1159`），在那里
把新 token 追加进 `Req`：

`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1250-1254`

```python
            else:
                req.output_ids.extend(next_token_id)
                new_accept_len = len(next_token_id)
                self._maybe_update_reasoning_tokens(req, next_token_id)
            req.update_finish_state(new_accept_len)
```

`update_finish_state` 判定是否命中 `max_new_tokens` / EOS / stop，命中就设置
`finished_reason`。紧接着 `_handle_finish_state_updated_req` 释放 KV、把请求移出
running batch（第 7 章）。

然后才是"发不发"的决策，这个决策不在 scheduler 主循环里，而在 output streamer 里：

`python/sglang/srt/managers/scheduler_components/output_streamer.py:583-614`

```python
        if req.finished():
            assert not req.finished_output
            req.finished_output = True
            record_send(req, "stream")
            if req.finished_len is None:
                req.finished_len = len(req.output_ids)
            should_output = True
        else:
            if req.stream:
                stream_interval = (
                    req.sampling_params.stream_interval or self.default_stream_interval
                )

                # Send every step at the default interval of 1. Otherwise send
                # the first token at once, then whenever at least
                # stream_interval tokens are unsent: a step can append several
                # tokens (speculative decoding, dLLM), so it can pass a multiple
                # of the interval without landing on it.
                num_unsent = len(req.output_ids) - req.send_token_offset
                should_output = (
                    stream_interval == 1
                    or num_unsent >= stream_interval
                    or (req.send_token_offset == 0 and num_unsent > 0)
                )

                if should_output:
                    # check_match_stop_str_prefix if  tail_str's suffix match stop_str prefix
                    should_output &= not req.check_match_stop_str_prefix()
            else:
                should_output = (
                    len(req.output_ids) % self.default_force_stream_interval == 0
                )
```

这段代码回答了"`stream` 与 `stream_interval` 如何决定发多少 chunk"：

- `req.finished()`：无条件发，且只发一次（`finished_output` 断言保证）。
- `req.stream == True`：`stream_interval == 1`（服务端默认值，
  `python/sglang/srt/arg_groups/fields/serving.py:258-261` 里 `stream_interval = 1`）时**每步发**；
  否则攒够 `stream_interval` 个未发 token 才发，但首 token 例外（
  `send_token_offset == 0 and num_unsent > 0` 立即发）。
- `req.stream == False`：按 `len(req.output_ids) % default_force_stream_interval == 0`
  发，`default_force_stream_interval` 来自环境变量 `SGLANG_FORCE_STREAM_INTERVAL`，
  默认 **50**（`python/sglang/srt/environ.py:789`）。也就是说非流式请求在 64 token 的场景下
  只会产生 2 次输出：第 50 个 token 一次、结束一次。
- 最后那道 `check_match_stop_str_prefix()`：如果已生成文本的尾巴是某个 stop
  字符串的前缀，就先压住不发，否则客户端会看到 stop 串的一部分。

这里还有一个容易被忽略的"攒批"机制：`_GenerationStreamAccumulator` 把同一批里
所有"该发"的请求攒成一个 `BatchTokenIDOutput`（`python/sglang/srt/managers/scheduler_components/output_streamer.py:887` 的
`to_payload`），而不是每个请求一条消息。所以 N 个并发请求同一 step 结束，
Scheduler → Detokenizer 的消息数是 1 而不是 N。

### 第 9 步：Detokenizer 变成文本

`DetokenizerManager.event_loop`（`python/sglang/srt/managers/detokenizer_manager.py:164`）
是一个死循环：收一个对象、派发、有返回值就发回去。生成路径进
`handle_batch_token_id_out`：

`python/sglang/srt/managers/detokenizer_manager.py:406-425`

```python
    def handle_batch_token_id_out(self, recv_obj: BatchTokenIDOutput):
        maybe_perturb_batch_token_id_out(recv_obj)
        states = self._update_detokenize_states(recv_obj)
        headers = [None if s is None else s.header for s in states]
        # Beam decoding is additive: a batch may mix beam leaders with normal
        # requests, so every item still goes through the standard decode.
        if is_beam_search_batch(recv_obj):
            decode_beam_search_output(
                recv_obj,
                headers,
                tokenizer=self.tokenizer,
                disable_batch_decode=self.disable_tokenizer_batch_decode,
                trim_matched_stop=self.trim_matched_stop,
            )
        # If handling idle batch, set output_strs to [].
        output_strs = (
            self._decode_batch_token_id_output(recv_obj, states)
            if len(recv_obj.rids) > 0
            else []
        )
```

`_decode_batch_token_id_output`（同文件 `308` 起）做**增量解码**：每个 rid 有一份
`DetokenizeState`，只解码"还没解过的那几个 id"，再把结果与上次的文本对比取增量。
这样做是因为 BPE 的 token 边界不等于 UTF-8 字符边界——一个汉字可能由 2 个 token
拼成，只解最后一个 token 会得到乱码。状态表是 `OrderedDict` 子类
`LimitedCapacityDict`：`__setitem__` 里发现 `len >= capacity` 就 `popitem(last=False)`
淘汰最旧（`python/sglang/srt/managers/incremental_detokenize.py:261-272`）；容量默认
65536（`SGLANG_DETOKENIZER_MAX_STATES`，`python/sglang/srt/environ.py:792`）。

返回的 `BatchStrOutput`（`python/sglang/srt/managers/detokenizer_manager.py:428`）字段与入参一一对应，只是多了
`output_strs`、少了 `mm_inputs`。

### 第 10 步：TokenizerManager 收结果并转成回包

`handle_loop`（`python/sglang/srt/managers/tokenizer_manager.py:3167`）收到 `BatchStrOutput` 后进
`_handle_batch_output`（`3182`）：拼 `meta_info`（`finish_reason`、`prompt_tokens`、
`completion_tokens`、`cached_tokens`、可选 logprobs），把增量文本与 token id 追加到
`ReqState`，然后 `state.event.set()` 唤醒第 3 步那个 `async for`。

`_stream_one_response`（`2551`）负责把 `out_list` 里的多帧合并成一帧交给调用方：
在 `incremental_streaming_output` 模式下会 `_coalesce_streaming_chunks`（`2448`），
非增量模式下取最后一帧并补上累积文本。**这意味着"引擎产出多少帧"和
"HTTP 层写出多少帧"在并发下不一定相等**——合并只发生在同一次 `event` 唤醒里
积压了多帧时。

### 第 11 步：写成 SSE

`python/sglang/srt/entrypoints/http_server.py:973-993`

```python
        async def stream_results() -> AsyncIterator[bytes]:
            # A client may stop reading at a request's finishing event; a proxy
            # that has not read [DONE] by then sees a cancelled stream. So a
            # single request's last event, and an error event, go out in one
            # write with [DONE]. A batch (several prompts, or n > 1) still
            # writes [DONE] on its own. The tokenizer manager sets is_single
            # when it normalizes obj, before the first output; one that
            # normalizes a copy leaves it unset, which reads as a batch.
            done_sent = False
            try:
                async for out in _global_state.tokenizer_manager.generate_request(
                    obj, request
                ):
                    event = b"data: " + dumps_json(out) + b"\n\n"
                    if (
                        getattr(obj, "is_single", False)
                        and out["meta_info"]["finish_reason"] is not None
                    ):
                        event += b"data: [DONE]\n\n"
                        done_sent = True
                    yield event
```

`stream` 为真时返回 `StreamingResponse`（`media_type="text/event-stream"`），
并且挂了一个 background task（`_global_state.tokenizer_manager.create_abort_task(obj)`）。
非流式则只取一帧 `__anext__()` 直接 JSON 返回（`python/sglang/srt/entrypoints/http_server.py:1021-1029`）。

`[DONE]` 的发送规则值得记：单个请求（`is_single`）时，最后一个事件和 `[DONE]`
**拼在同一个 write 里**——注释解释得很直接：客户端读完最后一帧就断开，如果
`[DONE]` 单独写，中间经过的代理会看到流被取消。多请求批（batch 或 `n > 1`）仍
单独写 `[DONE]`。

OpenAI chat 这条路径的 `[DONE]` 在另一处：`python/sglang/srt/entrypoints/openai/serving_chat.py:2883`，在
`_generate_chat_stream` 的末尾无条件 `yield "data: [DONE]\n\n"`。两条路径都发
一次，但位置不同——`/generate` 在 http_server，`/v1/chat/completions` 在 serving 层。

## 四、一个真实规模的算例

设定：1 个请求，prompt 512 token（tokenize 后），`max_new_tokens=64`，
未命中 EOS，`stream=true`，未显式设置 `stream_interval`，TP=1，未开投机解码，
未开 chunked prefill（512 远小于默认预算）。

| 量 | 值 | 推法 |
|---|---|---|
| 调度步数 | **64** | 1 个 prefill 步（512 token 一次 forward，产出第 1 个 token）+ 63 个 decode 步（每步 1 token，产出第 2—64 个）。第 64 步后 `output_ids` 长度达到 `max_new_tokens`，`update_finish_state` 置结束 |
| prefill 的 GPU token 数 | 512 | 一次 forward 的 `input_ids` 长度 |
| decode 的 GPU token 数 | **63** | 63 个 decode 步，每步 forward 1 个 token |
| `BatchTokenIDOutput` 条数 | **64** | `stream=true` 且 `stream_interval=1`：每个产生 token 的 step 发一条（`python/sglang/srt/managers/scheduler_components/output_streamer.py:602-605`） |
| `BatchStrOutput` 条数 | 64 | detokenizer 一进一出 |
| `/generate` 的 SSE 事件数 | **65** | 64 个 `data: {...}` + 1 个 `data: [DONE]`；最后一个 write 里两者合并，所以 write 次数是 64 |
| `/v1/chat/completions` 的 SSE 帧数 | ≈66 + `[DONE]` | 64 个内容帧 + 1 个 role-only 首帧（`python/sglang/srt/entrypoints/openai/serving_chat.py:2660` 附近）+ 1 个 finish 帧；若带 `stream_options.include_usage` 再多 1 个 usage 帧 |
| 跨 ZMQ 消息数 | **129** | 1（`TokenizedGenerateReqInput`）+ 64（`BatchTokenIDOutput`）+ 64（`BatchStrOutput`） |
| 其中"大对象" | 1 次 | 只有第 1 条消息带 512 个 token（`array("q")`，4 KiB）；其余每条只带 1 个 token 的增量 |
| 若 `stream=false` | 消息数 **5**，HTTP 只回 1 个 JSON | `1(Tokenized) + 2(BatchTokenIDOutput) + 2(BatchStrOutput)`：输出只在第 50 个 token（`% 50 == 0`）与结束时各发一次 |

三个可以把这张表推翻的条件，也一并记住：

1. **chunked prefill**：若把 `--chunked-prefill-size` 压到 256，512 会被切成 2 块，
   第一块 `is_prefill_only` 不采样（`python/sglang/srt/managers/tp_worker.py:800`），于是步数变 65、输出消息
   仍是 64（第一块不产生 token）。
2. **并发**：如果有 N 个请求同一步都在跑，`BatchTokenIDOutput` 会被攒成一条
   （`python/sglang/srt/managers/scheduler_components/output_streamer.py:887`），此时"每请求一条"不成立，但"每 step 一条"仍然成立。
3. **投机解码**：一次 decode 可能接受多个 token（第 15 章），步数会明显少于 64，
   而 `num_unsent` 可能一次跨过多个 `stream_interval`，所以代码里判的是
   `num_unsent >= stream_interval` 而不是相等。

首 token 路径与后续 token 路径的差别只有一处：首 token 的生产者是**prefill 那一次
forward**，之后每次 forward 只处理 1 个 token。所以 TTFT ≈ 队列等待 + 1 次
（可能分块）prefill forward + 采样 + detokenize + 写 socket；而 TPOT ≈ 1 次
decode forward + 采样 + detokenize + 写 socket。这也解释了为什么"prompt 越长
TTFT 越高，但 TPOT 几乎不变"。

## 五、边界、并发与错误路径

### 5.1 客户端断开

断开是**最常见的失败**，也是最容易被误判成错误的失败。图 3-3 是它的完整路径。

![图 3-3 客户端断连后的 abort 路径](img/fig-3-abort.svg)

图 3-3 断连后的 abort 路径：轮询连接状态是 TokenizerManager 自己做的（它持有 `request`
对象），HTTP 层只观察到"生成器结束"，真正的回收发生在调度器。

有两个独立的探测器：

1. **等待期轮询**：`_stream_one_response`（`python/sglang/srt/managers/tokenizer_manager.py:2551`）用
   `asyncio.wait_for(state.event.wait(), timeout=_REQUEST_STATE_WAIT_TIMEOUT)`
   等结果，超时后如果 `await request.is_disconnected()` 为真，就
   `self.abort_request(obj.rid)` 并抛 `ValueError`（"type 1"）。
2. **响应结束后的兜底**：`create_abort_task` 挂了一个 background task：

`python/sglang/srt/managers/tokenizer_manager.py:3129-3142`

```python
    def create_abort_task(self, obj: GenerateReqInput):
        # Abort the request if the client is disconnected.
        async def abort_request():
            await asyncio.sleep(2)
            rids = [obj.rid] if obj.is_single else obj.rid
            for rid in rids:
                if rid in self.rid_to_state:
                    self.abort_request(rid)

        background_tasks = BackgroundTasks()
        background_tasks.add_task(abort_request)
        return background_tasks
```

它睡 2 秒再检查 rid 是否还在——因为正常结束的请求会先一步把 `rid_to_state`
里的条目删掉。睡眠既是"给正常路径让路"，也是"SSE 写完再收尾"的粗糙同步。

`abort_request(rid)` 在 TokenizerManager 侧构造 `AbortReq` 并发给调度器。
`AbortReq`（`python/sglang/srt/managers/io_struct.py:2557`）只有几个字段：`abort_all`、
`finished_reason`、`abort_message`，以及从 `BaseReq` 继承的 `rid`。匹配语义
在 `matches`（`python/sglang/srt/managers/io_struct.py:2570-2573`）里：`abort_all or rid.startswith(self.rid)`
——用 `startswith` 而不是 `==`，因为批请求的 rid 是"前缀 + 序号"：
`GenerateReqInput._normalize_rid` 会把一个字符串 rid 展开成 `f"{rid}_{i}"` 的逐条 rid
（`python/sglang/srt/managers/io_struct.py:893-900`，注释写明"clients and the Rust server
rebuild `<rid>_<i>`"），所以一个前缀能匹配整批。

调度器侧的处理在 `abort_request`（`python/sglang/srt/managers/scheduler.py:6838`）：

```python
    def abort_request(self, recv_req: AbortReq):
        # Encoder waiters were already aborted in arrival order by
        # mm_receiver.process_waiting_requests; scanning them again here would
        # also hit requests that arrived after this AbortReq.
        for request_list in self.request_lists().values():
            request_list.abort(recv_req)
```

跑到一半的请求不会被强行掐断 GPU 工作，而是 `request_finish(FINISH_ABORT())`，
让它在**这一次 forward 结束后**走正常结束流程（释放 KV、移出 batch、回传），
避免在 forward 中途改 batch 造成状态不一致。这正是注释里那句"still runs one
decode forward pass"的意思。

回程由 `send_abort_output`（`python/sglang/srt/managers/scheduler.py:2484`）完成：把 `AbortReq` 直接发到
tokenizer 的 socket（不经过 detokenizer，因为不需要文本）。TokenizerManager 的
`_handle_abort_req`（`python/sglang/srt/managers/tokenizer_manager.py:4227`）把 `finish_reason` 设成
`{"type": "abort", ...}`，并处理"结束消息与 abort 消息竞争同一个 rid"的情况
——如果正常结束先到，rid 已经不在了，直接返回。

最后，HTTP 层看到的是生成器里的 `ValueError`：

`python/sglang/srt/entrypoints/http_server.py:994-1001`

```python
            except ValueError as e:
                # A client disconnect also surfaces here. It's a client-side
                # cancellation, not a server error or bad input -- log it and
                # stop (the request was already aborted upstream) instead of
                # emitting a 400.
                if request is not None and await request.is_disconnected():
                    logger.info(f"[http_server] Client disconnected: {e}")
                    return
```

这段的全部处理就是"记一条 info 然后 return"——**断连不写错误帧，也不写 400**。

### 5.2 超时与 OOM

调度器会主动中止：`_poll_timeout_aborts`（`python/sglang/srt/managers/scheduler.py:4167`）扫描超过
时间预算的请求，构造带 `abort_message` 的 `AbortReq`（`python/sglang/srt/managers/scheduler.py:4180`、`4209`）。
带 `abort_message` 的中止在 `abort_request` 里被转成
`FINISH_ABORT(message, HTTPStatus.SERVICE_UNAVAILABLE)`（`python/sglang/srt/managers/scheduler.py:6856`），
HTTP 层据此给 503 而不是 200。**同样是 abort，"客户端走了"与"服务端超时"
在 `finish_reason` 上区分**：前者没有 `status_code`，后者带 `status_code`。

### 5.3 多进程下的顺序问题

三份日志的时间戳不能直接比较，因为它们来自不同进程的时钟采样点。可靠的对齐
方式是 `rid`：投递时 `rid` 就定了，之后每一条 `BatchTokenIDOutput` /
`BatchStrOutput` / `AbortReq` 都带同一个 `rid`。`ReqState` 上还挂了
`time_stats`（`APIServerReqTimeStats`），记录的是同一套采样点（api server
dispatch、prefill finish、decode finish、response sent），跨进程比较要用这些
字段而不是 logger 的 wall clock。口径在第 19 章（可观测性与性能）。

### 5.4 并发与背压

1. `batch_notify_size`（默认 16，`python/sglang/srt/arg_groups/fields/serving.py:263-266`）控制
   每攒够多少条流式通知才 `await` 一次，把控制权还给事件循环。它降低的是
   asyncio 唤醒开销，增大的是单次响应的延迟。
2. ZMQ 单向无应答意味着 TokenizerManager 不知道调度器的队列深度。真正的背压
   来自 `max_running_requests` 与 waiting queue 的准入（第 7 章），表现为 TTFT
   变长而不是报错。
3. 请求状态的删除有两个责任方：正常路径在 `_handle_batch_output` 里删，异常路径在
   `generate_request` 的 `except BaseException`（`python/sglang/srt/managers/tokenizer_manager.py:1169`）里删。
   漏掉任一处都会让 `rid_to_state` 泄漏，表现为长跑后内存缓慢上涨。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/entrypoints/http_server.py` | 3358 行 | FastAPI app、路由、`/generate` 的 SSE、lifespan、uvicorn 启动 |
| `python/sglang/srt/entrypoints/openai/serving_base.py` | 295 行 | `handle_request`：校验 → 转换 → 流式/非流式分叉 |
| `python/sglang/srt/entrypoints/openai/serving_chat.py` | 4024 行 | chat 协议：模板渲染、`GenerateReqInput` 构造、流式帧组装 |
| `python/sglang/srt/entrypoints/engine.py` | 2193 行 | 离线 API 与 `_launch_subprocesses` |
| `python/sglang/srt/managers/tokenizer_manager.py` | 5027 行 | 分词、投递、`ReqState`、收结果拼包、abort |
| `python/sglang/srt/managers/io_struct.py` | 3075 行 | 所有跨进程消息的 schema |
| `python/sglang/srt/managers/scheduler.py` | 7614 行 | 两条事件循环、请求接收与派发、abort |
| `python/sglang/srt/managers/schedule_batch.py` | 2135 行 | `ScheduleBatch` 与组批辅助；`req.py`（1637 行）是 `Req` 的状态机与 KV 账本 |
| `python/sglang/srt/managers/tp_worker.py` | 842 行 | `TpModelWorker.forward_batch_generation` |
| `python/sglang/srt/managers/detokenizer_manager.py` | 510 行 | 增量 detokenize |
| `python/sglang/srt/managers/scheduler_components/` | 20+ 文件 | 输出流、结果处理、请求接收等被拆出来的组件 |

## 常见误读

1. **"HTTP 请求会走 `Engine.generate`"**——不会。HTTP 路由 → serving 层 →
   `tokenizer_manager.generate_request`，`Engine` 是离线 API，两者并列
   （`python/sglang/srt/entrypoints/openai/serving_base.py:102-118` vs `python/sglang/srt/entrypoints/engine.py:484-530`）。在 HTTP 服务里，
   `Engine` 这个类甚至没有被实例化；`launch_server` 直接调
   `Engine._launch_subprocesses` 这个类方法拿回 `tokenizer_manager`。
2. **"`ScheduleBatch` 是请求"**——它是"一次 forward 的请求集合"。请求的生命
   周期在 `Req` 里，batch 每步重组，`ScheduleBatch.reqs` 只是当次快照。
3. **"每个 decode step 发一个 SSE 帧"**——只在 `stream=true` 且
   `stream_interval=1` 时成立。非流式默认 50 token 一发；`stream_interval=4`
   时约 16 发；并发时多请求还会被攒成一条 `BatchTokenIDOutput`。
4. **"Detokenizer 是把整段文本重新解一遍"**——不是。它按 rid 保存
   `DetokenizeState`，只解新增的 token，并把结果与上次比较取增量。
5. **"`stream=true` 只是 HTTP 层的事"**——`stream` 一路传到 `Req.stream`
   （`python/sglang/srt/managers/req.py:478`），直接决定调度器**发不发**输出（`python/sglang/srt/managers/scheduler_components/output_streamer.py:587`）。
   HTTP 层只是决定"发出去以后怎么包装"。
6. **"断连会返回 400 或错误帧"**——不会：HTTP 层自查 `is_disconnected()` 为真就静默 return
   （`python/sglang/srt/entrypoints/http_server.py:994-1001`）。
7. **"调度器收到请求就开始跑"**——中间还有准入与组批：`handle_generate_request` 只建
   `Req` 并放进 waiting queue（`python/sglang/srt/managers/scheduler.py:4314`），开跑要等 `get_next_batch_to_run`。
8. **"`[DONE]` 是 OpenAI 库发的"**——服务端发的，且有两条实现：`/generate` 在
   `python/sglang/srt/entrypoints/http_server.py:987-993`，chat 在 `python/sglang/srt/entrypoints/openai/serving_chat.py:2883`。

## 自测

1. 一次 `POST /v1/chat/completions` 在服务端依次经过哪几个函数？写出前 4 个
   （含文件）。
2. `GenerateReqInput.sampling_params` 与 `TokenizedGenerateReqInput.sampling_params`
   类型不同，为什么？校验发生在哪一行？
3. 为什么只有 rank 0 的 Scheduler 从 ZMQ 拉请求？其余 rank 怎么拿到请求？
4. prompt 512 + 输出 64、`stream=true`、默认参数下，`BatchTokenIDOutput` 有几条？
   如果改成 `stream=false` 呢？数字分别怎么来的？
5. 首 token 和后续 token 的生产路径差在哪一步？这如何影响 TTFT 与 TPOT？
6. 客户端读到第 3 帧就断开，服务端谁先发现？`AbortReq` 到调度器后请求是立刻
   停止还是跑完当前 forward？为什么？
7. `AbortReq.matches` 用 `startswith` 而不是 `==`，这个设计服务于哪种请求？
8. 一个请求在 `handle_generate_request` 里就发现 prompt 超长，它会抛异常吗？
   如果不抛，错误怎么传到客户端？

<details>
<summary>参考答案</summary>

1. `openai_v1_chat_completions`（`python/sglang/srt/entrypoints/http_server.py:1889`）→
   `OpenAIServingChat.handle_request`（`python/sglang/srt/entrypoints/openai/serving_chat.py:390`，实际转到
   `python/sglang/srt/entrypoints/openai/serving_base.py:80`）→ `_validate_request` + `_convert_to_internal_request` →
   `_handle_streaming_request`（`python/sglang/srt/entrypoints/openai/serving_chat.py:2427`）→
   `tokenizer_manager.generate_request`（`python/sglang/srt/managers/tokenizer_manager.py:1100`）。
2. 前者是 pydantic/协议层的**字典**，此时还不知道 tokenizer 与 vocab；后者是
   `SamplingParams` **对象**，已 `normalize()`（展开 stop、算 `stop_str_max_len`）
   并 `verify(token_id_vocab_size)`。校验点在 `python/sglang/srt/managers/tokenizer_manager.py:1889-1890`
   （`sampling_params.normalize(...)` / `.verify(...)`）。
3. 因为 `scheduler_input_ipc_name` 这个 `PULL` socket 只有 `pp_rank==0 &&
   attn_tp_rank==0 && attn_cp_rank==0` 的那个调度器绑定（`python/sglang/srt/managers/scheduler_components/request_receiver.py:141-152`），
   其余 rank 通过 `_broadcast_reqs_across_ranks` 从 tp/cp 通信组接收同一份请求
   （同文件 `183` 起），保证各 rank 的 batch 组成一致。
4. 64 条：1 个 prefill 步 + 63 个 decode 步，每步都产生 token，`stream_interval=1`
   使每步都发。`stream=false` 时按 `len(output_ids) % 50 == 0` 与结束时各发一次，
   共 2 条。
5. 首 token 由 prefill 那次 forward 产出（`is_prefill_only` 为假，走
   `model_runner.sample`），后续每个 decode step 的 forward 只处理 1 个 token。
   所以 TTFT 含一次长 forward，TPOT 只含一次短 forward。
6. `_stream_one_response` 在等 `state.event` 超时后 `await request.is_disconnected()`
   发现，然后 `abort_request(rid)` 并发 `AbortReq`。调度器收到后调用
   `request_finish(FINISH_ABORT())`，**当前 forward 会跑完**，靠正常结束流程释放
   KV（`python/sglang/srt/managers/scheduler.py:6845-6858`），避免 forward 中途改 batch。
7. 批请求与 `n > 1`：`rid` 是"前缀 + 序号"，一个前缀匹配整批
   （`python/sglang/srt/managers/io_struct.py:2570-2573`）。
8. 不抛。走 `req.set_finish_with_abort(error_msg)` 再 `_add_request_to_queue(req)`，
   请求带着失败状态进入队列，由正常输出流程（或 abort 回显）把
   `finish_reason` 送到 TokenizerManager，HTTP 层据此返回错误。

</details>

## 延伸阅读

- `docs/docs/developer_guide/`：架构与请求流程的官方说明。
- `python/sglang/srt/managers/io_struct.py` 各 message 类的注释：字段级契约，比任何二手文档都准。
- `python/sglang/srt/managers/tokenizer_manager.py` 里 `ReqState` 与 `_stream_one_response`
  的注释：解释了为什么"结果到了不直接 yield"。
- `python/sglang/srt/managers/scheduler_components/output_streamer.py` 的注释：`stream_interval`
  与 `finished_output` 的不变量。
- 相关 PR 主题：incremental streaming output、`[DONE]` 与客户端断开的竞争、非流式请求的 force stream interval。
- 下一站：[第 4 章 服务与入口层](../04-openai-server/README.md) 把 HTTP 这一端拆开；[第 6 章 输入处理](../06-input-processing/README.md) 从第 3 步往回看分词。
