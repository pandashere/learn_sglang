# 第 6 章：分词与输入处理

第 3 章把一次请求的旅程画成了一条链：HTTP → Tokenizer → Scheduler → Worker →
Detokenizer。这一章只放大其中一站——**从 API 层拿到一个请求对象，到它变成一张
可以被调度的 token 表**。

这一段看起来简单（"调 `tokenizer.encode`"），实际是整条链上语义最杂的一站：
文本要按 chat template 渲染、图片要换成几十到几万个占位 token、采样参数要过一遍
默认值与合法性检查、超长输入要决定截断还是拒绝、多模态特征要跨进程搬过去。这些
事全挤在 `TokenizerManager` 里，而它同时还要维持"不阻塞事件循环"的承诺。

本章要回答：`TokenizerManager` 的职责边界在哪；请求对象在它手里怎么变形；
多模态占位符怎么被替换；为什么 tokenize 的位置在后来的版本里被挪来挪去；以及
一个具体的"3 条 message + 1 张图"请求最后有多少 token。

与上一章的分工：第 5 章讲这些行为由哪些参数控制，本章讲参数生效的具体代码。
与下一章的分工：本章止于 `send_to_scheduler` 把请求塞进 ZMQ，之后的排队、组
batch、抢占全在[第 7 章](../07-scheduler/README.md)。

## 本课定位

### 你将学会

- 划清 `TokenizerManager` 的边界：它做四件事，另有四件事明确不做，各有下家。
- 说出 `GenerateReqInput` 与 `TokenizedGenerateReqInput` 的字段差异，并解释每个
  新增字段是"谁算出来的"。
- 跟踪一次 chat 请求里 chat template、`tools`、图片占位符三者在哪一步合流。
- 描述多模态 processor 的触发条件、占位符展开规则，以及 `mm_inputs` 到 worker
  的完整路径。
- 用源码解释 tokenize 为什么放在主进程、什么情况下才拆成独立 worker 进程。
- 手算一个多模态请求的 token 账本，并推出 `max_new_tokens` 会被截到多少。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：ZMQ 通道与
  三段式运行时的进程布局。
- [第 5 章 配置系统](../05-server-args/README.md)：`get_serving()` / `get_model()`
  这类命名空间访问器，以及 `max_req_len` 是从 worker 回流的。
- 会用 HuggingFace `tokenizer.apply_chat_template`，知道它接受 `tools` 参数。

### 本章不深入

- 采样器怎么用 `sampling_params`：见[第 12 章](../12-sampling/README.md)。
- 多模态 encoder 怎么跑、特征怎么进 forward：见
  [第 17 章](../17-multimodal-lora/README.md)。
- 输出侧增量 detokenize 与 stop 判定：见[第 12 章](../12-sampling/README.md)。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 输入请求 | `GenerateReqInput` | API 层的请求对象，字段是"调用者能说什么" | `python/sglang/srt/managers/io_struct.py:220` |
| 已分词请求 | `TokenizedGenerateReqInput` | 投给 Scheduler 的对象，字段是"引擎已确定什么" | `python/sglang/srt/managers/io_struct.py:1207` |
| 归一化 | normalize | 把单条/批量、单值/多值统一成固定形态 | `python/sglang/srt/managers/io_struct.py:477` |
| 占位符 | placeholder | prompt 里代表一张图的特殊 token，如 `<image>` | `python/sglang/srt/multimodal/processors/base_processor.py:101` |
| 特征项 | mm item | 一张（或一帧）图处理后的张量 + 元数据 | `python/sglang/srt/multimodal/processors/base_processor.py:65` |
| 分词后端 | tokenizer backend | `huggingface` 或 `fastokens` | `python/sglang/srt/arg_groups/fields/serving.py:44-49` |
| 动态批分词 | dynamic batch tokenizer | 把并发到达的短 prompt 攒批编码 | `python/sglang/srt/managers/async_dynamic_batch_tokenizer.py:17` |
| 多分词 worker | multi-tokenizer | `--tokenizer-worker-num > 1` 时的多进程分词 | `python/sglang/srt/managers/multi_tokenizer_mixin.py:398` |
| 投递 | dispatch | 把已分词对象 send 到 Scheduler 的 PUSH socket | `python/sglang/srt/managers/tokenizer_manager.py:882` |
| 背压 | backpressure | 生产快于消费时的阻塞/拒绝机制 | `python/sglang/srt/utils/network.py:324` |

## 一、模块总览：它站在哪，管到哪

一句话定位：`TokenizerManager` 是**唯一持有 tokenizer 与多模态 processor 的
进程内组件**，负责把"人说的话"变成"引擎能调度的整数序列 + 采样配置"，然后把
结果推给 Scheduler。它不参与任何 GPU 计算。

![图 6-1 一次多模态 chat 请求：从进入 TokenizerManager 到投递 Scheduler](img/fig-1-request-flow.svg)

图 6-1 一次多模态 chat 请求：从进入 TokenizerManager 到投递 Scheduler

图 6-1 的顺序有三处值得记住。第一，chat template 与 `tools` 的渲染发生在
**HTTP 层**（`OpenAIServingChat`），不在 TokenizerManager 里——所以 TokenizerManager
收到的 `text` 已经是渲染过的字符串，里面还带着尚未展开的图片占位符。第二，
图片处理是 `await` 出去的异步调用，期间事件循环可以服务别的请求。第三，投递是
`await` 一个 ZMQ send 的 Future，不是"调用即返回"。

边界画成图更清楚（图 6-2）：第二行是它做的四件事，第三行是下游，最后一行是它
明确不做、交给别章的事（每格都写了下家）。

![图 6-2 TokenizerManager 的职责边界](img/fig-2-boundary.svg)

图 6-2 TokenizerManager 的职责边界

值得强调的是"不做"里的第一条：grammar 编译与 sampling mask 构建在
[第 16 章](../16-constrained-decoding/README.md)，因为那需要知道每个请求的
输出进度；logits 与采样在[第 10 章](../10-model-runner/README.md) 与
[第 12 章](../12-sampling/README.md)；增量 detokenize 在
`DetokenizerManager`。TokenizerManager 只保证"发出去的东西是对的"。

## 二、两类请求结构

`python/sglang/srt/managers/io_struct.py` 用两类结构把"调用者的语言"和"引擎的语言"分开。所有跨进程的
消息都继承 `BaseReq` / `BaseBatchReq`，因此可以被同一套 IPC 编解码器处理
（`python/sglang/srt/managers/io_struct.py:2989-2994` 收集子类构建 `Union` 类型）。

### 2.1 `GenerateReqInput`：调用者能说什么

它有 75 个字段（`ast` 数 `AnnAssign` 可复核），按用途分五组：

| 组 | 字段（节选） | 说明 |
|---|---|---|
| 输入 | `text`、`input_ids`、`input_embeds`、`image_data`、`video_data`、`audio_data` | 三者只能给一个；媒体字段可以是单条或列表 |
| 采样 | `sampling_params`、`return_logprob`、`logprob_start_len`、`top_logprobs_num` | `sampling_params` 是 dict，尚未校验 |
| 输出形态 | `stream`、`return_hidden_states`、`return_prompt_token_ids`、`return_sampling_mask` | 决定回包长什么样 |
| 路由 | `rid`、`priority`、`cache_salt`、`routing_key`、`routed_dp_rank` | 缓存隔离与 DP 路由 |
| 多模态 | `mm_hashes`、`mm_content_hashes`、`mm_routing_labels`、`modalities`、`max_dynamic_patch` | 身份、标签、tiling 控制 |

关键设计：**单条与批量共用同一个类型**。`text` 是 `str` 还是 `List[str]` 决定
`is_single`，`sampling_params` 是 dict 还是 list of dict 也随之一致缩放。
`normalize_batch_and_arguments` 负责这套归一化，`python/sglang/srt/managers/io_struct.py:477-494`：

```python
    def normalize_batch_and_arguments(self):
        """
        Normalize the batch size and arguments for the request.

        This method resolves various input formats and ensures all parameters
        are properly formatted as either single values or batches depending on the input.
        It also handles parallel sampling expansion and sets default values for
        unspecified parameters.
        # …
        """
        self._validate_inputs()
        self._determine_batch_size()
        if self.session_id is not None and self.session_params is not None:
            raise ValueError("session_id and session_params cannot both be set.")
        self._handle_parallel_sampling()

        if self.is_single:
            self._normalize_single_inputs()
        else:
            self._normalize_batch_inputs()

        self._validate_rid_uniqueness()
```

`_handle_parallel_sampling()` 是容易被忽略的一步：OpenAI 的 `n=3` 在内部会被
展开成 3 个独立请求（各自有 rid 与 seed），而不是一个请求三种输出。所以
"批量"在这里有两种来源——调用者给了 list，或者 `n > 1`。

### 2.2 `TokenizedGenerateReqInput`：引擎已确定什么

`python/sglang/srt/managers/io_struct.py:1207-1216`：

```python
class TokenizedGenerateReqInput(BaseReq, kw_only=True):
    input_text: Optional[Union[str, List[Union[str, List[str]]]]]
    # The input token ids
    input_ids: Optional[array]  # Optional[array[int]]
    # The input embeds
    input_embeds: Optional[List[List[float]]]
    # The multimodal inputs
    mm_inputs: Optional[MultimodalProcessorOutput]
    token_type_ids: Optional[List[int]]
    # The sampling parameters
    sampling_params: SamplingParams
    # Whether to return the logprobs
    return_logprob: bool
```

三个类型变化值得注意：`input_ids` 从 `list[int]` 变成 `array("q")`（连续内存的
C 数组，省掉每个整数的对象开销，序列化时也不需要逐个装箱——注意它不等于"零拷贝"，
ZMQ 仍要编码/拷贝一次）；`sampling_params` 从 dict 变成 `SamplingParams`
实例；`mm_inputs` 是 `MultimodalProcessorOutput`，里面是已经处理完的张量。
`kw_only=True` 是给这 50 个字段（加继承来的 `rid`、`http_worker_ipc` 共 52 个）用的
——字段多且多数有默认值，位置参数在这种规模下不可维护。

### 2.3 字段变化表

| 字段 | `GenerateReqInput` | `TokenizedGenerateReqInput` | 谁算的 |
|---|---|---|---|
| `input_ids` | 可选（调用者也可直接给） | 必有或 `None`（`input_embeds` 模式） | `_tokenize_texts` 或 mm processor |
| `sampling_params` | `dict` / `list[dict]` | `SamplingParams`（已 `normalize`+`verify`） | `_create_tokenized_object` |
| `mm_inputs` | 无（只有 `image_data` 等原始输入） | `MultimodalProcessorOutput` | `mm_processor.process_mm_data_async` |
| `lora_path` | 路径字符串 | `lora_name`（id 另算 `lora_id`） | `_validate_and_resolve_lora` |
| `image_data` | 原始 URL / base64 / 路径 | 消失（并入 `mm_inputs.mm_items`） | processor |
| `logprob_start_len` | `Optional[int]` | `int`（未给时填 `-1`） | `normalize_batch_and_arguments` |
| `time_stats` | 无 | `APIServerReqTimeStats` | `_init_req_state` |
| `bootstrap_room` | 可选 | 未给时由 `fake_bootstrap_room_counter` 生成 | `_create_tokenized_object` |

表中"消失"的字段是一类重要信号：`image_data` 不进 Scheduler，因为 Scheduler
不需要知道图从哪来，只需要知道"有几个 image token、特征张量在哪"。反过来，
`time_stats` 是新增的——它让分阶段的耗时统计能跟着请求流动，见
[第 19 章 可观测性与性能](../19-observability/README.md)。

## 三、主流程逐步拆解

### 3.1 `generate_request`：总控与失败清理

`python/sglang/srt/managers/tokenizer_manager.py:1100-1120`（节选）：

```python
    async def generate_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()

        # Normalize the request
        obj.normalize_batch_and_arguments()
        self._set_default_priority(obj)
        # …（strict thinking 前置检查、routed_dp_rank 校验）

        self._init_req_state(obj, request)
        request_states = {
            rid: self.rid_to_state[rid]
            for rid in ([obj.rid] if obj.is_single else obj.rid)
        }
        for state in request_states.values():
            state.waiting_at_pause_gate = True
```

两个非显然的点。`auto_create_handle_loop()` 保证"接收 Scheduler 回包"的后台
协程存在——TokenizerManager 是双向的：发请求，也收输出。`_init_req_state` 为
每个 rid 建一条 `ReqState`（累积文本、统计、abort 标志），并在异常路径上被
`_release_req_states_on_failure` 清掉（`python/sglang/srt/managers/tokenizer_manager.py:1170-1179`）——
否则在 tokenize 阶段被拒的请求会在 `rid_to_state` 里永久泄漏一条记录。

### 3.2 tokenize 本身

`_tokenize_texts` 先判输入形态（单串、批、cross-encoder 对），再选路径
（动态批分词器或普通 tokenizer），最后按形态拆结果，
`python/sglang/srt/managers/tokenizer_manager.py:1231-1250`：

```python
    async def _tokenize_texts(
        self, texts: Union[str, List[str]], is_cross_encoder: bool = False
    ) -> Union[
        Tuple[List[int], Optional[List[int]]],
        Tuple[List[List[int]], Optional[List[List[int]]]],
    ]:
        if (
            texts is None
            or (isinstance(texts, list) and len(texts) == 0)
            or self.tokenizer is None
        ):
            raise ValueError("texts cannot be empty and tokenizer must be initialized")

        # Step 1: Detect input format and prepare for tokenization
        input_format = self._detect_input_format(texts, is_cross_encoder)
        tokenizer_input = self._prepare_tokenizer_input(texts, input_format)
        original_batch_size = len(texts) if not isinstance(texts, str) else 1
        # …（Step 2/3：kwargs、动态批或普通编码）
```

注意 `raise ValueError` 而不是 assert：这是**用户输入错误**，必须变成 HTTP 400
而不是进程崩溃（第 4 章的错误映射）。

### 3.3 多模态 processor 什么时候跑

`python/sglang/srt/managers/tokenizer_manager.py:1391-1402`：

```python
        should_run_mm_processor = self.mm_processor is not None and (
            contains_mm_input or is_mossvl
        )

        if should_run_mm_processor:
            if obj.image_data is not None and not isinstance(obj.image_data, list):
                obj.image_data = [obj.image_data]
            if obj.video_data is not None and not isinstance(obj.video_data, list):
                obj.video_data = [obj.video_data]
            if obj.audio_data is not None and not isinstance(obj.audio_data, list):
                obj.audio_data = [obj.audio_data]
            with media_budget():
```

三个条件缺一不可：模型是多模态（`init_tokenizer_and_processor` 时才建
processor）、请求里确实有媒体、或者模型强制（`is_mossvl` 这类无论有没有图都要走
processor 归一化）。`media_budget()` 是资源闸门：并发解码大图会一起吃内存，这个
上下文管理器限制同时进行的媒体解码量。

真正的处理是异步的，`python/sglang/srt/managers/tokenizer_manager.py:1436-1441`：

```python
                        mm_inputs = await self.mm_processor.process_mm_data_async(
                            image_data=obj.image_data,
                            audio_data=obj.audio_data,
                            input_text=mm_processor_input,
                            request_obj=obj,
                        )
```

`input_text` 是**已经渲染过的 prompt 字符串**，processor 要在这个字符串里找
占位符。这也是为什么 `_tokenize_one_request` 在调用 processor 之前可能故意
不 tokenize（`python/sglang/srt/managers/tokenizer_manager.py:1339-1348`：若 processor 声明
`generates_input_ids_from_raw_prompt`，就先跳过文本分词，等 processor 一起给）。

### 3.4 占位符替换：一个 `<image>` 变成 N 个 token

多模态 prompt 里，一张图只对应**一个**占位符，但它要占**很多** token。
展开发生在 processor 里，`python/sglang/srt/multimodal/processors/base_processor.py:1076-1102`：

```python
                    if modality == Modality.IMAGE:
                        if is_precomputed:
                            new_text_parts += [text_part]
                        else:
                            count = len(new_imgs)
                            if count > 0:
                                new_text_parts += [
                                    multimodal_tokens.image_token
                                ] * count
                    elif modality == Modality.VIDEO:
                        # load as video
                        mm_tokens = (
                            text_part
                            if is_precomputed
                            else multimodal_tokens.video_token
                        )
                        new_text_parts += mm_tokens
```

`count = len(new_imgs)` 是关键：一张图可以被切成多个 tiling（高分辨率图像分块），
每块各自产生一组 image token，所以"1 个占位符 → count 个占位符"。随后
`process_and_combine_mm_data` 重新 tokenize，此时每个占位符已经是模型词表里的
真实 token id。

如果调用者直接给的是 `input_ids`（预分词），走另一条路，
`python/sglang/srt/multimodal/processors/base_processor.py:1333-1365`：

```python
    @staticmethod
    def _expand_input_ids(
        original_ids: List[int],
        counts: List[int],
        placeholder_token_id: Optional[int],
    ) -> List[int]:
        """Rebuild final input_ids for a pre-tokenized (list[int]) prompt.

        Keep the user's ORIGINAL tokens verbatim and expand the i-th image
        placeholder into ``counts[i]`` copies of ``placeholder_token_id``. The HF
        processor's re-tokenization is discarded, so non-media tokens cannot
        drift.

        """
        num_placeholders = sum(
            1 for token_id in original_ids if token_id == placeholder_token_id
        )
        if num_placeholders != len(counts):
            raise ValueError(
                f"prompt has {num_placeholders} image placeholder token(s) but "
                f"{len(counts)} image(s) were provided"
            )
        rebuilt: List[int] = []
        next_image_idx = 0
        for token_id in original_ids:
            if token_id == placeholder_token_id:
                rebuilt.extend([placeholder_token_id] * counts[next_image_idx])
                next_image_idx += 1
            else:
                rebuilt.append(token_id)
        return rebuilt
```

注释里那句 "the HF processor's re-tokenization is discarded, so non-media tokens
cannot drift" 说明了动机：HF processor 会重新 tokenize 整段文本，而 re-tokenize
不保证与调用者给的 id 一致（特殊 token、空格归一化都可能变）。凡是引擎能自己
算的，就不要让上游重算。

### 3.5 校验：截断还是拒绝

`python/sglang/srt/managers/tokenizer_manager.py:1555-1600`：

```python
        input_len = len(input_ids) if input_ids is not None else 0
        error_msg = get_input_length_error(
            input_len, self.max_req_input_len, is_multimodal=is_multimodal
        )
        if error_msg is not None:
            if is_multimodal or not self.allow_auto_truncate:
                raise ValueError(error_msg)
            logger.warning(
                f"The input ({input_len} tokens) is longer than the maximum "
                f"allowed length ({self.max_req_input_len} tokens on this "
                "server). Truncating the input."
            )
            input_ids[:] = truncate_input_ids(
                input_ids,
                max_len=self.max_req_input_len,
                preserve_last_token_id=self._embedding_preserve_last_token_id,
            )

        input_token_num = len(input_ids) if input_ids is not None else 0
        input_token_num += self.num_reserved_tokens
        max_new_tokens = obj.sampling_params.get("max_new_tokens")
        context_max_new_tokens = self.max_req_len - input_token_num
        if (
            self.validate_total_tokens
            and max_new_tokens is not None
            and max_new_tokens > context_max_new_tokens
        ):
            if self.allow_auto_truncate:
                logger.warning(
                    f"Requested token count ({input_token_num} input + {max_new_tokens} new) "
                    f"exceeds the model's context length ({self.max_req_len} tokens "
                    "on this server). Truncating max_new_tokens."
                )
                obj.sampling_params["max_new_tokens"] = max(0, context_max_new_tokens)
            else:
                # …（拼一条包含 requested/total 的错误信息，然后 raise）
                raise ValueError(error_msg)
```

三段判断，三条不同策略：

1. **prompt 超长**：多模态一律拒绝（`is_multimodal` 分支），因为截断会切断占位符
   块，图与 token 就错位了（`python/sglang/srt/managers/utils.py:364-383` 的注释写明了这一点）；
   纯文本在 `--allow-auto-truncate` 下才截。
2. **prompt + max_new_tokens 超上下文**：只截 `max_new_tokens`，保 prompt 完整。
3. **没给 `max_new_tokens`**：不检查，由 Scheduler 侧按剩余预算兜住
   （`python/sglang/srt/managers/scheduler.py:3188` 有同样的算式，这是刻意的双保险：TokenizerManager 可能被
   `--skip-tokenizer-init` 绕过）。

`input_ids[:] = ...` 的就地切片赋值不是风格问题：`input_ids` 可能已经是
`array("q")`，重新赋值会让后面持有引用的地方拿到旧值。

### 3.6 采样参数：dict → `SamplingParams`

`python/sglang/srt/managers/tokenizer_manager.py:1869-1884`（节选）：

```python
        if self.preferred_sampling_params:
            sampling_kwargs = {**self.preferred_sampling_params, **obj.sampling_params}
        else:
            sampling_kwargs = dict(obj.sampling_params)
        # …（watermark / thinking_budget 合入）
        sampling_params = self.sampling_params_class(**sampling_kwargs)
        sampling_params.normalize(self.tokenizer)
        sampling_params.verify(self.model_config.token_id_vocab_size)
```

三步各有分工：`normalize(tokenizer)` 把 stop 字符串、stop token id 统一成 id
集合（需要 tokenizer）；`verify(vocab_size)` 检查 `top_k`、`min_p`、`logit_bias`
的键是否落在词表内。这两步必须在这里做，因为 Scheduler 与 worker 手里没有
tokenizer。细节留给[第 12 章](../12-sampling/README.md)。

### 3.7 投递：默认 pickle，msgpack 是可选路径

`python/sglang/srt/managers/io_struct.py:3046-3052`：

```python
def sock_send(socket: zmq.Socket, obj: Any, flags: int = 0):
    """Return enqueue completion for async sockets; sync sockets return None."""
    if _USE_PICKLE_IPC:
        return socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)

    return socket.send(msgpack_encode(obj), flags=flags)
```

`_USE_PICKLE_IPC` 来自环境变量，**默认 `True`**（`python/sglang/srt/environ.py:435`：
`SGLANG_USE_PICKLE_IPC = EnvBool(True)`；读取点 `python/sglang/srt/managers/io_struct.py:3006`）。
所以默认路径是 `send_pyobj`，即 pickle 整个 `TokenizedGenerateReqInput`；只有把它显式
关掉（`SGLANG_USE_PICKLE_IPC=0`）才会走下面的 msgpack 分支。

两条路径的存在理由不同：pickle 能序列化任意 Python 对象，代价是解码侧要执行
reduce 协议、payload 更大、也无法被非 Python 的 IPC 端读取；msgpack 走 msgspec 的
静态类型编码，快且窄，但**只接受 `msgspec.Struct` 与少数原生类型**，`mm_inputs` 里的
torch 张量编不了。于是 msgpack 模式要求把这类字段显式包成 `PickleWrapper`，
`PickleWrapper` 的文档字符串把两条路径写得很清楚
（`python/sglang/srt/managers/io_struct.py:132-140`）：

> In msgpack mode, fields that carry opaque or non-msgspec-typed payloads … are stored
> as PickleWrapper so the outer struct can still be msgpack-encoded. In pickle mode
> (`_USE_PICKLE_IPC=True`), wrap_as_pickle / unwrap_from_pickle are no-ops and this
> class is not used on the wire.

`TokenizedGenerateReqInput.wrap_pickle_fields()`（`python/sglang/srt/managers/io_struct.py:1332-1337`）
因此在默认路径上只是空转：`wrap_object_fields_as_pickle` 在
`_USE_PICKLE_IPC` 为真时直接返回原对象（`io_struct.py:2971-2976`）。它仍然被无条件
调用（见下面的发送点），是为了让代码只有一条分支——省掉一次 `if` 换来的复杂度，
而不是因为默认路径需要它。

发送点是 `python/sglang/srt/managers/tokenizer_manager.py:2209-2224`（节选）：

```python
            time_stats = tokenized_obj.time_stats
            tokenized_obj.wrap_pickle_fields()
            send_future = self._dispatch_to_scheduler(tokenized_obj)
            try:
                tokenized_obj.time_stats = time_stats
                tokenized_obj.time_stats.set_api_server_dispatch_finish_time()
            finally:
                await await_zmq_send(
                    send_future,
                    mark_dispatched,
                    require_future=isinstance(
                        getattr(self, "send_to_scheduler", None), zmq.asyncio.Socket
                    ),
                )
```

`_dispatch_to_scheduler` 只是把消息交给 asyncio 的发送队列；真正确认"已入队"
的是 `await await_zmq_send(...)`，它在 Future 完成后调用 `mark_dispatched`。
`python/sglang/srt/utils/network.py:27-41` 的注释说明了为什么要分开：`await` 可能被
取消，而请求所有权必须转移。于是"abort 与 dispatch 撞车"分三种情形：

| 时序 | 谁处理 | 结果 |
|---|---|---|
| abort 早于发送 | `_skip_dispatch_if_aborted`（`tokenizer_manager.py:2267`） | 本地丢弃，并释放多模态特征 |
| 已入队但 Scheduler 还没读到 | Scheduler 收到 `AbortReq` | 该 rid 若已在 `waiting_queue`，就地删除并回一个 finish |
| `await` 被取消、Future 已成功 | `await_zmq_send` 的 `finally` 分支 | 仍调 `mark_dispatched`，按"已发出"处理，避免泄漏 |

最后一行的 `require_future` 参数（`utils/network.py:39-40`）把"异步 socket 必须返回
Future"这件事变成显式契约：拿不到 Future 就抛 `TypeError`，而不是猜一个状态。

## 四、chat template 与工具调用

渲染不在 TokenizerManager 里，在 OpenAI 服务层。
`python/sglang/srt/entrypoints/openai/serving_chat.py:2329-2340`：

```python
            else:
                rendered_prompt = self.tokenizer_manager.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    tools=tools,
                    return_dict=False,
                    **template_kwargs,
                )
                prompt_ids = parallel_prompt_encode(
                    self.tokenizer_manager.tokenizer, rendered_prompt, encode_kwargs
                )
```

要点三条：

- **`tools=tools` 直接进 Jinja 模板**。模板里用 `{% if tools %}` 决定是否渲染
  工具段，用 `{{ tool.function.name }}`、`{{ tool.function.parameters | tojson }}`
  之类把 JSON Schema 写进 prompt。所以"工具调用"在 SGLang 里首先是一次
  **文本渲染**，解析是输出侧的事（见[第 16 章](../16-constrained-decoding/README.md)）。
- **`tokenize=False` + 单独 encode**。注释（`python/sglang/srt/entrypoints/openai/serving_chat.py:2188-2191`）说明了
  原因：要能对"不会自动加 special token"的分词器跳过 `add_special_tokens=False`，
  避免双 BOS。代价是"渲染成文本再编码"在有损分词器上会丢控制 token，于是有一整套
  探测（`_probe_prompt_text_round_trip`，`python/sglang/srt/entrypoints/openai/serving_chat.py:489-517`）来决定是否改用
  `tokenize=True`。
- **`tools` 的取值经过规范化**：`_effective_tools` 把请求级 `tools` 与
  system/developer message 里的 `tools` 合并（`python/sglang/srt/entrypoints/openai/serving_chat.py:667-676`），
  失败时还会退化成"扁平 function 格式"重试（`python/sglang/srt/entrypoints/openai/serving_chat.py:2214-2234`），因为
  Mistral 一类模板期望的工具结构不同。

渲染完的字符串带着 `<image>` 占位符，经 `GenerateReqInput(text=..., image_data=...)`
进入 TokenizerManager——这就是图 6-1 里 `chat → TokenizerManager` 那一跳。

## 五、算例：3 条 message + 1 张图

设定：`--context-length 32768`，非投机解码（`num_reserved_tokens = 0`），
请求是 3 条 message——system、纯文本 user、含图 user——外加模板自动追加的 assistant
头；调用者给了 `max_new_tokens=33000`，服务端开了 `--allow-auto-truncate`。

**第一步，渲染。** chat template 把 3 条 message 变成一段带特殊 token 的字符串，
其中图片位置是**一个** `<|image_pad|>`（下面是渲染结果，`<image>` 已换成模型自己的
占位 token）：

```text
<|im_start|>system
You are a careful assistant.<|im_end|>
<|im_start|>user
只回答一句话。<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>描述这张图。<|im_end|>
<|im_start|>assistant
```

**第二步，展开。** processor 读出图片尺寸，按 `patch_size=14`、`merge_size=2`
算出网格：448×448 的图 → 32×32 patch → 合并后 16×16 = **256** 个 image token。
公式写在 `python/sglang/srt/multimodal/processors/qwen_vl.py:487-492`：

`num_image_tokens = llm_grid_t * llm_grid_h * llm_grid_w`，其中
`llm_grid_h = h // spatial_merge_size`。于是那个 `<|image_pad|>` 变成 256 个。

**第三步，账本。** 逐段数，每一段都把标记 token 列全（下面的字数是**示意值**：
真实 tokenizer 可能把 `user` + 换行合成一个 token，也可能把中文切成多 token，
但每段的加总关系与截断算式不变）：

| 段 | 拆项 | 小计 |
|---|---|---|
| system | `<|im_start|>`1 + `system`1 + 换行1 + 句子 4 + `<|im_end|>`1 + 换行1 | 9 |
| user（纯文本） | `<|im_start|>`1 + `user`1 + 换行1 + 6 字 6 + `<|im_end|>`1 + 换行1 | 11 |
| user（图文） | `<|im_start|>`1 + `user`1 + 换行1 + vision 块 258 + 6 字 6 + `<|im_end|>`1 + 换行1 | 269 |
| assistant 头 | `<|im_start|>`1 + `assistant`1 + 换行1（`add_generation_prompt`） | 3 |
| **prompt 合计** | 9 + 11 + 269 + 3 | **292** |

其中 vision 块 = `<|vision_start|>`1 + 256 个 image token + `<|vision_end|>`1 = 258。
`292` 就是 `len(input_ids)`。

![图 6-3 算例：3 条 message + 1 张图的 token 账本](img/fig-3-token-ledger.svg)

图 6-3 算例：3 条 message + 1 张图的 token 账本

**第四步，预算。** `max_req_len = min(context_len, kv_capacity) = 32768`（假设
KV 池够大），`input_token_num = 292 + num_reserved_tokens(0) = 292`，于是

```text
context_max_new_tokens = 32768 - 292 = 32476
max_new_tokens(33000) > 32476  →  截断为 32476（并打 warning）
```

三个开关决定这一步的行为，默认值都影响结论：`--context-length`（此处 32768）给出
`max_req_len` 的上界；`validate_total_tokens` 默认打开（`python/sglang/srt/managers/tokenizer_manager.py:785`），关掉它就不再截 `max_new_tokens`、把超额留给 Scheduler 兜底；
`--allow-auto-truncate` 决定超限时是"截"还是"拒"。

**第五步，投递。** 对象里 `input_ids` 是 292 个整数的 `array("q")`——连续内存，
比 `list[int]` 少一层对象开销，序列化时也不必逐个装箱；`mm_inputs` 里是 1 个 image
item：预处理后的像素/特征张量与 `image_pad_len=256` 等元数据，它和 `input_ids` 里
那 256 个 image token 按顺序一一对应（张量第 i 块的特征填进第 i 个 image token 的
位置）；`sampling_params` 是已经 verify 过的 `SamplingParams`
（`max_new_tokens=32476`）。

如果服务端没开 `--allow-auto-truncate`，同样这条请求会在第四步抛 `ValueError`，
HTTP 层映射成 400，错误信息里会同时出现 `requested a total of 33292 tokens`
（33000 + 292）与两个可修方向。

若开了 EAGLE 投机解码，`compute_num_reserved_tokens()` 会返回
`max(topk * num_steps, max_speculative_num_draft_tokens)`（`python/sglang/srt/managers/utils.py:650-667`），
`input_token_num` 要加上这个数，可用输出预算相应减少——因为 EAGLE 把草稿 token
写进输出槽位。

## 六、为什么 tokenize 在这里

这一节要先纠正一个流行说法。

### 6.1 事实：默认就在主进程

`Engine` 的类文档字符串（`python/sglang/srt/entrypoints/engine.py:268-269`）写得很明确：

> 1. The HTTP server, Engine, and TokenizerManager all run in the main process.
> 2. Inter-process communication is done through IPC (each process uses a different port) via the ZMQ library.

所以在默认部署里，tokenize **没有**被放进独立
进程，它和 HTTP server 共享一个 Python 进程与一个事件循环。只有
`--tokenizer-worker-num > 1` 时才引入 `MultiTokenizerRouter` 与多个分词 worker
（`python/sglang/srt/managers/multi_tokenizer_mixin.py:399-403`）：

> Forward: tokenizer managers → router → scheduler.
> Backward: detokenizer manager → router → tokenizer managers.

### 6.2 为什么这样也够用

先分型，否则 §6.2 与 §6.3 会读起来互相否定：**短文本 prompt 的分词开销靠攒批就能
吸收**（下面三条理由说的是这一类）；**多模态解码、超长 prompt、慢分词器是 CPU
密集型**，单进程会被一条请求卡住几百毫秒，那时才需要多个 worker（§6.3）。

三条理由，每条都能在代码里找到对应物：

**（1）tokenize 不在 GPU 关键路径上。** Scheduler 的每一步只等"队列里有没有
请求"，不等"下一个请求什么时候被分词"。分词慢只会抬高这个请求的 TTFT，不会
拖慢已经在跑的 batch。这与 detokenize 不同：输出流必须逐 chunk 追上，所以
`detokenizer_worker_num` 是另一套参数。

**（2）GIL 的影响被切成小段。** 纯 Python 分词确实持 GIL，但单次 encode 通常在
毫秒级；真正的解法不是"换进程"而是"攒批 + 线程池"。`AsyncDynamicbatchTokenizer`
（`python/sglang/srt/managers/async_dynamic_batch_tokenizer.py:17-28`）是标准做法：

> Dynamically batches pending encode requests from a queue to reduce overhead.
> Only handles single string prompts. A single-thread ThreadPoolExecutor is used
> so the event loop stays responsive.

一个线程做阻塞的 `encode`，事件循环只 `await` 结果；`max_batch_size=32`、
`batch_wait_timeout_s=0.002` 两个默认值决定了"最多攒 2ms"。

**（3）坏输入必须在这里挡住。** 超长 prompt、非法 `input_ids`、坏了的多模态
媒体、`top_k` 超词表——这些都会在 tokenize 阶段暴露。放在主进程的好处是能立刻
变成 400 响应并复用 HTTP 层的错误映射；若拆成独立进程，就要额外设计一套跨进程
错误回传。这也是 3.5 节那段 `raise ValueError` 密集出现的原因。

### 6.3 什么时候必须拆

三种情况会把 `--tokenizer-worker-num` 调大：多模态重预处理（图片解码与 resize
是 CPU 密集，单进程会被一张 4K 图卡住几百毫秒）、超长 prompt 的批量离线任务、
以及分词器本身很慢（大词表 + 慢后端）。此时拓扑变成
"多个 TokenizerManager → 一个 Router → Scheduler"，回包走
"DetokenizerManager → Router → 各自的 TokenizerManager"，路由键是
`http_worker_ipc`（`python/sglang/srt/managers/io_struct.py:364-366` 的字段注释）。

### 6.4 背压：谁在什么时候阻塞

ZMQ socket 的配置在 `python/sglang/srt/utils/network.py:324-352`。先补两个词：
**HWM（high water mark，高水位）**是"这个方向最多允许积压多少条消息"，到达上限后
ZMQ 默认的行为是阻塞发送端（PUSH 侧）；**SNDBUF/RCVBUF** 是操作系统层的
socket 缓冲区字节数，与 HWM 是两层队列。

```python
    def set_send_opt():
        socket.setsockopt(zmq.SNDHWM, 0)
        socket.setsockopt(zmq.SNDBUF, buf_size)

    def set_recv_opt():
        socket.setsockopt(zmq.RCVHWM, 0)
        socket.setsockopt(zmq.RCVBUF, buf_size)
    # …（PUSH 配 send 侧，PULL 配 recv 侧）
```

`SNDHWM=0` 在 ZMQ 里是"无上限"：发送端不会因为本端队列长而阻塞，再加上 0.5 GiB
的 `SNDBUF`（`total_mem > 32` 且 `available_mem > 16` 时才给，否则 `-1` 用系统默认），
TokenizerManager 可以持续往 Scheduler 灌请求。也就是说**这条链路上没有背压**，
准入被有意挪到 Scheduler：`waiting_queue` 受 `max_queued_requests` 约束
（[第 7 章](../07-scheduler/README.md)），超限的请求被拒绝而不是无限堆积。
取舍是显式的——把"排队"集中在一个进程里做，策略才一致；代价是压力大时
TokenizerManager 自己不会减速，内存风险落在接收端。

## 七、边界与错误路径

- **`--skip-tokenizer-init`**：`self.tokenizer = None`，此时只接受 `input_ids`
  或 `input_embeds`；文本请求会得到明确的 `ValueError`
  （`python/sglang/srt/managers/tokenizer_manager.py:1332-1336`）。多模态 processor 仍然会建，因为"跳过
  分词"不等于"跳过图片编码"。
- **`input_embeds` 与 radix cache 互斥**：给了 `input_embeds` 又没开
  `--disable-radix-cache` 会直接报错（`python/sglang/srt/managers/tokenizer_manager.py:1320-1325`），因为
  前缀缓存按 token id 建索引，嵌入向量没有 id。
- **多模态与 `--language-model-only` 互斥**：有媒体输入但编码器未加载时抛错
  （`python/sglang/srt/managers/tokenizer_manager.py:1353-1357`）。
- **音频能力探测**：模型 `audio_config` 显式为 `None` 时提前拒绝音频请求，
  而不是让它跑到 worker 里炸掉（`python/sglang/srt/managers/tokenizer_manager.py:1366-1384`）。
- **abort 与投递竞态**：`_skip_dispatch_if_aborted` 在发送前再查一次状态；已
  abort 的请求不再发送，并释放它占用的多模态特征
  （`python/sglang/srt/managers/tokenizer_manager.py:2233-2265`）。
- **编码器分离（EPD）**：`get_disagg().language_only` 时先尝试从 encoder 侧
  收特征，收不到再回退本地处理并打 warning（`python/sglang/srt/managers/tokenizer_manager.py:1422-1441`），
  细节见[第 18 章 分离式 P/D 与 HiCache](../18-disaggregation-hicache/README.md)。
- **流式取消**：客户端断连由 `_send_with_disconnect_monitor` 感知
  （`python/sglang/srt/managers/tokenizer_manager.py:2118`），触发 abort 而不是让请求白跑。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/managers/tokenizer_manager.py` | 5027 行 | 归一化、分词、校验、投递、回包处理 |
| `python/sglang/srt/managers/io_struct.py` | 3075 行 | 两类请求结构、msgpack 编解码、`sock_send` |
| `python/sglang/srt/multimodal/processors/base_processor.py` | 1606 行 | 占位符展开、processor 基类 |
| `python/sglang/srt/multimodal/processors/qwen_vl.py` | — | 具体模型的网格与 token 数计算 |
| `python/sglang/srt/managers/multimodal_processor.py` | — | `get_mm_processor` 与 processor 选择 |
| `python/sglang/srt/managers/async_dynamic_batch_tokenizer.py` | 200 行 | 攒批分词器 |
| `python/sglang/srt/managers/multi_tokenizer_mixin.py` | — | `MultiTokenizerRouter` |
| `python/sglang/srt/managers/utils.py` | — | 长度上限、`compute_num_reserved_tokens` |
| `python/sglang/srt/entrypoints/openai/serving_chat.py` | — | chat template 渲染与 `tools` 规范化 |
| `python/sglang/srt/utils/network.py` | — | ZMQ socket 配置与 `await_zmq_send` |

## 常见误读

- **"tokenize 一定在独立进程里，因为 GIL"** → 默认在主进程，与 HTTP server 同
  一个事件循环；只有 `--tokenizer-worker-num > 1` 才有独立 worker。
- **"chat template 在 TokenizerManager 里渲染"** → 在 `OpenAIServingChat`，
  TokenizerManager 收到的是已渲染字符串。
- **"一张图对应一个 image token"** → 一个占位符展开成 `count × 每块 token 数`，
  448×448 / patch14 / merge2 是 256 个。
- **"占位符由 Scheduler 展开"** → 展开发生在 tokenizer 侧的 processor 里，
  Scheduler 只见到最终 `input_ids`。
- **"`sampling_params` 直接透传给 Scheduler"** → 它在 TokenizerManager 里被
  `normalize` + `verify` 成 `SamplingParams` 实例，Scheduler 拿到的是结构化对象。
- **"超长 prompt 一律截断"** → 多模态一律拒绝；纯文本要看
  `--allow-auto-truncate`；`max_new_tokens` 超限时截的是输出预算不是 prompt。
- **"默认走 msgpack"** → 默认 `SGLANG_USE_PICKLE_IPC=True`，`sock_send` 走 `send_pyobj`
  （pickle）；msgpack 只有显式关掉该环境变量才启用。
- **"`send_to_scheduler` 返回就代表请求已排队"** → 只有
  `await await_zmq_send(...)` 完成后才算，`mark_dispatched` 的时机影响 abort 语义。

## 自测

**1.** `TokenizerManager` 做哪四件事？哪四件事它不做？

<details>
<summary>答案</summary>

做：请求归一化、tokenize（含多模态占位符展开）、采样参数与长度校验、投递
`TokenizedGenerateReqInput`。不做：grammar 编译/sampling mask、排队与批选择、
logits 与采样、增量 detokenize。

</details>

**2.** 为什么 `input_ids` 在 `TokenizedGenerateReqInput` 里是 `array("q")` 而不是
`list[int]`？

<details>
<summary>答案</summary>

省内存且可零拷贝跨 IPC（`array` 的缓冲区能直接序列化）。100 万 token 的
`list[int]` 是 8 MB 指针加对象开销，`array("q")` 是 8 MB 连续内存。

</details>

**3.** 一个 `<image>` 占位符什么时候变成多个？谁决定个数？

<details>
<summary>答案</summary>

processor 读图片尺寸后按 patch/merge 网格算，一张图若被切成多个 tiling，
`count = len(new_imgs)` 就是切块数；每个占位符复制 `count` 份
（`python/sglang/srt/multimodal/processors/base_processor.py:1076-1095`）。

</details>

**4.** prompt 超长时，为什么多模态不允许自动截断？

<details>
<summary>答案</summary>

截断会切断 image token 块，图片特征与 token 位置错位。`get_input_length_error`
对多模态直接返回错误，`_validate_one_request` 里 `is_multimodal` 分支永不截断。

</details>

**5.** `max_new_tokens` 的截断用的是哪两个量？`num_reserved_tokens` 为什么要加进去？

<details>
<summary>答案</summary>

`context_max_new_tokens = max_req_len - (len(input_ids) + num_reserved_tokens)`。
EAGLE 投机解码把草稿 token 写进输出槽位，所以要预留
`max(topk * num_steps, max_draft_tokens)` 个位置。

</details>

**6.** 投递之后立刻 abort，可能发生什么？代码怎么处理？

<details>
<summary>答案</summary>

请求可能已入队但 Scheduler 尚未收到 abort，或尚未发送。发送前
`_skip_dispatch_if_aborted` 再查一次状态并释放多模态特征；`await_zmq_send` 用
`mark_dispatched` 记录是否真的发出，决定后续是本地丢弃还是向 Scheduler 发 abort。

</details>

## 延伸阅读

- 进程与 IPC 全貌：[第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)。
- 采样参数语义：[第 12 章 采样与输出](../12-sampling/README.md)。
- 多模态处理链与 `mm_inputs` 的后续旅程：
  [第 17 章 多模态与 LoRA](../17-multimodal-lora/README.md)。
- 工具调用与结构化输出：[第 16 章 约束解码与输出解析](../16-constrained-decoding/README.md)。
- 官方文档：`docs/docs/advanced_features/` 下的多模态与结构化输出章节（源码树内）。
