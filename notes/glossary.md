# 全课程统一术语表

本表是 SGLang 源码解读课程的唯一术语裁决点：同一个概念在 21 章里只允许一种中文叫法；章内表与本表冲突时，改章、不改表。基线为 `be59d56`（2026-12-01）。

## 怎么用

- 按主题查，不按拼音查。八组大致对应一条请求从进来到跑完的顺序：服务与协议 → 运行时与调度 → KV 与缓存 → 执行与算子 → 并行 → 高级特性 → 部署与可观测 → 工程与 CI。
- 每条三行：第一行给中文名、英文名和一两句解释；第二行是源码落点（相对源码根，只写文件、不写行号）；第三行是第一次系统讲它的章节。
- 读某章前先扫该章"术语先行"表；表里没有的词回本表查。读完再用本表把新词串回全局。
- 源码落点不写行号：行号会随基线漂移，文件路径在固定 commit 上稳定；需要行号时按 `docs/source-map.md` 的方法现场定位。同一文件被多条引用是正常的。
- 章内表是**子集**（只收当章正文真正用到的 8—15 条），本表是**并集与裁决**。章内表给行号用于精读，本表不给行号用于跨章对齐。
- 章节链接只指向**已写成且确实讲到该词**的章节；"→ 第 9 章"表示从那一章开始系统使用该词，不表示它是唯一出处。

## 译名约定

- 不译：KV cache、worker、model runner、attention backend、token、logits、kernel；RadixAttention、EAGLE 这类专名同样只写英文，条目标题不硬造中文名。
- 译：block → 块；prefill → 预填充；decode → 解码；chunked prefill → 分块预填充；continuous batching → 连续批处理；prefix caching → 前缀缓存；preemption → 抢占；admission → 准入；eviction → 淘汰；graph capture → 图捕获。
- 缩写首现给全称，之后用缩写；`Req`、`ScheduleBatch`、`ForwardBatch` 这类类名保持代码写法，不翻译。括号里的英文是检索用的，不是第二个中文名。
- 前缀共享是效果、前缀缓存是实现机制；"前缀复用"只在解释里出现，不作词条名。`lock_ref` 统一写"锁引用"。
- rank 分三种：全局编号（global rank）、本地编号（local rank）、组内编号（rank_in_group）；口语的"TP rank"指 `rank_in_group`。

## 一、服务与协议

**运行时（SRT, SGLang Runtime）** — 真正执行推理的 Python 包，HTTP 入口、分词、调度、KV 管理与模型执行都在 `srt/` 下；`lang/` 前端 DSL 不属于它。
`源码落点`：`python/sglang/srt/entrypoints/http_server.py`
→ [第 0 章](../lessons/00-reading-guide/README.md)

**HTTP 服务进程（http server）** — 对外的 uvicorn 进程（默认一个），负责协议适配、鉴权，把请求交给 `tokenizer_manager.generate_request`；HTTP 路径不经过 `Engine`，它也不直接调 GPU。
`源码落点`：`python/sglang/srt/entrypoints/http_server.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**FastAPI 应用（app）** — 模块级单例，路由与中间件都挂在它上面；运行期对象放 `app.state`，不放模块全局。
`源码落点`：`python/sglang/srt/entrypoints/http_server.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**生命周期钩子（lifespan）** — uvicorn 启动/关闭时执行的异步上下文：建 serving 对象、起 warmup 线程、注册清理。
`源码落点`：`python/sglang/srt/entrypoints/http_server.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**OpenAI 兼容协议（OpenAI-compatible API）** — 采用 OpenAI 的路径、字段与错误形状对外服务，使现有 SDK 不改代码即可接入。
`源码落点`：`python/sglang/srt/entrypoints/openai/protocol.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**协议请求模型（ChatCompletionRequest）** — pydantic 模型，把 `/v1/chat/completions` 的 JSON 字段固定下来，后续各层只读它转换出的内部请求。
`源码落点`：`python/sglang/srt/entrypoints/openai/protocol.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**协议服务对象（OpenAIServingChat）** — 持有 TokenizerManager 引用，把协议模型翻译成 `GenerateReqInput`，再把内部输出翻译回响应或 SSE 帧。
`源码落点`：`python/sglang/srt/entrypoints/openai/serving_chat.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**服务器推送事件（SSE）** — `text/event-stream` 分帧协议，每个 `data:` 是一个增量 chunk，以 `data: [DONE]` 收尾。
`源码落点`：`python/sglang/srt/entrypoints/openai/sse_utils.py`
→ [第 3 章](../lessons/03-request-lifecycle/README.md)

**流式生成器（stream generator）** — 异步生成器，逐帧 yield 响应对象，由 `StreamingResponse` 写成 SSE；帧的边界由 `stream_interval` 决定。
`源码落点`：`python/sglang/srt/entrypoints/openai/serving_chat.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**对话模板（chat template）** — 把 `messages` 数组渲染成模型训练时见过的 prompt 字符串的 Jinja 模板。
`源码落点`：`python/sglang/srt/parser/template_manager.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**模板管理器（TemplateManager）** — 选择并缓存模板、处理默认模板与工具 schema 注入的组件。
`源码落点`：`python/sglang/srt/parser/template_manager.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**分词后端（tokenizer backend）** — 实际做 string → token id 的实现，可选 HuggingFace tokenizers 或 fastokens。
`源码落点`：`python/sglang/srt/arg_groups/fields/serving.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**动态批分词（dynamic batch tokenizer）** — 把并发到达的短 prompt 攒成一批编码，减少小请求各自的 CPU 开销。
`源码落点`：`python/sglang/srt/managers/async_dynamic_batch_tokenizer.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**多分词 worker（multi-tokenizer）** — `--tokenizer-worker-num > 1` 时把分词拆到多个进程，主进程只做路由与汇总。
`源码落点`：`python/sglang/srt/managers/multi_tokenizer_mixin.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**背压（backpressure）** — 下游消费不过来时对上游施加的阻塞或拒绝；本系统靠 ZMQ 发送阻塞与队列上限实现。
`源码落点`：`python/sglang/srt/utils/network.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**中止（abort）** — 客户端断连或取消时发出的控制请求，释放 KV 与队列位置，但不产生错误响应。
`源码落点`：`python/sglang/srt/managers/io_struct.py`
→ [第 3 章](../lessons/03-request-lifecycle/README.md)

**结束原因（finish_reason）** — 请求为何停止的枚举（长度、eos、stop string、abort 等），内部对象最终映射成 OpenAI 的 `stop`/`length`。
`源码落点`：`python/sglang/srt/managers/req_types.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**错误体（ErrorResponse）** — 统一的错误 JSON，含 `object`、`message`、`type`、`param`、`code` 五个字段。
`源码落点`：`python/sglang/srt/entrypoints/openai/protocol.py`
→ [第 4 章](../lessons/04-openai-server/README.md)

**工具调用（tool call）** — 模型输出的结构化函数名与参数；解析器把文本流切成 `tool_calls` 增量，供客户端直接执行。
`源码落点`：`python/sglang/srt/function_call/function_call_parser.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**推理内容（reasoning content）** — 思维链段落（如 `<think>…`）的文本，与最终答案分开流式返回。
`源码落点`：`python/sglang/srt/parser/reasoning_parser.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**路由器（router）** — 多引擎部署前面的独立 Rust 服务，按负载、前缀命中与会话绑定决定请求发给哪个引擎。
`源码落点`：`sgl-router/src/lib.rs`
→ [第 1 章](../lessons/01-project-map/README.md)

**桶（bucket）** — router 把配置相同、可互相替代的引擎实例归成的一组；一个桶是一组实例而不是一台机器，P/D 分离时是 prefill 桶 + decode 桶。它与第 11 章 CUDA Graph 的"分桶"不是一回事。
`源码落点`：`sgl-router/src/policies/buckets.rs`
→ [第 1 章](../lessons/01-project-map/README.md)

## 二、运行时与调度

**三段式运行时（three-process runtime）** — HTTP/分词、调度、反分词三类角色分居不同进程；"三段"指角色而不是进程数，Scheduler 一侧每个 `(pp_rank, tp_rank)` 各有一个。
`源码落点`：`python/sglang/srt/entrypoints/engine.py`
→ [第 2 章](../lessons/02-architecture-highlights/README.md)

**分词管理器（TokenizerManager）** — 主进程里的请求入口：渲染模板、分词、多模态预处理、维护请求状态，并通过 ZMQ 与 Scheduler 通信。
`源码落点`：`python/sglang/srt/managers/tokenizer_manager.py`
→ [第 3 章](../lessons/03-request-lifecycle/README.md)

**调度器（Scheduler）** — 每个 `(pp_rank, tp_rank)` 一个子进程，循环执行"取请求 → 组批 → forward → 采样 → 回传"，并管理 KV 与请求生命周期；Scheduler 数 = `(pp_rank, tp_rank)` 组合数 × DP 副本数 = TP × PP × DP。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**反分词管理器（DetokenizerManager）** — 独立进程，把 Scheduler 回传的增量 token id 还原成文本，并在结束时裁掉已匹配的 stop string。
`源码落点`：`python/sglang/srt/managers/detokenizer_manager.py`
→ [第 13 章](../lessons/13-sampling/README.md)

**TP 工作进程（TpModelWorker）** — Scheduler 内部真正调用模型的对象，持有 ModelRunner（模型、KV 池与采样器都在里面）；同进程运行，Ray 模式除外。
`源码落点`：`python/sglang/srt/managers/tp_worker.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**引擎对象（Engine）** — 离线 API 的入口与进程启动器：`Engine.generate` 直接驱动 TokenizerManager，服务模式只用 `_launch_subprocesses` 拉起子进程，不参与 HTTP 请求路径。
`源码落点`：`python/sglang/srt/entrypoints/engine.py`
→ [第 3 章](../lessons/03-request-lifecycle/README.md)

**输入请求（GenerateReqInput）** — API 层的请求对象，字段描述"调用者能说什么"：文本或 token、采样参数、是否流式。
`源码落点`：`python/sglang/srt/managers/io_struct.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**已分词请求（TokenizedGenerateReqInput）** — 投给 Scheduler 的对象，字段描述"引擎已确定什么"：`input_ids`、校验后的采样参数、多模态特征。
`源码落点`：`python/sglang/srt/managers/io_struct.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**调度器请求（Req）** — Scheduler 视角的请求账本：prompt、已生成 token、KV 占用、`prefix_len` 与 `extend_len`、结束状态。
`源码落点`：`python/sglang/srt/managers/req.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**调度批（ScheduleBatch）** — 一次 forward 的请求集合，外加拼好的输入张量与 `out_cache_loc` 等 GPU 侧张量。
`源码落点`：`python/sglang/srt/managers/schedule_batch.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**调度步（scheduling step）** — 一次 `schedule()` + 一次 forward + 一次结果处理的循环体，是吞吐统计的基本单位。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**连续批处理（continuous batching）** — 每步重新组批：完成的请求立即离开、等待中的请求立即补位，而不是等整批结束再换。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**运行批（running batch）** — 已完成 prefill、正在逐 token 解码的请求集合。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**等待队列（waiting queue）** — 已通过输入校验但还没拿到 KV 的请求；调度策略按前缀命中与长度给它排序。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**分块预填充（chunked prefill）** — 把一条长 prompt 的 prefill 拆到多个调度步执行，避免一步占满 KV 与算力。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**预填充块（prefill chunk）** — 分块预填充切出的一段 token 区间；同一请求的多个块首尾相接，接续点是 `prefix_len`，最后一块完成后转入 decode。
`源码落点`：`python/sglang/srt/managers/schedule_policy.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**续块请求（chunked request）** — 上一步没填完、这一步继续填的那一个请求；同一时刻至多一个。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**预填充（prefill）** — 对 prompt 全部 token 做前向、建立 KV 的阶段，对应 `ForwardMode.EXTEND`。
`源码落点`：`python/sglang/srt/model_executor/forward_mode.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**解码（decode）** — 每次只用上一步采到的 token 做前向、追加一格 KV 的阶段。
`源码落点`：`python/sglang/srt/model_executor/forward_mode.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**准入（admission）** — 判断某请求能否在这一步进入 prefill batch：检查 KV 余量、token 预算与优先级，不行就排队或抢占。
`源码落点`：`python/sglang/srt/managers/schedule_policy.py`
→ [第 8 章](../lessons/08-scheduler-policy/README.md)

**抢占（preemption）** — KV 不够时把运行中的请求退出运行批、释放其 KV，之后重新 prefill；与"撤回"（retraction）指同一动作。
`源码落点`：`python/sglang/srt/managers/schedule_policy.py`
→ [第 8 章](../lessons/08-scheduler-policy/README.md)

**重叠调度（overlap scheduling）** — CPU 在 GPU 执行第 N 步 forward 时准备第 N+1 步的 batch，把 Python 开销藏进 GPU 时间里。
`源码落点`：`python/sglang/srt/managers/scheduler.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**两批重叠（TBO, two-batch overlap）** — 把一个调度步拆成两个 micro-batch 交替发射，让一个批的通信/attention 与另一个批的 GEMM 重叠；mask 与 CUDA Graph 要按 TBO 形状单独准备。
`源码落点`：`python/sglang/srt/batch_overlap/two_batch_overlap.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**中继（relay）** — 把上一步在 GPU 上采到的 token 直接传给下一步 forward 的输入缓冲，不经主机往返。
`源码落点`：`python/sglang/srt/managers/overlap_utils.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**前缀长度（prefix_len）** — 请求中已由前缀缓存提供、无需重算的 token 数。
`源码落点`：`python/sglang/srt/managers/req.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**扩展区间（extend）** — 这一步真正要 forward 的 token 区间 `[prefix_len, extend_end)`。
`源码落点`：`python/sglang/srt/managers/req.py`
→ [第 7 章](../lessons/07-scheduler/README.md)

**输出批（BatchTokenIDOutput / BatchStrOutput）** — Scheduler → Detokenizer 的 token id 批，与 Detokenizer → Tokenizer 的文本批；两者字段不同，不能混用。
`源码落点`：`python/sglang/srt/managers/io_struct.py`
→ [第 3 章](../lessons/03-request-lifecycle/README.md)

**进程间通道（ZMQ）** — SGLang 用 ZeroMQ 的 PUSH/PULL 单向管道在 TokenizerManager、Scheduler、Detokenizer 之间传消息；PUSH 端不阻塞、不确认，失败只能靠回程通道发现。
`源码落点`：`python/sglang/srt/managers/tokenizer_manager.py`
→ [第 3 章](../lessons/03-request-lifecycle/README.md)

**进程间通信（IPC）** — 上述角色之间传对象的方式：默认 `SGLANG_USE_PICKLE_IPC=True`，走 `send_pyobj`（pickle）；显式关掉才走 msgpack，此时非 msgspec 字段包成 `PickleWrapper`。
`源码落点`：`python/sglang/srt/managers/io_struct.py`
→ [第 6 章](../lessons/06-input-processing/README.md)

**调度策略（schedule policy）** — 决定等待队列排序与准入顺序的策略，默认 `fcfs`，cache-aware 一侧有 `lpm`、`dfs-weight` 等取值。
`源码落点`：`python/sglang/srt/managers/schedule_policy.py`
→ [第 8 章](../lessons/08-scheduler-policy/README.md)

## 三、KV 与缓存

**KV cache** — 每层 attention 的 key/value 张量，避免解码时重算历史 token；SGLang 把它按 token 切槽、按页分配。
`源码落点`：`python/sglang/srt/mem_cache/memory_pool.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**RadixAttention** — 用基数树索引 KV 前缀、让多个请求共享同一段已算前缀的机制；共享发生在 token 级，不是请求级。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**基数树（radix tree）** — 每条边带一段 token 序列的树；公共前缀只存一份，节点 value 指向 KV 槽位。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**基数缓存（RadixCache）** — 基数树加淘汰策略、再适配分配器的实现，对外提供 match_prefix/insert/evict 与 inc/dec_lock_ref。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**逻辑键（RadixKey）** — 一次匹配或插入的键：token 序列，加上命名空间 `extra_key` 与 `cache_salt`；它决定两段前缀能否共享。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**树节点（TreeNode）** — 树的一个结点，持有 `key`、`value`（KV 槽位张量）、`children`、`lock_ref` 与访问时间。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**前缀匹配（match_prefix）** — 在树里找与请求 token 序列最长的公共前缀，返回命中长度与命中前缀末尾那段 KV 的槽位索引。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**插入（insert）** — 把一段刚算完的 token 前缀与它的 KV 槽位挂进树；遇到分叉时分裂节点。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**分裂（split）** — 命中结束在节点中间时，把该节点切成"命中段 + 剩余段"两个节点，使每条边仍对应一段连续 token。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**淘汰（evict）** — 按策略释放叶子节点的 KV 槽位并从树中摘除；只有 `lock_ref == 0` 的叶子可被淘汰。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**淘汰策略（eviction policy）** — 给每个可淘汰节点算优先级并排序的策略族：LRU/LFU/FIFO/MRU 以及带优先级的变体。
`源码落点`：`python/sglang/srt/mem_cache/evict_policy.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**锁引用（lock_ref）** — 节点被运行中的请求引用时递增的计数；大于 0 的节点及其祖先不能被淘汰，淘汰只看 `lock_ref == 0` 的叶子。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**可淘汰叶子（evictable leaf）** — 无子节点、`lock_ref == 0`、value 尚未释放的节点；淘汰只从这个集合里取。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**前缀共享（prefix sharing）** — 多个请求的相同 token 前缀在树里指向同一段 KV，物理上只存一份；"前缀复用"只是对共享结果的描述，不是另一个机制。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**前缀缓存（prefix caching）** — 实现前缀共享的机制：把算过的前缀 KV 留在树里供后来的请求命中；收益由匹配率与淘汰策略决定。
`源码落点`：`python/sglang/srt/mem_cache/base_prefix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**命名空间（extra_key）** — 参与建树与匹配的额外键，用来隔离 LoRA 适配器或不同缓存域，避免跨域误共享。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**缓存盐（cache_salt）** — 调用方给的隔离串，进入 `RadixKey` 并影响树、存储与 KV 事件，用于在同一模型内切出互不可见的缓存分区。
`源码落点`：`python/sglang/srt/mem_cache/radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**页（page）** — KV 分配与树粒度的对齐单位，含 `page_size` 个连续 token 槽位；CP/DCP 下分配器实际页宽是 `logical_page_size = page_size × cp_size`，树的分叉点只能落在页边界。
`源码落点`：`python/sglang/srt/mem_cache/allocator/paged.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**KV 槽位（slot）** — KV 池里"一行"的编号，`out_cache_loc` 的元素；页大小为 1 时它就是分配单位，页变大后一页含多个连续 slot。
`源码落点`：`python/sglang/srt/mem_cache/memory_pool.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**输出槽位（out_cache_loc）** — 这一步 forward 要写入的 KV 槽位编号张量，长度等于本步 token 数；attention 后端按它写 K/V。
`源码落点`：`python/sglang/srt/managers/schedule_batch.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**请求行（request row）** — `ReqToTokenPool` 的一行，属于一个请求；行里按位置记录该请求用了哪些 KV slot，行数（还要与 `pp_max_micro_batch_size` 取小）决定 `max_running_requests`。
`源码落点`：`python/sglang/srt/mem_cache/memory_pool.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**请求 token 表（ReqToTokenPool）** — 每行一个请求，记录该请求每个位置对应哪个 KV 槽位；attention 据它建分页表。
`源码落点`：`python/sglang/srt/mem_cache/memory_pool.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**KV 池（TokenToKVPool）** — 真正占显存的 K/V 缓冲，每层一对；MHA 版本按 `[层, 槽, 头, 维]` 布局。
`源码落点`：`python/sglang/srt/mem_cache/memory_pool.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**内存池（memory pool）** — KV 张量、请求表、索引缓冲等预分配显存结构的统称；启动时按显存预算一次分好。
`源码落点`：`python/sglang/srt/mem_cache/memory_pool.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**分配器（allocator）** — 维护空闲页表、把"需要 N 个 token 的 KV"换成槽位编号的组件；分 token 级与 page 级两种。
`源码落点`：`python/sglang/srt/mem_cache/allocator/base.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**空闲页表（free_pages）** — 当前可分配的页号张量，用切片消费、归还时写回；它是分配器的核心状态。
`源码落点`：`python/sglang/srt/mem_cache/allocator/token.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**单元字节（cell_size）** — 一个 token 在所有层上占的 KV 字节数，容量规划用它把显存换算成可容纳的 token 数。
`源码落点`：`python/sglang/srt/model_executor/pool_configurator.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**填充槽（padding slot）** — slot 0 专供 CUDA Graph 的哑写入，永不分配给真实请求，避免图重放越界。
`源码落点`：`python/sglang/srt/mem_cache/memory_pool.py`
→ [第 10 章](../lessons/10-kv-memory-pool/README.md)

**分层缓存（HiCache）** — 把 KV 按 GPU(L1)/主机内存(L2)/磁盘或远端(L3) 三级放置；L2 是本实例私有的 host DRAM，不跨实例共享，L3 是否共享取决于后端，索引仍由 RadixCache 管。
`源码落点`：`python/sglang/srt/managers/cache_controller.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**KV 校验（KV canary）** — 在真实 forward 旁跑一组探针请求/kernel，校验 KV 写入与读取是否一致；偏差即上报，用来抓不会崩但会算错的静默 KV 损坏。
`源码落点`：`python/sglang/srt/kv_canary/runner/canary_manager.py`
→ [第 1 章](../lessons/01-project-map/README.md)（仅点名，未展开）

**滑动窗口注意力（SWA, sliding window attention）** — 使用 SWA 的层只看最近 W 个 token；对应的 KV 池与 radix 树都要按窗口截断。
`源码落点`：`python/sglang/srt/mem_cache/swa_memory_pool.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**统一基数缓存（UnifiedRadixCache）** — 支持一个模型多种 KV 结构（全注意力、滑窗、Mamba）与分层存储的通用树实现，对外仍是同样五个动作。
`源码落点`：`python/sglang/srt/mem_cache/unified_radix_cache.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

## 四、执行与算子

**模型执行器（ModelRunner）** — 持有模型、KV 池与 attention 后端，负责组装一次 forward 的输入并返回 logits 与元数据，采样由上层完成；每个 `(pp_rank, tp_rank)` 的 worker 各一个。
`源码落点`：`python/sglang/srt/model_executor/model_runner.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**前向批（ForwardBatch）** — 一次 forward 的全部输入：token、位置、序列长度、KV 槽位、采样参数；由 `ScheduleBatch` 派生。
`源码落点`：`python/sglang/srt/model_executor/forward_batch_info.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**前向模式（ForwardMode）** — 这次 forward 属于哪类：EXTEND/DECODE/MIXED/TARGET_VERIFY/DRAFT_EXTEND_V2/PREBUILT 等，模型与后端据此分支。
`源码落点`：`python/sglang/srt/model_executor/forward_mode.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**eager 执行（eager mode）** — 不走 CUDA Graph、逐 kernel 发射的常规执行路径；图没命中或形状不支持时回退到它，launch 开销回到常态。
`源码落点`：`python/sglang/srt/model_executor/runner/eager_runner.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**CUDA Graph** — 把一段固定的 GPU kernel 序列录成图、之后一次 replay 提交，省掉逐 kernel 的 launch 开销。
`源码落点`：`python/sglang/srt/model_executor/cuda_graph_config.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**图捕获（graph capture）** — 启动时用假 batch 跑一遍 forward 并录成 CUDA Graph 的过程；捕获时的 shape 必须固定。
`源码落点`：`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**CUDA Graph runner** — 管理捕获、按 shape 选图、准备静态输入缓冲并 replay 的执行体；decode 与 prefill 各有实现。
`源码落点`：`python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**分桶（bucket）** — 捕获时选定的一组固定 batch/token 数；重放时把真实 batch 填到最近的桶并做 padding。
`源码落点`：`python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**分段图（piecewise graph）** — 只把模型的一段（如 attention 前后）录成图、其余 eager 执行的折中，兼顾灵活性与 launch 开销。
`源码落点`：`python/sglang/srt/compilation/cuda_piecewise_backend.py`
→ [第 11 章](../lessons/11-model-runner/README.md)

**attention 后端（attention backend）** — 决定本 batch 的 metadata 格式与实际 attention kernel 的对象；全模型共享一个实例。
`源码落点`：`python/sglang/srt/layers/attention/base_attn_backend.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**后端注册表（backend registry）** — 名字到工厂函数的字典；启动时按 `--attention-backend` 与设备能力选一个。
`源码落点`：`python/sglang/srt/layers/attention/attention_registry.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**分页表（page table）** — 每个序列的 KV 页号列表，attention kernel 靠它 gather 出 K/V；SGLang 的分页表由 `ReqToTokenPool` 派生。
`源码落点`：`python/sglang/srt/layers/attention/flashattention_backend.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**变长布局（ragged / varlen）** — 把 batch 内所有 query 摊成一维、用 `cu_seqlens` 切段的布局，避免 padding 浪费。
`源码落点`：`python/sglang/srt/layers/attention/flashattention_backend.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**多头潜在注意力（MLA, multi-head latent attention）** — DeepSeek 系把 K/V 压成低秩 latent 的 attention；KV cache 只存一份 latent，显著省显存。
`源码落点`：`python/sglang/srt/layers/attention/flashinfer_mla_backend.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**FlashInfer** — 带可定制 metadata 与分页 KV 的 attention/采样 kernel 库，是 SGLang 多个后端的底座。
`源码落点`：`python/sglang/srt/layers/attention/flashinfer_backend.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**FlashAttention** — 以 tiling 加 online softmax 减少 HBM 读写的 attention 实现；SGLang 的 FA 后端直接吃 ragged 布局。
`源码落点`：`python/sglang/srt/layers/attention/flashattention_backend.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**logits** — 最后一层 hidden 过 lm_head 得到的未归一化分数，形状 `[#seq, vocab]`。
`源码落点`：`python/sglang/srt/layers/logits_processor.py`
→ [第 13 章](../lessons/13-sampling/README.md)

**logits 处理器（LogitsProcessor）** — 只对需要采样的位置算 lm_head，输出 `[#seq, vocab]` 的 logits，避免整段序列都做词表投影。
`源码落点`：`python/sglang/srt/layers/logits_processor.py`
→ [第 13 章](../lessons/13-sampling/README.md)

**采样器（Sampler）** — 在已由采样流水线应用过 penalty/bias 的 logits 上按 temperature/top-k/top-p/min-p 选下一个 token，独立于 forward。
`源码落点`：`python/sglang/srt/layers/sampler.py`
→ [第 13 章](../lessons/13-sampling/README.md)

**kernel 注册表（kernel registry）** — Python 侧调用算子的统一入口：按 op、backend 与设备能力选实现。
`源码落点`：`python/sglang/kernels/registry.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**即时编译与预编译（JIT / AOT）** — JIT 在首次调用时现场编译 kernel，灵活但首调慢；AOT 把 kernel 预编译进 wheel，启动即可用，但需按目标架构预先构建。
`源码落点`：`python/sglang/kernels/jit/__init__.py`、`python/sglang/kernels/aot/python/sgl_kernel/__init__.py`
→ [第 12 章](../lessons/12-attention-backends/README.md)

**混合专家（MoE）** — 每层有多个专家、每个 token 只激活其中几个的前馈结构；路由层决定 token 去哪些专家。
`源码落点`：`python/sglang/srt/layers/moe/fused_moe_triton/layer.py`
→ [第 15 章](../lessons/15-model-layers/README.md)

**融合 MoE（fused MoE）** — 把路由、permute、分组 GEMM、反 permute 合成少量 kernel 的实现，减少中间张量与 launch。
`源码落点`：`python/sglang/srt/layers/moe/fused_moe_triton/layer.py`
→ [第 15 章](../lessons/15-model-layers/README.md)

**量化方法（quant method）** — 绑定到单层、负责建权重并执行反量化/量化的对象；FP8、AWQ、INT4 等都是它的实例。
`源码落点`：`python/sglang/srt/layers/quantization/fp8.py`
→ [第 15 章](../lessons/15-model-layers/README.md)

## 五、并行

**张量并行（TP）** — 把单层权重按列/行切到多卡；行并行层的结尾用 all-reduce 合并各卡的部分和。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**流水线并行（PP）** — 把层按 stage 切到多卡，micro-batch 在 stage 之间流动。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**数据并行（DP）** — 多份完整模型副本各跑各的请求，副本之间不共享 KV。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**专家并行（EP）** — 把 MoE 专家分散到不同 rank，token 通过 all-to-all 去对应专家。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**上下文并行（CP/DCP）** — 把序列（或 KV 的上下文维）切到多卡，各算一段再做 attention 合并；DCP 是 decode 阶段的上下文并行，分配器页宽要按 `cp_size` 放大。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**全局编号（global rank）** — 进程在整个 torch.distributed world 里的编号（`GroupCoordinator.rank`）；在同一模型副本内可由 `tp_size * pp_rank + tp_rank` 算出。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**本地编号（local rank）** — 进程在所在节点上的 GPU 序号，用来选 device。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**组内编号（rank_in_group）** — 进程在某个通信子组里的编号；TP 组里的那个就是 `tp_rank`，口语常说的"TP rank"指它。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**并行状态（parallel_state）** — 全局单例，保存各并行维度的 group、rank 与 size，并提供初始化与销毁。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**通信组协调器（GroupCoordinator）** — 对一个通信组封装的薄层，提供 all_reduce/all_gather/send/recv 与 rank 查询。
`源码落点`：`python/sglang/srt/distributed/parallel_state.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**全归约（all-reduce）** — 所有 rank 求和并把结果广播回所有 rank；TP 的 row-parallel 层结尾必用。
`源码落点`：`python/sglang/srt/distributed/communication_op.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**环状全归约（ring all-reduce）** — 把每 rank 数据切 N 块，先 reduce-scatter 再 all-gather，每 rank 收发约 `2(N-1)/N × payload`；NCCL 会按张量大小在 ring 与 tree 之间选择。
`源码落点`：`python/sglang/srt/distributed/device_communicators/ring_simple_all_reduce.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**全收集（all-gather）** — 收集所有 rank 的分片并拼成完整张量；列并行输出拼接时用。
`源码落点`：`python/sglang/srt/distributed/communication_op.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**全对全（all-to-all）** — 每个 rank 向每个 rank 发不同分片；EP 的 token dispatch 与 combine 用它。
`源码落点`：`python/sglang/srt/distributed/communication_op.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**专家并行负载均衡（EPLB）** — 按专家热度在物理槽位间搬移或复制逻辑专家，避免个别 rank 过载。
`源码落点`：`python/sglang/srt/eplb/eplb_manager.py`
→ [第 14 章](../lessons/14-distributed/README.md)

**弹性专家并行（elastic EP）** — 不重启服务地增减 EP rank，并把专家分布重新映射到新拓扑。
`源码落点`：`python/sglang/srt/elastic_ep/elastic_ep.py`
→ [第 14 章](../lessons/14-distributed/README.md)

## 六、高级特性

**投机解码（speculative decoding）** — 先用便宜方式猜若干 token，再用目标模型一次前向批量验证，按接受规则决定收几个。
`源码落点`：`python/sglang/srt/speculative/spec_info.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**草稿模型（draft model）** — 猜 token 的小模型或 n-gram 结构，只求快，不要求与目标分布完全一致。
`源码落点`：`python/sglang/srt/speculative/spec_info.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**目标模型（target model）** — 做验证的正式模型；它一次 forward 可同时验证多个草稿 token。
`源码落点`：`python/sglang/srt/speculative/spec_info.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**EAGLE** — 用目标模型 hidden state 接一个轻量 draft head 做草稿的投机方案；SGLang 支持 EAGLE-2/3 变体。
`源码落点`：`python/sglang/srt/speculative/eagle_worker_v2.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**n-gram 投机（n-gram speculation）** — 不训练草稿模型，直接在请求上下文（或外部语料）的 trie 里查后继作为草稿。
`源码落点`：`python/sglang/srt/speculative/ngram_worker.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**DFlash** — 草稿模型一次 forward 产出整个 block 的 hidden states，再由 selector 选路径；其验证是线性的（`topk=1`）。
`源码落点`：`python/sglang/srt/speculative/dflash_worker_v2.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**验证（verify）** — 目标模型对草稿树做一次 forward，得到每个位置的目标分布，再逐位置判定接受或拒绝。
`源码落点`：`python/sglang/srt/speculative/spec_utils.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**接受长度（accept_lens）** — 一次投机步里每个请求被接受的总 token 数；`accept_lens = num_correct_drafts + 1`，那个 +1 是 bonus，所以"接受 m 个"永远含 1 个 bonus，不是 m+1。
`源码落点`：`python/sglang/srt/speculative/spec_utils.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**奖励 token（bonus token）** — 最后一个被接受位置之后由目标分布本身多采的一个 token（argmax 或按 p 采样）；它不来自草稿，只贡献账本里的 +1，不引入偏差。
`源码落点`：`python/sglang/srt/speculative/eagle_worker_common.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**拒绝采样（rejection sampling）** — 以 `min(1, p/q)` 接受草稿、否则从残差分布重采的严格无偏验证规则。
`源码落点`：`python/sglang/srt/speculative/eagle_utils.py`
→ [第 16 章](../lessons/16-speculative/README.md)

**约束解码（constrained decoding）** — 每步只允许采样文法接受的 token，使输出满足 JSON schema、正则或 EBNF。
`源码落点`：`python/sglang/srt/constrained/grammar_manager.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**文法（grammar）** — 描述合法输出集合的自动机或产生式；运行时对象持有它的当前状态。
`源码落点`：`python/sglang/srt/constrained/base_grammar_backend.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**xgrammar** — 默认文法后端：把 JSON schema/正则/EBNF 编译成 token 级 bitmask（1 = 允许）；编译是异步的，结果以 `Future` 交给 `GrammarManager` 轮询。
`源码落点`：`python/sglang/srt/constrained/xgrammar_backend.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**llguidance** — 一个文法后端（Rust 实现），把 schema/正则编译成 token 级掩码，擅长 JSON schema。
`源码落点`：`python/sglang/srt/constrained/llguidance_backend.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**outlines** — 另一个文法后端，用 FSM 索引把正则或 JSON schema 转成每步允许的 token 集合。
`源码落点`：`python/sglang/srt/constrained/outlines_backend.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**结构化标签（structural tag）** — 用 begin/end/trigger 把多个子文法（思考段、工具调用、答案）拼成一个整体文法。
`源码落点`：`python/sglang/srt/constrained/base_grammar_backend.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**词表掩码（vocab mask）** — 形状 `[batch, vocab]` 的允许/禁止表，把文法不允许的 token 的 logit 置为 `-inf`；极性随后端不同：xgrammar/llguidance 的 1 表示允许，outlines 的 True 表示禁止，应用时必须调各自的 apply。
`源码落点`：`python/sglang/srt/sampling/grammar_mask.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**扣留（holdback）** — 流式输出时把可能是停止标记或标签前缀的尾巴留在缓冲区，等下一 chunk 再判定；避免把半个 `<think>` 或半个 JSON 发出去。
`源码落点`：`python/sglang/srt/parser/reasoning_parser.py`
→ [第 17 章](../lessons/17-constrained-decoding/README.md)

**低秩适配（LoRA）** — 冻结基座权重、给部分层加 A·B 低秩增量的微调方式；serving 时按请求切换适配器。
`源码落点`：`python/sglang/srt/lora/lora_manager.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**适配器内存池（LoRAMemoryPool）** — 在显存里为多个适配器预分配权重槽位、按需换入换出的池。
`源码落点`：`python/sglang/srt/lora/mem_pool.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**Punica** — 多租户 LoRA serving 的代表方案；本仓库在 `lora/backend/chunked_backend.py` 注释里署名，并实现了自己的分段 GEMM 变体。
`源码落点`：`python/sglang/srt/lora/backend/chunked_backend.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**分段 GEMM（segmented GEMM）** — 一次 kernel 内按每个 token 所属适配器分段做 LoRA 矩阵乘，避免逐适配器切 batch。
`源码落点`：`python/sglang/srt/lora/layers.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**多模态输入（MultimodalInputs）** — 一次请求携带的图像、视频、音频张量与元数据的容器。
`源码落点`：`python/sglang/srt/managers/req_types.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**多模态处理器（processor）** — 把原始媒体转成模型输入（像素、帧、特征），并做校验与裁剪的组件。
`源码落点`：`python/sglang/srt/multimodal/processors/base_processor.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**占位符（placeholder token）** — prompt 里代表一段媒体、稍后由 embedding 替换的特殊 token；其数量决定视觉 token 预算。
`源码落点`：`python/sglang/srt/managers/req_types.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**编码器输出缓存（encoder cache）** — 按媒体内容哈希缓存 vision/audio encoder 的输出，避免同一图片在多次请求里重复编码。
`源码落点`：`python/sglang/srt/mem_cache/embedding_cache_controller.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

**编码-预填充-解码分离（EPD, encoder-prefill-decode）** — 把多模态 encoder 也拆成独立服务，image/video 的 embedding 经网络送给 prefill；它是与 P/D 分离正交的另一段拆分。
`源码落点`：`python/sglang/srt/disaggregation/encoder/runtime.py`
→ [第 18 章](../lessons/18-multimodal-lora/README.md)

## 七、部署与可观测

**P/D 分离（prefill-decode disaggregation）** — 把 prefill 与 decode 放到不同实例：prefill 实例算完 KV 后传给 decode 实例，两者可独立扩缩容。
`源码落点`：`python/sglang/srt/disaggregation/mode.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**引导（bootstrap）** — decode 通过与 prefill 共享的注册表/会合点找到对端的传输端点，再建立 KV 传输；失败会计入 bootstrap 失败指标。
`源码落点`：`python/sglang/srt/disaggregation/common/bootstrap.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**房间（bootstrap room）** — 一次请求的会合标识，一个 room 只服务一个请求；复用会让迟到的端点或写操作落到错误的请求上。
`源码落点`：`python/sglang/srt/disaggregation/common/bootstrap.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**预填充实例（prefill instance）** — 只跑 prefill、产出 KV 并把 KV 交给 decode 侧的引擎角色。
`源码落点`：`python/sglang/srt/disaggregation/prefill.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**解码实例（decode instance）** — 只跑 decode、接收 prefill 传来的 KV 后逐 token 生成的引擎角色。
`源码落点`：`python/sglang/srt/disaggregation/decode.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**KV 传输（KV transfer）** — 把 KV 块从 prefill 显存搬到 decode 显存的过程，可走 RDMA、共享内存或远端存储。
`源码落点`：`python/sglang/srt/disaggregation/transport/base.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**加载期连接器（connector）** — 模型权重与文件的来源抽象（HF、S3、Azure、Redis 等）；它与 P/D 的 KV 传输无关，后者在 `disaggregation/base/conn.py`。
`源码落点`：`python/sglang/srt/connector/base_connector.py`
→ [第 19 章](../lessons/19-disaggregation-hicache/README.md)

**KV 事件（KV events）** — 树插入或淘汰时发布的块级事件，router 或外部缓存据此跟踪哪个引擎持有哪些前缀。
`源码落点`：`python/sglang/srt/disaggregation/kv_events.py`
→ [第 9 章](../lessons/09-radix-cache/README.md)

**首 token 时延（TTFT）** — 从请求到达服务端到客户端收到第一个带内容的输出 token：排队 + prefill forward + 首 token 采样/反分词 + IPC 回传；TPOT 从首 token 之后起算，ITL 是逐 chunk 间隔；PD 下由 decode 侧统计，prefill 角色不报。
`源码落点`：`python/sglang/srt/observability/req_time_stats.py`
→ [第 20 章](../lessons/20-observability/README.md)

**每输出 token 时延（TPOT）** — 首 token 之后到请求结束的平均每 token 耗时，公式 `(finished_time - first_token_time) / (completion_tokens - 1)`；分母是 n−1，只有 1 个输出 token 时为 `None`。
`源码落点`：`python/sglang/srt/observability/req_time_stats.py`
→ [第 20 章](../lessons/20-observability/README.md)

**token 间隔（ITL）** — 相邻两个输出 chunk 到达客户端的时间差，再除以本 chunk 的新 token 数；投机解码一次吐多个 token 时必须除，与"整段平均"的 TPOT 口径不同。
`源码落点`：`python/sglang/srt/observability/metrics_collector.py`
→ [第 20 章](../lessons/20-observability/README.md)

**缓存命中率（cache hit rate）** — 每次 prefill 报告里"命中前缀 token / 总输入 token"的比值（用去重后的 effective token 数）；gauge 是 per-report，窗口内另有平滑值，decode tick 不更新它。
`源码落点`：`python/sglang/srt/managers/scheduler_components/metrics_reporter.py`
→ [第 20 章](../lessons/20-observability/README.md)

**基准测试（benchmark）** — 固定数据集与并发下测吞吐和时延的脚本；`python/sglang/benchmark/` 提供 serving/offline/one-batch 三类。
`源码落点`：`python/sglang/benchmark/serving.py`
→ [第 20 章](../lessons/20-observability/README.md)

**性能剖析（profiler）** — 采集 kernel 级耗时、显存与 CPU 栈的工具链，用来定位瓶颈在 launch、带宽还是调度。
`源码落点`：`python/sglang/srt/observability/profile_utils.py`
→ [第 20 章](../lessons/20-observability/README.md)（只点名，细节留官方文档）

## 八、工程与 CI

**注册（registration）** — 在测试文件模块级调用 `register_*_ci(est_time=..., stage=..., runner_config=...)`，声明这个文件的成本、属于哪个 stage/suite；目录不表达成本，注册调用才表达。
`源码落点`：`python/sglang/test/ci/ci_register.py`
→ [第 21 章](../lessons/21-engineering/README.md)

**套件（suite）** — 一组测试的调度单位，如 `base-b-test-1-gpu-small`；由 `CIRegistry.effective_suite` 从 stage 与 runner_config 推导。
`源码落点`：`python/sglang/test/ci/ci_register.py`
→ [第 21 章](../lessons/21-engineering/README.md)

**阶段（stage）** — CI 的三段门：A 预检、B 基础、C 进阶；`stage="base-b"` 决定测试进入哪一段门禁。
`源码落点`：`python/sglang/test/ci/ci_register.py`
→ [第 21 章](../lessons/21-engineering/README.md)

**分片（shard）** — 把一个 suite 按 `est_time` 做 LPT 切成 N 份并行跑；由 `run_suite.py --auto-partition-size` 控制。
`源码落点`：`test/run_suite.py`
→ [第 21 章](../lessons/21-engineering/README.md)

**预估时间（est_time）** — 单个测试文件的预计秒数，用于切分与超时；必须在注册调用里写成字面量，否则 AST 收集拿不到数值。
`源码落点`：`python/sglang/test/ci/ci_register.py`
→ [第 21 章](../lessons/21-engineering/README.md)

**门禁（gate）** — PR 必须带 `run-ci` 标签且 commit 被批准才触发 CI；tier 配置决定哪条 workflow 被拉起来。
`源码落点`：`scripts/ci/opt_in_ci_tiers.json`
→ [第 21 章](../lessons/21-engineering/README.md)

## 符号与缩写

| 缩写 | 全称 / 含义 |
|---|---|
| KV | key/value，attention 的键值缓存 |
| TP / PP / DP / EP | 张量并行 / 流水线并行 / 数据并行 / 专家并行 |
| CP / DCP | 上下文并行 / 解码上下文并行 |
| MLA / MoE | 多头潜在注意力 / 混合专家 |
| SSE | server-sent events，服务器推送事件 |
| TTFT / TPOT / ITL | 首 token 时延 / 每输出 token 时延 / token 间隔 |
| SWA | sliding window attention，滑动窗口注意力 |
| HiCache | hierarchical KV cache，分层 KV 缓存 |
| P/D | prefill / decode，预填充与解码（分离式部署） |
| EPLB | expert parallel load balance，专家并行负载均衡 |
| JIT / AOT | 即时编译 / 预编译 |
| IPC | inter-process communication，进程间通信（默认 pickle） |
| TBO | two-batch overlap，两批重叠 |
| EPD | encoder-prefill-decode，编码-预填充-解码分离 |
| CI / LPT / P99 | 持续集成 / 最长处理时间优先 / 99 分位 |
| ZMQ | ZeroMQ，进程间消息库 |
| FSM | finite state machine，有限状态机（文法后端用） |
| LoRA | low-rank adaptation，低秩适配 |
