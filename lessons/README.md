# SGLang 源码解读课程目录

本课程只读**源码**，不读二手笔记。所有章节锚定同一份源码基线：

| 基线项 | 值 |
|---|---|
| commit | `be59d5659e8fbdea5bca75b4235db90dd409cf30` |
| 日期 | 2026-12-01（main 分支） |
| 构建依赖 | `torch==2.14.1`、Python `>=3.11` |
| 源码副本 | `/home/zhaochen/learning/.sglang-src`（可用 `SGLANG_SRC` 覆盖） |

完整说明与复现命令见 [项目 README 的"源码基线"一节](../README.md#源码基线source-baseline)。

阅读顺序是**自顶向下**：先用四章建立全局地图与端到端时序，再沿一条请求的真实
路径（HTTP → Tokenizer → Scheduler → Worker → Detokenizer → SSE）逐层下钻，
最后读模型层、高级特性与运维工具。

> 图：本课程的所有结构图/流程图都是预渲染 SVG，数据流用动画表示；规则见
> [`docs/diagram-style.md`](../docs/diagram-style.md)。正文不出现 ASCII 框图。

## 第一部分 · 全局视角

### 0. [阅读指南：基线、源码地图与读码方法](00-reading-guide/README.md)

源码怎么放、commit 怎么锚、`路径:行号` 怎么复核、四条读码方法、图的约定，
以及 SGLang 与 `transformers` 脚本在结构上的根本差别。

### 1. [项目全景：SGLang 是什么，仓库长什么样](01-project-map/README.md)

`python/sglang/srt` 的 20 多个子包各管什么；`lang/` 前端 DSL 与 `srt/` 运行时
的关系；`sgl-router/` 与 `rust/` 为什么存在；`test/`、`benchmark/`、`docs/`
的角色；构建与安装链。**图 2 张。**

### 2. [架构亮点：三段式运行时、RadixAttention 与重叠调度](02-architecture-highlights/README.md)

为什么拆 TokenizerManager / Scheduler / DetokenizerManager；RadixAttention 解决
什么；overlap scheduling 如何在 CPU 调度与 GPU 执行之间重叠；CUDA Graph 与前缀共享
各优化掉哪一段；Rust router 在部署里的位置。**图 3 张，其中
1 张数据流动画。**

### 3. [一次请求的完整旅程（端到端时序）](03-request-lifecycle/README.md)

从 `POST /v1/chat/completions` 到 SSE 最后一个 chunk：协议、tokenize、请求对象、
ZMQ 投递、调度、forward、采样、detokenize、回包。只给主干与接口，内部实现留给
后续章节。**图 2 张，其中请求数据流必须是动画。**

## 第二部分 · 服务与输入

### 4. [服务与入口层](04-openai-server/README.md)

`http_server.py` 启动了什么；FastAPI 路由、OpenAI 兼容协议、流式生成器、
错误码；`Engine` 与 HTTP server 的关系；gRPC/其它协议；Rust router 模式的差异。

### 5. [配置系统：ServerArgs、参数组与模型配置](05-server-args/README.md)

`ServerArgs` 主体只有 993 行、字段散在 `arg_groups/fields/`（4,527 行），怎么读；`arg_groups/` 如何按组拆分；参数 → 运行时组件的
传递路径；环境变量；`ModelConfig` 与 HF 配置适配。

### 6. [分词与输入处理](06-input-processing/README.md)

`TokenizerManager` 的职责；`GenerateReqInput` → `TokenizedGenerateReqInput`
的字段变化；多模态占位符与 processor；采样参数校验；为什么 tokenize 放在
独立进程。

## 第三部分 · 调度、策略与缓存

### 7. [调度器：事件循环、batch 生命周期与 overlap](07-scheduler/README.md)

`event_loop_overlap` / `event_loop_normal` 两条主循环；`ScheduleBatch` 的生命
周期；prefill/decode 混排；chunked prefill；`schedule_policy` 的优先级与抢占。
**核心动画图：一个 batch 如何被调度、执行、回收。**

### 8. [调度策略：预算、chunked prefill 与抢占](08-scheduler-policy/README.md)

三份预算如何同时约束一次准入；`AddReqResult` 的四种返回；策略枚举（lpm /
shortest-prefill-first / fcfs / lof…）；优先级抢占与 KV 不足撤回；回滚状态；
一个可对账的 chunked prefill 算例。**图 2 张（1 张动画）。**

### 9. [RadixAttention 与前缀缓存](09-radix-cache/README.md)

`RadixKey` / `TreeNode` / `RadixCache` 的结构；match/insert/evict/lock_ref 的
不变量；页面化 radix cache 与 SWA 变体；命中率与淘汰策略。**Radix tree 示意图
必须是图，不是字符画。**

### 10. [KV 内存池与分配](10-kv-memory-pool/README.md)

`ReqToTokenPool`、`TokenToKVPool` / `MHATokenToKVPool` 等池的布局；
`allocator/` 的分配与回收；page size；显存容量怎么定；与 radix cache 的引用
关系。**核心动画图：一次分配/释放如何改 memory pool 与 radix tree。**

### 11. [模型执行：ModelRunner 与 ForwardBatch](11-model-runner/README.md)

`ModelRunner.forward` 的输入组装；`ForwardBatch` 的字段；`ForwardMode` 的
分派；CUDA Graph runner 的捕获与复用；TP 下的通信点。

## 第四部分 · 执行、算子与模型

### 12. [Attention 后端与算子层](12-attention-backends/README.md)

`layers/attention/` 的 backend 注册与选择；FlashInfer/FA/Triton/MLA 的差异；
`python/sglang/kernels/` 的 JIT 与 AOT 两套路径；`layers/sampler.py` 的算子化
采样。**一张"后端 × 能力"表 + 一张 kernel 调用链动画。**

### 13. [采样与输出](13-sampling/README.md)

`Sampler` 的 logits 处理顺序；top-k/top-p/min-p/penalties/logit_bias；
`grammar_mask`；`DetokenizerManager` 的增量解码与 stop 判定；流式 chunk 的边界。

### 14. [分布式并行](14-distributed/README.md)

`tp_worker` 的 rank 角色；`parallel_state` 的 TP/PP/DP/EP 组；all-reduce 与
all-gather 在 forward 里的位置；EPLB/弹性 EP 的目标。

### 15. [量化与模型层](15-model-layers/README.md)

`models/registry.py` 的注册机制；模型 `__init__` 约定；`layers/linear.py` 与
`quantization/` 的分派；MoE 层；权重加载。

## 第五部分 · 高级特性

### 16. [投机解码](16-speculative/README.md)

EAGLE / draft model / n-gram / DFlash 的工作方式；草稿与验证的 token 账本；
接受率与自适应参数；与调度器的交互。

### 17. [约束解码与输出解析](17-constrained-decoding/README.md)

`grammar_manager.py` 的编译与推进；llguidance / outlines 后端；`sampling_mask`；
`parser/` 与 `function_call/` 的解析链。

### 18. [多模态与 LoRA](18-multimodal-lora/README.md)

多模态输入处理链（processor → embedding → forward）；encoder 的独立执行；
LoRA 的加载、缓存与 batch 内多适配器。

## 第六部分 · 部署与工程

### 19. [分离式 P/D 与 HiCache](19-disaggregation-hicache/README.md)

P/D 分离的请求流与 KV 传输；`connector/` 的抽象；HiCache 的 host/disk 分层
存储；与 RadixAttention 的关系。

### 20. [可观测性与性能](20-observability/README.md)

指标定义（TTFT/TPOT/ITL、cache hit、running/waiting）；`observability/` 的
采集点；`benchmark/` 的用法；profiler 与常见瓶颈的定位。

### 21. [工程实践：测试、CI 与读 PR](21-engineering/README.md)

`test/registered/` 的组织；CI 的 shard 与回归；如何读一个 PR、如何加一个
feature flag；`docs/developer_guide/` 的使用。

## 附录

- [术语表（全课程统一）](../notes/glossary.md)
- [源码坐标地图](../docs/source-map.md)
- [图表规范](../docs/diagram-style.md)
