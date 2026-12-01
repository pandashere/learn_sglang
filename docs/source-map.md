# 源码坐标地图

本课程所有引用锚定在同一份源码快照上：

| 项 | 值 |
|---|---|
| 源码路径 | `/home/zhaochen/learning/.sglang-src` |
| 基线 commit | `be59d5659e8fbdea5bca75b4235db90dd409cf30` |
| commit 日期 | 2026-12-01（main 分支） |
| 获取方式 | GitHub tarball（`codeload.github.com/sgl-project/sglang/tar.gz/<sha>`） |
| Python | `>=3.11`（`python/pyproject.toml`） |
| 构建依赖 | `torch==2.14.1`；`setuptools-rust`（Rust 扩展） |
| 规模 | `python/` 下 5,713 个 `.py`（其中 `srt/` 2,560）；`test/` 3,432 个 `.py`；`sgl-router/` + `rust/` 共 437 个 `.rs`；`docs/` 404 个 `.md/.mdx` |

> 为什么用 tarball 而不是 `git clone`：SGLang 仓库很大，浅克隆在多轮重试后仍会
> `early EOF`；按 SHA 下 tarball 是一次 HTTP 请求，可断点续传、可校验，得到的
> 目录内容与 `git archive` 等价（只是没有 `.git` 历史）。课程只需要文件内容，
> 不需要历史。

## 一、顶层目录

| 目录 | 作用 |
|---|---|
| `python/sglang/` | Python 主包：`srt/`（运行时）、`lang/`（前端 DSL）、`kernels/`、`cli/`、`api/` |
| `sgl-router/` | 独立的 Rust 路由服务（多引擎、P/D 桶、负载与 KV 事件路由） |
| `rust/` | Rust crates：`sglang-radix-tree`、`sglang-server`、`sglang-processor`、`sglang-mm`、`sglang-bench` |
| `test/` | 测试（`registered/` 是正式套件，`manual/` 是手动脚本） |
| `benchmark/` | 基准脚本（吞吐/延迟/长上下文/投机） |
| `docs/` | 文档站（`docs/` 子目录是正文，含 `developer_guide/`、`advanced_features/`） |
| `3rdparty/` | 第三方子模块占位（当前只有 `amd/`） |
| `examples/` `proto/` `scripts/` `docker/` | 示例、gRPC proto、脚本、镜像 |

## 二、`python/sglang/srt/` 子包

文件数来自 `find <pkg> -name '*.py' | wc -l`。

| 子包 | 文件数 | 职责 | 章节 |
|---|---|---|---|
| `layers/` | 504 | 模型层的实现：attention 后端、MoE、量化、通信、norm、线性层、sampler | 11、12、14 |
| `models/` | 355 | 各模型族的实现与注册表 | 14 |
| `mem_cache/` | 231 | RadixAttention、KV 内存池、分配器、HiCache 分层存储 | 8、9、18 |
| `multimodal/` | 133 | 图像/音频/视频处理与多模态模型适配 | 17 |
| `configs/` | 101 | 各模型的 HF 配置适配（`model_config.py` 在这里） | 5、14 |
| `arg_groups/` | 95 | 命令行参数按组拆分（`ServerArgs` 的字段来源） | 5 |
| `speculative/` | 79 | 投机解码：EAGLE、draft model、n-gram、DFlash、自适应 | 15 |
| `entrypoints/` | 79 | HTTP server、Engine、OpenAI 兼容层、gRPC | 3、4 |
| `model_executor/` | 75 | `ModelRunner`、`ForwardBatch`、CUDA Graph runner | 10 |
| `managers/` | 72 | `TokenizerManager`、`Scheduler`、`DetokenizerManager`、请求对象、调度策略 | 3、6、7、12 |
| `lora/` | 70 | LoRA 适配器加载与执行 | 17 |
| `function_call/` | 54 | 工具调用解析 | 4、16 |
| `disaggregation/` | 51 | 分离式 prefill/decode、KV 传输 | 18 |
| `distributed/` | 40 | 并行状态、通信组 | 13 |
| `sampling/` | 29 | 采样参数、logit 处理、mask | 12 |
| `parser/` | 23 | 输出解析框架 | 16 |
| `observability/` | 18 | 指标、请求计时、profiler | 19 |
| `constrained/` | 10 | 约束解码（grammar 后端） | 16 |
| `connector/` | 10 | 外部 KV/HiCache 存储连接器 | 18 |
| `server_args.py` | 993 行 | `ServerArgs` 主体；字段定义在 `arg_groups/fields/`（12 文件、共 4,527 行） | 5 |
| `runtime_context.py`、`environ.py`、`constants.py` | — | 运行时上下文、环境变量、常量 | 5 |

其它值得知道的子包：`kv_canary/`（KV 校验）、`eplb/`（专家并行负载均衡）、
`elastic_ep/`（弹性专家并行）、`beam_search/`、`dllm/`（扩散语言模型）、
`batch_overlap/`、`checkpoint_engine/`、`hardware_backend/`、`compilation/`。

## 三、进程与组件（第 2、3、7 章展开）

SGLang 的运行时不是"一个引擎进程"，而是**三类常驻角色 + 每 TP rank 一个 worker**：

| 角色 | 数量 | 代码 |
|---|---|---|
| HTTP server（FastAPI/uvicorn） | 1 | `srt/entrypoints/http_server.py` |
| TokenizerManager | 1 | `srt/managers/tokenizer_manager.py:628` |
| Scheduler | 每个 TP rank 1 个 | `srt/managers/scheduler.py:516` |
| TP Worker（模型执行） | 每个 Scheduler 内 1 个（`TpModelWorker`） | `srt/managers/tp_worker.py:295` |
| DetokenizerManager | 1 | `srt/managers/detokenizer_manager.py` |
| Rust router（可选） | 1 | `srt/entrypoints/engine.py` 里的 `router_proc`、`sgl-router/` |

`Engine._launch_subprocesses`（`srt/entrypoints/engine.py:1178`）负责把上述进程拉起来；
Scheduler 与 TokenizerManager/DetokenizerManager 之间用 ZMQ 通信，Scheduler 与
worker 之间是**同进程**的 `TpModelWorker`（Ray 模式除外）。

## 四、一条请求的主干（第 3 章逐站展开）

```text
HTTP  ─► srt/entrypoints/http_server.py
      ─► srt/entrypoints/openai/...（协议适配）
      ─► srt/entrypoints/engine.py  Engine.generate
      ─► srt/managers/tokenizer_manager.py  GenerateReqInput → TokenizedGenerateReqInput
      ─► [ZMQ] srt/managers/scheduler.py  event_loop_overlap / event_loop_normal
      ─► srt/managers/schedule_batch.py  ScheduleBatch
      ─► srt/managers/tp_worker.py → srt/model_executor/model_runner.py  forward
      ─► srt/layers/sampler.py  采样
      ─► srt/managers/scheduler.py  BatchTokenIDOut
      ─► [ZMQ] srt/managers/detokenizer_manager.py  BatchStrOut
      ─► srt/entrypoints/http_server.py  SSE
```

## 五、各章主入口

| 章 | 主入口文件 |
|---|---|
| 3 | `srt/entrypoints/http_server.py`、`srt/entrypoints/engine.py`、`srt/managers/tokenizer_manager.py` |
| 4 | `srt/entrypoints/http_server.py`、`srt/entrypoints/openai/`、`srt/entrypoints/engine.py` |
| 5 | `srt/server_args.py`、`srt/arg_groups/`、`srt/configs/model_config.py` |
| 6 | `srt/managers/tokenizer_manager.py`、`srt/managers/io_struct.py`、`srt/multimodal/` |
| 7 | `srt/managers/scheduler.py`（事件循环/组批）、`schedule_batch.py`、`req.py` |
| 8 | `srt/managers/schedule_policy.py`（`PrefillAdder`/策略）、`scheduler.py` 的准入部分 |
| 9 | `srt/mem_cache/radix_cache.py`、`unified_radix_cache.py`、`base_prefix_cache.py` |
| 10 | `srt/mem_cache/memory_pool.py`、`mem_cache/allocator/`、`cache_init_params.py` |
| 11 | `srt/model_executor/model_runner.py`、`forward_batch_info.py`、`cuda_graph_runner.py` |
| 12 | `srt/layers/attention/`、`python/sglang/kernels/`、`python/sglang/srt/layers/sampler.py` |
| 13 | `srt/layers/sampler.py`、`srt/sampling/`、`srt/managers/detokenizer_manager.py` |
| 14 | `srt/managers/tp_worker.py`、`srt/distributed/parallel_state.py`、`eplb/` |
| 15 | `srt/layers/quantization/`、`srt/models/registry.py`、`srt/models/` |
| 16 | `srt/speculative/`（`eagle_worker_v2.py`、`standalone_worker_v2.py`、`dflash_worker_v2.py`、`cpp_ngram/`、`adaptive_*`） |
| 17 | `srt/constrained/`（`grammar_manager.py`、`llguidance_backend.py`、`outlines_backend.py`） |
| 18 | `srt/multimodal/`、`srt/lora/`、`python/sglang/encoder/` |
| 19 | `srt/disaggregation/`、`srt/connector/`、`srt/mem_cache/hicache_storage.py` |
| 20 | `srt/observability/`、`benchmark/`、`srt/managers/scheduler.py` 的指标部分 |
| 21 | `test/`、`.github/`、`docs/developer_guide/` |

## 六、官方文档索引（`docs/`）

优先读这些（`docs/` 是 Docusaurus 站，正文在 `docs/docs/`）：

- `docs/docs/developer_guide/`：架构、请求流程、benchmark 与 profile。
- `docs/docs/advanced_features/`：HiCache、投机解码、分离式、结构化解码、LoRA。
- `docs/docs/references/`：`ServerArgs` 全量参数说明。
- `sgl-router/ARCHITECTURE.md`、`sgl-router/REFERENCE.md`：路由服务设计。
