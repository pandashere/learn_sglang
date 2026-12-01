# 第 1 章：项目全景——SGLang 是什么，仓库长什么样

第 0 章给了你读码方法与坐标规则，这一章给你地图。SGLang 的仓库有 5,713 个 Python
文件、437 个 Rust 文件，但真正决定系统形状的只有几层：北向协议、控制面、执行面、
存储面，加上两侧的 Rust 组件（独立的 router 与 radix-tree 加速）。把这四层看清，
后面每读一个文件你都能立刻回答两个问题：它属于哪一层？它和谁说话？

![图 1-1 SGLang 仓库的分层](img/fig-1-layers.svg)

图 1-1 是本章的骨架：请求从北向进来，控制面（TokenizerManager / Scheduler /
DetokenizerManager）负责"决定算什么"，执行面（TpModelWorker / ModelRunner /
layers）负责"真的算"，存储面（RadixCache / KV pool）负责"KV 放哪、能不能复用"。

## 本课定位

### 你将学会

- 用一句话说清 SGLang 在 2026 年的定位：**LLM/VLM 的推理服务框架**，前端 DSL +
  运行时（SRT）+ 多引擎路由三件套。
- 读懂仓库顶层目录与 `python/sglang/srt` 下 20 多个子包的分工表。
- 解释 `lang/`（前端 DSL）与 `srt/`（运行时）为什么是两套东西。
- 说清 `sgl-router/` 与 `rust/` 各自解决什么问题，以及它们和 Python 运行时的边界。
- 按五条入口各走一遍：HTTP、Engine、TokenizerManager、Scheduler、ModelRunner。

### 前置知识

读完 [第 0 章](../00-reading-guide/README.md)。知道 `nn.Module`、KV cache、
TP/PP 的基本含义即可。

### 本章不深入

不展开任何模块的实现。调度、RadixAttention、KV 池分别在 7、8、9 章；Rust 组件
只讲定位与接口，不读 Rust 源码细节。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| SRT | SGLang Runtime | 真正跑推理的运行时（服务、调度、执行、缓存） | `python/sglang/srt/` |
| 前端 DSL | SGLang frontend language | 用 Python 表达 prompt 程序（IR、控制流、并行）的层 | `python/sglang/lang/ir.py` |
| 路由器 | router | 多引擎部署时决定"请求发给哪个引擎"的独立服务 | `sgl-router/` |
| 基数树 | radix tree | 按 token 前缀组织的 KV 索引结构 | `srt/mem_cache/radix_cache.py` |
| 分层缓存 | HiCache | 把 KV 扩到 host/disk 的层次化缓存 | `srt/mem_cache/hicache_storage.py` |
| kernel 注册表 | kernel registry | Python 侧调用 JIT/AOT kernel 的统一入口 | `python/sglang/kernels/registry.py` |

## 一、SGLang 到底卖什么

SGLang 的官方定位是"fast serving framework for large language models and vision
language models"。它由三块组成：

| 组成 | 解决什么 | 落点 |
|---|---|---|
| **前端 DSL**（`lang/`） | 用 Python 写"带分支、并行、约束的 prompt 程序"，编译成请求 | `python/sglang/lang/` |
| **运行时 SRT**（`srt/`） | 高吞吐 serving：连续批处理、RadixAttention、分页 KV、TP/PP/DP/EP | `python/sglang/srt/` |
| **多引擎路由**（`sgl-router/`） | 多实例部署时的负载均衡、P/D 分组、KV 事件路由 | `sgl-router/` |

它不是"模型库"（那是 transformers），也不是"训练框架"。它更像一个**推理服务的
操作系统**：管内存（KV 池 + 基数树）、管进程（Tokenizer/Scheduler/Detokenizer）、
管调度（连续批处理 + 重叠调度）、管设备（TP/PP/DP/EP），模型只是负载。

2026 年的两个新事实值得知道：

1. **Rust 化**：`sgl-router/` 是独立服务；`rust/sglang-radix-tree` 把基数树核心
   放到 Rust（`rust/sglang-radix-tree/Cargo.toml` 里写着"Rust tree core for the
   Unified Radix Cache"，并通过 `sglang.srt.mem_cache.rust_tree_core` 暴露给 Python）。
2. **多引擎**：一个部署可以是多个 SGLang 实例 + 一个 router，router 按桶（bucket）
   和负载/前缀命中选引擎；P/D 分离时分别发给 prefill 与 decode 引擎。

## 二、`python/sglang/` 顶层：`srt` 是主战场，`lang` 与 `kernels` 是两侧

```text
python/sglang/
  srt/          运行时（本课程 90% 的内容）
  lang/         前端 DSL：ir.py / tracer.py / interpreter.py / api.py
  kernels/      kernel 注册与 JIT/AOT 封装
  api/          v1 对外 API 定义
  encoder/      语义编码相关的 v1 入口
  cli/          命令行
  benchmark/    内置基准
  launch_server.py
  version.py
```

`lang/` 与 `srt/` 的关系要特别说清：`lang` 产出的是"要模型做什么"的程序表示，
最终仍然变成 `srt` 的请求；读运行时不需要读 `lang`。相反，`lang` 的并行/分支语义
最终由 `srt` 的多请求调度实现——**两端共享同一个 `Req` 世界**。

## 三、`srt/` 子包地图

![图 1-2 srt 子包地图](img/fig-2-srt-map.svg)

按职责分五组（括号里是 `.py` 文件数，用来看体量）：

| 组 | 子包 | 说明 |
|---|---|---|
| 北向（northbound，对外协议入口）/控制 | `entrypoints/`（79）、`managers/`（72）、`server_args.py`、`arg_groups/`（95） | HTTP、OpenAI 协议、Tokenizer/Scheduler/Detokenizer、参数 |
| 缓存 | `mem_cache/`（231）、`connector/`（10）、`kv_canary/`（57） | RadixAttention、KV 池、HiCache、KV 校验 |
| 执行 | `model_executor/`（75）、`layers/`（504）、`models/`（355） | runner、attention/MoE/量化层、模型实现 |
| 特性 | `speculative/`（79）、`constrained/`（10）、`lora/`（70）、`multimodal/`（133）、`disaggregation/`（51） | 投机、约束解码、LoRA、多模态、P/D 分离 |
| 平台 | `distributed/`（40）、`observability/`（18）、`configs/`（101）、`hardware_backend/`（134） | 并行、指标、HF 配置适配、硬件后端 |

三条读表经验：

- **`layers/` 504 个文件**是最大的坑：不要通读，按第 11/14 章的分类查。
- **`mem_cache/` 231 个文件**排第二：核心只有 `radix_cache.py`、`unified_radix_cache.py`、
  `memory_pool.py` + `allocator/`，其余是变体（SWA、DeepSeek、HiCache）。
- **`models/` 355 个文件**是模型实现，靠 `models/registry.py` 反查，不要按目录名猜。
- **`speculative/`** 先读 `eagle_worker_v2.py` 的 `forward`（第 15 章），其余是变体。
- **`hardware_backend/`** 是厂商差异的隔离层，主线只需知道它存在，不必读。

## 四、Rust 组件：两块，边界不同

### 4.1 `sgl-router/`：独立的路由服务

`SGLang router architecture`（`sgl-router/ARCHITECTURE.md`）描述：一个部署 =
**router + 若干 engine 桶**。桶（bucket）是一组配置相同、可互相替代的引擎实例；
P/D 分离时就是「prefill 桶 + decode 桶」。桶里可以是统一的引擎组，也可以是分开的
prefill 组与 decode 组。router 根据负载报告、KV 事件、会话绑定来选择引擎，并处理准入、重试、
输出解析。

关键点：**router 是独立进程/服务**，它不理解模型内部，只理解「哪个引擎更合适」。
它和引擎的耦合面是两句话：**router → engine 走 HTTP（OpenAI 兼容接口）**；
**engine → router 是周期性的负载/事件上报**（负载报告、KV 事件），router 据此打分。

### 4.2 `rust/sglang-radix-tree`：把树核心换成 Rust

`rust/` 下有 7 个 crate：`sglang-radix-tree`、`sglang-server`、`sglang-processor`、
`sglang-mm`、`sglang-bench`、`sglang-api-types`、`sglang-api-codegen`。其中与课程
最相关的是 `sglang-radix-tree`：它被编译成 Python 扩展后，由
`srt/mem_cache/unified_cache/tree_core_registry.py:147` 的
`register_tree_core_backend("rust", …)` 注册成名为 `rust` 的 tree-core 后端；
统一缓存在初始化时按配置从注册表里选后端（`rust` 或 `python`）。

这就是为什么第 8 章会同时出现 Python 版 `RadixCache` 与 Rust tree core：**算法在
Python 里讲，热点结构在 Rust 里跑**。课程只读 Python 侧接口，Rust 内部不展开。

## 五、构建与安装

`python/pyproject.toml` 的构建系统：

```toml
[build-system]
requires = [
  "setuptools>=61.0",
  "setuptools-rust>=1.11",
  "setuptools-scm>=8.0",
  "torch==2.14.1",
  "wheel",
]
build-backend = "setuptools.build_meta"
```

四个关键点：

1. **torch 版本强绑定**（`torch==2.14.1`）：自定义 kernel 与 torch C++ ABI 绑定。
2. **setuptools-rust**：把 `rust/` 的 crate 编成 `sglang._rust_*` 之类的扩展。
   没有 `rust` 后端时，tree-core 注册表里只注册 `python` 后端，统一缓存就选它——
   这是**选型回退**，不是异常兜底（`tree_core_registry.py`）。
3. **setuptools-scm**：版本来自 git tag/commit；源码树里通常回退成 `0.0.0.dev0`。
4. **多平台 pyproject**：`pyproject_cpu.toml`、`pyproject_npu.toml`、
   `pyproject_xpu.toml` 说明 CPU/NPU/XPU 是同一套代码的不同构建目标。

安装命令（开发模式）：

```bash
cd python && pip install -e ".[all]"    # 很重：会编译 kernel 与 Rust
```

读源码**不需要**安装，本课程只读文件。

## 六、五条进入源码的路线

| 目的 | 入口（`文件:行`） | 下一步 |
|---|---|---|
| 服务怎么起 | `python/sglang/launch_server.py:17`（`run_server`）→ `srt/entrypoints/engine.py:259`（`class Engine`） | 第 3、4 章 |
| 一次请求怎么进来 | `srt/entrypoints/http_server.py` → `srt/entrypoints/openai/` | 第 3、4 章 |
| 请求怎么被分词与投递 | `srt/managers/tokenizer_manager.py:628`（`class TokenizerManager`） | 第 6 章 |
| 一次调度步怎么发生 | `srt/managers/scheduler.py:516`（`class Scheduler`）→ `:2249` / `:2286`（两条事件循环） | 第 7 章 |
| 一次 forward 怎么执行 | `srt/model_executor/model_runner.py:1990`（`forward`） | 第 10 章 |

读一个类之前先做两步：`grep -n "^class"` 确认定义，再 `grep -rn "<类名>("` 找
调用者。第二步通常信息量更大。

## 七、版本演进的痕迹

SGLang 的结构演进不像 vLLM 那样有"V0/V1"的大断代，但从目录能看出几条线：

| 现象 | 说明 |
|---|---|
| `unified_radix_cache.py` 与 `radix_cache.py` 并存 | 新的统一缓存（支持多种 KV 结构/HiCache）与经典实现并存，按模型/配置选择 |
| `pure_swa_radix_cache.py` | 面向滑动窗口注意力的专用树 |
| `rust/` 与 Python 双实现 | 热点结构逐步下沉到 Rust，Python 侧保留接口 |
| `hardware_backend/` | 把 GPU 厂商差异（CUDA/ROCm/NPU）从主逻辑里剥离 |
| `multimodal_gen/` 平级于 `srt/` | 生成式多模态（图像/视频）是另一套 runtime：有自己的入口与模型加载，不经过 Scheduler / RadixCache，不在本课程主线 |

判断"读哪份实现"的原则：**看调用点**，不要看文件名的新旧。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/pyproject.toml` | 290 行 | 构建系统与依赖（torch 固定版本） |
| `python/sglang/launch_server.py` | 100+ 行 | 启动入口 `run_server` |
| `python/sglang/srt/entrypoints/engine.py` | 2,193 行 | `Engine` 与 `_launch_subprocesses` |
| `python/sglang/srt/server_args.py` | 993 行 | `ServerArgs`（第 253 行）；字段在 `arg_groups/fields/` |
| `python/sglang/srt/models/registry.py` | 159 行 | 模型注册表 |
| `python/sglang/srt/mem_cache/radix_cache.py` | 839 行 | `RadixCache`（第 282 行） |
| `rust/sglang-radix-tree/Cargo.toml` | 20 行 | Rust tree core 的定位 |
| `sgl-router/ARCHITECTURE.md` | 文档 | 路由服务的部署与请求流 |

## 常见误读

**误读 1：`python/sglang/lang/` 是"旧版 API"，可以忽略。**
实际：它是前端 DSL（IR/tracer/interpreter），是 SGLang 名字的由来；只是读运行时
不需要它。

**误读 2：router 是 SGLang 进程内的一部分。**
实际：`sgl-router/` 是独立服务（Rust），与引擎通过 HTTP + 事件通信；单机默认部署
可以不用它。

**误读 3：`sgl-kernel` 是仓库里的一个目录。**
实际：当前主线里 kernel 的 Python 封装在 `python/sglang/kernels/`，CUDA 实现由
独立的 `sgl-kernel` 包提供（`pip install sgl-kernel`）；仓库里没有同名目录。

**误读 4：模型文件都在 `layers/`。**
实际：模型实现在 `models/`（355 个文件），`layers/` 是可复用的层与算子。

**误读 5：源码版本号能直接告诉你基线。**
实际：源码树通常回退成 `0.0.0.dev0`，版本看 `docs/source-map.md` 的 commit。

## 自测

**1.** `sgl-router/` 与 `rust/` 有什么区别？

<details><summary>参考答案</summary>

`sgl-router/` 是一个独立的 Rust 路由服务（多引擎部署时选引擎）；`rust/` 是若干
被 Python 运行时调用的 crate（radix tree、server、processor、mm 等），其中
`sglang-radix-tree` 编译成扩展给 `unified_radix_cache` 用。

</details>

**2.** 你想读"请求进来后怎么被分词"，该去哪个文件？为什么不是 `srt/entrypoints`？

<details><summary>参考答案</summary>

`srt/managers/tokenizer_manager.py`（`TokenizerManager` 在 628 行）。entrypoints
只负责 HTTP 协议与把请求交给 Engine；分词与模板在 TokenizerManager 进程里。

</details>

**3.** `lang/` 与 `srt/` 的关系是什么？

<details><summary>参考答案</summary>

`lang/` 是前端 DSL，负责表达"要模型做什么"（分支、并行、约束），最终编译成请求
发给 `srt/`；`srt/` 是真正跑推理的运行时。两者共享请求模型，但读运行时不需要读
`lang/`。

</details>

**4.** 为什么课程建议不要通读 `layers/`？

<details><summary>参考答案</summary>

504 个文件，覆盖 attention 后端、MoE、量化、通信、norm 等；按第 11/14 章的分类
反查调用点即可，通读既慢又会被变体淹没。

</details>

**5.** 一个部署里可能有几个 Scheduler 进程？

<details><summary>参考答案</summary>

每个 `(pp_rank, tp_rank)` 一个。TP=8、PP=1 时 8 个进程；PP=2 时 16 个。每个
Scheduler 管自己的 `TpModelWorker`，彼此通过通信组同步。

</details>

**6.** 仓库里有几处 radix tree 实现？为什么？

<details><summary>参考答案</summary>

至少三处：`radix_cache.py`（经典）、`unified_radix_cache.py`（统一/多种 KV 结构，
接 Rust core）、`pure_swa_radix_cache.py`（滑动窗口）。不同模型/缓存配置选不同
实现，以调用点为准。

</details>

## 延伸阅读

- `docs/source-map.md`：本章的详细版（进程模型、主干、各章入口）。
- `sgl-router/ARCHITECTURE.md`、`sgl-router/REFERENCE.md`。
- `docs/docs/developer_guide/`：官方开发者文档。
- 下一章：[第 2 章 架构亮点](../02-architecture-highlights/README.md)。
