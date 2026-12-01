# 第 0 章：阅读指南——基线、源码地图与读码方法

SGLang 的主线仓库此刻有 5,713 个 Python 文件（`srt/` 占 2,560 个）、437 个 Rust
源文件，`srt/managers/scheduler.py` 一个文件 7,614 行。直接打开 GitHub 搜
"schedule"，你会得到上百个同名符号，分落在调度器、投机解码、专家并行和测试里。
读不下去通常不是因为难，而是因为没有坐标：不知道哪个文件属于哪一层、哪个函数
是入口、哪段代码是当前版本。

这一章只做五件事：把源码钉在一个 commit 上；把引用变成可机器校验的坐标；教会你
读本课程的图（预渲染 SVG，关键数据流带**动画**）；给出四条可复用的读码方法；
说明章节为什么按这个顺序展开。

![图 0-1 课程的四类资产与校验链](img/fig-1-assets.svg)

图 0-1 说明本课程的"事实链"：源码是唯一事实来源，章节只是对它的带坐标的注解，
而注解是否成立由脚本验收——不是由作者的口才验收。

## 本课定位

### 你将学会

- 拿到并锚定一份 SGLang 源码，知道为什么用 tarball 而不是浅克隆。
- 用 `路径:行号` 写可复核的引用，并用 `tools/check_refs.py` 批量校验。
- 用四种方法定位任意功能：入口反查、数据结构优先、时序优先、边界穷举。
- 看懂 `flow` 动画图：圆点沿箭头移动，表示数据在组件之间流动的方向与顺序。
- 说清 SGLang 与 `transformers.generate` 在结构上的根本差别。

### 前置知识

Python（含 `dataclass`、`asyncio`、`multiprocessing`）、PyTorch（`nn.Module`、
张量形状）、Transformer 推理的基本流程（prefill/decode、KV cache 是干什么的）。
不需要读过任何推理引擎源码。

### 本章不深入

不解释调度、RadixAttention、KV 池、并行策略——那是第 2 章之后的事。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 运行时 | SRT (SGLang Runtime) | 真正跑推理的那套代码，`python/sglang/srt/` | `python/sglang/srt/` |
| 前端 DSL | SGLang language | 用 Python 写 prompt 程序的那层，`python/sglang/lang/` | `python/sglang/lang/ir.py` |
| 基线 | baseline | 课程所有引用共同指向的 commit | `docs/source-map.md` |
| 令牌管理器 | TokenizerManager | 负责 tokenize、模板、多模态预处理、投递请求的进程 | `srt/managers/tokenizer_manager.py:628` |
| 调度器 | Scheduler | 每个 `(pp_rank, tp_rank)` 一个，决定每步跑哪些请求 | `srt/managers/scheduler.py:516` |
| 反分词管理器 | DetokenizerManager | 把 token id 增量还原成文本的进程 | `srt/managers/detokenizer_manager.py` |
| 工作进程 | TpModelWorker | Scheduler 内部真正调用模型的组件（同进程） | `srt/managers/tp_worker.py:295` |
| RadixAttention | RadixAttention | 用基数树组织 KV 前缀、让请求共享已算过的前缀 | `srt/mem_cache/radix_cache.py:282` |
| 前缀缓存命中 | prefix cache hit | 新请求的前缀在树里已存在，直接复用其 KV | `srt/mem_cache/radix_cache.py` |
| 重叠调度 | overlap scheduling | CPU 在 GPU 算第 N 步时准备第 N+1 步 | `srt/managers/scheduler.py:2286` |
| 图（本课程） | figure | 预渲染 SVG；`flow` 类型带 SMIL 动画 | `lessons/*/img/*.svg` |

## 一、先把源码钉在基线上

### 1.1 为什么用 tarball

SGLang 仓库很大（解压后 208 MB），浅克隆在网络抖动时会 `early EOF`。按 commit 下
tarball 是一次 HTTP 请求，可续传、可校验，字节内容与 `git archive` 等价：

```bash
SHA=be59d5659e8fbdea5bca75b4235db90dd409cf30
curl -L --retry 5 -C - -o sglang.tar.gz \
  "https://codeload.github.com/sgl-project/sglang/tar.gz/$SHA"
mkdir .sglang-src && tar xzf sglang.tar.gz -C .sglang-src --strip-components=1
```

代价是没有 `.git`：不能 `git log -p` 追某行代码的来历。课程只需要文件内容，不需要
历史；要追 PR 时再 `git fetch --unshallow` 或直接看 GitHub 的 blame。

### 1.2 版本号从哪里来

源码树里没有 `_version.py`（构建时由 setuptools-scm 生成），`python/sglang/version.py`
会依次回退：已安装元数据 → 源码根目录的 setuptools-scm → `0.0.0.dev0`。

```python
try:
    from sglang._version import __version__, __version_tuple__
except ImportError:
    try:
        import importlib.metadata

        __version__ = importlib.metadata.version("sglang")
```

所以**不要用 `sglang.__version__` 判断源码版本**——直接 clone 的源码树通常回退到
`0.0.0.dev0`。判断基线用 `docs/source-map.md` 里的 commit。

### 1.3 目录先扫一眼

```text
.sglang-src/
  python/sglang/        主包：srt/ 运行时、lang/ 前端 DSL、kernels/、cli/
  sgl-router/           独立的 Rust 路由服务
  rust/                 Rust crates（含 sglang-radix-tree）
  test/                 3,432 个测试文件（registered/ 是正式套件）
  benchmark/            113 个基准脚本
  docs/                 文档站（正文在 docs/docs/）
```

## 二、把引用变成可验证的坐标

### 2.1 引用格式

统一写成 `python/sglang/srt/managers/scheduler.py:516`：

- 路径相对源码根，不带 `.sglang-src/` 前缀；
- 单点写 `:516`，区间写 `:2286-2320`；
- 不写 `L516`、不写超链接，方便脚本抽取。

代码片段必须来自真实文件；允许用 `# …` 省略中间行，但首尾行号必须真实存在。

### 2.2 用脚本兜底

```bash
python3 tools/check_refs.py                        # 全量：引用 + 链接 + 图
python3 tools/check_refs.py lessons/07-scheduler/README.md
python3 tools/check_refs.py --stats                # 每章行数/引用数/图数
```

它会检查三件事：引用的文件是否存在、行号是否越界、正文里的图是否真的存在。
这就是"相近版本可兼容"的具体做法：换版本后跑一遍，越界的坐标就是需要重新定位的
地方；按类名/函数名搜一下即可，讲解逻辑通常不用改。

### 2.3 一个真实的工作流

![图 0-2 读一章的工作流](img/fig-2-workflow.svg)

图 0-2 是本课程建议的循环：先在正文里**预测**实现，再跳到 `路径:行号` 对照，
修正心智模型，最后跑一遍校验。校验失败往往不是课程写错了，而是你读的代码版本
不同——先检查基线。

## 三、本课程的图：预渲染 SVG + 动画

### 3.1 三类图

| 类型 | 长什么样 | 用来讲什么 |
|---|---|---|
| `arch` | 分层/并排的方框 + 箭头（静态） | 组件关系、进程拓扑、模块分层 |
| `flow` | 参与者为列、时间为轴，圆点沿箭头移动 | **数据在组件间怎么流动**（时序） |
| `tree` | 树节点 + 边（静态） | Radix tree、调度队列、状态机 |

`flow` 的动画是 SMIL（SVG 内建动画）：每个圆点在一步的前 18% 时间里走完箭头，然后
停在终点，等下一轮循环。**暂停动画也能读懂**——每一步都有静态文字标签，动画只是
把"顺序"和"方向"变得直观。

### 3.2 为什么不用字符画

字符画在等宽字体、深色主题、不同字号下都会错位；改一个字要重排整张图；没法表达
动画；也没法被脚本校验。SVG 是文本（可 diff）、矢量（不糊）、可动画、可解析。

### 3.3 自己生成一张

```bash
python3 tools/diagram.py lessons/07-scheduler/img/fig-1.spec.json \
    -o lessons/07-scheduler/img/fig-1.svg
python3 tools/diagram.py --validate
```

spec 是 JSON，三种类型各有字段；完整格式与调色板见 `docs/diagram-style.md`。

## 四、四条读码方法

### 4.1 入口反查：先找调用者

拿到陌生函数，先问"谁调它"，而不是"它内部做了什么"。SGLang 的主干调用链：

主干调用链（按顺序读，箭头表示调用方向）：

1. `http_server.py` 收请求
2. `serving_base.handle_request`（HTTP）或 `Engine.generate`（离线）建请求，交给 `tokenizer_manager.generate_request`
3. `TokenizerManager` 分词后通过 ZMQ 投递
4. `Scheduler.event_loop_overlap` 组批、发射
5. `TpModelWorker` → `ModelRunner.forward`
6. `Sampler` 采样，结果回到 `Scheduler`
7. 通过 ZMQ 交给 `DetokenizerManager`，再回 `http_server` 发 SSE

反查命令（在源码根目录）：

```bash
grep -rn "def event_loop_overlap" python/sglang/srt
grep -rn "event_loop_overlap(" python/sglang/srt | head
```

### 4.2 数据结构优先

先读 dataclass，再读逻辑。SGLang 里最值得先读的四个结构：

- `GenerateReqInput` / `TokenizedGenerateReqInput`（`srt/managers/io_struct.py`）
- `Req`（`srt/managers/req.py`）——调度器的操作单位
- `ScheduleBatch`（`srt/managers/schedule_batch.py`）——一步要算什么
- `ForwardBatch`（`srt/model_executor/forward_batch_info.py`）——一次 forward 的输入

读字段时追问三件事：谁写它、谁读它、不变量是什么。

### 4.3 时序优先于类图

SGLang 的类继承不深，复杂度在时序：一个调度步里谁先谁后、哪些动作必须在同一
步完成、哪些可以跨步。第 7 章的两条事件循环（`event_loop_overlap` /
`event_loop_normal`）就是纯时序问题——同样的组件，**顺序不同，吞吐差一截**。

### 4.4 边界穷举

正常路径最容易读懂，也最容易让人误以为懂了。真正区分"读过"和"读懂"的是边界：

- KV 不够时调度器怎么办？（第 7、9 章）
- 前缀命中到节点中间，怎么切？（第 9 章）
- 请求被 abort，已经发出的 token 怎么收尾？（第 7、12 章）
- 投机草稿被拒，KV 怎么回滚？（第 16 章）
- 某个 rank 卡住，其它 rank 怎么发现？（第 14 章）

每读一个模块，至少穷举三条失败路径。

## 五、SGLang 与 `transformers.generate` 差在哪

| 维度 | `transformers` 脚本 | SGLang SRT |
|---|---|---|
| 批处理 | 一个 batch 固定，跑完再换 | 请求随时进出，每步重新组 batch |
| KV cache | 每请求一段连续显存 | 分页内存池 + 基数树共享前缀 |
| 前缀复用 | 无 | RadixAttention：命中即复用 |
| 进程 | 单进程 | HTTP / Tokenizer / Scheduler×（TP×PP）/ Detokenizer 多进程 |
| 调度 | Python `for` 循环 | 连续批处理 + chunked prefill + 重叠调度 |
| 输出 | 一次返回整段 | 增量 token 流，边算边发 |
| 性能手段 | 少 | 重叠调度、RadixAttention 前缀共享、CUDA Graph、量化、投机 |

一句话：`generate` 是"对一批张量做推理"，SGLang 是"对一组持续变化的请求做资源
调度 + KV 复用"。

## 六、课程地图与读法

| 部分 | 章节 |
|---|---|
| 一、全局 | 0 指南、1 项目全景、2 架构亮点、3 端到端时序 |
| 二、服务 | 4 入口、5 参数、6 输入 |
| 三、核心 | 7 调度、8 RadixAttention、9 KV 池、10 runner |
| 四、执行 | 11 attention/算子、12 采样/输出、13 并行、14 模型层 |
| 五、特性 | 15 投机、16 约束解码、17 多模态/LoRA |
| 六、部署 | 18 分离式/HiCache、19 可观测、20 工程 |

建议节奏：0—3 章一次读完（地图）；7—10 章是主干，按顺序读；11—14 章偏底层，
第一遍可只读"总览 + 数据结构"；15—20 章按场景挑读，第 20 章的排查表建议都看。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/version.py` | 40 行 | 版本回退链 |
| `python/sglang/srt/server_args.py` | 993 行 | `ServerArgs` 主体（类在 253 行）；字段在 `arg_groups/fields/`（4,527 行） |
| `python/sglang/srt/managers/scheduler.py` | 7,614 行 | 调度器（类在 516 行） |
| `python/sglang/srt/managers/tokenizer_manager.py` | 5,027 行 | 分词管理器（类在 628 行） |
| `python/sglang/srt/managers/tp_worker.py` | 2.4k 行 | `TpModelWorker`（295 行） |
| `python/sglang/srt/model_executor/model_runner.py` | 2,917 行 | `ModelRunner.forward`（1990 行） |
| `python/sglang/srt/mem_cache/radix_cache.py` | 1.6k 行 | `RadixCache`（282 行） |
| `python/sglang/srt/layers/sampler.py` | 700+ 行 | `Sampler`（119 行） |

## 常见误读

**误读 1：`python/sglang/lang/` 是运行时的一部分。**
实际：`lang/` 是写 prompt 程序的**前端 DSL**（IR、tracer、interpreter），最终仍然
把请求发给 `srt/`。读运行时只需要 `srt/`。

**误读 2：一个 Scheduler 管所有卡。**
实际：**每个 `(pp_rank, tp_rank)` 一个 Scheduler 进程**（`engine.py:930-970`
是 `for pp_rank: for tp_rank:` 两层循环），各自管自己的 worker；它们之间靠通信组
同步，不是单点调度。

**误读 3：前缀缓存是"把 KV 存到磁盘"。**
实际：RadixAttention 首先是把**显存里的 KV** 组织成基数树以便跨请求复用；
"存到 host/disk"是 HiCache（第 19 章）的另一件事。

**误读 4：`sglang.__version__` 就是源码版本。**
实际：源码树里通常回退成 `0.0.0.dev0`；版本要看基线 commit。

**误读 5：动画只是装饰。**
实际：`flow` 动画表达的是**顺序与方向**（哪一步先发生、数据往哪边走）；每一步都有
静态标签，但顺序信息只在动起来之后才直观。

## 自测

**1.** 你克隆/下载了一份 SGLang，`python -c "import sglang; print(sglang.__version__)"`
输出 `0.0.0.dev0`。说明源码坏了吗？

<details><summary>参考答案</summary>

不说明。`python/sglang/version.py` 在 `_version` 缺失、包未安装、setuptools-scm 也
不可用时回退到 `0.0.0.dev0`。判断版本用基线 commit（`docs/source-map.md`）。

</details>

**2.** 为什么本课程用 tarball 而不是 `git clone --depth 1`？

<details><summary>参考答案</summary>

SGLang 仓库大，浅克隆在网络抖动时容易 `early EOF`；tarball 是单次 HTTP 请求、可
续传，内容与 `git archive` 等价。代价是没有 git 历史，但读代码不需要历史。

</details>

**3.** `flow` 图里圆点沿箭头移动，这个动画在表达什么？暂停后还能读懂吗？

<details><summary>参考答案</summary>

表达"数据在哪个组件之间、按什么顺序流动"。每个箭头都有静态文字标签（请求/响应
对象名），暂停后仍能按标签读懂时序；动画只是把顺序与方向变得直观。

</details>

**4.** 你要找"KV 池是怎么分配的"，用本章哪条方法最快？

<details><summary>参考答案</summary>

入口反查 + 数据结构优先：先 grep `class .*KVPool` / `def alloc` 定位池与分配器，
再顺着 `Scheduler` 里调用分配的位置看谁在什么时候分配；配合第 10 章的坐标表。

</details>

**5.** 一个 Scheduler 进程对应几张卡？

<details><summary>参考答案</summary>

一张（一个 `(pp_rank, tp_rank)` 组合）。TP 的每个 rank 都有独立的 Scheduler 进程与
`TpModelWorker`；PP>1 时每个 stage 也有自己的 Scheduler，彼此通过通信组同步。
所以 TP=8、PP=1 是 8 个，PP=2 是 16 个。

</details>

**6.** 课程为什么要求每章至少两张图、数据流章节至少一张动画？

<details><summary>参考答案</summary>

这个画像的读者缺的是"数据怎么流动、顺序如何"的直觉；静态组件图讲不清时序，
字符画又不可读、不可校验。预渲染 SVG 兼顾清晰、可 diff、可动画与可脚本校验。

</details>

## 延伸阅读

- `docs/source-map.md`：本课程的源码地图（进程、主干、各章入口）。
- `docs/diagram-style.md`：图的规范与生成器用法。
- `docs/docs/developer_guide/`：官方开发者文档（架构与调试）。
- 下一章：[第 1 章 项目全景](../01-project-map/README.md)。
