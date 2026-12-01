# 第 17 章：约束解码与输出解析

一个带 `response_format={"type": "json_object"}` 的请求，和普通请求走同一条调度、
同一次 forward、同一个 `Sampler`。区别只有两处：**logits 在 softmax 之前被一张掩码
改写**；detokenize 之后的文本会被解析器再切分一次。两处都不改模型权重，也不改
attention，却决定了服务能否稳定吐出合法 JSON、能否把 `<think>` 与答案分开、能否把
一段文本变成结构化的工具调用。

本章回答四个问题。请求里的 schema/regex 在哪里、由谁编译成状态机，编译失败或超时
时系统怎么收场；每步的候选 token 限制怎么变成 mask、又怎么进入采样，为什么必须在
softmax 之前；`parser/` 与 `function_call/` 如何把一条文本流切成 reasoning /
content / tool_calls；流式下遇到半个标签、半个 JSON 时，代码靠什么缓冲把边界处理
正确。

不读这一章，你会在三个地方卡住：`Req.grammar` 是 `Future` 却不知道谁在轮询；在
`Sampler` 里找不到 mask 的构建代码（它在 `sampling/grammar_mask.py`）；把
`sampling_mask.py` 误当成约束掩码——那是另一个特性。

本章与[第 13 章 采样](../13-sampling/README.md)的分工：第 13 章讲 top-k/top-p/
min-p、temperature、logprob 的完整流水线；本章只讲这条流水线里**多出来的 grammar
阶段**插在哪，以及它前后两个阶段（penalty、logit_bias）为什么是现在这个顺序。

## 本课定位

### 你将学会

- 画出一次带 `json_schema` 的请求从 `SamplingParams` 到 grammar 对象、再到每步
  bitmask 的路径，并指出每一步的源码位置。
- 区分三层职责：`GrammarManager`（调度侧生命周期）、`BaseGrammarBackend`
  （编译/缓存/线程池）、具体后端（FSM 与 kernel）。
- 按源码比较 xgrammar / llguidance / outlines 的编译产物、mask 格式、批处理方式与
  支持的结构，并说明默认后端为什么是 xgrammar。
- 解释 grammar mask 为什么必须放在 softmax 之前，以及它与 penalty、logit_bias、
  temperature 的先后关系。
- 用 `ReasoningParser` 与 `FunctionCallParser` 的接口说明输出如何被切成
  reasoning / content / tool_calls。
- 处理流式下的"半个标签、半个 JSON"：扣留（holdback）、缓冲、`finish()` 三条规则。
- 审计约束解码的失败路径：编译异常、编译超时、后端不支持、TP rank 不一致。

### 前置知识

- [第 13 章 采样](../13-sampling/README.md)：`SamplingBatchInfo`、`Sampler`、
  temperature/softmax/top-k 的顺序。
- [第 7 章 调度器](../07-scheduler/README.md)：`get_new_batch_prefill` 与
  `process_batch_result_decode` 的位置。
- [第 6 章 分词与输入处理](../06-input-processing/README.md)：`SamplingParams`
  如何从请求体构造。
- 概念上知道"有限状态机"与"正则/上下文无关文法"即可，不需要编译原理背景。

**rank 速查（读 TP 相关内容前花 8 行）**
- rank：一个进程；TP=8 就有 8 个 scheduler/worker，各自持有 grammar 状态。
- TP：同一层切到多卡，每步用 all_reduce 对齐。
- PP：把层切成 stage，stage 之间只传激活。
- DP：复制整份模型，各跑各的请求。
- 集合通信是"全员到齐"的屏障：一个 rank 多等或少等就会错位。
- 本章的两次对齐：编译就绪集合（all_gather 取交集）、采样 token（all_reduce MIN）。
- 细节见 [第 14 章 分布式](../14-distributed/README.md)。

### 本章不深入

- top-k/top-p/min-p 的具体 kernel 与 logprob 计算，留给第 13 章。
- TP/PP 通信组的建立，留给[第 14 章 分布式](../14-distributed/README.md)。
- 各模型 chat template 里 `<think>` 标签的实际拼法，留给第 6 章。
- 投机解码的草稿树结构，留给[第 16 章 投机解码](../16-speculative/README.md)；
  本章只讲 grammar 在 verify 阶段如何对整棵树建 mask。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 约束解码 | constrained decoding | 每步只允许采样文法接受的 token | `srt/constrained/` |
| 文法 | grammar | 描述合法输出集合的自动机/产生式 | `BaseGrammarObject` |
| 编译 | compile | 把 schema/regex/EBNF 变成可执行状态机 | `dispatch_json` 等 |
| 匹配器 | matcher / guide | 持有 FSM 当前状态的运行时对象 | `LLMatcher`、`RegexGuide` |
| 词表掩码 | vocab mask / bitmask | 每行每 token 一位或一 bool 的允许表 | `allocate_vocab_mask` |
| 结构化标签 | structural tag | 用 begin/end/trigger 把多个子文法拼起来 | `dispatch_structural_tag` |
| 推理内容 | reasoning content | `<think>` 段落的文本 | `ReasoningParser` |
| 工具调用 | tool call | 结构化的函数名 + 参数 JSON | `FunctionCallParser` |
| 扣留 | holdback | 流式时把可能是标签前缀的尾巴留在缓冲区 | `_ends_with_partial_token` |

## 一、模块总览：它在系统里的位置

约束解码不是"一个 filter"，而是三段职责分离的链路：

1. **编译（CPU、异步）**：请求到达 scheduler 时，`GrammarManager` 把
   `json_schema`/`regex`/`ebnf`/`structural_tag` 归一成一个 `(type, string)` 键，
   交给 `BaseGrammarBackend` 的线程池编译，请求先停在 `grammar_queue` 里。
2. **逐步掩码（CPU 建表 + GPU 应用）**：每个调度步，`SamplingBatchInfo.grammars`
   收集这一步的 grammar，`build_grammar_mask` 为每个请求填一行 mask，
   `GrammarMask.apply` 把不允许的 logits 写成 `-inf`。
3. **解析（detokenize 之后）**：`ReasoningParser` 切出 reasoning 段，
   `FunctionCallParser` 把普通文本里的工具调用解析成 `ToolCallItem`。这两步不参与
   采样，只影响返回给客户端的 JSON 形状。

图 17-1 把这三段与它们依赖的后端画在一起。

![图 17-1 约束解码的两层结构：编译后端与输出解析](img/fig-1-layers.svg)

图 17-1 约束解码的两层结构：编译后端与输出解析。

**它不负责什么**：不校验"业务语义"（`{"type":"object"}` 只保证语法是对象）；不改
模型权重与 attention；不保证"模型本来想说的内容"能出来——约束越紧，被迫改写的
概率越高。`validate_*_json_schema` 也只检查"后端是否支持这个特性"，不检查输出。

入口在 scheduler：`handle_generate_request` 入队前先调 `process_req_with_grammar`；
每次 `get_new_batch_prefill` 开头检查 `grammar_queue` 是否有编译完成的请求。

## 二、关键数据结构

### 2.1 `BaseGrammarObject`：一个请求的 FSM 句柄

`BaseGrammarObject`（`python/sglang/srt/constrained/base_grammar_backend.py:59-134`）
定义"一个 grammar 对象要能被调度器怎样使用"，字段极少：`_finished` 表示请求是否
因文法终止而结束，由 `accept_token`/调度器写、`finished` 属性与 mask 构建读；
`grammar_stats` 记录编译耗时/缓存命中/分派类型（`num_timeout` 已定义但当前未使用）；
它主要由 xgrammar 填，llguidance/outlines 为 `None`（`xgrammar_backend.py:108-117`）。
`current_token` 是最近接受的 token（xgrammar 用于报错）。

**不变量**：`copy()` 必须返回状态独立的对象，因为缓存里保存的是"模板"；每个请求
拿一份副本。`fill_vocab_mask` 只读当前状态，不能推进状态；`accept_token` 失败时
不能留下半个状态——llguidance 用"先检查再消费"保证，xgrammar 的 matcher 本身在
拒绝时不改状态。

### 2.2 `GrammarMask` 与 `GrammarRow`

`python/sglang/srt/constrained/base_grammar_backend.py:137-147`

```python
class GrammarMask(NamedTuple):
    """A filled vocab_mask plus the backend that applies it.

    The grammar is any one of the batch's -- a handle, not per-request state.
    """

    grammar: BaseGrammarObject
    vocab_mask: torch.Tensor

    def apply(self, logits: torch.Tensor) -> None:
        self.grammar.apply_vocab_mask(logits=logits, vocab_mask=self.vocab_mask)
```

`GrammarMask` 只保存"任意一个 grammar 对象"作为应用 mask 的句柄，因为
`apply_vocab_mask` 是静态方法、不依赖实例状态；真正的每行数据在 `vocab_mask` 里，
行号与 batch 行号一一对应。一批请求里可能既有 grammar 行、也有普通行，所以需要
"句柄 + 张量"的组合，而不是一个 grammar 列表。

`GrammarRow(row, grammar)` 指定"哪一行用哪个 grammar 填"；未列出的行保持 buffer
初始的"全允许"状态，于是"batch 里只有部分请求受约束"不需要特殊分支。

### 2.3 后端缓存：`OrderedDict` + 字节预算

`BaseGrammarBackend` 持有 `OrderedDict[(type, string), BaseGrammarObject]`
（`base_grammar_backend.py:217-225`），用 `cache_limit_bytes` 限制总字节。默认预算
`1 << 30`（1 GiB）；没有 `memory_size_bytes` 的后端（outlines、llguidance）每个
条目按 `NOMINAL_GRAMMAR_BYTES = 1 << 20` 计费（同文件 `213-215`）。

为什么用字节而不是条目数？每条编译产物的成本取决于客户端发来的 schema，条目数上限
对小 schema 太紧、对大 schema 太松；字节预算还能覆盖 xgrammar 自己的编译器缓存。
淘汰时保留刚插入的那一条，所以"反复请求同一个 schema"永远命中。

### 2.4 `SamplingBatchInfo.grammars`

`set_step_state` 在每个 launch 前执行，其中两行负责 grammar：

`python/sglang/srt/sampling/sampling_batch_info.py:174-175`

```python
        grammars = [r.grammar for r in reqs]
        self.grammars = grammars if any(grammars) else None
```

它把"每行请求"映射成"每行 grammar"，没有 grammar 时置 `None`，让后面的阶段整体
跳过；同文件 `235-237` 把 `grammar=self.grammars is not None` 记进 `SamplingFacts`。

## 三、主流程逐步拆解

图 17-2 把一步约束解码的动作按时间顺序串起来：编译只发生一次，之后每一步都是
"建 mask → 采样 → FSM 推进"。

![图 17-2 一步约束解码：从 schema 到 mask 再到 FSM 推进](img/fig-2-loop.svg)

图 17-2 一步约束解码：从 schema 到 mask 再到 FSM 推进。

以下片段均为源码节选：省略与合并处用 `...` 或 `# ...` 标出，变量名与调用顺序
保持原样；坐标给出的是被引用函数的行号范围。

### 3.1 入口：把四种约束归一成一个键

`python/sglang/srt/constrained/grammar_manager.py:157-199`

```python
    def process_req_with_grammar(self, req: Req) -> bool:
        # Init grammar cache for this request
        add_to_grammar_queue = False
        if (
            req.sampling_params.json_schema is not None
            or req.sampling_params.regex is not None
            or req.sampling_params.ebnf is not None
            or req.sampling_params.structural_tag is not None
        ):
            # ... key = ("json"|"regex"|"ebnf"|"structural_tag", 原字符串)
            key = self.grammar_backend.get_request_grammar_key(
                key,
                input_ids=req.origin_input_ids,
                thinking_budget=self._get_request_thinking_budget(req),
            )
            value, cache_hit = self.grammar_backend.get_cached_or_future_value(
                key, req.require_reasoning
            )
            req.grammar = value
```

三个要点：**互斥**由 `SamplingParams.normalize` 保证
（`sampling/sampling_params.py:351-359`）；**键是 `(类型, 原始字符串)`**，同一份
编译产物可直接复用，`get_request_grammar_key` 允许后端把提示词结尾与 thinking
budget 揉进键里；**工件有两种形态**（`copy()` 或 `Future`），命中非法对象也 abort。

### 3.2 编译：线程池 + 每步 5ms 的轮询预算

`python/sglang/srt/constrained/base_grammar_backend.py:323-333`

```python
    def get_cached_or_future_value(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> Tuple[BaseGrammarObject | Future[BaseGrammarObject], bool]:
        value = self.cache.get(key)
        if value:
            self.cache.move_to_end(key)  # mark as most recently used
            copied_value = value.copy()
            copied_value.maybe_init_reasoning(require_reasoning)
            return copied_value, True
        value = self.executor.submit(self._init_value_dispatch, key, require_reasoning)
        return value, False
```

未命中就 `submit` 到 `ThreadPoolExecutor`，不等待——scheduler 继续调度别的请求，
这是"约束解码不阻塞调度"的关键。命中也要 `copy()`：缓存里是模板，状态必须干净，
copy 的代价远小于重新编译。

编译完成前请求停在 `grammar_queue`。每轮 `get_new_batch_prefill` 开头调用
`get_ready_grammar_requests`，先做一次最长 5ms（`SGLANG_GRAMMAR_POLL_INTERVAL`
默认 0.005）的轮询：

`python/sglang/srt/constrained/grammar_manager.py:245-261`

```python
        # ...
        while time.perf_counter() - start_time < self.SGLANG_GRAMMAR_POLL_INTERVAL:
            for i, req in enumerate(grammar_queue):
                if i in ready_req_idxs:
                    continue
                if req.finished() or req.grammar is None:  # aborted
                    ready_req_idxs.add(i)
                else:
                    assert isinstance(req.grammar, futures.Future), f"{req=}"
                    if req.grammar.done():
                        ready_req_idxs.add(i)
```

它不是"等编译"，而是给编译线程一个 5ms 的时间片：有请求编译完就本轮带走，没有就
下一轮再查。`grammar_wait_ct` 每轮加一，超过 `SGLANG_GRAMMAR_MAX_POLL_ITERATIONS`
（默认 10000）判定超时——按注释，最少 50 秒，实际还要加每轮 forward 的耗时。

为什么需要 `all_gather_object`？编译发生在**每个 TP rank 各自的进程**里，完成
顺序可能不同。若各 rank 对"哪些请求可以开始 prefill"意见不一致，后续集合通信就会
错位。代码对 ready 取**交集**、对 failed 取**并集**；PP 下 PP0 决定后通过
`_pp_sync_ready_failed` 往后传。

### 3.3 就绪之后：取结果、写缓存、失败转 abort

`python/sglang/srt/constrained/grammar_manager.py:308-329`

```python
        for i in synced_ready_req_idxs:
            req = grammar_queue[i]
            return_reqs.append(req)
            # ...
            try:
                req.grammar = req.grammar.result()
            except Exception as e:
                req.grammar = InvalidGrammarObject(f"Grammar compilation failed: {e}")
            self.grammar_backend.set_cache(req.grammar_key, req.grammar.copy())
            self._apply_request_reasoning_config(req)
            if isinstance(req.grammar, InvalidGrammarObject):
                req.set_finish_with_abort("Failed to compile ...")
```

异常被收敛成 `InvalidGrammarObject`，不让 future 的异常穿到调度循环——一个客户端
的坏 schema 不该让整个 scheduler 崩溃。`set_cache` 把结果（包括失败结果）写回缓存，
随后请求要么带着可用 grammar 进入 waiting queue，要么被 abort。**不存在"编译失败
就退化成无约束继续生成"的路径**。

### 3.4 每步建 mask：一行一个请求

`python/sglang/srt/sampling/grammar_mask.py:42-70`

```python
    first_grammar = next(grammar for grammar in grammars if grammar)
    vocab_mask = first_grammar.allocate_vocab_mask(
        vocab_size=vocab_size, batch_size=len(grammars), device=device)
    entries = [GrammarRow(row=row, grammar=grammar)
               for row, grammar in enumerate(grammars)
               if grammar and not grammar.finished and not grammar.is_terminated()]
    first_grammar.fill_vocab_mask_batched(entries, vocab_mask)
    vocab_mask = first_grammar.move_vocab_mask(vocab_mask, device)
    return GrammarMask(first_grammar, vocab_mask)
```

`entries` 的过滤条件保证已结束的请求不会被掩码误伤（否则终止后可能把 EOS 也
mask 掉）。被省略的行保留 buffer 的初始值：xgrammar/llguidance 的初始值是"全 1 =
全允许"，outlines 是"全 False = 全不屏蔽"。**两个后端 mask 极性相反**，所以应用
必须调各自的 `apply_vocab_mask`，不能拿一个通用函数 `masked_fill_`。

`fill_vocab_mask_batched` 默认逐行调用（`base_grammar_backend.py:98-104`）；
llguidance 覆盖为原生批量 kernel：

`python/sglang/srt/constrained/llguidance_backend.py:54-62`

```python
def fill_token_bitmask_batched(
    entries: List[GrammarRow], vocab_mask: torch.Tensor,
) -> None:
    """Fill regular-decode mask rows with llguidance's native kernel."""
    if not entries:
        return
    matchers = [(e.grammar.ll_matcher, e.row) for e in entries]
    fill_next_token_bitmask_par(_get_or_init_mask_executor(), matchers, vocab_mask)
```

xgrammar 也有原生的 `matcher.fill_next_token_bitmask(mask, idx)`；outlines 没有
批处理，只能逐行 `get_next_instruction(state).tokens` 再 scatter。

### 3.5 mask 进入采样：softmax 之前的最后一个改写

`python/sglang/srt/sampling/sampling_pipeline.py:229-245`

```python
    penalties = sampling_info.step_penalties
    if penalties is not None:
        if draft_tokens is None:
            penalties.apply(logits)
        else:
            penalties.apply_verify(
                logits, draft_tokens, next_child=next_child, next_sibling=next_sibling
            )
    if draft_tokens is None:
        apply_grammar_mask(logits, sampling_info)
    elif grammar_mask is not None:
        grammar_mask.apply(logits)
    apply_logit_bias(logits, sampling_info, rows_per_request=rows_per_request)
```

顺序是 **penalty → grammar mask → logit_bias**，之后才是 watermark、custom logit
processor、sanitize，最后进 `Sampler`。文件开头的 docstring 把整条链写死成一句话：
`penalty -> grammar mask -> logit_bias -> watermark -> custom logit processor
-> sanitize -> sampler or accept core -> commit`。

penalty 在 mask 前，因为重复惩罚要基于模型原本的偏好调整 logits；若先 mask，被
禁止的位置是 `-inf`，惩罚对它没有意义。logit_bias 在 mask 后，因为
`-inf + finite = -inf`，bias 无法突破约束——这是结构性保证。

### 3.6 采样之后：推进 FSM，终止请求

非投机路径在 decode 结果处理里逐请求推进：

`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1292-1297`

```python
            if req.grammar is not None:
                if not is_spec:
                    # Normal decode advances the grammar for its single token
                    # here; spec already advanced it in _resolve_spec_v2_tokens.
                    self._accept_grammar_tokens(req, next_token_id)
                req.grammar.finished = req.finished()
```

`_accept_grammar_tokens` 逐个 token 调 `accept_token`，一旦 `is_terminated()` 就
停；若抛 `ValueError`（token 不在文法里，mask 与 matcher 失步），请求以 500 终止
（`batch_result_processor.py:1050-1085`）。

prefill 结束也会采样一个 token，它同样要被 FSM 接受：`batch_result_processor.py:586-590`
在结果处理里调 `_apply_prefill_grammar`（实现 `912-936`），对首 token 执行
`accept_token`。不能等到 decode 再补：该 token 已写进 `output_ids`，下一步 mask 会
按"没接受过它"的旧状态生成，可能放行非法续写；`already_advanced` 是 spec-overlap
路径的去重标记。

终止条件在 `Req.update_finish_state` 里，排在 stop token 与长度上限之后：

`python/sglang/srt/managers/req.py:1398-1400`

```python
        if self.grammar is not None and self.grammar.is_terminated():
            self.finished_reason = FINISH_MATCHED_TOKEN(matched=self.output_ids[-1])
            return
```

stop token 优先保证"模型自己吐的 EOS"不会被文法终止覆盖成错误的 finish reason。

## 四、后端差异：xgrammar、llguidance、outlines

启用 `--reasoning-parser` 时，`ReasonerGrammarBackend` 会在具体后端外面再包一层，
把 thinking 段与答案段的 grammar 串起来；本节先比较三个底层后端。

| 维度 | xgrammar（默认） | llguidance | outlines |
|---|---|---|---|
| 编译入口 | `GrammarCompiler.compile_json_schema` | `LLMatcher.grammar_from_json_schema` | `build_regex_from_schema` + `RegexGuide` |
| 编译产物 | `CompiledGrammar` + `GrammarMatcher` | 序列化 grammar 字符串 + `LLMatcher` | token 级 FSM（`RegexGuide`） |
| 运行时状态 | matcher 内部 | matcher 内部 | 一个整数 `state` |
| mask 类型 | packed int32 bitmask | packed int32 bitmask | `bool` 张量 `[bs, vocab]` |
| mask 极性 | 1 = 允许 | 1 = 允许 | True = **禁止** |
| 应用方式 | `apply_token_bitmask_inplace` | `apply_token_bitmask_inplace` | `logits.masked_fill_(mask, -inf)` |
| 批量填充 | 原生逐行 kernel | 原生并行 kernel（`_par`） | Python 逐行 |
| JSON schema / regex | 支持 | 支持 | 支持（先转正则） |
| EBNF / Lark | 支持 | 支持 | **不支持** |
| structural tag | 支持 | 支持 legacy 格式 | **不支持** |
| 缓存计费 | 有 `memory_size_bytes` | 名义 1 MiB | 名义 1 MiB |

### 4.1 llguidance：序列化 grammar + 原生 bitmask kernel

llguidance 的编译产物是序列化 grammar 字符串，matcher 由它构造；`copy()` 走
`ll_matcher.deep_copy()`（`llguidance_backend.py:210-217`），命中缓存不必重解析。
mask 是 packed int32：`reset_vocab_mask` 填 `-1`（全部允许），
`fill_next_token_bitmask` 写入允许位，`apply` 把 0 位写成 `-inf`。`accept_token`
有一处分叉：

`python/sglang/srt/constrained/llguidance_backend.py:117-145`

```python
    def accept_token(self, token: int):
        if self.finished:
            return
        # consume_token leaves the matcher in a sticky error state on reject;
        # check first so a rejected token raises with the state untouched.
        if not self._is_allowed(token):
            raise ValueError(f"Tokens not accepted: {token}")
        self.ll_matcher.consume_token(token)
        self._check_err()
        # ... EOS 终止分支

    def _is_allowed(self, token: int) -> bool:
        if token not in self.eos_tokens:
            return self.ll_matcher.validate_tokens([token]) > 0
        mask = self.ll_matcher.compute_bitmask()
        return bool(mask[token // 8] >> (token % 8) & 1)
```

`mask` 是 packed int32：一个 byte 内低位在前，`token % 8` 就是位号。两个真实坑：`consume_token` 在拒绝时会进入粘性错误状态，必须先检查再消费；
EOS 可能既是"序列结束"又是"字面 token"，`validate_tokens` 只认前者，所以单独走
bitmask 检查。`_eos_in_matcher` 记录 EOS 是否被 matcher 消费，回滚时据此少退一个
token（`llguidance_backend.py:155-165`）。

### 4.2 outlines：schema → 正则 → token FSM

outlines 先把 JSON Schema 变成正则，再把正则编译成 token 级 FSM。因此能力边界由
"正则能表达什么"决定；EBNF 与 structural_tag 则直接落到基类的 `_not_supported`：

`python/sglang/srt/constrained/outlines_backend.py:144-167`

```python
    def dispatch_ebnf(self, key_string: str):
        return super().dispatch_ebnf(key_string)

    def dispatch_structural_tag(self, key_string: str):
        return super().dispatch_structural_tag(key_string)

    def dispatch_json(self, key_string: str):
        try:
            validate_outlines_json_schema(json.loads(key_string))
            regex = build_regex_from_object(key_string, whitespace_pattern=...)
        except (NotImplementedError, json.decoder.JSONDecodeError, ValueError) as e:
            return InvalidGrammarObject(str(e))
        return self._compile_regex(regex)
```

基类的 `_not_supported` 是 `logger.warning` + `InvalidGrammarObject()`：请求被
abort，而不是退化成无约束。**这是选 outlines 最容易踩的坑**。

outlines 的 mask 是 bool 张量，True 表示禁止：

`python/sglang/srt/constrained/outlines_backend.py:72-82`

```python
    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        tokens = torch.tensor(
            self.guide.get_next_instruction(self.state).tokens, dtype=torch.int64
        ).to(vocab_mask.device, non_blocking=True)
        vocab_mask = vocab_mask[idx]
        vocab_mask.fill_(1)
        vocab_mask.scatter_(0, tokens, torch.zeros_like(tokens, dtype=torch.bool))

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor):
        logits.masked_fill_(vocab_mask, float("-inf"))
```

每行先全填 1（禁止），再把允许的 token scatter 成 0。`get_next_instruction` 是
纯 Python + 张量索引，没有原生批量 kernel；`copy()` 只复制 `state`、共享 `guide`
（同文件 `84-85`），缓存收益主要在编译阶段。

## 五、mask 与采样的顺序：为什么必须在 softmax 前

### 5.1 采样器内部做了什么

`python/sglang/srt/layers/sampler.py:260-289`

进入这里之前，logits 已被 `_adjust_before_watermark` 改写；softmax 之后
`_sample_from_probs` 才做 top-k/top-p/min-p 与 multinomial。

```python
            else:
                # Standard path: do softmax and sample from probs.
                if self.enable_deterministic:
                    logits.div_(sampling_info.temperatures)
                    ...
                    logits[:] = torch.softmax(logits, dim=-1)
                else:
                    # Temperature fused; the probs overwrite the logits in place.
                    sampler_softmax(logits, sampling_info.temperatures, out=logits)
                probs = logits
                batch_next_token_ids, sampling_mask_capture = self._sample_from_probs(
                    probs, sampling_info, positions, simple_sampling_case)
```

### 5.2 为什么不能放到 softmax 之后

三个理由，按重要性排序：

1. **归一化会错**。`-inf` 在 softmax 里的作用是"这些项概率为 0"，分母自然只统计
   合法 token。若先 softmax 再置零，剩下的概率和小于 1，必须再做一次
   renormalize；多一次全词表扫描，还引入"全被 mask 掉"时除零的边界。
2. **top-k/top-p 的候选集会错**。`_sample_from_probs` 在概率上做核采样。若 mask
   在之后才生效，被禁止的 token 会先占 top-k 名额、计入 top-p 累积概率，可能出现
   "top-p 选中的全是禁止 token，过滤完一个不剩"。
3. **logprob 与温度的顺序会错**。logprob 取自同一份概率，若 renormalize 发生在
   采样之后就会与真实分布不一致；`sampler_softmax(logits, temperatures)` 又把除法
   与 softmax 融合在一个 kernel 里，mask 必须在此之前落地。

用 `-inf` 而不是"很小的负数"也是刻意的：`-1e9` 在 bf16 下仍可能被 exp 成非零，而
`-inf` 经过 exp 一定是 0。outlines 的 `masked_fill_` 与 llguidance/xgrammar 的
`apply_token_bitmask_inplace` 都写 `-inf`。

### 5.3 与第 13 章的顺序关系

补上 grammar 后，完整顺序是：

`penalty → grammar mask → logit_bias → watermark → custom logit processor
→ sanitize → sampler (temperature + softmax + top-k/top-p/min-p) → commit`

第 13 章讲后半段的数学与 kernel；本章只多一个阶段，但它要求 mask 在"上一步 token
被接受"之后构建（§3.6），且 dtype/极性由后端决定（§4）。采样器本身不知道 grammar
的存在，只看到一份被改过的 logits。

### 5.4 一个容易混淆的文件：`sampling/sampling_mask.py`

docstring 第一行是"Host-side transport of output-token sampling masks"：把**采样后**
每个输出 token 的候选支持集（top-k 的 token id 与 logprob）打包，供
`return_sampling_mask` 回传给客户端/离线工具：

`python/sglang/srt/sampling/sampling_mask.py:12-22`

```python
class SamplingMaskChunk(msgspec.Struct, frozen=True, kw_only=True, ...):
    """One request's sampling masks in one output batch, one row per output token."""
    lengths: np.ndarray      # int32 [num_rows]
    token_ids: np.ndarray    # int32 [sum(lengths)]
    logprobs: np.ndarray     # float32 [sum(lengths)] or [num_rows]
```

## 六、`parser/`：把输出切成 reasoning / content / tool_calls

### 6.1 抽象：一个检测器 + 三个入口

`parser/reasoning_parser.py` 的核心是 `BaseReasoningFormatDetector`（`66-377`）与
注册表 `ReasoningParser.DetectorMap`（`2446-2487`，40 多个模型格式）。检测器只需
回答三个问题：`detect_and_parse(text)`（非流式，一次切两段）、
`parse_streaming_increment(new_text)`（流式，吃一小段增量）、`finish()`（流结束
时 flush 缓冲区）。外层 `ReasoningParser` 只按 `model_type` 选检测器、把请求级
配置传进去：

`python/sglang/srt/parser/reasoning_parser.py:2598-2621`

```python
    def parse_non_stream(self, full_text):
        ret = self.detector.detect_and_parse(full_text)
        return ret.reasoning_text, ret.normal_text

    def parse_non_stream_blocks(self, full_text):
        if hasattr(self.detector, "detect_and_parse_block_sequence"):
            return [{"type": k, "text": t} for k, t in
                    self.detector.detect_and_parse_block_sequence(full_text)]
        ...

    def parse_stream_chunk(self, chunk_text):
        ret = self.detector.parse_streaming_increment(chunk_text)
        return ret.reasoning_text, ret.normal_text
```

`parse_non_stream_blocks` 说明输出不总是"两段"：有些格式是 reasoning/text 交替。
检测器只做**字符串层**切分，不做 JSON 解析，不决定 `finish_reason`。

## 七、`function_call/`：从文本到结构化调用

### 7.1 检测器与返回值

`FunctionCallParser` 持有 `ToolCallParserEnum`（40 多个格式，`83-132`），每种格式
对应一个 `BaseFormatDetector` 子类。输出是 `StreamingParseResult`，其中 `calls`
是 `ToolCallItem` 列表：

`python/sglang/srt/function_call/core_types.py:7-20`

```python
class ToolCallItem(BaseModel):
    """Simple encapsulation of the parsed ToolCall result for easier usage in streaming contexts."""

    tool_index: int
    name: Optional[str] = None
    parameters: str  # JSON string
    source_text: Optional[str] = Field(default=None, exclude=True)

class StreamingParseResult(BaseModel):
    """Result of streaming incremental parsing."""

    normal_text: str = ""
    calls: List[ToolCallItem] = []
```

`parameters` 是**字符串**而不是 dict，因为流式时参数逐字符增长，上层要等调用完整
才能 `json.loads`。`tool_index` 是该调用在请求 `tools` 列表里的下标，用于回填
OpenAI 协议的 `index`。

### 7.2 两条路径：一次性解析与流式增量

基类把两种路径分开：`detect_and_parse` 一次性 `json.loads`；
`parse_streaming_increment` 用 `partial_json_loads` 边到边解析：

`python/sglang/srt/function_call/base_format_detector.py:196-219`

```python
                if start_idx >= len(current_text):
                    return StreamingParseResult()
                try:
                    obj, end_idx = _partial_json_loads(current_text[start_idx:], flags)
                except (MalformedJSON, json.JSONDecodeError):
                    ...
                is_current_complete = _is_complete_json(
                    current_text[start_idx : start_idx + end_idx])
```

（省略了注释中的 Qwen25 示例与一处 mid-loop 早退。）`Allow.ALL & ~Allow.STR` 是
关键参数：解析未完成 JSON 时字符串可能还没闭合，所以要允许"部分字符串"；但工具名
一旦开始流式输出，就不能把后面的参数误吞进名字。`is_current_complete` 决定"这一版
参数是否完整"，完整才发最终版本。

一个 chunk 里可能包含多个完整调用（批量 detokenize、`stream_interval > 1`、投机
解码都会造成），所以还有 `parse_streaming_segments`：对同一 chunk 反复调用
`parse_streaming_increment`，直到某步"没有进展"，并保持"文本在前、调用在后"的
顺序（`349-387`）。

### 7.3 与 grammar 的闭环：tools → structural_tag

工具调用也能在生成时约束：`get_structural_tag` 把 `tools` 编译成 XGrammar
`StructuralTag`，塞进 `SamplingParams.structural_tag`；若 `ReasonerGrammarBackend`
已管 `<think>`，检测器用 `thinking_mode=False`，避免两层同时约束
（`base_format_detector.py:440-481`）。

## 八、流式边界：半个标签与半个 JSON

流式解析的本质困难：**你永远不知道当前缓冲区末尾是不是一个更长标记的前缀**。
`<thi` 可能是普通文本，也可能是 `<think>` 的开头。SGLang 用三条规则处理。

### 规则一：整段是标记前缀时，先不吐

`python/sglang/srt/parser/reasoning_parser.py:240-248`

```python
        # If the current text is a prefix of the think token, keep buffering
        tokens_to_check = [think_start_text, self.think_end_token]
        if self.tool_start_token:
            tokens_to_check.append(self.tool_start_token)
        if any(
            token.startswith(current_text) and token != current_text
            for token in tokens_to_check
        ):
            return StreamingParseResult()
```

若缓冲区整体是某个标记的严格前缀（例如只收到 `<thi`），本次不吐任何文本，等下一个
chunk。条件里的 `token != current_text` 意味着已经收全 `<think>` 时不再缓冲。

### 规则二：尾巴可能是标记前缀时，扣留尾巴

`python/sglang/srt/parser/reasoning_parser.py:290-306`

```python
            if self.stream_reasoning:
                holdback_tokens = [self.think_end_token]
                if self.tool_start_token:
                    holdback_tokens.append(self.tool_start_token)
                if not self.stripped_think_start:
                    holdback_tokens.append(think_start_text)
                holdback = max(
                    self._ends_with_partial_token(current_text, token)
                    for token in holdback_tokens)
                self._buffer = current_text[len(current_text) - holdback :]
```

`_ends_with_partial_token` 返回"最长的、同时是某个标记前缀的后缀长度"
（`323-331`）。取 `max` 而不是逐个判断，是为了处理"标记自身前缀在标记内部重复"的
情况（如 `</thin` 里也含 `<`），否则会少扣留、把半个标记漏给客户端。

### 规则三：流结束时 flush，而不是丢弃

`python/sglang/srt/parser/reasoning_parser.py:348-376`

```python
    def finish(self) -> StreamingParseResult:
        if not self._in_reasoning:
            leftover = self._buffer
            self._buffer = ""
            return StreamingParseResult(normal_text=leftover)
        ...
        if buffer:
            return StreamingParseResult(reasoning_text=buffer)
```

没有这条规则，`max_tokens` 截断时缓冲区里的几十个字符会凭空消失。这里还顺手处理
"结尾是半个 tool_start_token"的情况：`_strip_partial_tool_start` 在满足"行首"条件
时把半个标记丢掉，避免把 `</tool_` 这种原始标记吐给客户端。

### 半个 JSON

工具调用的 JSON 边界由 `partial_json_loads` 处理：返回"当前能解析出的最长前缀"与
消费到的位置。策略是先发 `name`（`parameters` 为空串），之后每次只发参数字符串的
增量；`is_current_complete` 为真时这一版就是最终参数；流结束调 `finish()` flush。

## 九、具体例子：一个小 schema 的逐步限制

考虑请求体里的 schema：

```json
{"type": "object", "properties": {"name": {"type": "string"}}}
```

先说一个容易忽略的事实：这个 schema **不要求** `name` 出现，也**不禁止**其他
字段。JSON Schema 的默认语义是 `required: []`、`additionalProperties: true`，
所以 `{}`、`{"age": 3}`、`{"name": "x", "age": 3}` 都合法。想让模型只能输出
`{"name": "..."}`，要写
`{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}`。
下面按严格版本讲，方便看清状态推进；最后再回到宽松版本说明差异。

### 9.1 逐步状态表

下表描述"从空输出开始走一条合法路径"时，每一步 FSM 期待什么、掩码允许哪些 token
**文本**。token 切分由 tokenizer 决定，一个 token 可能包含多个字符（例如 `{"` 或
`":` 可能是一个 token），所以"步"是采样步，不是字符。

| 步 | 已输出 | FSM 状态（期待） | 允许的 token 文本（示例） | 被 mask 的 |
|---|---|---|---|---|
| 0 | 空 | JSON 起始，允许前导空白 | 空白、`{`、以它们开头的 token | 字母、数字、`[` |
| 1 | `{` | 对象开始，期待键或 `}` | 空白、`"`、`}`（仅宽松版） | 数字、裸标识符 |
| 2 | `{"` | 键字符串开始 | `n`（严格版）、其他键首字符（宽松版） | `}`、`,` |
| 3 | `{"name` | 键字符串继续 | `"`（结束键）、`a`（继续 `name`） | `x`（严格版） |
| 4 | `{"name"` | 键结束，期待冒号 | 空白、`:` | `,`、`}` |
| 5 | `{"name":` | 值开始，类型 string | 空白、`"` | 数字、`true`、`null` |
| 6 | `{"name":"` | 字符串内容 | 任意普通字符、转义 `\` | 裸 `"`、控制字符 |
| 7 | `{"name":"x` | 字符串继续或结束 | 任意普通字符、`"` | 控制字符；裸 `"` 此时是结束符 |
| 9 | `{"name":"x"` | 值结束，期待 `,` 或 `}` | 空白、`,`、`}` | 字母 |
| 10 | `{"name":"x"}` | 对象结束；顶层可终止 | 空白、EOS | 任何非空白 token |

几个要点：

- **第 0 步就可能有多字符 token**：若词表里有 `{"`，模型可一步跳到第 2 步；状态表
  是文本层面的示意，真实步数取决于 tokenizer。
- **空白不是一步**。xgrammar 默认 `any_whitespace=True`（`xgrammar_backend.py:213`），
  llguidance 用 `whitespace_flexible`（`llguidance_backend.py:280-286`），所以 JSON
  token 之间可插入任意空白；掩码在"期待下一个语法元素"时同时允许空白 token。
- **字符串内容阶段几乎不限制**：`type: string` 不限长度和字符集，第 6—7 步的掩码
  接近全开。约束解码保证的是**结构**，不是**内容质量**。
- **终止由 FSM 决定**：第 9 步 `is_terminated()` 为真，请求标记为
  `FINISH_MATCHED_TOKEN`，即使模型没吐 EOS；若在第 5 步想吐 `}`，掩码会写成 `-inf`。

回到原始 schema：第 1 步就允许 `}`；第 2 步允许任意键首字符；第 8 步后可接下一
个键。掩码是按 schema 语义编译的，不是按属性名硬编码——模型总输出多余字段时，先
检查 `additionalProperties`。

## 十、边界、并发与错误路径

### 10.1 失败与降级矩阵

| 失败点 | 代码位置 | 行为 |
|---|---|---|
| 启动时 `--grammar-backend none` 但请求带约束 | `python/sglang/srt/constrained/grammar_manager.py:166-168` | 请求 abort，错误信息说明不支持 |
| xgrammar 初始化时 tokenizer 不支持 | `python/sglang/srt/constrained/base_grammar_backend.py:457-471` | 整个后端降级为 `none`，打 warning；若开了 strict thinking 则直接报错 |
| schema 编译抛异常/含 NUL | `python/sglang/srt/constrained/grammar_manager.py:317-324` | 包成 `InvalidGrammarObject`，请求 abort（NUL 在 `base_grammar_backend.py:303-307` 先拦） |
| 编译超时（轮询 10000 次） | `python/sglang/srt/constrained/grammar_manager.py:266-278`、`332-341` | cancel future，请求 abort，**不缓存** |
| `accept_token` 收到非法 token | `python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1071-1084` | 请求以 500 abort |
| TP rank 就绪集合不一致 | `python/sglang/srt/constrained/grammar_manager.py:280-294` | ready 取交集、failed 取并集 |
| 编译中被 abort | `python/sglang/srt/constrained/grammar_manager.py:121-129` | 取消 future，`set_finish_with_abort` |

最值得注意的是"超时不缓存"：轮询预算包含排队时间，超时不能证明文法非法，缓存成
非法会让后续同样请求永远失败；而编译异常是确定性的，可以缓存。

### 10.2 TP 采样后的强制同步

各 rank 的采样结果可能因数值差异而不同。grammar 下这种分歧致命：一个 rank 的 FSM
接受了 token，另一个没接受，下一步 mask 就不同。所以 `grammars` 非空时强制做一次
`MIN` all-reduce：

`python/sglang/srt/layers/sampler.py:733-750`

```python
    def _sync_token_ids_across_tp(
        self, batch_next_token_ids: torch.Tensor, sampling_info: SamplingBatchInfo
    ):
        if SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars:
            # ... Grammar always syncs: xgrammar makes it likely.
            if dist.get_world_size(self.tp_sync_group) > 1:
                torch.distributed.all_reduce(
                    batch_next_token_ids, op=dist.ReduceOp.MIN,
                    group=self.tp_sync_group)
```

用 `MIN` 而不是 broadcast，是因为各 rank 采样到的都是合法 token（mask 相同），取
最小值确定且与 rank 顺序无关；普通请求默认省掉这次通信，grammar 请求不能省。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/constrained/grammar_manager.py` | 343 行 | 请求准入、grammar 队列、编译轮询、跨 rank/PP 同步、失败 abort |
| `python/sglang/srt/constrained/base_grammar_backend.py` | 512 行 | `BaseGrammarObject`/`GrammarMask`、LRU 缓存、线程池、后端工厂 |
| `python/sglang/srt/constrained/xgrammar_backend.py` | 504 行 | 默认后端：`CompiledGrammar` + `GrammarMatcher` |
| `python/sglang/srt/constrained/llguidance_backend.py` | 331 行 | `LLMatcher` + 原生 bitmask kernel |
| `python/sglang/srt/constrained/outlines_backend.py` | 179 行 | schema→regex→`RegexGuide`，bool mask |
| `python/sglang/srt/sampling/grammar_mask.py` | 220 行 | 每步建 mask、apply、投机树遍历 |
| `python/sglang/srt/parser/reasoning_parser.py` | 2627 行 | 40+ 推理格式检测器、流式扣留与 flush |

规模会随基线漂移：行数用 `wc -l <file>`，文件数用 `find <dir> -name '*.py' | wc -l`。

## 常见误读

1. **"约束解码是在采样之后过滤 token"** → 实际是在 softmax 之前把非法 token 的
   logits 写成 `-inf`，采样器根本看不到它们（`sampling_pipeline.py:241`）。
2. **"`sampling_mask.py` 就是 grammar mask"** → 它是 `return_sampling_mask` 特性
   的传输结构，记录采样支持集；grammar mask 在 `grammar_mask.py`。
3. **"llguidance 和 outlines 都支持 EBNF / structural tag"** → 源码里只有
   llguidance 和 xgrammar 实现了 `dispatch_ebnf`/`dispatch_structural_tag`；
   outlines 这两个方法直接调基类，返回 `InvalidGrammarObject`
   （`outlines_backend.py:144-148`）。
4. **"编译失败会退化成无约束继续生成"** → 不会。编译异常/超时都走
   `set_finish_with_abort`；只有**启动时** xgrammar 初始化失败才把整个后端降级为
   `none`，此后带约束的请求一律 abort。
5. **"每个请求都要重新编译 schema"** → 命中缓存时只做 `copy()`；llguidance 复制
   matcher，xgrammar 用同一 `CompiledGrammar` 新建 matcher，outlines 只复制一个
   整数状态。

## 自测

1. 一个带 `json_schema` 的请求到达 scheduler 后，到它第一次参与 prefill 之间经过
   哪些函数？什么条件下它会停在 `grammar_queue` 里？
2. `get_cached_or_future_value` 命中缓存时为什么还要 `copy()`？三个后端的 `copy()`
   各自复制了什么？
3. 为什么 mask 必须在 softmax 之前应用？如果放到之后，top-p 采样会出现什么具体
   问题？
4. 流式输出收到 `<thi` 时检测器会怎么做？收到 `hello<thi` 呢？
5. `FunctionCallParser` 如何在参数还没生成完时就把函数名发给客户端？靠什么判断
   参数已完整？
6. 用原始 schema `{"type":"object","properties":{"name":{"type":"string"}}}` 解释
   为什么 `{}` 也合法；要排除它 schema 该怎么改？

<details>
<summary>参考答案</summary>

1. `handle_generate_request` → `process_req_with_grammar`（构造键、提交编译、挂
   `Future`）→ 未命中则进 `grammar_queue`；`get_new_batch_prefill` 每轮调
   `get_ready_grammar_requests` 轮询，就绪后才进 waiting queue。
2. 缓存里是"模板"，直接返回会污染缓存。llguidance 复制 `LLMatcher.deep_copy()`，
   xgrammar 新建 `GrammarMatcher`，outlines 复制 `state`。
3. 放在之后，非法 token 已分到概率质量，必须再归一化；top-p/top-k 还会先把它们
   计入候选集，可能"过滤后一个不剩"。放在之前，`exp(-inf)=0`，分母只统计合法 token。
4. `<thi` 是 `<think>` 的严格前缀，检测器继续缓冲；`hello<thi` 中 `hello` 作为
   reasoning 吐出，末尾 `<thi` 被 `_ends_with_partial_token` 扣留。
5. 第一次解析出 `name` 字段时就发一个 `parameters` 为空串的调用
   （`current_tool_name_sent` 标记），后续只发参数字符串增量；用
   `_is_complete_json` 判断当前 JSON 是否闭合。
6. schema 没有 `required`，`properties` 只描述"出现时必须是 string"；且
   `additionalProperties` 默认 true。加上 `required` 与 `false` 后才会排除 `{}`。

</details>

## 延伸阅读

- `docs/docs/advanced_features/` 下的 `structured_outputs.mdx`：三种后端的能力对比
  与请求示例；同目录的 `structured_outputs_for_reasoning_models.mdx`：reasoning 与
  约束的组合。
- xgrammar 的 `GrammarCompiler` / `GrammarMatcher`、llguidance 的 `LLMatcher` 与
  `fill_next_token_bitmask_par`、outlines 的 `RegexGuide`：三者接口差异已在第四节
  按 SGLang 的封装层说明。
- 回到[第 13 章](../13-sampling/README.md)看 `_sample_from_probs` 的 top-k/top-p
  实现，理解为什么 mask 的位置会改变核采样的候选集。
