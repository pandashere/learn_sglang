# 第 12 章：采样与输出

模型 forward 出来的是 `[batch, vocab]` 的一堆浮点数。从这堆数到屏幕上出现 "Hello"，
中间还有四件事：按请求参数改写 logits、抽一个 token、把 token 增量还原成文本、在合适
的时机把文本推给客户端。这四件事分别在 `Sampler`、`Scheduler` 的停止判定、
`DetokenizerManager` 和 SSE 层完成。

这一章回答四个问题。第一，一个 token 按什么顺序被处理：temperature、penalty、
grammar mask、logit_bias、top-p/top-k 谁先谁后，顺序错了会错在哪里。第二，
`srt/sampling/` 下每个模块负责什么，哪些张量在 GPU、哪些工作在 CPU。第三，半个
UTF-8 字节、跨 token 的 stop string、一次 speculative decode 吐出多个 token 时，
增量 detokenize 的边界在哪里。第四，流式输出对象长什么样，为什么不是每个 token
都发一帧。

不读这一章，读第 10 章时 `model_runner.sample()` 会像一个黑盒；读第 16 章时
`grammar_mask` 与 sampling mask 的关系会说不清；排查"输出多/少一个 token"、
"stop string 被吐出来一半"、"logprobs 和 temperature 对不上"时也没有坐标可查。

## 本课定位

### 你将学会

- 按源码顺序复述一次采样：penalty → grammar mask → logit_bias → sanitize →
  temperature/softmax → top-p/top-k/min-p → 抽样。
- 解释 `SamplingFacts` 的 `all_greedy` / `need_top_p` / `need_top_k` 如何决定采样
  路径，以及为什么这些布尔值要在 host 上先算好。
- 说出 `PenaltyTables`、`GrammarMask`、`LogitBiasStore`、`SamplingParamsPool`
  各自在 CPU 还是 GPU，数据什么时候跨 PCIe。
- 用 `DetokenizeState` 的 `surr_offset` / `read_offset` 解释半个 byte-level token
  为什么不会被丢掉，也不会被吐两次。
- 说清 stop token、stop string、`max_new_tokens` 三种结束条件的优先级，以及
  `finished_len` 与 `output_ids` 的区别。
- 解释 `BatchTokenIDOutput` 与 `BatchStrOutput` 的字段，以及 `stream_interval` 如何
  决定一帧里装几个 token。
- 针对 `temperature=0.7、top_p=0.9、logprobs=3` 写出输出中的 logprob 字段，并解释
  每个数从哪个张量来。

### 前置知识

- [第 6 章 分词与输入处理](../06-input-processing/README.md)：tokenizer 在哪个进程、`GenerateReqInput` 的字段。
- [第 7 章 调度器](../07-scheduler/README.md)：一个调度步如何产生 `ScheduleBatch`，请求何时被判定结束。
- [第 10 章 模型执行](../10-model-runner/README.md)：`ForwardBatch` 与 `LogitsProcessorOutput`。
- 概率论基础：softmax、log-probability、多项式抽样。

### 本章不深入

- attention 与 lm_head 如何算出 logits：见 [第 11 章](../11-attention-backends/README.md)。
- grammar 的编译、缓存与 llguidance/outlines 后端：见 [第 16 章](../16-constrained-decoding/README.md)。
- speculative decoding 的草稿树与接受规则：见第 15 章；本章只讲它在采样与输出侧
  留下的接口（多 token、`new_accepted_len`、verify 的 mask）。
- SSE/HTTP 协议细节：见第 4 章《服务与入口层》。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| logits | logits | 模型最后一层输出的未归一化分数，`[bs, vocab]` | `LogitsProcessorOutput.next_token_logits` |
| logprob | log-probability | 对数概率；`log_softmax(logits)` 或 `log(probs)` | `srt/layers/logprob_processor.py` |
| temperature | temperature | 除以它再 softmax，越小分布越尖 | `Sampler.forward` 的 `sampler_softmax` |
| top-k | top-k truncation | 只保留概率最大的 k 个 token | `sampling_info.top_ks` |
| top-p | nucleus sampling | 保留累计概率达到 p 的最小集合 | `sampling_info.top_ps` |
| min-p | min-p sampling | 丢掉概率低于 `max_prob * min_p` 的 token | `sampling_info.min_ps` |
| penalty | repetition / frequency / presence penalty | 按已生成 token 的计数改写 logits | `StepPenalties.apply` |
| logit bias | logit bias | 给指定 token id 加一个常数 | `LogitBiasRows.apply` |
| grammar mask | grammar / structured output mask | 把语法不允许的 token 置为 `-inf` | `apply_grammar_mask` |
| detokenize | detokenization | token id → 文本 | `DetokenizerManager` |
| stop string | stop string | 生成文本中出现即结束的字符串 | `Req._check_str_based_finish` |
| stream interval | stream interval | 攒够几个 token 才发一帧 | `OutputStreamer.accept` |

## 一、模块总览：它在系统里的位置

一次 decode 步的调用链：

1. `Scheduler.run_batch` 构造 `ForwardBatch`，调用 `TpModelWorker.forward_batch_generation`；
2. worker 在最后一个 PP stage 上调用 `ModelRunner.forward` 得到 logits，再调用
   `ModelRunner.sample`；
3. `ModelRunner.sample` 把 logits 交给 `SamplingPipeline.sample`（`model_runner.py:2304`）；
4. `SamplingPipeline` 依次跑 penalty、grammar、logit_bias、watermark、custom processor、
   sanitize，最后调用 `Sampler.forward`；
5. `Sampler.forward` 做 temperature/softmax、top-p/top-k/min-p 截断、抽样、logprobs，
   并把 token id 同步到 TP 组；
6. scheduler 生成 `BatchTokenIDOutput`，经 ZMQ 发给 `DetokenizerManager`；
7. detokenizer 用每个请求的 `DetokenizeState` 做增量解码，生成 `BatchStrOutput`；
8. `TokenizerManager` 把 `BatchStrOutput` 转成 SSE chunk，HTTP 层写给客户端。

图 12-1 把这条链画成时序，并用 ①—⑨ 编号；正文第 5 步的 sampler 内部在图里拆成
⑤ softmax、⑥ 截断、⑦ 抽样，正文第 4 步的 watermark/custom/sanitize 合并为 ④。

![图 12-1 一次 decode 步从 logits 到 SSE chunk 的数据流（④ 合并 watermark/custom/sanitize）](img/fig-1-sampling-flow.svg)

图 12-1 一次 decode 步从 logits 到 SSE chunk 的数据流（④ 合并 watermark/custom/sanitize）

这张图有一个地方容易看错：模型 forward 只产出 logits，penalty、grammar、bias 都不是
模型的一部分，而是采样管线在 logits 上做的原地改写。`Sampler.forward` 的 docstring
写得很直接：传进来的 `logits_output` 是 "adjusted by every stage of `SamplingPipeline`
before the sampler"（`sampler.py:153-157`）。所以"采样"在 SGLang 里是一条管线，不是
一个函数。

模块分工先一句话概括：

- `sampling_params.py`：**请求级**参数的解析与校验，纯 CPU。
- `sampling_batch_info.py`：**一步/一个 batch** 的采样状态；字段是 GPU 张量，但
  `SamplingFacts` 是 host 上的布尔值。
- `penalties.py` / `logit_bias.py`：按请求维护计数与 bias，在 GPU 上改写 logits。
- `grammar_mask.py`：host 上填 bitmask，搬到 GPU 上 apply。
- `sampling_pipeline.py` 写下 stage 顺序；`layers/sampler.py` 做 softmax/截断/抽样。
- `detokenizer_manager.py`：增量解码与 stop trim，独立进程。

图 12-2 把这些工作按 host / device 分开：grammar 的自动机匹配、停止判定、detokenize
都在 CPU；逐 token 的 mask、penalty、softmax、抽样在 GPU。

![图 12-2 采样链路的 host / device 分工](img/fig-2-host-device.svg)

图 12-2 采样链路的 host / device 分工

## 二、关键数据结构

### 2.1 `SamplingBatchInfo`：一次 launch 的采样输入

字段按"谁写"分组（`sampling_batch_info.py:103-146`）。本章用到的：

| 字段 | 形状/类型 | 谁写 | 谁读 | 含义 |
|---|---|---|---|---|
| `temperatures` | `[bs,1]` fp32 | `set_step_state` 从 pool gather | `Sampler` | 温度 |
| `top_ps` | `[bs]` fp32 | 同上 | `Sampler` | nucleus 阈值 |
| `top_ks` | `[bs]` int32 | 同上 | `Sampler` | top-k；`TOP_K_ALL=1<<30` 表示不截断 |
| `min_ps` | `[bs]` fp32 | 同上 | `Sampler` | min-p 阈值 |
| `sampling_seed` | `[bs]` int64 或 None | 同上 | `Sampler` | 确定性采样 |
| `step_penalties` | `StepPenalties` 或 None | `StepPenalties.build` | pipeline | 本步的惩罚 |
| `logit_bias` | `LogitBiasRows` 或 None | `LogitBiasStore.gather` | pipeline | 本步的 bias |
| `grammars` | `List[BaseGrammarObject]` 或 None | `set_step_state` | pipeline | 本步的语法对象 |
| `facts` | `SamplingFacts` | `set_step_state` 最后算 | `Sampler` | host 侧快路径开关 |

`facts` 不是配置，而是**对这批请求参数的归纳**：

```python
python/sglang/srt/sampling/sampling_batch_info.py:42-100
class SamplingFacts(msgspec.Struct, frozen=True):
    """Facts over one launch's sampling, derived once. The param facts come from
    `from_top_ks` (over the host side of `SamplingParamsPool` in `gather`), the
    stage facts from the step state (`set_step_state`). The defaults describe a
    sampled batch with no truncation and no stage."""

    # Every row is greedy (top_k 1); `SamplingRows.empty` sets it for no rows.
    all_greedy: bool = False
    any_greedy: bool = False
    # Some row truncates with top-k, top-p, or min-p.
    need_top_k: bool = False
    need_top_p: bool = False
    need_min_p: bool = False
    # Whether torch_npu.npu_top_k_top_p takes every row.
    npu_top_k_top_p_eligible: bool = False
    # The largest top_k, or None when some row samples from the whole vocabulary.
    max_top_k: Optional[int] = None

    # Which stages run this step, each set when some row has one.
    grammar: bool = False
    watermark: bool = False
    penalties: bool = False
    logit_bias: bool = False
    custom_logit_processor: bool = False
    # The sanitize stage heals NaN and inf only under SGLANG_SANITIZE_NAN_LOGITS.
    sanitize: bool = False
    # Some row samples with its own seed (deterministic mode seeds every row).
    seeded: bool = False

    # … from_top_ks / truncates / edits_logits 省略
```

`all_greedy` 要求**所有行**都是 greedy（`hi <= 1`；`lo`/`hi` 是 `from_top_ks` 对本批
`top_ks` 取的 min/max，见 `sampling_batch_info.py:71-84`）。只要有一行 `top_k > 1`，整批就
走采样路径，greedy 的行由 `top_ks` 里的 1 限制——这是"按行参数、按批分派"的典型
取舍：不为少数 greedy 行拆 batch。`edits_logits`（`grammar or watermark or penalties
or logit_bias or custom_logit_processor or sanitize`）被投机解码的 verify 用来判断
"accept core 读原始 logits 还是读 stage 处理后的 logits"
（`sampling_pipeline.py:349-352`）。这也是 stage 必须**原地**改 logits 的原因：调用
方拿不到新张量，只能靠"有没有 stage 跑过"来判断。

### 2.2 `LogitsProcessorOutput` 与 logprobs

采样器的输入不是裸 logits，而是 `LogitsProcessorOutput`。本章只关心
`next_token_logits`（`[bs, vocab]`，被 stage 原地改写）、`next_token_logprobs`
（`[bs]`）、`next_token_top_logprobs_val/_idx`、`next_token_token_ids_logprobs_val/_idx`。

logprobs 的组装在 `OutputLogprobProcessor.compute_logprobs`
（`logprob_processor.py:1059-1089`）：先 `clamp_` 掉 `-inf`，再对每行取 top-k 或按
用户点名的 token id gather，最后取被选 token 的 logprob。所有 gather 都用
`no_copy_to_cpu=True`，结果留在 GPU，等 scheduler 要发 IPC 时才拷回 host。

### 2.3 `DetokenizeHeader` / `DetokenizeState`

detokenizer 的状态每个请求一份，按 `rid` 存在 `DetokenizeStateTable` 里，容量默认
`SGLANG_DETOKENIZER_MAX_STATES=1<<16`（`environ.py:792`），满了淘汰最老的。

| 字段 | 含义 |
|---|---|
| `decode_ids` | prompt 尾巴（最多 5 个 token）+ 已收到的输出 id |
| `surr_offset` | surrogate 区间起点，只作上下文 |
| `read_offset` | 本次要读的输出起点 |
| `sent_offset` | 已发给客户端的字符数 |
| `decoded_text` / `decoded_text_len` | 已提交的文本及其长度 |

`decode_ids` 里同时存 prompt 的尾巴（最多 5 个 token，`PROMPT_TAIL_LEN=5`）和已经
收到的输出 token。`surr_offset..read_offset` 是"只作为上下文、不往外交"的 surrogate
区间；`read_offset` 之后是本次要读的输出（完整字段见
`incremental_detokenize.py:122-155`）。为什么需要 surrogate，步骤 11 展开。

### 2.4 输出对象

scheduler → detokenizer 传 token id，detokenizer → tokenizer 传字符串。两个对象的
字段几乎一一对应，后者多 `output_strs`，少 `detokenize_headers`（header 被 state
持有）。

| 字段 | 含义 |
|---|---|
| `output_strs` / `output_ids_flat`+`offsets` | 本帧文本 / ragged token ids |
| `output_token_logprobs_*` / `output_top_logprobs_*` | 本帧 token / top-k logprobs |
| `finished_reasons` / `completion_tokens` | 结束原因 / 整请求累计 token 数 |

（完整字段见 `io_struct.py:1946-1973`。）

`output_ids_flat` + `output_ids_offsets` 是 batch 内的 ragged 列：第 i 行的 id 是
`output_ids_flat[offsets[i]:offsets[i+1]]`。一次 IPC 只序列化一个连续数组，不需要
每行一个 list；`row_output_ids`（`io_struct.py:2027-2030`）就是切片工具。

`output_strs` 与 `output_ids` 不一一对应：一个字符串可能由多个 token 拼成，也可能
这一帧为空（半个字节，或 stop prefix 被扣住）。下游不能用 `len(output_strs[i])`
推 token 数，必须看 `completion_tokens`。

## 三、主流程逐步拆解

### 步骤 1：请求级参数解析（CPU）

`SamplingParams.__post_init__` 先规范化，`verify` 再校验范围（`sampling_params.py:262-284`）。两个特殊规则：

`temperature=0` 不是"除以零"，而是改写成 `temperature=1, top_k=1` 的 greedy。
`top_k=-1` 也不是"关掉 top-k"，而是改写成 `1<<30`；真正判断"要不要截断"的是
`SamplingFacts.from_top_ks` 的 `(lo, hi) != (TOP_K_ALL, TOP_K_ALL)`。这两个改写让
下游不必处理特殊值，代价是 `SamplingParams` 上已不是用户传的原值。

### 步骤 2：每个 launch 重新 gather 一次

`ScheduleBatch` 构造时创建 `SamplingBatchInfo`，但每个调度步都要用
`set_step_state` 刷新：

```python
python/sglang/srt/managers/scheduler.py:5547-5549
        batch.sampling_info.set_step_state(
            batch.reqs, rows, num_prefill_rows=batch.num_prefill_rows()
        )
```

`rows` 来自 `SamplingParamsPool.gather`（`sampling_params_pool.py:224-245`）。pool 的
表**按 slot 存**，每个请求在 `req_pool_idx` 上有一列；`gather` 用
`index_select(1, req_pool_indices)` 一次取出整个 batch 的温度、top-p/top-k/min-p、
seed、penalty index、logit_bias offset，再用 host 上的 `top_ks` 取 min/max 算
`SamplingFacts`。每步的 host 工作量和 batch size 成正比，而不是和 vocab 成正比。

`set_step_state` 还装本步的 grammar、custom logit processor、sampling mask 行号，
最后用 `msgspec.structs.replace` 生成新的 `facts`（`sampling_batch_info.py:235-244`）。
`facts` 不可变，换一步就换一个对象；这与"原地改 logits"的风格正好相反。

### 步骤 3：stage 顺序

这是本章最需要记清楚的一段。`sampling_pipeline.py` 的模块 docstring 第一行就是顺序（摘录，省略 verify 分支细节）：

```python
python/sglang/srt/sampling/sampling_pipeline.py:1-34
"""The stage order of one sampling step, written once for decode and for every
speculative target verify:

    penalty -> grammar mask -> logit_bias -> watermark -> custom logit processor
    -> sanitize -> sampler or accept core -> commit

- decode: `SamplingPipeline.sample`, which binds, applies, samples, and commits
  in one call;
- verify: `SamplingPipeline.plan_verify` returns a `VerifyStep` before the
  target forward launches; ...
"""
```

注意这里**没有 temperature**。temperature 是 `Sampler.forward` 内部、softmax 之前
才做的事。很多时序图把 temperature 画在 penalty 之前，按这份源码是错的：temperature
在 stage 之后，且和 penalty 不可交换（5.1 解释）。

三个 stage 的具体调用在 `_adjust_before_watermark`（docstring 有省略）：

```python
python/sglang/srt/sampling/sampling_pipeline.py:209-246
def _adjust_before_watermark(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    observer: Optional[SamplingObserver] = None,
    draft_tokens: Optional[torch.Tensor] = None,
    next_child: Optional[torch.Tensor] = None,
    next_sibling: Optional[torch.Tensor] = None,
    grammar_mask: Optional[GrammarMask] = None,
) -> Any:
    """Penalty, grammar mask, then logit_bias, in place; ..."""
    penalties = sampling_info.step_penalties
    if penalties is not None:
        if draft_tokens is None:
            penalties.apply(logits)
        else:
            penalties.apply_verify(
                logits, draft_tokens, next_child=next_child, next_sibling=next_sibling
            )
    # … observer 钩子省略
    if draft_tokens is None:
        apply_grammar_mask(logits, sampling_info)
    elif grammar_mask is not None:
        grammar_mask.apply(logits)
    rows_per_request = 1 if draft_tokens is None else draft_tokens.shape[1]
    apply_logit_bias(logits, sampling_info, rows_per_request=rows_per_request)
```

确定顺序是 `_adjust_before_watermark`（penalty→grammar→logit_bias）→ watermark →
`_adjust_after_watermark`（custom processor）→ `_sanitize_stage`；见
`sampling_pipeline.py:105-156` 与 `249-257`。后两者本章不展开。

### 步骤 4：temperature、softmax 与截断

`Sampler.forward` 先处理 greedy 快路径：所有行都 greedy 时直接 `argmax`，连 softmax
都不做（`sampler.py:197-212`）。非 greedy 时走三条路：Ascend NPU 的 fused kernel；
RL on-policy + deterministic + 无截断的 Gumbel 路径；以及标准路径。标准路径：

```python
python/sglang/srt/layers/sampler.py:260-300
            else:
                # Standard path: do softmax and sample from probs.
                if self.enable_deterministic:
                    # … 为 bitwise 对齐改用 F.log_softmax 的分支省略
                    logits[:] = torch.softmax(logits, dim=-1)
                else:
                    # Temperature fused; the probs overwrite the logits in place.
                    sampler_softmax(logits, sampling_info.temperatures, out=logits)
                probs = logits

                batch_next_token_ids, sampling_mask_capture = self._sample_from_probs(
                    probs,
                    sampling_info,
                    positions,
                    simple_sampling_case,
                )
                if (
                    return_logprob
                    and not SGLANG_RETURN_ORIGINAL_LOGPROB
                    and target_logprobs is None
                ):
                    logprobs = (
                        logprobs_via_logsoftmax_kernel
                        if logprobs_via_logsoftmax_kernel is not None
                        else torch.log(probs)
                    )
                del probs
```

`sampler_softmax` 把 temperature 融进 softmax kernel，输出**覆盖** logits 缓冲区。
这一行之后 `logits_output.next_token_logits` 里已经是概率而不是 logits；所以
`logprobs` 只能在覆盖前算好，或者像这里一样直接对 `probs` 取 `log`。

截断发生在 `_sample_from_probs`。以 FlashInfer 后端、需要 min-p 的分支为例：

```python
python/sglang/srt/layers/sampler.py:384-426
        else:
            backend = get_exec().kernel.sampling_backend
            if sampling_info.sampling_seed is not None:
                # Seeded draws must not depend on the row's batch slot.
                backend = "pytorch"
            if backend in ("flashinfer", "intel_xpu"):
                if sampling_info.facts.need_min_p:
                    # Apply top-p before top-k renormalization to preserve the original
                    # nucleus and match the other samplers' joint support.
                    probs = top_p_renorm_prob(probs, sampling_info.top_ps)
                    probs = top_k_renorm_prob(probs, sampling_info.top_ks)
                    batch_next_token_ids = min_p_sampling_from_probs(
                        probs, sampling_info.min_ps
                    )
                else:
                    batch_next_token_ids = top_k_top_p_sampling_from_probs(
                        probs.contiguous(),
                        sampling_info.top_ks,
                        sampling_info.top_ps,
                        filter_apply_order="joint",
                    )
```

两个细节：

1. **top-p 先于 top-k 重归一化**（min-p 分支的注释）：先 top-k 再算 top-p，nucleus
   是在被截断后的分布上算的，和"原始 nucleus"不一致；先 top-p 再 top-k 才能保证
   joint support 和别的采样器一致。
2. **top-p/top-k 只决定"谁能被抽到"，不重新归一化返回的 logprobs**。第 4 节算例
   会看到：被 top-p 丢掉的质量仍然在 logprob 的分母里。

`simple_sampling_case = not facts.truncates`。没有任何截断时走
`sampling_from_probs_torch`，可以直接 `torch.multinomial`，也可以走 Gumbel-max
（`SGLANG_OPT_USE_GUMBEL_SAMPLE`，`sampler.py:1031-1040`）。Gumbel-max 避免
`multinomial` 在 CPU 侧维护 philox offset 和做分布合法性 assert，在 decode critical
path 上更快。

### 步骤 5：penalty 改了什么

penalty 分四种：frequency、presence、repetition、min_new_tokens。前三种在
`StepPenalties._build_logit_penalties` 里算成两个 `[bs, vocab]` 张量：`additive` 和
`scaling`；`StepPenalties.apply` 先 `logits.add_(additive)` 再
`apply_scaling_penalties`（`penalties.py:215-220`）。

`apply_scaling_penalties` 对负数乘、正数除（`penalties.py:48-54`）：logit 为正时除以
r 会降低它，为负时乘以 r 会把它推得更负。

**顺序为什么重要**：如果先除以 temperature 再乘 repetition penalty，等价于
`p ∝ exp((l/T) * r)`；源码的顺序是 `p ∝ exp((l * r) / T)`。两者只在 r=1 或 T=1 时
相同。OpenAI 风格的 repetition penalty 语义是作用在 logits 上，所以必须先 penalty
后 temperature。同理，frequency/presence 是加性项，`(l + b)/T` 与 `l/T + b` 也不
相同：源码选择让 b 也被 temperature 缩放。

### 步骤 6：grammar mask 与 logit_bias 的先后

grammar mask 分两半：host 上填 bitmask，device 上 apply。

```python
python/sglang/srt/sampling/grammar_mask.py:42-82
def build_grammar_mask(
    grammars: Optional[List[Optional[BaseGrammarObject]]],
    *,
    vocab_size: int,
    device: str,
) -> Optional[GrammarMask]:
    """The vocab mask for the grammars' current state, one row per request."""
    if not grammars:
        return None
    first_grammar = next(grammar for grammar in grammars if grammar)
    vocab_mask = first_grammar.allocate_vocab_mask(
        vocab_size=vocab_size,
        batch_size=len(grammars),
        device=device,
    )
    entries = [
        GrammarRow(row=row, grammar=grammar)
        for row, grammar in enumerate(grammars)
        if grammar and not grammar.finished and not grammar.is_terminated()
    ]
    first_grammar.fill_vocab_mask_batched(entries, vocab_mask)
    vocab_mask = first_grammar.move_vocab_mask(vocab_mask, device)
    return GrammarMask(first_grammar, vocab_mask)
```

`allocate_vocab_mask` 返回 **pinned CPU** 张量（xgrammar 后端的
`_allocate_token_bitmask` 用 `pin_memory=is_pin_memory_available()`），matcher 在 host
上逐行填 bit，`move_vocab_mask` 做一次 non_blocking H2D。`GrammarMask.apply` 最终
调用 `apply_token_bitmask_inplace_triton`（CUDA）或对应后端 kernel，把 bit=0 的位置
写成 `-inf`。

为什么 grammar 必须在 logit_bias 之前？bias 是加法：`-inf + b = -inf`，先 mask 后
bias，被语法禁止的 token 不会被正 bias 复活；而且 custom logit processor 在 bias
之后运行，它需要看到"已经被语法筛过"的支撑集。源码把 grammar 放在 bias 前、custom
processor 放在 bias 后，等于规定：**系统级约束先于用户级偏好，用户级 processor 最后
但有责任自己保持约束**。

grammar 只改 logits 的支撑集，不碰采样 kernel；采样仍然是在被 mask 过的分布上做
普通的 top-p/top-k/多项式抽样。细节（自动机如何推进、`grammar_manager` 如何在 host
上 accept token、verify 时如何对 draft tree 建 mask）留给第 16 章。这里只需记住一个
后果：**有 grammar 时 TP 各 rank 必须同步 token id**，见步骤 8。

### 步骤 7：logit_bias 的存储与 apply

logit_bias 在 admission 时解析成 `(token_ids, values)` 字节串，按 slot 写入
`LogitBiasStore` 的 GPU 缓冲；采样时只做"按 batch 行 gather + 加法"：`LogitBiasRows.apply`
在 CUDA 上走 `add_logit_bias` Triton kernel，否则退回 advanced indexing
（`logit_bias.py:54-65`）。

`rows_per_request` 是为投机解码准备的：verify 时一个请求有 `draft_tokens.shape[1]`
行，每行都加同一个请求的 bias；decode 时是 1。Triton 版本避免 `unflatten` 和
advanced indexing 的临时张量。`LogitBiasStore.write` 用"每个 slot 一段连续 run + 一个
flat buffer"的布局，放不下时 compaction（`logit_bias.py:84-132`）；`parse` 先按
`int(key)` 去重，因为重复 token id 会让 apply 产生 race（注释在
`logit_bias.py:36-37`）。

### 步骤 8：抽样、logprobs 与 TP 同步

抽样输出是 `[bs]` 的 int32 token id。随后 `Sampler.forward` 填 logprobs、做 TP 同步、
（可选）打包 sampling mask。TP 同步的代码解释了为什么默认不开：

```python
python/sglang/srt/layers/sampler.py:733-750
    def _sync_token_ids_across_tp(
        self, batch_next_token_ids: torch.Tensor, sampling_info: SamplingBatchInfo
    ):
        if SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars:
            # Off by default to save an all-reduce; correct only while the last all-reduce,
            # the lm_head matmul and every sampling kernel agree across ranks (the top-p /
            # top-k renorm kernels run deterministically whenever tp_size > 1, see
            # sampling_renorm.py). Enable this when TP ranks still desynchronize. Grammar
            # always syncs: xgrammar makes it likely.

            # A 1-rank all-reduce is the identity, but its first call lazily creates
            # the communicator, which stalls the first grammar batch after startup.
            if dist.get_world_size(self.tp_sync_group) > 1:
                torch.distributed.all_reduce(
                    batch_next_token_ids,
                    op=dist.ReduceOp.MIN,
                    group=self.tp_sync_group,
                )
```

`MIN` 是确定性的选择规则：所有 rank 取最小 token id。正常情况所有 rank logits 相同，
MIN 幂等；一旦某个 rank 因 numerical noise 选了不同 token，MIN 让所有 rank 收敛，
避免下一步 KV 和 attention 错位。代价是每步一次 all-reduce，默认只在 grammar 请求上付。

### 步骤 9：scheduler 侧的停止判定

`Sampler` 只负责"下一个 token 是什么"，不负责"要不要停"。停止判定在
`Req.update_finish_state`：

```python
python/sglang/srt/managers/req.py:1359-1400
    def update_finish_state(self, new_accepted_len: int = 1):
        if self.finished():
            return
        new_accepted_tokens = self.output_ids[-new_accepted_len:]

        # Sanitize out-of-range / NaN token ids before any decode.
        if self._check_vocab_boundary_finish(new_accepted_tokens):
            self._cap_finished_len_at_max_new_tokens()
            return

        # Stop string beats EOS/stop-token matched in the same step (speculative
        # decoding can accept >1 token): token-based would trim only the last
        # token and leak the stop string.
        if self._check_str_based_finish(new_accepted_len):
            self._cap_finished_len_at_max_new_tokens()
            return

        # Stop token/EOS beats the length cap: a spec accept run can cross
        # max_new_tokens in the very step the EOS lands.
        if self._check_token_based_finish(new_accepted_tokens):
            self._cap_finished_len_at_max_new_tokens()
            return

        if len(self.output_ids) >= self.sampling_params.max_new_tokens:
            self.finished_reason = FINISH_LENGTH(
                length=self.sampling_params.max_new_tokens,
                ignored_stop_position=self.ignored_stop_token_len,
            )
            self.finished_len = self.sampling_params.max_new_tokens
            return
```

优先级：**非法 token（NaN/越界）→ stop string/regex → stop token/EOS →
max_new_tokens → grammar terminated**。两个反直觉点：

- stop string 优先于 stop token：投机解码一步可能接受多个 token，按"最后一个
  token 是 stop token"trim 会把 stop string 前半段留在输出里。
- stop token/EOS 优先于长度上限：一个 spec accept run 可能同时越过
  `max_new_tokens` 并包含 EOS，先判长度会保留 EOS 后面多接受的 token。

`_check_str_based_finish` 只看输出尾部一个窗口，长度是
`max(stop_str_max_len + 1, stop_regex_max_len + 1) + max(new_accepted_len - 1, 0)`
（`req.py:1136-1146`）。窗口在 scheduler 进程的 CPU 上 decode 后匹配，每个 decode
step 都做；stop string 越长、batch 越大，这段 host 开销越明显。

`finished_len` 是"有效输出的 token 数"（包含 stop token/string 本身），`output_ids`
可能还包含判定之后多接受的 token。流式层用 `req.output_ids_through_stop` 切片
（`output_streamer.py:68`），detokenizer 再用 `trim_matched_stop` 把 stop 本身裁掉
（除非 `no_stop_trim`）。三处各管一段，不能混用。

### 步骤 10：输出攒批与 `stream_interval`

scheduler 不是每产生一个 token 就发一次 IPC。`OutputStreamer.accept` 决定这一行要不要
出现在本批 `BatchTokenIDOutput` 里：

```python
python/sglang/srt/managers/scheduler_components/output_streamer.py:592-614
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
```

这回答了"为什么不是每个 token 都发一帧"的一半：即使 `stream_interval=1`，一个调度步
也可能产出多个 token（投机解码、dLLM），所以"一帧"本来就不等于"一个 token"；当
`stream_interval>1` 时还要攒够 `num_unsent` 个才发。另一半在 detokenizer：半个 UTF-8
字节或 stop string 的前缀会被扣住，这一帧可能只有空串。

`check_match_stop_str_prefix` 是流式保护：若尾部是 stop string 的前缀（stop="###"、
尾部"##"）就先不发；否则客户端看到"##"后无法撤回，SSE 没有撤回机制。

### 步骤 11：增量 detokenize

detokenizer 的核心在 `DetokenizeState.step`：

```python
python/sglang/srt/managers/incremental_detokenize.py:207-246
    def step(
        self,
        *,
        read_text: str,
        surr_text: str,
        finished_reason: Optional[Dict],
        trim_matched_stop: Callable,
    ) -> str:
        new_text = read_text[len(surr_text) :]
        if finished_reason is None:
            # `pending` is "printable but uncommitted" text from a prior "�" step.
            pending = self.sent_offset - self.decoded_text_len
            if new_text and not new_text.endswith("�"):
                self.append_decoded_text(new_text)
                self.surr_offset = self.read_offset
                self.read_offset = len(self.decode_ids)
                self.sent_offset = self.decoded_text_len
                return new_text[pending:] if pending else new_text
            else:
                # Incomplete UTF-8: emit the printable prefix only; do not
                # commit (token offsets stay so the next iteration retries).
                printable = find_printable_text(new_text)
                self.sent_offset = self.decoded_text_len + len(printable)
                return printable[pending:] if pending else printable

        # Finished: materialize once, trim the matched stop, emit the tail.
        output_str = trim_matched_stop(
            self.get_decoded_text() + new_text,
            finished_reason,
            self.header.no_stop_trim,
        )
        incremental_output = output_str[self.sent_offset :]
        self.sent_offset = len(output_str)
        return incremental_output
```

三个不变量：

1. `read_ids` 是 `decode_ids[surr_offset:]`，`surr_ids` 是
   `decode_ids[surr_offset:read_offset]`；先分别 decode 再按字符串长度相减。BPE/
   byte-level 的 decode 不是逐 token 拼接（前导空格、大小写、UTF-8 多字节都依赖
   前文），把 surrogate 一起 decode 才能得到正确增量。
2. `new_text.endswith("�")` 检测"半个 UTF-8 字节"：不完整序列会 decode 成 U+FFFD，
   这时**不能提交**、不能推进 `read_offset`，只把 `find_printable_text` 的可打印
   前缀发出去，`sent_offset` 记到"已发但未提交"。下一帧重新 decode 更长的
   `decode_ids`，完整后提交并推进 offset；`pending` 是"上次发过、这次不要重复发"
   的长度。
3. `find_printable_text`：换行全发；最后一个是 CJK 全发；倒数第二个是 CJK 就发到
   倒数第二个；否则发到最后一个空格。代价是"半个英文单词"会延迟一个 token。

为省表格宽度，假设 prompt 尾巴是 2 个 token `p0,p1`（源码最多 5），输出 id 从 10 起：

| 帧 | decode_ids | surr / read | decoded_len | sent | new_text | 返回 |
|---|---|---|---|---|---|---|
| 1 | `[p0,p1,10]` | 0 / 2 | 2 | 2 | `"AB"` | `"AB"` |
| 2 | `[p0,p1,10,11]` | 2 / 3 | 2 | 3 | `"中�"` | `"中"` |
| 3 | `[p0,p1,10,11,12]` | 2 / 3 | 4 | 4 | `"中文"` | `"文"` |

第 2 帧只发可打印的 `"中"`，`decoded_len` 仍是 2、`sent` 3（多出的 1 就是 pending）；
第 3 帧提交 `"中文"` 后 `pending = 3 - 2 = 1`，返回 `new_text[1:] = "文"`，不会重发
`"中"`。

`decode_inputs` 把 `finished_reason` 传进 `trim_matched_stop`，finished 时先裁 stop
再交给 `step`。`handle_batch_token_id_out` 收集一批 `read_ids`/`surr_ids`，用
`tokenizer.batch_decode` 分组解码（`detokenizer_manager.py:313-334`）后逐行 `step`；
finished 的行立刻 `release(rid)`（`detokenizer_manager.py:357-359`）。

### 步骤 12：组装 `BatchStrOutput`

最后一步是把 `BatchTokenIDOutput` 的字段搬过去，加上 `output_strs`，并对
`routed_experts` / `indexer_topk` 做 base64 编码（`detokenizer_manager.py:371-388`、
`428-473`）。logprobs、spec 统计、请求计时都是透传。这个"透传 + 少量加工"的设计让
detokenizer 除 `DetokenizeState` 外无状态，也让 `skip_tokenizer_init` 模式可以绕过
它直接发 `BatchTokenIDOutput`。

## 四、一个算例：temperature=0.7、top_p=0.9、logprobs=3

用 6 token 玩具词表，logits 为 `[4.0, 3.0, 2.5, 1.0, 0.5, -1.0]`，文本假设为
`["Yes", "No", "Maybe", "Hello", " world", "!"]`；这不是真实模型输出。

除以 temperature：

| token | logit | `logit / 0.7` |
|---|---:|---:|
| Yes | 4.0 | 5.7143 |
| No | 3.0 | 4.2857 |
| Maybe | 2.5 | 3.5714 |
| Hello | 1.0 | 1.4286 |
| " world" | 0.5 | 0.7143 |
| ! | -1.0 | -1.4286 |

softmax：

| token | `p = softmax(logit/0.7)` | `log p` |
|---|---:|---:|
| Yes | 0.725551 | -0.320824 |
| No | 0.173879 | -1.749395 |
| Maybe | 0.085121 | -2.463681 |
| Hello | 0.009986 | -4.606538 |
| " world" | 0.004889 | -5.320824 |
| ! | 0.000574 | -7.463681 |

top-p=0.9：按概率降序累加，Yes 0.7256，+No = 0.8994，+Maybe = 0.9846。到 Maybe 才
超过 0.9，所以 nucleus 是 `{Yes, No, Maybe}`，总质量 0.984551。top-k 没设置，
`top_k=TOP_K_ALL`，不额外截断。采样 kernel 在这 3 个 token 上重新归一化（Yes 0.7369、
No 0.1766、Maybe 0.0865），然后抽一个。

假设抽到 **No**。输出里的 `output_token_logprobs` 有一项：

```text
[-1.749395, <No 的 token id>, "No"]
```

这个 `-1.749395` 是**未重新归一化**的 `log(0.173879)`，不是
`log(0.1766) = -1.7338`。因为 `logprobs = torch.log(probs)` 在 top-p 截断之前
（`sampler.py:295-299`），top-p 丢掉的质量仍然留在分母里。`temperature=0.7` 也已
体现在这个数里；如果 temperature=1，No 的 logprob 约是 `-1.5174`。

`output_top_logprobs` 每行 3 项，按 logprob 降序：

```text
[
  [-0.320824, <Yes 的 token id>,   "Yes"],
  [-1.749395, <No 的 token id>,    "No"],
  [-2.463681, <Maybe 的 token id>, "Maybe"]
]
```

原生 `/generate` 的 `meta_info` 字段名是 `output_token_logprobs`、
`output_top_logprobs`；OpenAI 兼容接口的 `logprobs=3` 实际对应 `logprobs=true` +
`top_logprobs=3`，返回结构是每个 token 的 `logprob` 加一个 `top_logprobs` 数组。
SGLang 内部统一用 `top_logprobs_num=3`，再在
`TokenizerManager.convert_logprob_style` 里转成两种风格
（`tokenizer_manager.py:3731-3829`）。

响应还带 `completion_tokens`（累计值，不是本帧）与 `finish_reason`。**logprobs
的"行数"等于本帧新增 token 数，不是 `completion_tokens`。**

## 五、实现细节与设计取舍

### 5.1 为什么 stage 要原地改 logits

每个 stage 原地改同一个 `logits`：省内存（`[bs, vocab]` 在 vocab=128k、bs=256 时是
64 MiB bf16；fp32 才是 128 MiB），也让 CUDA Graph 能捕获整条链；代价是顺序不可交换。

`sampler_softmax(..., out=logits)` 把 temperature 融进 softmax 并覆盖输入；之后
`next_token_logits` 不再是 logits。

### 5.2 为什么 facts 在 host 上算

`all_greedy`、`need_top_p`、`need_top_k`、`need_min_p` 都是 host 上的 Python bool。
放到 GPU 判断会多一次 device→host 同步；代价是整批按最宽的需求走，其他行用
`top_ps=1.0` 退化。

### 5.3 为什么 top-p 不重新归一化 logprobs

从 API 语义看，用户要的是"模型分布下这个 token 的 logprob"，不是"截断后分布"。
SGLang 在截断前取 `log(probs)`，让 logprobs 与 temperature 一致、与 top-p 无关。
要截断后的 logprob，需打开 `SGLANG_RETURN_ORIGINAL_LOGPROB` 或走 RL 路径。

### 5.4 greedy 的 logprobs

全 greedy 时不算 softmax，直接 `argmax`；要 logprobs 时仍算一次
`log_softmax(logits)`（`sampler.py:209-212`），不除 temperature。

### 5.5 detokenizer 为什么独立成进程

`decode` 是纯 CPU 且需要 GIL，放在 scheduler 里会阻塞调度；独立进程的代价是一次
IPC 与一份 `DetokenizeState` 内存。

### 5.6 为什么采样不搬到 host

bs=256、vocab=128k 的 fp32 logits 是 128 MiB/步（bf16 64 MiB），PCIe ~25 GB/s 单程
约 5 ms；且 TP 各 rank 要选同一 token，host 采样仍需跨 rank 同步并打断 graph replay。

## 六、边界、并发与错误路径

**半个 byte-level token。** 已在步骤 11 展开：`new_text.endswith("�")` 时不提交、
不推进 `read_offset`，只发可打印前缀；下一帧重新 decode 更长的 `decode_ids`。如果
模型真的生成 U+FFFD，会被当"未完成"延迟到下一 token；代码没有区分两者。

**stop string 跨 token。** stop 判定在 scheduler，用输出尾部窗口 decode 后匹配；
`_locate_str_stop_finished_len` 从窗口开头逐 token 增加，找到**最早**能让 stop string
出现的 token 数，作为 `finished_len`。投机解码一次接受多个 token 时，
`new_accepted_len` 会加大窗口，避免漏掉跨 token 的 stop。流式层还用
`check_match_stop_str_prefix` 扣住可能是 stop 前缀的尾部。

**stop token 与 `no_stop_trim`。** `DetokenizerManager.trim_matched_stop` 在
`finished_reason["matched"]` 是 int 时默认 `output[:-1]`，把 stop token 从文本删掉；
`no_stop_trim=True` 时保留。对 gpt-oss 的 `<|call|>` 和 tool close token 有特判
（`detokenizer_manager.py:198-205`），因为它们是协议的一部分，不能当普通 stop token
裁掉。

**`max_new_tokens` 与 spec 越界。** `update_finish_state` 先判 stop 再判长度，
`_cap_finished_len_at_max_new_tokens` 把超出 cap 的 `finished_len` 压回 cap，并把
`finish_reason` 改成 `FINISH_LENGTH`。即使一个 accept run 越过了 cap，输出也不会超过
cap。

**NaN / 越界 token。** `maybe_detect_nan` 在 stage 之前检查模型 logits；
`_check_vocab_boundary_finish` 在采样之后检查 token id。如果 token id 越界，`Req` 会
把它替换成 stop token 或 EOS，并以
`FINISH_MATCHED_STR(matched="NaN happened")` 结束（`req.py:1308-1322`）。这是"坏
token 不要流到 detokenizer"的最后一道防线。

**detokenizer state 容量。** 默认 65536；超过时淘汰最老的 state。久未输出的请求
可能被淘汰，之后收到输出会打 warning 并丢掉这一帧文本（`detokenizer_manager.py:289-296`）。

**TP 不同步。** 正常路径所有 TP rank 的 logits 应相同；若 sampling kernel 非确定性，
token id 可能不同。`_sync_token_ids_across_tp` 用 MIN all-reduce 强制一致；grammar
请求总是开。关掉后若出现各 rank 输出长度/内容不一致、KV 长度漂移，再打开
`SGLANG_SYNC_TOKEN_IDS_ACROSS_TP`。

**grammar + overlap 的时序。** `facts.grammar` 会让 `TpModelWorker` 延迟采样，等上
一步 token 被 grammar accept 后再跑 mask（`grammar_mask.py:8-12`、`tp_worker.py:368-380`）；
否则 mask 会基于旧状态放行已 accept 的 token。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/sampling/sampling_pipeline.py` | 511 行 | stage 顺序；decode 与 verify 两个入口 |
| `python/sglang/srt/sampling/sampling_batch_info.py` | 258 行 | `SamplingBatchInfo`、`SamplingFacts` |
| `python/sglang/srt/sampling/sampling_params.py` | 515 行 | 参数定义、normalize、verify |
| `python/sglang/srt/sampling/penalties.py` | 644 行 | penalty 计数表、apply、verify 版 |
| `python/sglang/srt/sampling/logit_bias.py` | 170 行 | bias 的存储、gather、apply |
| `python/sglang/srt/sampling/grammar_mask.py` | 220 行 | bitmask 构建、apply、draft tree |
| `python/sglang/srt/layers/sampler.py` | 1059 行 | softmax、截断、抽样、logprobs、TP 同步 |
| `python/sglang/srt/layers/logprob_processor.py` | 1143 行 | top-k / token-ids / sampled logprobs |
| `python/sglang/srt/managers/incremental_detokenize.py` | 294 行 | `DetokenizeHeader` / `DetokenizeState` |
| `python/sglang/srt/managers/detokenizer_manager.py` | 510 行 | 增量解码、stop trim、`BatchStrOutput` |
| `python/sglang/srt/managers/req.py` | 1600+ 行 | stop 判定、`finished_len`、cap |
| `python/sglang/srt/managers/scheduler_components/output_streamer.py` | 700+ 行 | `stream_interval`、攒批、stop prefix |

## 常见误读

**误读 1：`Sampler.forward` 里先做 temperature，再做 penalty。**
实际是 penalty → grammar → logit_bias → … → `Sampler`，temperature 在 `Sampler`
内部、softmax 之前。顺序反了会改变 repetition penalty 的语义（见 5.1）。

**误读 2：top-p 之后 logprobs 会重新归一化。**
不会。`logprobs = log(probs)` 用的是截断前的 `probs`；top-p 只改"谁能被抽到"。

**误读 3：`stream_interval=1` 就是每个 token 一帧。**
一个调度步可能产出多个 token，detokenizer 也可能因为半个 UTF-8 字节或 stop prefix
把一帧扣成空串。`stream_interval` 控制的是至少攒几个未发 token。

**误读 4：stop string 的判定在 detokenizer。**
判定在 scheduler 的 `Req.update_finish_state`；detokenizer 只按
`finished_reason["matched"]` 做 trim。

## 自测

1. 写出 `SamplingPipeline` 的 stage 顺序，并指出 temperature 在哪一步。
2. `top_k=-1` 和 `temperature=0` 分别被改写成什么？为什么要改写？
3. `logprobs=3` 的 top-3 从哪个分布取？top-p 截断会不会影响它们？
4. 半个 UTF-8 字节到达 detokenizer 时，`read_offset` / `sent_offset` 各发生什么？
5. stop string、stop token、`max_new_tokens` 的优先级？为什么 stop string 优先于
   stop token？
6. 为什么 grammar 请求强制做 TP token 同步，而普通请求默认不同步？

<details>
<summary>答案</summary>

1. penalty → grammar mask → logit_bias → watermark → custom → sanitize →
   sampler（temperature/softmax → top-p/top-k/min-p → 抽样）。temperature 在
   `Sampler.forward` 里，位于所有 stage 之后。
2. `top_k=-1` → `TOP_K_ALL=1<<30`；`0<=temperature<1e-6` → `temperature=1,
   top_k=1`。改写让下游只处理一种"不截断"表示，避免 kernel 分支。
3. 从 `softmax(logits/temperature)` 的**未截断**分布取；top-p 只影响采样，不影响
   这 3 个 logprob 的归一化。
4. `read_offset` 和 `surr_offset` 都不推进；`sent_offset` 推进到
   `decoded_text_len + len(printable)`，即"已发但未提交"。下一帧重新 decode 更长的
   `decode_ids`。
5. 非法 token → stop string/regex → stop token/EOS → `max_new_tokens` → grammar
   terminated。stop string 优先是因为 spec 一步接受多个 token 时，只按最后一个
   token trim 会把 stop string 前半段留在输出里。
6. grammar 的 mask 依赖上一步 token 被 grammar accept 之后的状态；如果 TP 各 rank
   选了不同 token，各 rank 的 grammar 会推进到不同状态，下一步 mask 就不一致。
   普通请求没有这个跨 step 的 host 状态，默认省掉这次 all-reduce。

</details>

## 延伸阅读

- `python/sglang/srt/sampling/sampling_pipeline.py` 的模块 docstring：decode 与
  verify 共用 stage 顺序的设计说明。
- `python/sglang/srt/layers/sampler.py` 的 `top_k_top_p_min_p_sampling_from_probs_torch`：
  纯 PyTorch 参考实现，适合对照 kernel 语义。
- [第 16 章 约束解码与输出解析](../16-constrained-decoding/README.md)：draft tree mask。
