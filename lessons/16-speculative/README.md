# 第 16 章：投机解码

普通 decode 一步只推进一个 token，每步却要完整读一遍目标模型的权重。投机
解码（speculative decoding）把"读一遍权重"的摊销单位从 1 个 token 拉到
若干 token：先让一个便宜的草稿来源猜 k 个 token，再让目标模型一次 forward
验证这 k 个 token，最后只提交被接受的前缀，外加一个由目标模型自己采出的
bonus token。

SGLang 的 `srt/speculative/` 有 79 个 `.py`（含子目录）、约 2.9 万行，名字随
实现演进而变：没有 `eagle_worker.py`，只有 `eagle_worker_v2.py`；没有
`draft_model_worker.py`，草稿模型的通用装配在 `draft_worker_common.py`，
而"独立 draft 模型"这一算法叫 `STANDALONE`，worker 是
`standalone_worker_v2.py`。本章按源码实际名字讲，不按历史叫法讲。

这一章要回答：一次投机 step 的 token 与 KV 账本到底怎么记；草稿的 k 个
token 在验证失败后去了哪里；接受率、草稿长度与加速比之间的数量关系；EAGLE、
独立草稿模型、n-gram、DFlash 各自从哪产生草稿；以及自适应参数凭什么调 k。

## 本课定位

### 你将学会

- 用接受率 α、草稿长度 k、草稿代价 c 写出投机解码的期望产出与加速比公式，
  并对给定参数算出数值。
- 说出 `SpeculativeAlgorithm` 的取值与 `create_worker()` 的分派关系，指出
  EAGLE / STANDALONE / NGRAM / DFLASH 的草稿来源各是什么。
- 完整复述一次 step 的 token/KV 账本：草稿 k 个、接受 m 个（含 1 个 bonus）、
  拒绝部分的 KV 槽如何被下一轮覆写。
- 读懂 `adaptive_spec_params.py` 的 EMA 与阈值逻辑，说明它何时把 k 调大或
  调小。
- 指出 `ForwardMode.TARGET_VERIFY`、`ScheduleBatch.spec_info`、
  `GenerationBatchResult.next_draft_input` 在调度器与 worker 之间的传递顺序。
- 说明为什么贪心验证、target-only 树采样、拒绝采样都能保持目标分布，以及
  后两者在实现上的取舍。

### 前置知识

- [第 7 章 调度器](../07-scheduler/README.md)：`ScheduleBatch` 与
  `prepare_for_decode()`。
- [第 10 章 KV cache 与内存池](../10-kv-memory-pool/README.md)：
  `token_to_kv_pool_allocator` 与 `req_to_token`。
- [第 11 章 ModelRunner](../11-model-runner/README.md)：`ForwardBatch` 与
  `ForwardMode`。
- [第 13 章 采样与输出](../13-sampling/README.md)：温度、top-k/top-p 与
  logits 处理。

### 本章不深入

- EAGLE 草稿头的训练方法与树结构搜索：本章只讲推理侧怎么用。
- CUDA Graph 捕获细节：见 [第 11 章](../11-model-runner/README.md)。
- KV 池的页式分配器实现：见 [第 10 章](../10-kv-memory-pool/README.md)。
- 分离式部署下的投机传输：留给第 19 章，本章不展开。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 草稿 / 目标 | draft / target | 猜 token 的便宜模型与做验证的正式模型 | `python/sglang/srt/speculative/spec_info.py:31-47` |
| 草稿步数 | `speculative_num_steps` | 草稿模型自回归几步 | `python/sglang/srt/speculative/eagle_worker_v2.py:941` |
| 草稿宽度 | `speculative_num_draft_tokens` | 一次 verify 最多验证多少个草稿 token | `python/sglang/srt/arg_groups/speculative_hook.py:1558-1569` |
| 树宽度 | `speculative_eagle_topk` | 草稿每步保留几个分支 | `python/sglang/srt/speculative/eagle_worker_v2.py:1022` |
| 验证 | verify | 目标模型对草稿树做一次 forward | `python/sglang/srt/model_executor/forward_mode.py:31-34` |
| 接受长度 | `accept_lens` | 每个请求接受的总 token 数，含 bonus | `python/sglang/srt/speculative/spec_utils.py:1042` |
| 接受的草稿数 | `num_correct_drafts` | 不含 bonus，等于 `accept_lens - 1` | `python/sglang/srt/speculative/eagle_worker_v2.py:1431` |
| bonus token | bonus token | 最后一个被接受位置之后目标模型多采的一个 token | `python/sglang/srt/speculative/eagle_worker_common.py:884-895` |
| 草稿扩展 | draft extend | 用接受后的 token 补齐草稿模型 KV | `python/sglang/srt/speculative/eagle_worker_v2.py:1813-1820` |
| 拒绝采样 | rejection sampling | 以 min(1,p/q) 接受、否则从残差重采样 | `python/sglang/srt/speculative/eagle_utils.py:1063-1080` |
| target-only 采样 | target-only sampling | 只按目标分布采样，草稿 token 等于样本才接受 | `python/sglang/srt/speculative/eagle_utils.py:1064-1067` |
| 自适应步数 | adaptive steps | 按观察到的接受长度在线调整 k | `python/sglang/srt/speculative/adaptive_spec_params.py:145-155` |
| n-gram 语料 | n-gram corpus | 用请求上下文在 trie 里查后继，代替草稿模型 | `python/sglang/srt/speculative/ngram_worker.py:235` |
| 预分配游标 | `kv_committed_len` | 已提交的 KV 长度，投机步只推进它 | `python/sglang/srt/managers/req.py:142` |

## 一、模块总览：它在系统里的位置

投机解码把 worker 拆成两层：目标 worker 仍然是原来的 `TpModelWorker`，
草稿侧则是一个 `BaseSpecWorker`（EAGLE/STANDALONE/DFLASH/NGRAM）或一个独立的
`TpModelWorker`（STANDALONE 内部持有）。Scheduler 只认识一个
`self.model_worker`：没有投机时是 `tp_worker`，有投机时是
`self.draft_worker`（`python/sglang/srt/managers/scheduler.py:1313-1318`）。
因此 `run_batch` 里那句 `self.model_worker.forward_batch_generation(batch)`
在两种模式下是同一个调用点，差别全在 worker 内部。

图 16-1 是一次完整 step 的数据流：调度器把 decode batch 交给 spec worker，
worker 先申请 k 个草稿 KV 槽、跑草稿、把草稿树交给目标模型验证、采样接受
前缀、提交账本、再用接受后的 token 补齐草稿 KV，最后把结果还给调度器。

![图 16-1 一次投机 step 的完整数据流](img/fig-1-flow.svg)

图 16-1 一次投机 step：draft → verify → accept/reject → 回滚/续写。

`SpeculativeAlgorithm` 是算法枚举，也是 worker 工厂。它的取值与实现文件如下
（`python/sglang/srt/speculative/spec_info.py:38-47`、`python/sglang/srt/speculative/spec_info.py:330-398`）：

| 取值 | worker 类 | 草稿来源 | 备注 |
|---|---|---|---|
| `EAGLE` / `EAGLE3` | `EAGLEWorkerV2` | 目标 hidden states + 草稿头，多步自回归 | 复用 target 的 embedding / lm_head |
| `STANDALONE` | `StandaloneWorkerV2` | 独立草稿模型（自己的权重） | 不共享 embedding / lm_head |
| `NGRAM` | `NGRAMWorker` | 请求上下文在 n-gram trie 里查后继 | 无草稿模型、无草稿 KV |
| `DFLASH` | `DFlashWorkerV2` | 一次 forward 出 block hidden → 逐位置候选 → 沿 lattice 选一条链 | 线性验证，`topk=1` |
| `DSPARK` / `DFLY` / `UNO` | 各自 `*_worker_v2` | 变体 | 本章只在边界处提及 |
| `FROZEN_KV_MTP` | `FrozenKVMTPWorkerV2` | 冻结的 MTP 层 | EAGLE 家族 |
| `NONE` | 无 | 普通 decode | 默认 |

插件还可以通过 `SpeculativeAlgorithm.register(...)` 注册自定义算法，返回的
`CustomSpecAlgo` 与枚举值共享 `is_*()` / `create_worker()` 接口
（`python/sglang/srt/speculative/spec_info.py:67-91`）。因此调度器里那些
`if spec_algorithm.is_eagle():` 不需要区分"内建枚举"还是"插件对象"。

这个模块负责：草稿产生、验证、接受/拒绝、账本提交、草稿 KV 维护。它不负责：
目标模型本身的 forward（第 11 章）、KV 页的物理分配（第 10 章）、调度策略
（第 7 章）。换言之，投机解码是夹在"调度"与"模型执行"之间的一层协议。

## 二、关键数据结构

### 2.1 `SpecInputType` 与 verify input

`spec_info.py` 用 `SpecInputType` 区分不同算法的 draft/verify 输入
（`python/sglang/srt/speculative/spec_info.py:406-423`）。真正跨 worker 传递的
是具体 dataclass：

| 类型 | 关键字段 | 谁产生 | 谁消费 |
|---|---|---|---|
| `EagleDraftInput` | `topk_p`、`topk_index`、`hidden_states`、`bonus_tokens` | 上一轮 verify / draft_extend | 本轮 `draft()` |
| `EagleVerifyInput` | `draft_token`、`retrieve_index`、`retrieve_next_token`、`retrieve_next_sibling`、`draft_token_num` | `build_eagle_verify_input()` | 目标模型 verify |
| `NgramVerifyInput` | `draft_token`、`custom_mask`、`positions`、`draft_token_num` | `NGRAMWorker` | 目标模型 verify |
| `DFlashVerifyInput` | `draft_token`、`positions`、`draft_token_num`、`topk=1` | DFlash draft | 目标模型 verify |

`EagleVerifyInput` 里的三个 `retrieve_*` 张量是树的紧凑表示：每个节点的父、
下一个兄弟、以及按层展开后的索引。目标模型一次 forward 处理
`bs * draft_token_num` 个 token，attention mask 由这棵树决定；采样时再用
同一组索引在树上回溯接受路径。

### 2.2 `ScheduleBatch` 里的投机字段

| 字段 | 类型 | 含义 | 写入点 |
|---|---|---|---|
| `spec_algorithm` | `SpeculativeAlgorithm` | 本 batch 使用的算法 | `ScheduleBatch.init_new()` |
| `spec_info` | `Optional[SpecInput]` | 当前轮的草稿输入或验证输入 | 每轮 decode 前由 worker/scheduler 设置 |
| `forward_mode` | `ForwardMode` | `DECODE` / `TARGET_VERIFY` / `DRAFT_EXTEND_V2` | `prepare_for_decode()` 或 worker |
| `seq_lens` | `Tensor` | 已提交的序列长度（不含草稿） | 调度器；verify 后由 `new_seq_lens` 覆盖 |

`spec_algorithm` 在 `ScheduleBatch` 的 dataclass 字段里
（`python/sglang/srt/managers/schedule_batch.py:550`），`spec_info` 在
`python/sglang/srt/managers/schedule_batch.py:604`。二者一起决定 worker 走哪条路径。注意 `spec_info` 不是"可选装饰"：
EAGLE 的 decode 第一步如果它是 `None`，worker 会现场造一个 idle 输入
（`python/sglang/srt/speculative/eagle_worker_v2.py:1762-1774`）。

### 2.3 `GenerationBatchResult` 的投机字段

| 字段 | 含义 |
|---|---|
| `next_token_ids` | 本步输出的 token（长度 `bs * max_accept`，按 stride 切） |
| `accept_lens` | 每个请求接受的总 token 数，含 bonus |
| `accept_index` | 每个请求在验证树中的接受节点索引 |
| `new_seq_lens` | `batch.seq_lens + accept_lens`，下一步的已提交长度 |
| `next_draft_input` | 下一轮草稿的种子（`bonus_tokens` 等） |
| `speculative_num_draft_tokens` | 本轮验证宽度 |

这些字段由 `run_eagle_verify()` 组装
（`python/sglang/srt/speculative/eagle_worker_common.py:928-942`），scheduler
在 `run_batch` 之后把它们写回 batch / Req。

### 2.4 `ForwardMode`：verify 是一个独立的模式

`python/sglang/srt/model_executor/forward_mode.py:20-53`：

```python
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
    # …
    def is_extend(self, include_draft_extend_v2: bool = False):
        return (
            self == ForwardMode.EXTEND
            or self == ForwardMode.MIXED
            or (include_draft_extend_v2 and self == ForwardMode.DRAFT_EXTEND_V2)
            or self == ForwardMode.TARGET_VERIFY
            or self == ForwardMode.DLLM_EXTEND
        )
```

关键点：`TARGET_VERIFY` 被归入 `is_extend()`。验证在**形状上**相当于一次
定长 prefill（batch 固定 k 行）：每个 token 都要写 KV、都要算 attention；
但 attention mask 是树的祖先关系，不是因果掩码。因此它复用 extend 的 kernel
与 CUDA Graph 形状，而不是 decode 的逐 token kernel。`is_cuda_graph()` 也把
`TARGET_VERIFY` 算在内（`python/sglang/srt/model_executor/forward_mode.py:92-98`），所以验证批可以整图 replay。

### 2.5 `ReqKvInfo`：两个长度游标

`python/sglang/srt/managers/req.py:136-143` 定义：

```python
# The request's own KV is [cache_protected_len, kv_allocated_len). Only the
# methods below write the lengths.
cache_protected_len: int = 0  # Tree cache owns [0, here) (matched or inserted)
# This request already inserted [0, here) into the tree; later inserts count
# a hit only on the nodes past it, so a request counts each node once.
cache_inserted_len: int = 0
kv_committed_len: int = 0  # KV content committed up to here, <= kv_allocated_len
kv_allocated_len: int = 0
```

不变量是 `kv_committed_len <= kv_allocated_len <= row_width`。投机步的分配只
抬高 `kv_allocated_len`，不提交（`allocate_spec_decode()` 的注释明写
"commits nothing"，`python/sglang/srt/managers/req.py:228-232`）；验证后用 `commit_decode(num_accept_tokens)`
把 `kv_committed_len` 推进 m（`python/sglang/srt/managers/req.py:242-245`）。这两个游标的差就是"已占但未提交"
的草稿槽，下一轮会被覆写。

## 三、主流程逐步拆解

### 3.1 第一步：调度器准备 decode，先分配 k 个槽

`ScheduleBatch.prepare_for_decode()` 在投机模式下不再走普通 decode 的
"分配 1 个槽"，而是交给 `spec_prepare_for_decode()`
（`python/sglang/srt/managers/schedule_batch.py:1702-1710`）。
`spec_prepare_for_decode()` 按算法分派（`python/sglang/srt/speculative/spec_utils.py:1246-1270`）：

```python
def spec_prepare_for_decode(batch: ScheduleBatch) -> None:
    """eagle/ngram share a stateless free function; dflash keeps stateful
    prep on its draft input -- the dispatcher routes.
    """
    if (
        get_exec().mamba.enable_mamba_extra_buffer_lazy
        and batch.token_to_kv_pool_allocator.state.tracks_decode_state
    ):
        # Scheduler phase (outside forward isolation).
        batch.mamba_lazy_spec_prepare(
            mamba_track_grid(batch.tree_cache.page_size),
            max_speculative_num_draft_tokens(),
        )
    if batch.spec_algorithm.uses_block_verify():
        batch.spec_info.prepare_for_decode(batch)
    elif batch.spec_algorithm.is_uno():
        from sglang.srt.speculative.uno_info import UnoDraftInput

        if not isinstance(batch.spec_info, UnoDraftInput):
            raise RuntimeError("UNO decode preparation requires UnoDraftInput")
        batch.spec_info.prepare_for_decode(batch)
    else:
        from sglang.srt.speculative.eagle_utils import eagle_prepare_for_decode

        eagle_prepare_for_decode(batch)
```

EAGLE 家族走 `eagle_prepare_for_decode()`，它按 `get_decode_ahead()` 预留
"提交游标 + 一步写入 + 页对齐"的空间，再调用
`alloc_for_spec_decode()`（`python/sglang/srt/speculative/eagle_utils.py:1319-1359`）。
`get_decode_ahead()` 对投机模式返回 `2 * write_len`——双缓冲，因为 overlap
模式下上一轮的提交可能还没落到 `kv_committed_len`
（`python/sglang/srt/mem_cache/allocation_sizing.py:31-64`）。

`alloc_for_spec_decode()` 做两件事：分配物理槽并写 `req_to_token` 行，然后
`req.kv.allocate_spec_decode(nxt_kv_len)`（`python/sglang/srt/mem_cache/allocation.py:854-920`）。
这一步发生在 scheduler 线程、`forward_batch_generation()` 之前，属于
`prepare_for_decode()` 的一部分；它不产生任何"接受"语义，只是把 k 个位置
占住，防止别的请求复用。

### 3.2 第二步：worker 内部的 draft → verify → draft_extend

Scheduler 的 `run_batch` 调用 `self.model_worker.forward_batch_generation(batch)`；
投机模式下 `model_worker` 就是 spec worker。EAGLE 的实现把三个子阶段串在
一个方法里（`python/sglang/srt/speculative/eagle_worker_v2.py:1781-1822`，
省略 PP / DP 分支）：

```python
if batch.spec_info is not None and batch.spec_info.is_verify_input():
    # PP+spec: the scheduler pre-built this round's verify input
    # from relayed per-req chains -- it must match what earlier
    # stages already ran, so do not re-draft here.
    verify_input = batch.spec_info
elif self.speculative_num_steps == 0:
    # Drafting disabled (high batch size). _draft_extend below still
    # runs, keeping draft KV warm for when the batch shrinks.
    verify_input = self._build_trivial_verify_input(batch)
else:
    with (
        draft_tp_context(self.draft_worker.parallel_layout),
        speculative_moe_backend_context(),
        speculative_moe_a2a_backend_context(),
        spec_stage_span("draft"),
    ):
        verify_input: EagleVerifyInput = self.draft_worker.draft(batch)
assert verify_input.is_verify_input()
batch.spec_info = verify_input
batch_output = self.verify(
    batch,
    pp_proxy_tensors=pp_proxy_tensors,
    grammar_barrier=grammar_barrier,
)
# Publish before draft_extend so the fence is at verify-end.
if on_publish is not None:
    on_publish(batch_output.new_seq_lens)
if (
    self.speculative_num_steps == 0
    and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()
):
    self._stub_skipped_draft_extend(batch, batch_output)
else:
    with (
        draft_tp_context(self.draft_worker.parallel_layout),
        speculative_moe_backend_context(),
        speculative_moe_a2a_backend_context(),
        spec_stage_span("draft_extend"),
    ):
        self.draft_worker._draft_extend_for_decode(
            batch, batch_output, iteration_ids=verify_input.iteration_ids
        )
```

三段的职责：`draft()` 产出验证输入；`verify()` 跑目标模型并采样出接受前缀；
`_draft_extend_for_decode()` 用接受后的 token 跑草稿模型，把草稿 KV 追平到
目标 KV。`on_publish` 在 verify 之后、draft_extend 之前触发，这是 overlap
调度能重叠的关键：`new_seq_lens` 一旦可用，调度器就能准备下一批，而
draft_extend 还在算（`python/sglang/srt/managers/scheduler.py:5618-5636`）。

### 3.3 第三步：草稿怎么产生（EAGLE）

`draft()` 先调 `prepare_for_draft()` 组装 `ForwardBatch`，再走 `draft_forward()`。
后者是一个 `for i in range(self.speculative_num_steps)` 的循环：每步把上一步
选出的 top-k token 喂给草稿模型，取 logits 的 top-k 作为下一步分支
（`python/sglang/srt/speculative/eagle_worker_v2.py:941-1035`，省略
rejection-sampling 的 `sample_draft_proposal` 分支）：

```python
for i in range(self.speculative_num_steps):
    if draft_tokens_topk1 is not None:
        input_ids = topk_index.flatten()
    else:
        input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
            i, topk_p, topk_index, hidden_states, scores, self.topk
        )
        score_list.append(tree_info[0])
        token_list.append(tree_info[1])
        parents_list.append(tree_info[2])

    if i == self.speculative_num_steps - 1:
        break

    forward_batch.input_ids = input_ids
    forward_batch.out_cache_loc = out_cache_loc[i]
    spec_info.hidden_states = hidden_states

    # …（forward_context / canary 上下文）
    logits_output = self.draft_runner.forward(
        forward_batch
    ).logits_output
    # …（NaN / Inf 检查）
    if needs_draft_probs:
        # …（sample_draft_proposal 采样分支略）
    elif self.topk == 1:
        # …（链式 top-1 分支略）
    else:
        probs = renorm_draft_probs(
            logits_output.next_token_logits,
            forward_batch.sampling_info,
            needs_draft_probs,
        )
        topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
        forward_batch.positions.add_(1)
    # …（mrope / OOB / hot_token 映射）
    hidden_states = logits_output.hidden_states
```

产出不是一条链，而是一棵树：`topk > 1` 时每步保留 `topk` 个分支，
`select_top_k_tokens` 把父节点、分数、token 分别追加到 `parents_list` /
`score_list` / `token_list`，最后由 `organize_draft_results()` 压成
`parent_list`、`top_scores_index`、`draft_tokens`。树的总节点数受
`speculative_num_draft_tokens` 限制，而不是 `steps * topk` 无界增长。

`python/sglang/srt/speculative/eagle_utils.py:254-283`（省略 OOB 检查与
parent_list 拼接）：

```python
def organize_draft_results(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
):
    # b, n, topk; n = 1 + (num_steps-1) * topk
    score_list = torch.cat(score_list, dim=1).flatten(1)
    # b, (topk + (num_steps-1) * topk)
    ss_token_list = torch.cat(token_list, dim=1)
    top_scores = torch.topk(score_list, num_draft_token - 1, dim=-1)
    top_scores_index = top_scores.indices
    top_scores_index = torch.sort(top_scores_index).values
    draft_tokens = torch.gather(ss_token_list, index=top_scores_index, dim=1)
```

默认 `(steps=5, topk=4, draft_tokens=8)` 时，候选数是
`1 + (5-1)*4 = 17`，`topk(score, 8-1)` 只保留分数最高的 7 个草稿节点，
加上 1 个 bonus 正好 8 行验证。`topk` 只决定"候选有几个"，最终树宽由
`draft_tokens` 的预算裁剪；所以 `steps*topk=20` 与 `k=8` 并不矛盾。

EAGLE 的草稿模型不是从零训练的小模型：它复用目标模型的 embedding 与
lm_head（`python/sglang/srt/speculative/eagle_worker_v2.py:414-429`、
`python/sglang/srt/speculative/eagle_worker_v2.py:459-467` 的 `resolve_draft_embed_and_head`），只多一个/几个 MTP 层。
这也是它比"独立草稿模型"省显存的原因。

### 3.4 第四步：目标模型验证

验证复用普通 worker 的 `forward_batch_generation()`，只是显式传
`is_verify=True`，并把 `batch=None`（因为 `ForwardBatch` 已经由
`eagle_prepare_for_verify()` 组装好）。

`python/sglang/srt/speculative/eagle_worker_common.py:754-768`：

```python
# Run target verify batch in the main compute stream (GPU compute).
# Metadata init is skipped iff cuda-graph already ran load_batch —
# eagle_prepare_for_verify marked the batch in exactly that case; the
# non-cuda-graph path stays unmarked and gets forward_extend's init
# (post-pad).
forward_batch_output = target_worker.forward_batch_generation(
    batch=None,
    forward_batch=verify_forward_batch,
    is_verify=True,
    pp_proxy_tensors=pp_proxy_tensors,
)
logits_output = forward_batch_output.logits_output

kvcache = token_to_kv_pool_allocator.get_kvcache()
clears_c128 = isinstance(kvcache, DeepSeekV4TokenToKVPool)
```

验证的输出是 `bs * draft_token_num` 行 logits：每个草稿节点一行，因为树里
每个节点都要用"它自己的前缀"预测下一个 token。目标模型一次 forward 就把
所有分支的 logits 都算出来，这是投机解码相对"逐条验证"的算力优势来源。

### 3.5 第五步：接受 / 拒绝

采样分为三条路：全贪心、target-only 树采样、拒绝采样。贪心路径直接对每行
logits 取 argmax，再交给 `verify_tree_greedy_func` 沿树回溯。

`python/sglang/srt/speculative/eagle_utils.py:1061-1104` 是非贪心路径：

```python
# …（全贪心 / vocab_shard / sparse 三个分支略）
else:
    if use_rejection_sampling:
        sampling_fn = chain_speculative_sampling_triton
        if get_spec().speculative_use_block_verification:
            sampling_fn = partial(sampling_fn, block_verification=True)
    else:
        sampling_fn = tree_speculative_sampling_target_only

    target_probs = sampling_softmax(
        next_token_logits,
        temperatures=sampling_info.temperatures,
        rows_per_request=verify_input.draft_token_num,
    )  # (bs * num_draft_tokens, vocab_size)
    maybe_detect_nan(target_probs, "v2 verify: target_probs after softmax")
    target_probs = _apply_joint_top_k_top_p(
        target_probs,
        sampling_info,
        verify_input.draft_token_num,
        top_k_renorm_prob,
        top_p_renorm_prob,
    )
    # …（min_p 重归一）
    target_probs = target_probs.reshape(bs, verify_input.draft_token_num, -1)
    draft_probs = (
        verify_input.draft_probs
        if use_rejection_sampling
        else torch.zeros_like(target_probs)
    )
    # Defense-in-depth behind the spec_hook startup allowlist: validate
    # the actual kernel inputs before the Triton kernel.
    if use_rejection_sampling and (
        draft_probs is None or draft_probs.shape[-1] != target_probs.shape[-1]
    ):
        raise ValueError(
            "Rejection sampling requires a target-vocab draft proposal "
            "distribution; the current speculative algorithm/draft worker "
            "does not produce one (draft_probs missing or vocab-mismatched)."
        )
```

两条路的输入差异是决定性的：`target_only` 不需要 `draft_probs`（置零只是
占位），所以它能配合 `topk > 1` 的树；`rejection_sampling` 需要草稿在**目标
词表**上的完整分布，所以只支持 `topk == 1` 的链。启动参数里对此有硬校验
（`python/sglang/srt/arg_groups/speculative_hook.py:1513-1556`）：只允许
EAGLE/EAGLE3，要求 `speculative_eagle_topk == 1`，且不能同时设置
`--speculative-accept-threshold-*`。

### 3.6 第六步：算出新序列长度与 bonus token

验证结束后，`run_eagle_verify()` 先算 `new_seq_lens`，再算 bonus；真正写回 Req
在下一步由调度器完成。

`python/sglang/srt/speculative/eagle_worker_common.py:855-872`：

```python
# …（fused_commit_outputs 且 topk == 1 的分支略）
elif fused_commit_outputs:
    new_seq_lens, bonus_tokens = prepare_verify_commit_outputs(
        predict, accept_index, accept_lens, batch.seq_lens
    )
else:
    new_seq_lens = batch.seq_lens + accept_lens
if batch.hisparse_coordinator is not None:
    batch.hisparse_coordinator.commit_spec_accept_tokens(
        batch=batch,
        accept_indices=accept_index,
    )
if clears_c128 and not batch.forward_mode.is_idle():
    kvcache.clear_unaccepted_c128_draft_states(
        batch.req_pool_indices,
        batch.seq_lens,
        accept_lens,
        num_draft_tokens,
    )
```

记 `m := accept_lens`。它**已经包含 bonus**（文件里多次注明
"`accept_lens` already includes the bonus token"，
`python/sglang/srt/speculative/spec_utils.py:1042`），即
`m = num_correct_drafts + 1`；所以 `new_seq_lens = seq_lens + m` 一行就把
"接受 m 个（含 1 个 bonus）"写进了序列长度。`bonus_tokens` 则是从
`predict[accept_index]` 里按每个请求的接受末端取出的
那一个 token，作为下一轮 draft 的输入（`eagle_worker_common.py:884-895`）。
如果走的是 topk>1 的树，`_finalize_accept_tree_path()` 还会把接受路径压到
每个请求块的前部，方便下一步按链读取（`python/sglang/srt/speculative/eagle_worker_common.py:899-912`）。

### 3.7 第七步：调度器提交，Req 的两个游标分开走

worker 返回后，scheduler 的 `batch_result_processor` 才把接受结果落到 Req：

`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1017-1034`：

```python
predict_tokens = []
for i, req in enumerate(batch.reqs):
    accept_tokens = next_token_ids[i * stride : i * stride + accept_lens[i]]

    if not still_in_batch_rows[i]:
        # Nothing to settle: no worker pre-claims the bonus, so
        # kv_committed_len already holds the committed prefix.
        pass
    else:
        if req.grammar is not None:
            # FSM already advanced + truncated by advance_grammar_fsm; reuse
            # the retained (grammar-legal) run instead of advancing again.
            accept_tokens = result.grammar_retained_tokens[i]

        # Commit the full accepted run (drafts + bonus).
        num_accept_tokens = len(accept_tokens)
        req.kv.commit_decode(num_accept_tokens)
        req.spec_verify_ct += 1
```

`commit_decode(m)` 只推进 `kv_committed_len`；`kv_allocated_len` 保持在
前面预分配的更大值。于是"拒绝的 KV 槽"并不需要一次 `free`：它们从未被提交，
下一轮 `alloc_for_spec_decode()` 从 `kv_committed_len + ahead` 重新算目标，
同一批物理槽会被覆写。页式分配下，整页可能一直保留到下一轮，这部分内存
开销由 `get_decode_ahead()` 的上界兜住。

### 3.8 第八步：草稿 KV 的续写（draft extend）

目标模型的 KV 只对"接受路径"有效，草稿模型的 KV 必须跟着更新，否则下一轮
草稿会基于过期上下文。`_draft_extend_for_decode()` 用
`accept_lens` 与 `next_token_ids` 构造 `EagleDraftExtendInput`，跑一次
`DRAFT_EXTEND_V2` forward（`python/sglang/srt/speculative/eagle_worker_v2.py:1389-1480`）。

这一步的 token 账本与 verify 不同：它处理的是**已接受**的
`num_accept_tokens` 个 token，输出下一轮草稿的 `topk_p` / `topk_index` /
`hidden_states`。所以一次投机 step 的完整 token 账本是：

| 阶段 | 处理的 token 数 | 写 KV? | 产出 |
|---|---|---|---|
| draft | 最多 `steps * topk` 个草稿节点 | 写草稿 KV | 草稿树 |
| verify | `k = num_draft_tokens` 个节点 | 写目标 KV（全部 k 行） | k 行 logits |
| accept | 每请求 m = `accept_lens`（含 1 个 bonus） | — | m 个 token = m-1 个草稿 + 1 bonus |
| draft extend | 每请求 m（含 bonus） | 写草稿 KV | 下一轮种子 |
| commit | 每请求 m（含 bonus） | 只推进 `kv_committed_len` | 序列长度 +m |

"目标 KV 写了 k 行，但只提交 m 行"是这套账本的核心：未提交的行还在池子里，
但逻辑上不属于该请求，下一轮同位置会写新值。取 k=8、m=3 时，槽位账本是：
`[L, L+3)` 已提交，`[L+3, L+8)` 已写但未提交；`kv_allocated_len` 仍停在
`L+8`，下一轮从 `L+3` 起写入并覆写这 5 个槽。图 16-2 画出了树上的接受路径与被拒绝的分支。

![图 16-2 草稿树与接受路径](img/fig-2-tree.svg)

图 16-2 EAGLE 草稿树与接受路径（topk=2，2 步，k=4，m=3）。

## 四、实现细节与设计取舍

### 4.1 收益模型：α、k 与加速比

设每个草稿位置的**条件接受率**为 α（第 i 个草稿被接受，前提是前 i-1 个已
接受）。那么第 i 个草稿被接受的概率是 `α^i`，接受的草稿数
`D ∈ {0..k}` 的期望是：

```
E[D] = Σ_{i=1..k} α^i = α (1 - α^k) / (1 - α)
```

目标模型在最后一个被接受位置之后一定还能多产出一个 bonus token（拒绝时
也一样）。bonus 不是草稿：它由目标模型自己 argmax 或按目标分布采样得到，
因此不引入偏差，只影响账本里的 +1。每步吐出的 token 数是：

```
T(k, α) = E[D] + 1 = (1 - α^(k+1)) / (1 - α)
```

若一次草稿 step 的成本是目标模型一次 forward 的 c 倍（c 通常远小于 1，因为
草稿模型小），一次投机 step 的成本约为 `1 + c·k`，相对普通 decode 的加速比：

```
S(k, α, c) = T(k, α) / (1 + c·k)
```

算例：α=0.8、c=0.1。

| k | T(k, α) | 成本 1+0.1k | S |
|---|---|---|---|
| 1 | (1-0.64)/0.2 = 1.80 | 1.1 | 1.64 |
| 3 | (1-0.4096)/0.2 = 2.95 | 1.3 | 2.27 |
| 4 | (1-0.32768)/0.2 = 3.36 | 1.4 | 2.40 |
| 6 | (1-0.2097)/0.2 = 3.95 | 1.6 | 2.47 |
| 9 | (1-0.1342)/0.2 = 4.33 | 1.8 | 2.41 |

在 α=0.8、c=0.1 时 k≈6 附近最优，约 2.47×；k 再大，多出的草稿大多被拒绝，
成本却线性增长。若 c 升到 0.2（草稿模型更大或草稿步数更多），同样 α=0.8：
k=2 时 `(1-0.512)/0.2=2.44`、成本 1.4、S=1.74；k=4 时 3.36/1.8=1.87；
k=6 时 3.95/2.2=1.80，最优 k 降到 4 附近。**α 越高、c 越低，最优 k 越大**，
这就是自适应参数要在线跟踪实际接受水平的原因。

这套模型是近似：它没算验证 k 个 token 的 attention 成本高于 1 个 token、
也没算树的分支让 k 个节点共享前缀带来的节省。但趋势与代码里的默认值一致：
Llama 的自动参数是 `(5, 4, 8)`（steps、topk、draft_tokens）
（`python/sglang/srt/arg_groups/speculative_hook.py:1733-1750`），即
topk=4 的树、最多 8 个草稿 token、5 步；STANDALONE 是 `(3, 1, 4)`，因为
独立草稿模型每次前向更贵，c 更大，所以 k 更小。

### 4.2 四种草稿来源

**EAGLE / EAGLE3。** 草稿头复用目标模型的 embedding 与 lm_head，靠目标
hidden states 接续预测；`speculative_num_steps` 步、每步 top-k 分支，产出树
（3.3 节）。验证是树形的，`retrieve_next_token` / `retrieve_next_sibling`
描述树结构。

**独立草稿模型（STANDALONE）。** 一个真实的、独立的模型，权重自己的：
`StandaloneDraftWorker` 的 docstring 明写"doesn't share embeddings/lm_head
with target model"，内部用 `TpModelWorker(is_draft_worker=True)` 加载
（`python/sglang/srt/speculative/standalone_worker_v2.py:34-35`、`python/sglang/srt/speculative/standalone_worker_v2.py:67-83`）。
草稿产生方式与 EAGLE 共用同一套 `draft()` 多步循环，只是 embedding/head
不共享，验证仍是树形。

**n-gram。** 没有草稿模型，也没有草稿 KV：它在请求上下文尾部取
`max_trie_depth` 个 token，到 n-gram trie 里查后继，一次拿到固定宽度
`draft_token_num` 的候选树（`python/sglang/srt/speculative/ngram_worker.py:235-306`）。
随后直接改 `batch.forward_mode = ForwardMode.TARGET_VERIFY`、填
`out_cache_loc` 与 `NgramVerifyInput`（`python/sglang/srt/speculative/ngram_worker.py:373-395`）。因为草稿只存在于
verify mask 里，`SpeculativeAlgorithm.has_draft_kv()` 对 NGRAM 返回 `False`
（`python/sglang/srt/speculative/spec_info.py:180-184`），KV 预留也按这个
分支算。

**DFlash。** 一次 forward 产出整个 block 的 hidden states，再由
`candidate_selector` 在每个位置给出候选与分数，`sample_path()` 沿 lattice
选出一条链（`python/sglang/srt/speculative/dflash_worker_v2.py:1888-1935`）。
DFlash 的验证是线性的（`DFlashVerifyInput.topk` 恒为 1），因为它的草稿不是
树而是一条 block 链（`python/sglang/srt/speculative/dflash_info.py:24-33`）。

### 4.3 自适应 k：EMA + 候选步数

`adaptive_spec_params.py` 的默认配置按 batch size 给出候选步数：bs=1 时
`[1,3,5,7]`，bs=8 时 `[0,1,3]`，bs=32 时 `[0,1]`，bs=64 时 `[0]`
（`python/sglang/srt/speculative/adaptive_spec_params.py:25-42`）。大 batch
时候选步数变小，因为 decode 的算力已经被 batch 占满，草稿的边际收益低。

每个 BS 槽维护一个 `AdaptiveStepSlot`，核心是接受草稿数的 EMA：
`ema = (1-ema_alpha)·ema + ema_alpha·batch_avg`（`ema_alpha` 默认 0.2），
其中 `batch_avg` 是 `num_correct_drafts_per_req` 的均值（不含 bonus）。
warmup 之后每 `update_interval` 个 batch 重算一次。

`python/sglang/srt/speculative/adaptive_spec_params.py:221-243`：

```python
# TODO: Consider limiting step changes to avoid overshooting.
while current_idx > 0:
    prev_step = self.candidate_steps[current_idx - 1]
    # A zero-step candidate disables drafting. Treat zero accepted drafts
    # as low enough to reach it when it is the floor candidate.
    drop_threshold = 0.5 if prev_step == 0 else prev_step - 0.5
    drop_threshold += self.down_hysteresis
    if self.ema_accept_len <= drop_threshold:
        current_idx -= 1
    else:
        break

moved_down = current_idx < old_idx
if not moved_down:
    while current_idx < len(self.candidate_steps) - 1:
        current_step = self.candidate_steps[current_idx]
        rise_threshold = current_step - 0.5 + self.up_hysteresis
        if self.ema_accept_len > rise_threshold:
            current_idx += 1
        else:
            break
```

直觉：当前 k=5、候选 `[1,3,5,7]`，阈值是 `prev_step - 0.5` 再加
`down_hysteresis`。bs=1 的默认 `down_hysteresis=-0.25`，所以 EMA 跌到
2.25 以下（2.5 - 0.25）才退到 k=3；bs≥8 的配置 `down_hysteresis=0.0`，
阈值才是 2.5。上调用 `current_step - 0.5 + up_hysteresis`，默认 0，
涨过该值升一档；两侧都留半档死区，避免抖动。
升档后如果实际接受变差，EMA 会回落，下一轮再降。这是"探测一步"的策略，
不是 4.1 节公式的最优解——它只用接受长度一个信号，没有显式估计 c。

一个容易忽略的实现代价：每换一次 k，都要换一整套运行时资源
（draft attention backend、CUDA Graph runner、draft extend graph）。
`AdaptiveController` 为每个候选 k 预先建好 `SpecRuntimeState`，切换时整包
替换（`python/sglang/srt/speculative/adaptive_runtime_state.py:10-55`、
`python/sglang/srt/speculative/adaptive_runtime_state.py:99-135`）。所以 `init_states()` 在启动时会把所有候选 k 的图都捕获一遍，
显存与启动时间都按候选数放大。

### 4.4 与调度器的交互：谁在什么时候写 `spec_info`

时序可以压缩成四句：

1. `ScheduleBatch.prepare_for_decode()` 调 `spec_prepare_for_decode()`，
   分配草稿槽并把 `forward_mode` 置为 `DECODE`。
2. `run_batch` 调 `model_worker.forward_batch_generation(batch)`；worker 内部
   `draft()` 把 `batch.spec_info` 从 `EagleDraftInput` 换成
   `EagleVerifyInput`，并改 `forward_mode = TARGET_VERIFY`。
3. `verify()` 返回 `GenerationBatchResult`，其中 `new_seq_lens` 经
   `on_publish` 提前发布，`next_draft_input` 留在结果里。
4. scheduler 在 `run_batch` 末尾执行 `batch.spec_info = batch_result.next_draft_input`
   （`python/sglang/srt/managers/scheduler.py:5678-5684`），并在
   `batch_result_processor` 里 `commit_decode(m)`。

overlap 模式下，`on_publish` 让调度器在 draft_extend 还没结束时就开始准备
下一轮（`scheduler.py:5618-5629`）；代价是 `kv_committed_len` 的更新滞后于
`new_seq_lens` 的发布，所以 `get_decode_ahead()` 要留双缓冲。非 overlap 模式
下 worker 同步跑完三段，调度器最后统一提交。

### 4.5 正确性：为什么这三种采样都不改变目标分布

**贪心验证。** 目标模型对每个前缀取 argmax；草稿 token 等于该 argmax 就接受，
否则停在该位置，并用目标的 argmax 作为 bonus。因为目标模型是确定性的，
输出就是目标的贪心序列，逐 token 等价。

**target-only 树采样。** 对树里每个节点，按目标分布 `p` 采一个 token；草稿
token 等于这个样本就接受，否则用该样本作为 bonus 并停止。无论走哪条分支，
最终吐出的 token 都是从 `p` 里采出来的，草稿只影响"试几个位置"，不影响
分布。它的接受概率是 `p(draft_token)`，因此比拒绝采样低，但不需要草稿分布，
能配合任意树宽。数值上：草稿 token 处 p=0.2、q=0.5 时，target-only 只有
0.2 的概率接受，拒绝采样是 `min(1, 0.2/0.5)=0.4`；若 p=0.6、q=0.3，则
target-only 为 0.6、拒绝采样为 1。多花的 `draft_probs` 买的就是这段差值。

**拒绝采样。** 对草稿 token `x`，以 `min(1, p(x)/q(x))` 接受；拒绝时从残差
`max(p-q, 0)` 归一化后重采样。这是标准 speculative sampling，输出严格服从
`p`，且接受概率不低于 target-only。代价是需要草稿在目标词表上的
`draft_probs`，因此只支持 `topk=1` 的链；代码在 kernel 入口前还做了一次
形状校验，防止"算法声称支持、worker 却没产出分布"（
`python/sglang/srt/speculative/eagle_utils.py:1095-1100`）。

`--speculative-accept-threshold-single` / `--speculative-accept-threshold-acc`
是另一类旋钮：它们按概率阈值放宽/收紧接受，**不再保证与目标分布一致**。
所以启动校验明确禁止把它们与拒绝采样同用
（`python/sglang/srt/arg_groups/speculative_hook.py:1534-1540`）。要保正确性，
就别动这两个阈值；要调接受率，用自适应 k 或换草稿模型。

**TP 一致性。** 多卡上不同 rank 的 softmax/top-k 可能有浮点差异，导致接受的
token 数不同，进而 `seq_lens` 不同步，下一个集合通信直接死锁。代码在
ROCm 上把 `predict` / `accept_index` / `num_correct_drafts` 从 rank 0
广播到所有 rank（`python/sglang/srt/speculative/eagle_utils.py:970-983`），
非贪心路径同样广播（`python/sglang/srt/speculative/eagle_utils.py:1148-1152`）。这是正确性约束，不是性能优化。

## 五、边界、并发与错误路径

**TP rank 接受数不一致。** 见 4.5；ROCm 上必须广播。CUDA 上贪心路径的
argmax 通常一致，但非贪心路径仍可能因浮点差异分叉，所以采样后也广播。

**拒绝采样的启动约束。** 只支持 EAGLE/EAGLE3、`topk=1`；与
`--speculative-accept-threshold-*` 互斥；确定性推理只在 CUDA 兼容设备上
支持（`python/sglang/srt/arg_groups/speculative_hook.py:1513-1556`）。不满足
时启动直接报错，而不是运行到一半退化。

**ROCm 默认打开拒绝采样。** 因为 HIP 上没有 CUDA/MUSA 的 sampling-verify
kernel，不打开就只能退化成贪心、静默忽略温度和 top-p
（`python/sglang/srt/arg_groups/speculative_hook.py:1485-1508`）。

**NGRAM 没有草稿 KV。** `has_draft_kv()` 返回 `False`，KV 预留按
`max(steps*topk, draft_tokens)` 算但不做 per-topk 页取整
（`python/sglang/srt/speculative/spec_info.py:180-184`）。给 NGRAM 配
draft 专用的 KV 参数不会生效。

**自适应的限制。** 只支持 EAGLE/EAGLE3、`topk=1`、非 attention-DP、非
multi-layer EAGLE、非 two-batch-overlap
（`python/sglang/srt/speculative/adaptive_spec_params.py:45-79`）。违反时
启动报错，因为状态切换会替换整个 attention backend / graph runner。

**零步草稿。** 高 batch 下自适应可能把 k 调到 0。此时 `draft()` 被跳过，
`_build_trivial_verify_input()` 造一个"只有 bonus"的验证输入，draft_extend
仍会跑以保持草稿 KV 温暖（`python/sglang/srt/speculative/eagle_worker_v2.py:1786-1789`）。
这不是错误路径，而是自适应的正常档位。

**KV 行宽不够。** `alloc_for_spec_decode()` 会检查
`nxt_kv_len <= req_to_token.row_width`，否则抛 `RuntimeError`，消息明确说
"row width must cover the decode-ahead and its page rounding"
（`python/sglang/srt/mem_cache/allocation.py:870-878`）。把 `page_size`
调大或 `speculative_num_draft_tokens` 调大时最容易触发。

**PP + 投机。** draft 模型（MTP 层）需要最后一段的 hidden states 与 lm_head，
所以非最后 PP stage 上 `draft_worker = None`，scheduler 退回普通
`tp_worker`（`python/sglang/srt/managers/scheduler.py:1143-1152`）。每个 stage
从 relay 的链重建同一份 verify 输入，不能各自重新 draft。

**grammar + 投机。** grammar FSM 的推进要么在 verify 内部（带
`grammar_barrier` 的 worker），要么在 scheduler 的 `advance_grammar_fsm()`
里；后者会把接受串截断到 grammar 合法前缀，未合法部分既不提交 KV 也不输出
（`python/sglang/srt/managers/scheduler_components/batch_result_processor.py:1026-1032`）。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/speculative/spec_info.py` | 569 行 | `SpeculativeAlgorithm`、`SpecInputType`、worker 工厂 |
| `python/sglang/srt/speculative/eagle_worker_v2.py` | 2329 行 | EAGLE 的 draft / verify / draft_extend 主流程 |
| `python/sglang/srt/speculative/eagle_worker_common.py` | 942 行 | `run_eagle_verify()`、账本与 bonus |
| `python/sglang/srt/speculative/eagle_utils.py` | 1359 行 | 树构造、采样、KV 预分配入口 |
| `python/sglang/srt/speculative/spec_utils.py` | 约 1400 行 | `spec_prepare_for_decode`、commit 辅助 |
| `python/sglang/srt/speculative/adaptive_spec_params.py` | 350 行 | EMA、候选步数、BS 槽 |
| `python/sglang/srt/speculative/adaptive_runtime_state.py` | 143 行 | 每个 k 的运行时状态与切换 |
| `python/sglang/srt/speculative/ngram_worker.py` | 575 行 | n-gram 草稿与 verify 输入 |
| `python/sglang/srt/speculative/dflash_worker_v2.py` | 3936 行 | DFlash 的 block 草稿与线性验证 |
| `python/sglang/srt/speculative/standalone_worker_v2.py` | 205 行 | 独立草稿模型的装配 |
| `python/sglang/srt/managers/scheduler.py` | 约 6600 行 | 选 worker、调用 `forward_batch_generation`、发布 |
| `python/sglang/srt/managers/scheduler_components/batch_result_processor.py` | 约 1300 行 | `commit_decode(m)` 与输出切片 |
| `python/sglang/srt/mem_cache/allocation.py` | 约 1000 行 | `alloc_for_spec_decode()` |
| `python/sglang/srt/mem_cache/allocation_sizing.py` | 约 120 行 | `get_decode_ahead()`、页对齐 |
| `python/sglang/srt/managers/req.py` | 约 900 行 | `ReqKvInfo` 的两个游标 |

## 常见误读

**误读 1：投机解码一定更快。** 只有当 `S(k,α,c) > 1` 时才更快。α 低、c 高、
batch 已经很大时，草稿的算力会净亏；自适应把 k 调到 0 就是承认这一点。

**误读 2：`accept_lens` 就是"接受的草稿数"。** 它含 bonus，比
`num_correct_drafts` 大 1。代码里对这两个数分别统计，自适应用的是后者。

**误读 3：拒绝的草稿 KV 会被逐 token `free`。** 不会。投机步只提交
`m` 个，剩下的槽保持"已分配未提交"，下一轮从 `kv_committed_len + ahead`
重新分配并覆写。

**误读 4：`TARGET_VERIFY` 是 decode。** 它被归入 `is_extend()`，因为验证
是对 k 个 token 做定长 prefill；它也能整图 CUDA Graph replay。

**误读 5：n-gram 也有草稿模型和草稿 KV。** NGRAM 的草稿来自 trie 查询，
`has_draft_kv()` 为 `False`，没有草稿 KV。

**误读 6：开了拒绝采样就一定更准。** 拒绝采样与 target-only 都精确；区别是
前者接受率更高但需要 `draft_probs` 且只支持 `topk=1`。真正会破坏分布的是
`--speculative-accept-threshold-* != 1`。

**误读 7：自适应调 k 是"按公式求最优"。** 它只维护接受草稿数的 EMA，按
候选步数的半档阈值上下移动，是启发式；公式只解释趋势。

## 自测

1. α=0.7、k=4、c=0.15 时，期望每步产出多少 token？加速比约多少？
2. 为什么 `speculative_num_draft_tokens` 在 `topk=1` 时被强制改成
   `speculative_num_steps + 1`？
3. `accept_lens = 3` 时，`num_correct_drafts` 是多少？两者谁被喂给自适应？
4. 一次投机 step 中，目标模型写了多少行 KV？其中多少行被提交？剩下的行
   下一轮会怎样？
5. EAGLE 与 STANDALONE 在权重共享上的区别是什么？这如何影响 c 与最优 k？
6. NGRAM 为什么不需要 draft attention backend，也不需要草稿 KV？
7. 拒绝采样与 target-only 树采样各自对 `draft_probs` 和 `topk` 有什么要求？
8. 自适应在 batch size 64 时候选步数为什么是 `[0]`？

<details>
<summary>参考答案</summary>

1. `T = (1-0.7^5)/0.3 = (1-0.16807)/0.3 = 2.77`；成本 `1+0.15*4=1.6`；
   `S ≈ 1.73`。
2. 因为 `topk=1` 的草稿是一条链，每步只产 1 个草稿 token；验证宽度必须
   覆盖 `steps` 个草稿加 1 个 bonus，所以是 `steps+1`。启动时会自动改写并
   warning（`speculative_hook.py:1558-1569`）。
3. `num_correct_drafts = accept_lens - 1 = 2`。自适应用
   `num_correct_drafts_per_req`，不含 bonus。
4. 写 `k = num_draft_tokens` 行（每个草稿节点一行）；提交 `m = accept_lens`
   行；剩下的 `k-m` 行保持"已分配未提交"，下一轮从 `kv_committed_len + ahead`
   重新分配并覆写。
5. EAGLE 复用 target 的 embedding 与 lm_head，草稿模型更小，c 更低，最优 k
   更大；STANDALONE 是独立模型，c 更高，自动参数给的是 `(3,1,4)`，k 更小。
6. NGRAM 的草稿是 host 侧 trie 查询的结果，不跑草稿模型 forward，也不写
   草稿 KV；它只构造 verify 的 token 与自定义 mask，所以 `has_draft_kv()`
   为 `False`。
7. 拒绝采样需要目标词表上的 `draft_probs`，且只支持 `topk == 1`；target-only
   不需要 `draft_probs`（置零占位），可以配合 `topk > 1` 的树。
8. 大 batch 时 decode 已被 batch 填满，草稿的边际收益低于其算力成本；
   候选 `[0]` 表示可以退回普通 decode，避免净亏。

</details>

## 延伸阅读

- `python/sglang/srt/speculative/spec_info.py` 顶部：`SpeculativeAlgorithm`
  与插件注册接口的注释。
- `python/sglang/srt/speculative/eagle_worker_common.py` 的
  `run_eagle_verify()`：验证、接受、账本、bonus 的完整顺序。
- `python/sglang/srt/speculative/adaptive_spec_params.py` 的
  `AdaptiveStepSlot`：EMA 与候选步数的全部参数。
- 论文：Fast Speculative Decoding（Leviathan et al., 2022）、
  Speculative Sampling（Chen et al., 2023）、EAGLE（arXiv:2401.15077）、
  EAGLE-3（arXiv:2503.01840）。
- `benchmark/` 下的投机基准脚本：按 `speculative` 关键字检索。
