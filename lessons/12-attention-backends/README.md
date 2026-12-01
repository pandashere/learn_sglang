# 第 12 章：Attention 后端与算子层

第 11 章把 `ForwardBatch` 送进了 `model.forward`。这一章拆开模型里最贵的那一层：
attention。它在 decode 时几乎吃掉全部算力预算，在 prefill 时决定长序列能不能塞进
显存，而它的实现方式在 2026 年的 SGLang 里已经分裂成三十来个后端。

分裂的原因不是"选择多"，而是**约束多**。一个 attention 实现要同时满足：KV cache
的布局（page_size、MLA 还是 MHA、K/V head 数是否对称）、硬件指令（Hopper 的 FA3、
Blackwell 的 trtllm-gen、AMD 的 aiter、NPU 的 torch_npu）、以及调度器的行为
（是否投机解码、是否 CUDA graph、是否 chunked prefill）。任何一条不满足，选的
就不是"慢一点"，而是"结果错"或"跑不起来"。所以 SGLang 把这套判断写成了一条
可审计的决策链，而不是一句 `if flashinfer available: use flashinfer`。

这一章分两半。前半（§二—§四）讲**后端**：字符串怎么定、实例怎么建、接口长什么样、
主流实现差在哪。后半：§五 讲**算子层** `python/sglang/kernels/`——如何把 JIT 与 AOT
两条编译路径统一成"一个 op、多个 backend"；§六 用它解释采样，以及本章与第 13 章的分工。

和第 11 章的分工：第 11 章只关心"这次 forward 走哪条执行体"，把 attention 当黑盒；
这一章只看盒子里，但**不看** KV 池怎么布局（第 10 章）和采样顺序的语义（第 13 章）。

## 本课定位

### 你将学会

- 说出"选后端"链上的四个环节：默认选择、约束覆盖、字符串解析、查表构造，
  并指出每一环在哪个文件。
- 用决策表回答："H100 上的 Llama3、B200 上的 DeepSeek-V3、B200 上开了 EAGLE
  topk=8 的 Qwen3，各用什么后端，为什么。"
- 读懂 `AttentionBackend` 的三方法 metadata 契约，以及为什么拆成
  `out_graph` / `in_graph` 两半。
- 说清 KV 写入在哪个方法里发生、写到哪个池、为什么接口里没有 `write_kv`。
- 用一张表对比 FlashInfer / FA3 / Triton / MLA / decode-only kernel 的适用条件与
  数据结构。
- 解释 `sglang.kernels` 的 JIT 与 AOT 两条路径、`registry` 与 `selector` 的分工，
  以及 Python 侧为什么只 import `ops.<group>`。
- 指出采样里哪些步骤已经 kernel 化，以及第 13 章接着讲什么。

### 前置知识

- [第 10 章 KV 内存池](../10-kv-memory-pool/README.md)：`token_to_kv_pool` 的布局、
  page_size 的含义。本章反复提到"分页 KV 视图"。
- [第 11 章 ModelRunner 与 ForwardBatch](../11-model-runner/README.md)：
  `init_attention_backends` 在四阶段里的位置。
- 知道 paged attention 的基本思路（block table + 按需 gather），以及 MLA 把 K/V
  压成一个 latent 向量的前提。

### 本章不深入

- KV 池的分配与淘汰 → [第 10 章](../10-kv-memory-pool/README.md)。
- 采样的温度、top-k/top-p、penalty 顺序 → [第 13 章](../13-sampling/README.md)。
- 每层 attention 之外的模型结构（QKV 投影、RoPE、MoE）→
  [第 15 章](../15-model-layers/README.md)。
- 投机解码的 verify 语义 → [第 16 章](../16-speculative/README.md)。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| attention 后端 | attention backend | 决定 metadata 与 kernel 选择的对象，全模型共享一个实例 | `python/sglang/srt/layers/attention/base_attn_backend.py:85` |
| 后端注册表 | registry | 名字 → 工厂函数的字典，约 30 项 | `python/sglang/srt/layers/attention/attention_registry.py:44` |
| 前向元数据 | forward metadata | 本 batch 的分页表、indptr、cu_seqlens 等，每 forward 建一次 | `python/sglang/srt/layers/attention/flashinfer_backend.py:164` |
| 分页表 | page table | 每个序列的 KV 页号列表，kernel 靠它 gather | `python/sglang/srt/layers/attention/flashattention_backend.py:113` |
| 变长布局 | ragged / varlen | 把 batch 内所有 query 摊一维，用 `cu_seqlens` 切段 | `python/sglang/srt/layers/attention/flashattention_backend.py:126` |
| MLA | multi-head latent attention | K/V 压成 latent，KV cache 只存一份 | `python/sglang/srt/layers/attention/flashinfer_mla_backend.py:224` |
| decode-only 核 | decode-only kernel | 只实现单 token 路径，prefill 必须换人 | `python/sglang/srt/arg_groups/overrides.py:1519` |
| 算子命名空间 | kernel namespace | `sglang.kernels`：统一调用入口与实现清单 | `python/sglang/kernels/__init__.py:1` |
| JIT / AOT | just-in-time / ahead-of-time | 首次调用现编 / 预编译进 wheel | `python/sglang/kernels/jit/`、`python/sglang/kernels/aot/` |
| 内核清单 | kernel spec | `op + backend + import 目标 + 设备能力` 的元数据 | `python/sglang/kernels/spec.py:100` |

## 一、模块总览：两层抽象

attention 在 SGLang 里被切成两层，边界很清楚：

| 层 | 负责 | 不负责 | 代码位置 |
|---|---|---|---|
| 后端层 | 选 metadata 形状、准备分页表、把 `forward` 分派到 decode/extend、写 KV | 具体怎么算 | `python/sglang/srt/layers/attention/` |
| 算子层 | 真正在 GPU 上算的 kernel：flashinfer wrapper、triton kernel、CUTLASS… | 选谁、何时调 | `python/sglang/kernels/` |

模型代码只认第一层。每个 decoder 层持有一个 `RadixAttention`
（`python/sglang/srt/layers/radix_attention.py:60`），它的 `forward` 最后落到

```python
# python/sglang/srt/layers/radix_attention.py:204-206
        return get_attn_backend().forward(
            q, k, v, self, forward_batch, save_kv_cache, **kwargs
        )
```

`get_attn_backend()` 读 `ForwardContext`（`python/sglang/srt/model_executor/forward_context.py:78`），
即"这次 forward 用哪个后端"由 runner 在进入前设好，层自己不知道也不关心选型结果。
这条间接让同一个模型能在 prefill 与 decode 用不同后端——`HybridAttnBackend`
就是干这个的。

![图 12-1 attention 后端：从参数到实例的两段解析](img/fig-1-registry.svg)

图 12-1 是本章的地图：字符串在两处被定下来——启动期在 `arg_groups/` 里按硬件与
架构选默认值并叠加 page_size / dtype 约束；runner 期在 `model_runner_components/`
里把字符串查表成实例，必要时套 hybrid（prefill/decode 双后端）或 **TBO**
（two-batch overlap，两批重叠，见第 7 章）包装。

## 二、后端的注册与选择

### 2.1 注册表：一个字典，装饰器填

```python
# python/sglang/srt/layers/attention/attention_registry.py:44-54
ATTENTION_BACKENDS = {}
OOT_LINEAR_ATTENTION_BACKENDS = {}
HYBRID_GDN_SM100_BACKENDS = {"triton", "trtllm_mha", "fa4", "flashinfer"}


def register_attention_backend(name):
    def decorator(fn):
        ATTENTION_BACKENDS[name] = fn
        return fn

    return decorator
```

整个文件（662 行）主体就是这个字典的填充过程（另有 `attn_backend_wrapper`、
`register_oot_linear_attention_backend` 等非注册逻辑）：`flashinfer`、`fa3`、`fa4`、`triton`、
`trtllm_mha`、`trtllm_mla`、`flashinfer_mla`、`cutedsl_mla`、`aiter`、`ascend`、
`torch_native`…每个工厂都签同一个契约：`f(runner) -> AttentionBackend`。

工厂内部常要按 MLA / MHA 再分一次流：

```python
# python/sglang/srt/layers/attention/attention_registry.py:79-97
@register_attention_backend("flashinfer")
def create_flashinfer_backend(runner):
    if not runner.use_mla_backend:
        from sglang.srt.beam_search.shared_context_backend import (
            flashinfer_backend_cls,
        )
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
        )

        return flashinfer_backend_cls(FlashInferAttnBackend)(
            runner, init_new_workspace=runner.init_new_workspace
        )
    else:
        from sglang.srt.layers.attention.flashinfer_mla_backend import (
            FlashInferMLAAttnBackend,
        )

        return FlashInferMLAAttnBackend(runner)
```

两个细节。第一，`"flashinfer"` 对应**两个类**：MHA 建 `FlashInferAttnBackend`，
MLA 建 `FlashInferMLAAttnBackend`——所以"用哪个后端"其实是"名字 + 架构"两维，
日志里看到 `flashinfer` 并不能确定实现类。第二，函数体里的 import 是刻意的：
这个模块被参数解析链间接 import，顶层 import 所有后端会让启动拉起一堆可选依赖。

### 2.2 默认选择：一棵带注释的决策树

名字没显式指定时走 `get_default_attn_backend`（`381-467`，八十来行），每条分支都有
理由，docstring 本身就是决策表：

```python
# python/sglang/srt/arg_groups/model_override_base.py:381-397
def get_default_attn_backend(server_args: Any, use_mla_backend: bool, model_config):
    """
    Auto select the fastest attention backend.

    1. Models with MHA Architecture (e.g: Llama, QWen)
        1.1 We will turn on FA3 on hopper unless user use spec decode with topk > 1 or page_size > 1.
        1.2 Use trtllm_mha for SM100/SM103 (Blackwell B200/GB200/B300) excluding spec with topk > 1,
           when trtllm-gen ships kernels for the model's head dims. Otherwise use fa4 if it
           supports them (and for asymmetric K/V), else triton.
           Note: trtllm_mha does not support SM120, which will fall back to flashinfer.
        1.3 In other cases, we will use flashinfer if available and its FA2 prefill
           handles the model's head dims, otherwise use triton.
    2. Models with MLA Architecture and using FA3
        2.1 We will use FA3 backend on hopper.
        2.2 We will use Flashinfer backend on blackwell.
        2.3 Otherwise, we will use triton backend.
    """
```

判据函数是 `is_no_spec_infer_or_topk_one`（`python/sglang/srt/arg_groups/model_override_base.py:498-504`）：
只在"没有 EAGLE topk"或"topk=1 且 page_size=1"时返回真。所以 **topk>1 的投机解码会
让 Hopper 与 SM100 两条分支同时失效**，落到后面的 flashinfer/triton。

MHA 分支的代码把四个真正的自变量摆在了台面上：

```python
# python/sglang/srt/arg_groups/model_override_base.py:415-435
        if (
            get_platform().is_sail or get_platform().is_hopper_with_cuda_12_3
        ) and is_no_spec_infer_or_topk_one(resolved_view(server_args)):
            # Note: flashinfer 0.6.1 caused performance regression on Hopper attention kernel
            # Before the kernel is fixed, we choose fa3 as the default backend on Hopper MHA
            # ref: https://github.com/sgl-project/sglang/issues/17411
            return "fa3"
        elif (
            get_platform().is_sm100
            and is_no_spec_infer_or_topk_one(resolved_view(server_args))
            and (
                cfg.speculative_algorithm is None
                or cfg.speculative_eagle_topk is not None
                or _forces_eagle_topk_one(cfg.speculative_algorithm)
            )
        ):
            return _sm100_mha_backend(model_config)
        elif get_platform().is_hip:
            return "aiter"
        elif is_mps():
            return "torch_native"
```

1. **架构**：`use_mla_backend`，来自 `model_config.attention_arch`。
2. **硬件**：`is_hopper_with_cuda_12_3`、`is_sm100`、`is_hip`、`is_mps`、OOT 平台。
3. **调度形态**：`is_no_spec_infer_or_topk_one(...)`——投机 topk>1 会把 page_size
   变成 >1 的树状结构，FA3 与 trtllm_mha 的默认路径不再适用。
4. **模型细节**：`has_attention_sinks`（FlashInfer 不支持 sink）、head_dim 能否被
   FA2 prefill 服务。

第 4 条的判据很具体：

```python
# python/sglang/srt/arg_groups/model_override_base.py:368-378
def flashinfer_fa2_serves_head_dims(model_config) -> bool:
    """Whether FlashInfer's FA2 prefill handles every (qk, vo) head-dim pair.

    FA2 needs both dims to be multiples of 64, and a vo dim above 256 to be a
    multiple of 256. Other dims read out of bounds or return wrong results, and
    FlashInfer 0.7.5 rejects them in plan() (flashinfer-ai/flashinfer#4312).
    """
    return all(
        qk % 64 == 0 and vo % 64 == 0 and (vo <= 256 or vo % 256 == 0)
        for qk, vo in _attn_head_dim_pairs(model_config)
    )
```

"其他 head_dim 会越界读或算错"——这是正确性问题，必须前置拦截，而不是等
`plan()` 抛错。Blackwell 上还有一层更细的选择（`python/sglang/srt/arg_groups/model_override_base.py:346-352`）：
K/V 宽度不对称 → `fa4`（它支持 `v_head_dim ≠ head_dim`）；trtllm-gen 有对应
head_dim 的核 → `trtllm_mha`；否则 `fa4`，再否则 `triton`。

汇总成可查的表：

| 硬件 | 架构 | 约束 | 默认后端 |
|---|---|---|---|
| Hopper（CUDA ≥ 12.3） | MHA | 无投机或 topk=1 | `fa3` |
| Hopper | MHA | 投机 topk>1 或 page_size>1 | 落到 `flashinfer` / `triton` |
| SM100/SM103 | MHA | 无投机（或 topk=1 且 page_size=1）、K/V 对称、trtllm-gen 有该 head_dim | `trtllm_mha` |
| SM100 | MHA | 同上但 K/V 不对称或 head_dim 无核 | `fa4` / `triton` |
| **SM100 / Hopper** | **MHA** | **投机 topk>1，或 page_size>1**（`is_no_spec_infer_or_topk_one` 为假，整段 Hopper/SM100 分支被跳过） | `flashinfer`（有 flashinfer、无 sink、head_dim 合格）否则 `triton` |
| 其他 CUDA | MHA | 有 flashinfer、无 attention sink、head_dim 合格 | `flashinfer` |
| 其他 CUDA | MHA | 上述任一不满足 | `triton` |
| HIP | MHA | — | `aiter` |
| Hopper / SM100 | MLA | — | `fa3` / `flashinfer`（MLA 版） |
| HIP | MLA | KV head 数为 16 或 128 | `aiter` |
| 其他 | MLA | — | `triton` |
| MPS / OOT | 任意 | — | `torch_native` / 平台自带 |

### 2.3 参数期的约束覆盖：page_size 与 dtype

默认选择只决定名字；名字一旦定下，会反过来**约束其他参数**。这层覆盖在
`python/sglang/srt/arg_groups/overrides.py` 里逐后端实现：

```python
# python/sglang/srt/arg_groups/overrides.py:1434-1450
    page_size = view.page_size
    if (
        view.attention_backend == "flashmla"
        or view.decode_attention_backend == "flashmla"
    ):
        logger.warning(
            "FlashMLA only supports a page_size of 64, change page_size to 64."
        )
        page_size = 64
    if (
        view.attention_backend == "trtllm_mla"
        or view.decode_attention_backend == "trtllm_mla"
    ):
        if page_size not in [32, 64]:
            logger.warning(
                f"TensorRT-LLM MLA only supports page_size of 32 or 64, changing page_size from {page_size} to 64."
            )
            page_size = 64
```

同一个函数后面还有 `cutedsl_mla`（32/64）与 `trtllm_mha`（16/32/64/128）；
`fa4` 在**非 MLA + SM100 + 非 EAGLE topk>1** 时被强制成 `page_size=128`
（`python/sglang/srt/arg_groups/overrides.py:1568-1583`）；唯一例外是 DiffusionGemma，
它返回 `page_size=1`。也就是说：**page_size 不是纯用户参数，它被后端反向决定**——
写 `--page-size 8` 却选了 `trtllm_mla`，最终生效 64，只有一行 warning。

dtype 与平台则用硬拦截：

```python
# python/sglang/srt/arg_groups/overrides.py:1493-1505
    if (
        view.attention_backend == "trtllm_mla"
        or view.decode_attention_backend == "trtllm_mla"
    ):
        if not get_platform().is_blackwell:
            raise ValueError(
                "TRTLLM MLA backend is only supported on Blackwell GPUs (SM100/SM12x). Please use a different backend."
            )
        if view.kv_cache_dtype not in ["fp8_e4m3", "bf16", "auto"]:
            raise ValueError(
                "TensorRT-LLM MLA backend only supports kv-cache-dtype of fp8_e4m3, bf16, or auto."
            )
```

`raise` 而不是悄悄换后端是有意的：用户显式指定了后端，就该在启动时被告知这台
机器不支持，而不是跑起来才发现用的是别的核。

### 2.4 decode-only：一个后端只能干一半

最清楚的能力差异例子是 `cutedsl_mla`：只实现 decode，prefill 必须由别人做，
于是解析阶段直接补成 `trtllm_mla`（`python/sglang/srt/arg_groups/overrides.py:1528-1530`）：

```python
# python/sglang/srt/arg_groups/overrides.py:1528-1534
    assert view.prefill_attention_backend != "cutedsl_mla", (
        "CuteDSL MLA only supports decoding for now"
    )
    if not get_platform().is_sm100:
        raise ValueError(
            "CuteDSL MLA backend is only supported on Blackwell GPUs (SM100). Please use a different backend."
        )
```

所以"选后端"其实是**一对**字符串：`(prefill_attention_backend, decode_attention_backend)`。
真正补默认值的是函数末尾那两行（`python/sglang/srt/arg_groups/overrides.py:1544-1545`）：
`if view.prefill_attention_backend is None: return {"prefill_attention_backend": "trtllm_mla"}`。
于是写 `cutedsl_mla` 时，实际生效的是 `(trtllm_mla, cutedsl_mla)`。

### 2.5 runner 期：字符串 → 实例

到了 `ModelRunner.init_attention_backends`（第 11 章 §3.1），解析分三步。

**① 定字符串。** `resolve_attention_backend_strs` 处理投机 draft：draft 与 target
在同一个进程里，所以"进程级配置"不够用，后端必须挂在 runner 上。

```python
# python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:175-183
    if is_draft_worker and draft_attn_backend:
        logger.warning(f"Overriding draft attention backend to {draft_attn_backend}.")
        # Single backend for all draft modes (no prefill/decode split).
        return ResolvedAttentionBackendStr(
            prefill=draft_attn_backend,
            decode=draft_attn_backend,
            is_draft_override=True,
        )
    prefill, decode = attention_backends()
    return ResolvedAttentionBackendStr(prefill=prefill, decode=decode)
```

**② 要不要 hybrid。** prefill 与 decode 不是同一个名字时，`HybridAttnBackend` 把
两个都包起来。注释里那段"为什么不在每个子后端上分别套 wrapper"是踩坑记录：
混合线性注意力模型（GDN/KDA）若各建一次 side backend，就会有两套 dispatcher、
两套 workspace，而一次 forward 只可能用其中一个（
`python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:208-226`）。

**③ 查表。** 最终只有一行查找与一次调用：

```python
# python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:281-284
    if backend_str not in ATTENTION_BACKENDS:
        raise ValueError(f"Invalid attention backend: {backend_str}")
    model_runner.init_new_workspace = init_new_workspace
    return ATTENTION_BACKENDS[backend_str](model_runner)
```

所以想加一个后端，最小改动是：继承 `AttentionBackend` 写一个类 → 在
`python/sglang/srt/layers/attention/attention_registry.py` 注册工厂 → 让 `--attention-backend` 接受这个字符串
（`python/sglang/srt/arg_groups/choices.py`）。

## 三、接口契约

### 3.1 三方法 metadata

`AttentionBackend` 的类 docstring 就是契约本身：

```python
# python/sglang/srt/layers/attention/base_attn_backend.py:85-106
class AttentionBackend(ABC):
    """The base class of attention backends.

    Forward-data init contract (3 methods):

      - ``init_forward_metadata(fb)`` — eager entry point. Default is a wrapper
        that calls ``_out_graph(fb)`` then ``_in_graph(fb)``. Backends may
        override to keep an independent eager body.
      - ``init_forward_metadata_out_graph(fb, in_capture=False)`` — per-iter
        metadata prep, runs outside ``with graph.capture():``. Capture
        sites pass ``in_capture=True``; replay/eager use the default
        ``False``. Backends read ``in_capture`` only when capture / replay
        bodies diverge.
      - ``init_forward_metadata_in_graph(fb)`` — graph-recordable static-shape
        GPU op, runs inside ``with graph.capture():`` at capture time and
        is auto-replayed by ``graph.replay()``. Default is no-op.
    """
```

拆成两半的理由只有一个：**CUDA graph 只能录 GPU 操作，不能录 host 逻辑**。
"读 `seq_lens_cpu` 算最大长度"、"按动态形状 `torch.empty` 一个 buffer"必须在
`out_graph`；"把 `seq_lens` 填进预分配的 `kv_indptr`"这种固定形状的 GPU 操作可以
进图。`in_graph` 的 lint 契约写得很硬：不许 `.item()` / `.cpu()` / `.tolist()` /
动态 `torch.empty()`。

### 3.2 forward：一个分派器

```python
# python/sglang/srt/layers/attention/base_attn_backend.py:411-426
        """Run forward on an attention layer."""
        if forward_batch.forward_mode.is_idle():
            return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        elif forward_batch.forward_mode.is_decode():
            return self.forward_decode(
                q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
            )
        elif forward_batch.forward_mode.is_mixed() and is_npu():
            return self.forward_mixed(
                q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
            )
        else:
            return self.forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
            )
```

`is_extend()` 的语义在第 11 章 §2.1 讲过：投机 verify、draft extend、dLLM 都走
`forward_extend`。所以后端的 `forward_extend` 不只服务 prefill，它还要处理"一次
吃多个 token 的 verify"——这是很多后端在 extend 里写
`if forward_mode.is_target_verify()` 分支的原因。

三个 `forward_*` 签名几乎一样，但 `layer` 不是可选的：head 数、head_dim、scaling、
sliding window、量化 scale 都在层上，不在 batch 上。

![图 12-2 一次 attention 调用：从层到 kernel 再回到层](img/fig-2-attn-callchain.svg)

图 12-2 把上面两小节串起来：`init_forward_metadata` 每 forward 一次 → 层调
`backend.forward` → 分派到 decode/extend → 先写 KV 再调 kernel → kernel 读整个
history 的 KV → 返回 `[num_tokens, heads × head_dim]`。

### 3.3 KV 写入藏在 forward_decode / forward_extend 里

接口里**没有** `write_kv`。写 KV 是各自 `forward_decode` / `forward_extend` 的第一
步，因为不同后端的写入形式不同：MHA 写 K 和 V 两块，MLA 写一个 latent + 一个
rope 分量，统一签名反而丢信息。

FlashInfer MHA 的 decode 路径：

```python
# python/sglang/srt/layers/attention/flashinfer_backend.py:1731-1745
        if k is not None:
            assert v is not None
            if save_kv_cache:
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_layer(
                        forward_batch,
                        layer,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    ),
                    k,
                    v,
                    *self._kv_write_scales(layer),
                )
```

三个细节：`kv_layers.layer(layer_id)` 是后端构造时从 runner 拿到的 KV 路由器，
所以"写哪个池"由后端决定而不是 batch——这对混合 SWA（full 池 + 窗口池）很关键；
`KVWriteLoc.for_layer(...)` 把 `out_cache_loc` 翻译成"这一层要写的槽"（窗口层写
窗口池，槽号空间不同）；`*_kv_write_scales(layer)` 把量化 scale 一起传下去，让
"写 KV + 量化"在一次 kernel 里完成。

MLA 的写法不同（K 只存一份），结构一样：
`kv_layers.layer(id).store_mla(layer, loc, k, k_rope)` 收两个分量，
`store(layer, loc, k, v)` 收 K/V 两本账
（`python/sglang/srt/layers/attention/flashinfer_mla_backend.py:826-838`）。这就是
"KV 写入不配统一接口"的实证。

### 3.4 metadata 里到底有什么

metadata 是"每 forward 建一次、每层只读复用"的结构，内容完全由 kernel 风格决定。

FlashInfer 的 metadata 就是两个 wrapper 列表——它把 plan 与 run 分开，plan 的结果
全在 wrapper 对象里：

```python
# python/sglang/srt/layers/attention/flashinfer_backend.py:164-174
@dataclass
class DecodeMetadata:
    decode_wrappers: List[BatchDecodeWithPagedKVCacheWrapper]
    # full->SWA translated out_cache_loc (SWA KV-store write target)
    swa_out_cache_loc: Optional[torch.Tensor] = None


@dataclass
class PrefillMetadata:
    prefill_wrappers: List[BatchPrefillWithPagedKVCacheWrapper]
    use_ragged: bool
```

`decode_wrappers` 是**列表**而不是单个对象：一个 batch 里可能有不同 sliding-window
大小的层，需要不同的 plan（见 `_get_wrapper_idx`）。

Triton 后端的 metadata 是一堆裸张量：

```python
# python/sglang/srt/layers/attention/triton_backend.py:157-166
class ForwardMetadata:
    attn_logits: torch.Tensor
    attn_lse: torch.Tensor
    max_extend_len: int
    num_kv_splits: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    qo_indptr: torch.Tensor
    custom_mask: torch.Tensor
    mask_indptr: torch.Tensor
```

`attn_logits` / `attn_lse` 是 split-KV 的中间结果（每个 KV 分片的部分 softmax 与
logsumexp），`num_kv_splits` 是分片数——在 FlashInfer 里这些被 wrapper 藏起来，
在 Triton 里是显式的。同文件还有 `windows: Dict[str, WindowRail]`（按子池分组的
滑动窗口 indptr）与 `extra_attn_logits: Dict[int, Tensor]`（按 value 宽度分组）。

FlashAttention 又是另一种风格：varlen 的 `cu_seqlens_q/k` 与 `page_table` 摆在
外面，另加 FA3 专属的 `scheduler_metadata`（预计算 block 调度，避免每层重算，
`python/sglang/srt/layers/attention/flashattention_backend.py:122-143`）。

三类 metadata 的共同点只有一条：**每层都能只读复用**。所以
`init_forward_metadata` 在 `ModelRunner` 里每 forward 调一次，而不是每层调一次
（第 11 章 §3.2 的 `_execute_decode` 里，它在 `model.forward` 之前调用一次）。

## 四、主流后端的差异

把 §二的选择逻辑与 §三的 metadata 合起来，就能填出这张表：

| 后端 | 代表类 | 适用条件 | KV 数据结构 | metadata 形态 | prefill/decode |
|---|---|---|---|---|---|
| `flashinfer` (MHA) | `FlashInferAttnBackend` | 通用 CUDA、无 attention sink、head_dim 合格 | 分页 KV（page table + indptr） | wrapper 对象（plan 结果） | 都实现，两个 wrapper |
| `flashinfer_mla` | `FlashInferMLAAttnBackend` | MLA | latent KV（单 buffer，nope+rope） | `BatchMLAPagedAttentionWrapper` | 都实现 |
| `fa3` | `FlashAttentionBackend` | Hopper MHA、无 topk>1 投机 | 分页，也支持非分页 | cu_seqlens + page_table + scheduler_metadata | 都实现 |
| `fa4` | 同上（v4 路径） | SM100、K/V 不对称或 trtllm 无核 | 分页 | 同上，另带 sheared-bias 缓存 | 都实现 |
| `triton` | `TritonAttnBackend` | 兜底：CUDA 上任何不被特化的组合 | 分页 GPU 视图 | 裸 indptr/indices + split-KV buffer | 都实现 |
| `trtllm_mha` | `TRTLLMHAAttnBackend` | SM100/103、K/V 等宽、page_size 16/32/64/128 | 分页 HND 布局 | `TRTLLMMHAMetadata` | decode 用 trtllm-gen，extend 走 context 核 |
| `trtllm_mla` | `TRTLLMMLABackend` | 仅 Blackwell，kv dtype ∈ {fp8_e4m3, bf16, auto} | latent KV | prefill/decode 两个 metadata 类 | 都实现 |
| `cutedsl_mla` | CuteDSL MLA | 仅 SM100，**decode-only** | latent KV | 自有 | prefill 强制换 `trtllm_mla` |
| `aiter` | — | HIP | 分页 | 自有 | 都实现 |
| `torch_native` | `TorchNativeAttnBackend` | MPS / 调试 | 直接 gather | 无需 metadata | 都实现，但禁用 CUDA graph |

这张表要读出"为什么不能只留一个"：

1. **FlashInfer 覆盖面最广，但不支持 attention sink**（
   `python/sglang/srt/arg_groups/model_override_base.py:437-438`），也不支持某些 head_dim。
   模型带 sink 时 MHA 路径必须退回 Triton。
2. **FA3 在 Hopper 最快，但 topk>1 的投机解码会改 page_size**，它接不住。
   "最快的核"与"最通用的核"必须共存。
3. **TRT-LLM 的核与 Blackwell 绑死**，并要求 K/V 等宽；MLA 版只支持三种 kv dtype。
   这些是硬约束，只能在解析期拦住。
4. **decode-only 的核只能占一半**，prefill 必须借别人。

补一个容易忽略的点：`torch_native` 与 `flex_attention` 会把 CUDA graph 关掉——
选这两个后端时，`cuda_graph_config` 的 decode 与 prefill 都被置为 `disabled`
（`python/sglang/srt/arg_groups/attention_hook.py:114-160`）。这就是第 11 章说的
"图捕获的先决条件之一是后端支持"的具体来源。

## 五、算子层：`python/sglang/kernels/`

### 5.1 两套编译路径与一个清单

这个包是 2026 年重构出来的统一命名空间（RFC #29630）。README 第一段就说清了
目标：运行时代码从 `sglang.kernels.ops.<group>` import 可调用 kernel，具体实现
可以住在 JIT 源码、`sgl_kernel` wheel、Triton 模块、CUTLASS 等任意地方。

| 路径 | 作用 |
|---|---|
| `spec.py` | `KernelSpec` / `KernelBackend`（`python/sglang/kernels/spec.py:37-52`） |
| `registry.py` | 进程级 `KernelRegistry`，只存元数据（`python/sglang/kernels/registry.py:17-42`） |
| `selector.py` | 按设备能力过滤 + 解析成可调用对象（带缓存） |
| `fused_op.py` | `BaseFusedOp`：一个 op 多个 `forward_<backend>` |
| `ops/<group>/` | 按算子组分目录（`attention`、`sampling`、`gemm`、`moe`…） |
| `jit/` | JIT 基础设施（nvcc/hipcc 编译、缓存、`load_jit`） |
| `aot/` | `sgl_kernel` wheel 的源码树（独立打包） |
| `plugin_kernels/<hardware>/` | 外部核库的契约（megakernel / monokernel） |

两条路径的区别只有一句：**JIT 在首次调用时编译，AOT 在 wheel 里就编好了**。
两者都跨设备（CUDA 与 ROCm），所以 `KernelBackend` 记的是"来源"而不是设备
（`python/sglang/kernels/spec.py:37-52`）：`TORCH`/`TRITON`/`JIT`/`AOT`/`CUTE_DSL`/
`KDA`/`CAKE`/`PLUGIN`/`FLASHINFER`/`AITER`/`TORCH_NPU` 等。这条设计让"同一 op 有
CUDA 的 AOT 实现和 ROCm 的 JIT 实现"能表达成两个 spec，而不是两个设备分支。

### 5.2 registry：只存元数据，不 import torch

```python
# python/sglang/kernels/registry.py:23-42
    def register(self, spec: KernelSpec) -> KernelSpec:
        """Register ``spec``.

        Re-registering an identical spec is idempotent so that module reloads
        during tests remain safe. A different spec for the same ``(op,
        backend)`` pair is rejected because silently replacing it makes the
        selected implementation depend on import order.
        """
        existing = self._by_op[spec.op]
        for other in existing:
            if other.backend == spec.backend:
                if other != spec:
                    raise ValueError(
                        f"Conflicting kernel registration for op {spec.op!r}, "
                        f"backend {spec.backend.value!r}: "
                        f"{other.target!r} != {spec.target!r}"
                    )
                return spec
        existing.append(spec)
        return spec
```

两个反直觉但正确的性质：**注册不 import 任何东西**——`KernelSpec.target` 是
`"sglang.kernels.ops.sampling.argmax_jit:argmax"` 这样的字符串，真正 `importlib`
发生在第一次调用（`KernelSpec.load()`），所以 `import sglang.kernels` 在纯 CPU
机器上也很快；**同一 `(op, backend)` 的重复注册会被拒**——否则最终选到哪个实现
取决于 import 顺序。

### 5.3 selector：设备能力是硬门槛，不是偏好

```python
# python/sglang/kernels/selector.py:66-83
    if len(specs) == 1:
        return specs[0]

    # Multiple backends: hard-filter by device eligibility.
    platform = _platform()
    eligible = [s for s in specs if s.is_available(platform)]
    if len(eligible) == 1:
        return eligible[0]
    if not eligible:
        raise ValueError(
            f"op {op!r} has no backend usable on device {platform.device.value!r} "
            f"(registered: {[s.backend.value for s in specs]})"
        )
    raise ValueError(
        f"op {op!r} has multiple backends usable on device "
        f"{platform.device.value!r} ({[s.backend.value for s in eligible]}); "
        f"pass backend=... to choose one"
    )
```

模块 docstring 强调"没有优先级排序，也没有偏好启发式"——这是和 attention 后端选择
最大的设计差异：attention 要做性能取舍（Hopper 上 FA3 比 FlashInfer 快），策略
必须写死；算子层只做"能不能跑"的过滤，选不出来就让调用方显式指定，避免"性能由
import 顺序决定"。`get_kernel` 在其上加了 `lru_cache`（platform 在进程内是常量），
第一次调用解析并 import，之后命中缓存（`python/sglang/kernels/selector.py:86-97`）。

### 5.4 Python 侧怎么调：facade + 能力判断

调用方看到的是 `ops.<group>` 里的普通函数，函数内部判断"当前设备能不能用某个
快实现，不能就退 torch"。以采样用的 `argmax` 为例：

```python
# python/sglang/kernels/ops/sampling/__init__.py:155-176
def argmax(logits: torch.Tensor) -> torch.Tensor:
    """Row-wise int64 argmax of ``[rows, vocab]``; a value tie takes the lowest index.

    The CUDA JIT kernel never picks a NaN; the NPU kernel and torch fallback
    preserve torch.argmax's NaN selection.
    """
    import torch

    if logits.is_cuda and PlatformInfo.detect().device_type == "npu":
        if (
            logits.dim() == 2
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and (
                logits.shape[0] <= 64
                or (logits.shape[0] <= 384 and logits.shape[1] >= 65536)
            )
            and logits.shape[1] >= 4096
        ):
            from sgl_kernel_npu.operators.sample import row_argmax
            return row_argmax(logits)
```

三种情况并存：设备专用 kernel（`sgl_kernel_npu`）、torch 回退、JIT。判断条件是
**具体的**（只对 fp32、连续 stride、vocab≥4096 且 rows 在给定范围时用 NPU 核），
不是"有 NPU 就用"。

**这行条件本身可疑，值得在源码里跟进**：`logits.is_cuda` 是 torch 的属性，在
`torch_npu` 的张量上为 `False`，而 `PlatformInfo.detect().device_type` 才是 `"npu"`
（`python/sglang/kernels/spec.py:78`）。两者同时成立的字面含义是"NPU 张量且 is_cuda"，
按 torch 语义不可达——也就是说这个 NPU 分支可能从未被走到，NPU 上实际由后面的
JIT/兜底路径处理。这里按"源码原样 + 标注可疑"处理，不当成正常入口讲。

另一类 op 用 `BaseFusedOp` 组织：一个类里每个 backend 一个 `forward_*`，并强制
一个纯 torch 的 `forward_native` 作为数值参考。第 11 章用到的 `clamp_position`
就是这种（`python/sglang/kernels/ops/attention/clamp_position.py:39-52`）：
`priority = (KernelBackend.JIT, KernelBackend.TORCH)`、`forward_native` 是
`torch.clamp(seq_lens - 1, min=0)`、`forward_jit` 调 JIT 版。注意 `priority` 在这里
是允许的——`BaseFusedOp` 是"多后端择优"，和 `select_kernel` 的"硬过滤"是两套
机制，`python/sglang/kernels/fused_op.py:362-380` 定义 `priority`、`:545` 按它逐个尝试
后端，docstring（`:23-34`）明确区分二者。

### 5.5 plugin kernels：把整个 forward 换掉

最后一类不是"某个 op"，而是"整个模型的 step"。`kernels/plugin_kernels/` 只放契约，
`srt/kernel_plugins/` 放集成：`nvidia/` 对应 `--enable-nvidia-megakernel`
（sgl-nvidia-mega），`amd/` 对应 `--enable-amd-monokernel`（sgl-amd-mono）。

插件通过 entry point 注册 spec，绑定逻辑在 `srt/kernel_plugins/<hw>/binding.py`：
启动时校验 spec 与解析后的配置，不满足就列出全部原因并停服；满足则替换该模型在
spec 覆盖的步骤上的 forward，其余步骤仍走模型自己的实现。所以第 11 章 §4.3 里
`megakernel_can_run_graph` 会成为 `can_run_graph` 的第一个否决条件——插件没覆盖
的 batch 形状不能进图。

## 六、采样的算子化，以及与第 13 章的分工

采样是"每个 token 跑一次、每次只处理一小撮数"的典型，所以几乎全部 kernel 化了。
`Sampler` 里能看到三类调用。

**① greedy：一次 argmax。** 默认路径就是 §5.4 那个 facade：

```python
# python/sglang/srt/layers/sampler.py:197-205
        if sampling_info.facts.all_greedy:
            _trace_e2e_sampler("greedy_enter")
            if _use_aiter and not _disable_aiter_greedy_sample:
                batch_next_token_ids = torch.empty(
                    logits.shape[0], device=logits.device, dtype=torch.int32
                )
                _aiter_greedy_sample(batch_next_token_ids, logits)
            else:
                batch_next_token_ids = sampler_argmax(logits)
```

AMD 上换成 aiter 的 `greedy_sample`，其余走 JIT 的 argmax。注释里还留了一个坑：
aiter 的 greedy 在 all-NaN 行上会返回 `vocab_size`，于是有
`SGLANG_DISABLE_AITER_GREEDY_SAMPLE` 开关。这类"某个 kernel 的边界行为与 torch
不一致"的记录，是算子层代码里最常见的一类注释。

**② 温度 + softmax：融合成一个 kernel。** 非 greedy 时先做 `softmax(logits / T)`，
`Sampler` 调 `sampler_softmax(logits, temperatures, out=logits)`——`out=` 是
in-place 复用，省一次 `[bs, vocab]` 的分配（vocab 32k、bs 512 时是 64MB 级）。

**③ top-k / top-p / min-p：FlashInfer 的 fused sampling。**

```python
# python/sglang/srt/layers/sampler.py:383-399
            backend = get_exec().kernel.sampling_backend
            if sampling_info.sampling_seed is not None:
                # Seeded draws must not depend on the row's batch slot; FlashInfer's seeds do,
                # the torch sampler's hash of (seed, position) does not.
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
```

"有 seed 就强制回 pytorch"这条值得单独记：FlashInfer 的种子生成与 batch 槽位
绑定，同一请求换个槽位会得不同随机数，破坏可复现性；torch 侧
`multinomial_with_seed`（`python/sglang/srt/layers/sampler.py:977`）用 (seed, position) 的哈希，与槽位无关。

**和第 13 章的分工。** 这一章只说"哪个 kernel 被调用、走哪条后端、为什么有这个
分支"；第 13 章讲"这些 kernel 按什么顺序组合、温度与惩罚的数学语义、grammar mask
如何参与、logprob 怎么回填"。一句话：**本章管实现位置，第 13 章管语义顺序。**
比如"top-p 必须在 top-k 重归一化之前"这类规则，本章只引用它作为分支存在的原因，
完整推导在 [第 13 章](../13-sampling/README.md)。

## 七、边界与错误路径

**不支持就是启动失败，不是降级。** 硬约束都写成 `raise`：`trtllm_mla` 非
Blackwell、`cutedsl_mla` 非 SM100、`trtllm_mla` 的 kv dtype 越界。反过来，**软约束
写成 warning + 改参数**：page_size 不合规就被改成 64 或 128，日志里只有一行。

**混合注意力模型的断言。** `attn_backend_wrapper` 一进来就断言"hybrid GDN 不能配
MLA"（`python/sglang/srt/layers/attention/attention_registry.py:419-422`），因为
GDN 的线性注意力与 MLA 的 latent KV 在同一个模型里没有共同实现。

**实验性路径会明说。** hybrid 后端构完会打 warning：hybrid attention backend is
experimental and unstable（`python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:239-242`）。这不是客套——
双后端意味着两套 workspace 与两套 metadata 同时活着，显存比单后端高。

**图捕获的 lint 契约。** 在 `in_graph` 里调 `.item()` 会让捕获失败（
`torch.cuda.graph` 不允许同步点），而这在开发时很难定位。ABC 的 docstring 用
"must NOT"写死禁则，让 review 有依据。

**OOT 平台自己决定一切。** `get_default_attn_backend` 第一个分支就是
`if current_platform.is_out_of_tree(): return current_platform.get_default_attention_backend()`
——树外平台（新的加速卡）完全接管默认选择，主仓不为它写 if。

**算子层的失败模式。** `select_kernel` 在"没有任何后端可用"与"多个都可用的但调用
方没指定"两种情况下抛不同的 `ValueError`，消息里带上已注册的 backend 列表。这比
默默挑一个更容易在生产里定位问题。

**怎么确认最终选了谁。** 说实话：**单后端路径不打日志**（只有 hybrid、OOT 线性注意力、
draft override 三处有 `logger.info`）。可用的三个办法：① 在进程里读
`model_runner.prefill_attention_backend_str` / `decode_attention_backend_str`
（`python/sglang/srt/model_executor/model_runner.py:1255-1256`）或直接看
`model_runner.attn_backend` 的类名；② 看启动日志里有没有"page_size 被改成 64/128"这类
warning——有就说明后端触发过约束覆盖；③ 用 `--attention-backend` 显式钉死，避免
默认策略随硬件/版本漂移。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/layers/attention/attention_registry.py` | 662 行 | 约 30 个后端工厂与 `ATTENTION_BACKENDS` |
| `python/sglang/srt/layers/attention/base_attn_backend.py` | 492 行 | `AttentionBackend` ABC：metadata 契约与 forward 分派 |
| `python/sglang/srt/layers/attention/flashinfer_backend.py` | 3,044 行 | FlashInfer MHA：wrapper 与 indices updater |
| `python/sglang/srt/layers/attention/flashattention_backend.py` | 4,011 行 | FA3/FA4：varlen、page table、scheduler metadata |
| `python/sglang/srt/layers/attention/triton_backend.py` | 3,196 行 | Triton decode/extend：split-KV、lean attention |
| `python/sglang/srt/layers/attention/flashinfer_mla_backend.py` | 1,515 行 | MLA 版 FlashInfer |
| `python/sglang/srt/layers/attention/trtllm_mha_backend.py` | 2,360 行 | TRT-LLM MHA（继承 FlashInfer 后端） |
| `python/sglang/srt/arg_groups/model_override_base.py` | 500+ 行 | `get_default_attn_backend` 与 head_dim 判据 |
| `python/sglang/srt/arg_groups/overrides.py` | 1,600+ 行 | page_size / dtype / 平台约束的覆盖链 |
| `python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py` | 284 行 | 字符串解析、hybrid 组合、查表构造 |
| `python/sglang/kernels/registry.py` | 78 行 | `KernelRegistry` 与 `register_kernel` |
| `python/sglang/kernels/selector.py` | 97 行 | `select_kernel` / `get_kernel` |
| `python/sglang/kernels/spec.py` | 266 行 | `KernelSpec` / `KernelBackend` / 能力要求 |
| `python/sglang/kernels/ops/sampling/` | 4,100+ 行 | softmax / argmax / topk / synthid 等采样算子 |
| `python/sglang/srt/layers/sampler.py` | 1,059 行 | `Sampler` 与采样 kernel 分派 |

## 常见误读

**误读 1："`--attention-backend flashinfer` 只有一个实现。"**
MLA 模型下建 `FlashInferMLAAttnBackend`，MHA 下建 `FlashInferAttnBackend`
（`python/sglang/srt/layers/attention/attention_registry.py:79-97`）。名字是"族"，不是"类"。

**误读 2："page_size 是用户说了算。"**
它被后端反向决定：`flashmla` 强制 64、`trtllm_mla`/`cutedsl_mla` 32 或 64、
`trtllm_mha` 16/32/64/128、非 MLA 的 `fa4` 强制 128
（`python/sglang/srt/arg_groups/overrides.py:1434-1450`、`1568-1594`）。

**误读 3："选后端就是选最快的 kernel。"**
还要满足正确性前置：FlashInfer FA2 的 head_dim 必须是 64 的倍数
（`python/sglang/srt/arg_groups/model_override_base.py:368-378`）、不支 attention sink、trtllm_mha 要求 K/V
等宽。不满足就换，哪怕更慢。

**误读 4："`init_forward_metadata` 只有一个实现。"**
它是三方法契约：`out_graph`（host 逻辑，图外）+ `in_graph`（可捕获 GPU 操作，
图内）。把 `.item()` 写进 `in_graph` 会让捕获失败。

**误读 5："KV 写入是接口里的一个方法。"**
不是。写入发生在各后端的 `forward_decode` / `forward_extend` 里，通过
`kv_layers.layer(id).store(...)` / `store_mla(...)`——MHA 与 MLA 的参数个数都不同。

**误读 6："`sglang.kernels` 是个 kernel 库。"**
它是**命名空间与清单**：注册只写 import 字符串，不 import torch，也不触发编译。
实现在 `ops/<group>`、`jit/`、`aot/`、`plugin_kernels/` 各处。

**误读 7："`select_kernel` 会挑性能最好的实现。"**
它只做设备可用性硬过滤；多个都可用时直接抛错、要求调用方显式指定
（`python/sglang/kernels/selector.py:69-83`）。性能择优只发生在 `BaseFusedOp.priority` 那条路径。

## 自测

1. 说出"选 attention 后端"的四个环节，以及每环的落点文件。
2. H100（CUDA 12.3）上跑 Llama3、开了 EAGLE topk=8，默认后端是什么？为什么不是 FA3？
   B200 上同样配置呢？
3. B200 上跑一个 K/V head_dim 不对称的 MHA 模型，为什么默认是 `fa4` 而不是 `trtllm_mha`？
4. `cutedsl_mla` 为什么必须和别的后端配对出现？在哪一行被强制配对？
5. metadata 为什么拆成 `out_graph` / `in_graph` 两半？各举一个只能放在其中一半的操作。
6. FlashInfer、Triton、FA 三种 metadata 各长什么样？共同点是什么？
7. `KernelRegistry` 为什么不允许同一个 `(op, backend)` 注册两个不同实现？
8. 采样里"有 seed 就强制回 pytorch"这条分支解决什么问题？

<details>
<summary>参考答案</summary>

1. ① 默认选择 `get_default_attn_backend`
   （`python/sglang/srt/arg_groups/model_override_base.py:381`）；② 约束覆盖
   page_size / dtype / 平台（`python/sglang/srt/arg_groups/overrides.py`）；
   ③ 字符串解析 `resolve_attention_backend_strs`
   （`python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:165`）；
   ④ 查表构造（同文件 281 行）+ `ATTENTION_BACKENDS`
   （`python/sglang/srt/layers/attention/attention_registry.py:44`）。

2. 都落到 FlashInfer 或 Triton，而不是 FA3/trtllm_mha。Hopper 与 SM100 两条分支都带
   条件 `is_no_spec_infer_or_topk_one(...)`：EAGLE topk>1 让它为假（要求 topk=1 且
   page_size=1），整段分支被跳过。之后是否 `flashinfer` 还要看三条：有 flashinfer、
   无 attention sink、`flashinfer_fa2_serves_head_dims` 为真；否则 `triton`。

3. 因为 `_sm100_mha_backend` 第一行就判 `has_asymmetric_kv`：trtllm_mha 要求 K/V
   行宽相等，FA4 能把 `v_head_dim` 带过去（`python/sglang/srt/arg_groups/model_override_base.py:346-352`）。

4. 因为它只实现 decode（`assert view.prefill_attention_backend != "cutedsl_mla"`，
   消息是 "CuteDSL MLA only supports decoding for now"）；解析阶段把 prefill 补成
   `trtllm_mla`（`python/sglang/srt/arg_groups/overrides.py:1528-1534`）。

5. 因为 CUDA graph 只能录 GPU 操作，不能录 host 逻辑。只能放 `out_graph` 的：读
   `seq_lens_cpu` 算 `max_seq_len`、按动态形状 `torch.empty` buffer。可以放
   `in_graph` 的：把 `seq_lens` 写进预分配的 `kv_indptr`。

6. FlashInfer 是 wrapper 对象列表（plan 结果在 wrapper 里）；Triton 是裸张量
   （`kv_indptr`/`kv_indices`/`qo_indptr` + split-KV 的 `attn_logits`/`attn_lse`）；
   FA 是 varlen `cu_seqlens_*` + `page_table` + FA3 的 `scheduler_metadata`。
   共同点：每 forward 建一次、每层只读复用。

7. 因为允许覆盖会让"最终选到哪个实现"取决于模块 import 顺序；测试里 reload 模块
   会踩到。相同 spec 重复注册幂等，不同 spec 直接抛 `ValueError`
   （`python/sglang/kernels/registry.py:23-42`）。

8. FlashInfer 的随机种子与 batch 槽位绑定，同一请求换槽位会得不同随机数，破坏
   可复现性；torch 侧 `multinomial_with_seed` 用 (seed, position) 的哈希，与槽位
   无关（`python/sglang/srt/layers/sampler.py:384-388`）。

</details>

## 延伸阅读

- [第 10 章 KV 内存池](../10-kv-memory-pool/README.md)：page_size 与池布局。
- [第 11 章 ModelRunner 与 ForwardBatch](../11-model-runner/README.md)：
  `init_attention_backends` 的四阶段位置，`can_run_graph` 与后端的关系。
- [第 13 章 采样与输出](../13-sampling/README.md)：本章 §六 的下半段。
- [第 16 章 投机解码](../16-speculative/README.md)：`TARGET_VERIFY` 为什么走
  `forward_extend`、draft 的后端如何被覆盖。
- `python/sglang/kernels/README.md`：算子命名空间的完整组织约定与算子组归类规则，
  是本章 §五 的原始出处；`python/sglang/kernels/plugin_kernels/README.md` 讲插件契约。
