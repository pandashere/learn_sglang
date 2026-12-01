# 第 17 章：多模态与 LoRA

多模态请求与纯文本请求在调度器看来是同一个 `Req`、同一个 `ScheduleBatch`、同一次
forward。区别在于：prompt 里有一段 token 在进入 decoder 之前会被替换成视觉/音频
encoder 的输出；以及当请求带着 `lora_id` 时，线性层要在基础权重之外再加一个低秩
增量。前者改变的是**输入 embedding**，后者改变的是**权重**，但两者都不改变调度与
KV cache 的记账方式。

本章要回答五个问题：一张图从 HTTP 请求到 decoder 的 embedding 之间经过哪些进程和
数据结构；`multimodal/` 这个 133 文件的包如何组织模型适配；视觉 encoder 是不是
单独执行、单独用 CUDA Graph、单独 batch；LoRA 适配器如何加载、缓存，以及一个 batch
里混用多个适配器时 GEMM 怎么走；这两条链路与量化、投机解码、前缀缓存之间的兼容
边界到底在哪。

这一章和 [第 6 章 输入处理](../06-input-processing/README.md)的分工：第 6 章讲
`TokenizerManager` 如何把请求变成 `TokenizedGenerateReqInput`，多模态只作为其中
一个字段出现；本章从 `mm_inputs` 开始，一直讲到 encoder 输出如何被 `scatter` 进
`input_embeds`。LoRA 部分与[第 14 章 模型层](../14-model-layers/README.md)的分工：
第 14 章讲 `Linear` 的量化分派，本章讲 LoRA 如何"包"在这些层外面。

## 本课定位

### 你将学会

- 画出 `image_url → processor → 占位符 token → mm_inputs → encoder → input_embeds
  → decoder` 的完整链路，并指出每一步的源码位置。
- 解释多模态占位符为什么不能是全 0 的 pad id，而要绑定内容身份；这与前缀缓存
  命中/隔离的关系。
- 说明 encoder 的执行时机（只在 prefill）、它的独立 CUDA Graph、以及独立 batch/
  独立服务（EPD）两种形态。
- 说出 encoder cache 的键、分层（preprocess / embedding / KV）与淘汰策略。
- 解释 `LoRAManager`、`LoRAMemoryPool`、`LoRABatchInfo` 三者的分工，以及
  `weight_indices + segments + permutation` 如何让一个 GEMM 服务多个适配器。
- 对"LoRA 能不能和量化/投机/前缀缓存一起用"给出**能/不能/有条件**的判断与依据。
- 估算一张 1024×1024 图的视觉 token 数，以及它对 KV 和延迟的影响。

### 前置知识

- [第 6 章 输入处理](../06-input-processing/README.md)：`TokenizerManager`、
  `GenerateReqInput`、`SamplingParams`。
- [第 7 章 调度器](../07-scheduler/README.md)：`ScheduleBatch` 与 `ForwardBatch`
  的关系。
- [第 8 章 RadixAttention 与前缀缓存](../08-radix-cache/README.md)：`extra_key`
  如何参与前缀匹配。
- [第 10 章 model runner](../10-model-runner/README.md)：一次 forward 的输入输出。
- [第 14 章 模型层](../14-model-layers/README.md)：`ColumnParallelLinear` 等基础层。

### 本章不深入

- 图像/视频解码与 resize 的具体实现（`media_io.py`、`qwen_vl_media_processing.py`），
  只在算例里用到 `smart_resize` 的取整规则。
- 视觉 attention 的 kernel 与并行策略，留给第 11 章。
- LoRA 的训练、合并（merge）与导出，本章只讲推理侧的加载与执行。
- 多模态 RL / 数据旁路等训练相关特性，不在课程范围。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 多模态输入 | multimodal inputs | 图像/视频/音频的统称 | `MultimodalInputs` |
| 处理器 | processor | 把原始媒体转成模型输入（像素、帧、特征） | `BaseMultimodalProcessor` |
| 占位符 | placeholder token | prompt 里代表一段媒体、稍后被 embedding 替换的 token | `pad_value` |
| 内容身份 | identity | 媒体内容的摘要，用于缓存键与占位符取值 | `MultimodalDataItem.identity` |
| 特征搬运 | feature transport | 把 processor 产出的张量送到 worker | `transport/` |
| 视觉塔 | vision tower / ViT | 图像编码器 | `get_image_feature` |
| 编码器缓存 | encoder cache | 按内容哈希缓存 encoder 输出 | `EmbeddingCacheController` |
| 低秩适配 | LoRA | 用 A·B 两个小矩阵给基础权重加增量 | `LoRALayer` |
| 适配器 | adapter | 一组 LoRA 权重及其配置 | `LoRAAdapter` |
| 槽位 | slot / buffer id | 适配器权重在显存池中的位置 | `LoRAMemoryPool` |
| 分段 GEMM | segmented GEMM | 一次 kernel 按 adapter 分段计算 | `sgemm_lora_*` |

## 一、两条链路总览

多模态与 LoRA 是两条独立的链路，只在"一次 forward 的输入"处交汇：多模态改
`input_embeds`，LoRA 改每一层的权重增量。

![图 17-1 一张图的旅程：processor → 占位符 → encoder → embedding → decoder](img/fig-1-mm-flow.svg)

图 17-1 一张图的旅程：processor → 占位符 → encoder → embedding → decoder。

多模态链路的五个阶段：

1. **processor（tokenizer 进程）**：解码媒体、调 HF processor 得到 `pixel_values`
   与 `grid_thw`，并把 prompt 里的图片标记展开成 N 个占位符 token。
2. **打包**：`MultimodalDataItem` 带特征与内容身份，随 `mm_inputs` 经 ZMQ 送到
   scheduler；大张量走共享内存/CUDA IPC，不序列化进消息体。
3. **materialize**：scheduler 的入口 rank 调 `MultimodalInputs.from_processor_output`
   构造每请求的 `MultimodalInputs`，再广播给其它 TP rank。
4. **encoder**：prefill 时 `embed_mm_inputs` 按模态收集 items，调
   `get_image_feature` 等函数跑 ViT，得到 `[num_visual_tokens, hidden]`。
5. **拼接**：按占位符位置生成 mask，把视觉 embedding `scatter` 进文本 embedding，
   再送进 decoder。

LoRA 链路则是另一条：

![图 17-2 LoRA 的挂载：管理、内存池、分段 GEMM 与层包装](img/fig-2-lora.svg)

图 17-2 LoRA 的挂载：管理、内存池、分段 GEMM 与层包装。

1. **加载**：`LoRAManager` 读 `adapter_config.json`，校验 rank/target modules，
   把 A/B 切分后写进 `LoRAMemoryPool` 的一个 slot。
2. **准备 batch**：每步把每个请求的 `lora_id` 映射成 `weight_indices`（行 → slot），
   并填 rank/scaling 小数组。
3. **执行**：被包装的线性层先算基础 GEMM，再按 slot 取 A/B 算低秩增量；后端
   （默认 `csgmv`）把 token 按 adapter 排序、切段，一个 kernel 覆盖整个 batch。

## 二、关键数据结构与多模态请求链

| 结构 | 关键字段 | 不变量 / 作用 |
|---|---|---|
| `MultimodalProcessorOutput` | `input_ids`、`mm_items`、`padded_input_ids` | processor 的原始输出，`input_ids` 已含占位符 |
| `MultimodalDataItem` | `modality`、`identity`/`pad_values`、`offsets`、`feature` | 一个媒体一项；`identity` 是缓存键与哨兵来源 |
| `MultimodalInputs` | `mm_items`、`mrope_positions`、`token_modalities` | scheduler 侧物化结果，随 batch 进 worker |
| `LoRAConfig` | `r`、`lora_alpha`、`target_modules`、`use_dora` | 加载时校验；DoRA 被拒绝 |
| `LoRABatchInfo` | `weight_indices`、`seg_lens`/`seg_indptr`、`permutation` | 每步重填；决定 kernel 读哪个 slot |

### 2.1 processor：把媒体变成张量 + 占位符

processor 的入口是 `BaseMultimodalProcessor.process_mm_data_async`
（`python/sglang/srt/multimodal/processors/base_processor.py:761`），
`TokenizerManager` 在 tokenize 之前调用它（`tokenizer_manager.py:1436-1441`）。
返回值是 `MultimodalProcessorOutput`：`input_ids` 已含展开后的占位符，`mm_items`
是每个媒体一个 `MultimodalDataItem`。

`python/sglang/srt/multimodal/processors/base_processor.py:1368-1394`

```python
    def process_and_combine_mm_data(
        self,
        base_output: BaseMultiModalProcessorOutput,
        mm_tokens: MultimodalSpecialTokens,
        processor=None,
        **kwargs,
    ) -> Tuple[List[MultimodalDataItem], torch.Tensor, dict]:
        ...
        processor, tokenizer = self._resolve_processor(processor)

        # Collect all items and categorize them
        all_loaded_data = base_output.organize_results()
        # Handle text-only case
        if not all_loaded_data:
            input_ids = tokenizer(
                base_output.input_text,
                return_tensors="pt",
                add_special_tokens=True,
            ).input_ids.flatten()
            return [], input_ids, {}
```

三个要点。

- **文本请求走同一条函数**。`all_loaded_data` 为空时直接 tokenize 返回，不构造任何
  `mm_items`；这让"多模态服务收到纯文本请求"不需要另一条代码路径。
- **模态先分类再处理**：`organize_results()` 把 images/videos/audios 转成
  `(Modality, data)`，再按模态调用 HF processor。
- **`input_ids` 由 processor 产出**：占位符个数由分辨率决定（1024² 的图在
  Qwen2-VL 里是 1369 个 token），tokenizer 不知道图像尺寸就无法展开。

### 2.2 占位符：不是 padding，是内容身份

`MultimodalDataItem` 的 `pad_value` 看起来像 padding id，实际是**内容哈希派生出的
哨兵值**：

`python/sglang/srt/managers/req_types.py:180-194`

```python
    def set_identity(self, identity: bytes) -> None:
        """Adopt a full 32-byte digest and derive four 62-bit pad sentinels.

        ``hash`` keeps a compatibility scalar, never the embedding-cache key.
        The radix key also binds the full identity in the request namespace.
        """
        if len(identity) != _MM_IDENTITY_BYTES:
            raise ValueError(
                f"multimodal identity must be {_MM_IDENTITY_BYTES} bytes, "
                f"got {len(identity)}"
            )
        self.identity = bytes(identity)
        self.hash = int.from_bytes(identity[:8], byteorder="big", signed=False)
        self.pad_values = _compute_pad_values(self.identity)
        self.pad_value = self.pad_values[0]
```

为什么要这么绕？因为 **RadixAttention 的前缀匹配只看 token id**。如果所有图片的
占位符都用同一个 `<image>` id，那么"同一段 prompt + 不同图片"会被判成同一个前缀，
KV cache 就会被错误复用——KV 里存的是用该图片算出的 K/V；对 Qwen2-VL 这类把视觉
token 直接拼进序列的模型，这些位置的 KV 直接依赖图片内容。SGLang 的解法是：把
32 字节内容摘要摊成 4 个 62 位哨兵，循环填充占位符区间。这样：

- 不同图片 → 不同 token id → radix 前缀自然分叉；同一图片 → 相同 token id →
  可以命中前缀缓存与 embedding cache；
- 4 个哨兵各自保留 62 位；前缀匹配即使只走完一个哨兵，也能区分不同内容。

代价是这些 id 远超词表大小，所以 `embed_mm_inputs` 取 embedding 前要 `clamp_` 到
词表范围（见 §2.4），否则 `embed_tokens` 会越界。

### 2.3 `mm_inputs` 的传输：只传指针，不传像素

`TokenizedGenerateReqInput` 里 `mm_inputs` 的类型是
`Optional[MultimodalProcessorOutput]`（`managers/io_struct.py:1207-1214`）。
大张量不直接走 ZMQ 的 msgpack，而是先被包装：

`python/sglang/srt/managers/io_struct.py:1332-1340`

```python
    def wrap_pickle_fields(self):
        self.mm_inputs = wrap_object_fields_as_pickle(self.mm_inputs)
        self.positional_embed_overrides = wrap_object_fields_as_pickle(
            self.positional_embed_overrides
        )
        self.time_stats = wrap_as_pickle(self.time_stats)

    def unwrap_pickle_fields(self):
        self.mm_inputs = unwrap_object_fields_from_pickle(self.mm_inputs)
```

`wrap_object_fields_as_pickle` 会把 `MultimodalDataItem.feature` 换成共享内存或
CUDA IPC 的句柄（取决于 `--mm-feature-transport`：`cpu` / `cuda_ipc` /
`cuda_vmm`，见 `multimodal/transport/feature_transport.py:20-50`）。调度器侧收到
后由 `MultimodalInputs.from_processor_output` 重建：

`python/sglang/srt/managers/req_types.py:652-666`

```python
        # try reconstructing from cuda-ipc
        reconstruct_device = None
        try:
            for mm_item in mm_items:
                if (
                    mm_item.has_cuda_ipc_proxy()
                    and not mm_item.can_defer_cuda_ipc_feature_reconstruction()
                ):
                    if reconstruct_device is None:
                        reconstruct_device = torch.cuda.current_device()
                    mm_item.reconstruct(reconstruct_device)
        except BaseException:
            for mm_item in mm_items:
                mm_item.release_transport_proxies()
            raise
```

**只有入口 rank 做 materialize**：`scheduler.py:3280-3294` 说明，TP>1 时每个 rank
重复重建会占满主线程、拖慢 kernel launch，所以入口 rank 构造后广播。

### 2.4 encoder：只在 prefill 跑，输出 scatter 进 embedding

decoder 的入口在模型 `forward` 里：Qwen2-VL 调用
`general_mm_embed_routine`，后者先 `prepare_mm_inputs`，再调 language model：

`python/sglang/srt/managers/mm_utils.py:824-843`

```python
    input_embeds = prepare_mm_inputs(
        input_ids,
        forward_batch,
        language_model,
        kwargs,
        multimodal_model,
        data_embedding_funcs,
        placeholder_tokens,
        use_deepstack,
        feature_dtypes,
    )

    with torch.profiler.record_function("sglang.vlm.language_model_prefill"):
        hidden_states = language_model(
            input_ids=None,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )
    return hidden_states
```

`prepare_mm_inputs` 用一个条件决定是否跑 encoder（`managers/mm_utils.py:659-663`）：

```python
    is_mm_extend = (
        not forward_batch.forward_mode.is_decode()
        and not forward_batch.forward_mode.is_target_verify()
        and forward_batch.contains_mm_inputs()
    )
```

也就是说，**decode 步和投机 verify 步不会重新跑 ViT**：视觉 token 的 KV 已经在
prefill 时写进 cache，decode 只需要文本位置。这是"encoder 只执行一次"的实现方式，
不是靠额外的标记位，而是靠 forward mode。

真正的 encoder 调用在 `embed_mm_inputs` 里，按模态分组：

`python/sglang/srt/managers/mm_utils.py:426-470`

```python
    for modality in Modality.all():
        items = [
            item for item in item_flatten_list if item.is_modality(modality=modality)
        ]
        embedder = (
            None
            if data_embedding_func_mapping is None
            else data_embedding_func_mapping.get(modality, None)
        )
        if embedder is None:
            # "image", "video", etc
            modality_id = modality.name.lower()
            embedder = getattr(multimodal_model, f"get_{modality_id}_feature", None)
        if len(items) != 0:
            assert embedder is not None, f"no embedding method found for {modality}"
            placeholder_tensor = _sorted_pad_values_tensor(
                items=items, device=input_ids.device
            )
            ...
            embedding, mask, input_ids = get_embedding_and_mask(
                data_embedding_func=embedder,
                embedding_items=items,
                placeholder_tensor=placeholder_tensor,
                input_ids=input_ids,
                items_size=items_size,
                prefix_length=extend_prefix_lens,
                extend_length=extend_seq_lens,
                items_offset_list=items_offsets,
            )
```

模型只需要实现 `get_image_feature(items)`（Qwen2-VL 的实现见
`models/qwen2_vl.py:470-479`：拼 `pixel_values`、拼 `grid_thw`、调 `self.visual`），
就能接入整条链路。`get_embedding_and_mask` 负责"哪些位置要替换"：

`python/sglang/srt/managers/mm_schedule.py:707-718`

```python
def _get_multimodal_mask(
    input_ids: torch.Tensor, placeholder_tensor: torch.Tensor
) -> torch.Tensor:
    # Sorted lookup: never syncs the host (unlike unique()).
    # ...
    placeholders = placeholder_tensor.to(input_ids.dtype)
    idx = torch.searchsorted(placeholders, input_ids)
    idx.clamp_(max=placeholders.numel() - 1)
    return (placeholders[idx] == input_ids).unsqueeze(-1)
```

mask 是 `[seq_len, 1]` 的 bool，表示"这一行是占位符"。随后 `input_ids.clamp_` 到
词表范围、取文本 embedding，最后 `_scatter_mm_embedding(dest, mask, src)` 把 encoder
输出按行覆盖进去。clamp 必须在 `embed_tokens` 之前，scatter 必须在文本 embedding
之后——顺序反了会越界或覆盖错行。

## 三、`multimodal/` 的结构

`python/sglang/srt/multimodal/` 有 133 个 `.py`，按职责可以分成六层（目录以
`find` 结果为准）：

| 子目录/文件 | 规模 | 职责 |
|---|---|---|
| `processors/` | 75 个文件（含子目录） | 每个模型族的 processor：`qwen_vl.py`、`internvl.py`、`llava.py`、`whisper.py`… |
| `processors/base_processor.py` | 约 1700 行 | 注册、媒体加载、占位符展开、`process_and_combine_mm_data` |
| `cache/` | 4 个文件 | 预处理缓存（`preprocess_cache.py`）、内容摘要（`digest.py`、`identity.py`） |
| `transport/` | 6 个文件 | `cpu`/`cuda_ipc`/`cuda_vmm` 三种特征搬运、内存池、接收预算 |
| `vit_cuda_graph_runner.py` | 476 行 | ViT 的独立 CUDA Graph；另有 InternVL/Kimi 的专用 runner |
| `evs/` | — | 视觉 token 剪枝（EVS），会改变实际 token 数 |

注册机制是"类自己声明模型"：processor 类里写 `models = [Qwen2VLForConditionalGeneration]`，
`managers/multimodal_processor.py:24-49` 用 `pkgutil` 扫描 `processors/` 下所有模块，
把 `models` 里的每个架构登记进 `PROCESSOR_MAPPING`；`get_mm_processor_cls` 再用
`hf_config.architectures` 查表（同文件 `52-87`）。所以新增一个模型的支持 = 新增一个
processor 文件 + 在类里写 `models`，不需要改注册中心。

`cache/` 与 `transport/` 是这一版新增的两个横切层，值得单独记：

- **cache** 解决"同一张图在一个服务里被反复预处理"：`MultimodalPreprocessCache`
  是一个按字节计费的 CPU LRU，键是"媒体内容摘要 + processor fingerprint"，
  单飞（single-flight）避免并发 miss 重复计算。每个 tokenizer worker 一份，
  总预算按 worker 数均分（`base_processor.py:287-301`）。
- **transport** 解决"processor 在 CPU 进程、encoder 在 GPU worker"：`cpu` 模式把
  特征放共享内存；`cuda_ipc`/`cuda_vmm` 让特征留在 GPU，用 IPC 句柄传递，省掉
  H2D。选错模式的代价是每张图多一次 PCIe 拷贝。

## 四、encoder 的独立执行与缓存

### 4.1 独立的 CUDA Graph

ViT 与 decoder 的 CUDA Graph 是分开的。`ViTCudaGraphRunner` 只捕获
"blocks + merger + deepstack merger"这一段：

`python/sglang/srt/multimodal/vit_cuda_graph_runner.py:30-43`

```python
class ViTCudaGraphRunner:
    """Generic ViT CUDA Graph Runner.

    This runner captures the "blocks + merger + deepstack merger (optional)" part
    of a vision transformer into a CUDA graph and replays it for identical shapes.

    ...
    """
```

它的 key 是**patch 序列长度 S**（以及 `cu_seqlens` 的分段模式）：同一张图重复出现
时直接 replay，换分辨率就重新 capture。这与 decoder 的 CUDA Graph 是两套图、两套
静态 buffer，互不影响。默认关闭，需要 `SGLANG_VIT_ENABLE_CUDA_GRAPH=1`
（`environ.py:2016`）。

必须独立：decoder 图以 batch/token 数为 key、输入是 `input_ids`/`positions`；ViT
输入是 `pixel_values [num_patches, C*T*P*P]` 加 `grid_thw`。两者没有共同 key，共用
还会让 decoder 的静态 buffer 被 ViT 中间激活撑大。

### 4.2 独立 batch：一步内所有图拼一次 ViT

encoder 的 batch 不是"每个请求一次"，而是"这个调度步内所有 cache miss 的图拼成
一次 ViT 调用"。`mm_schedule.py` 的注释写得很直接：

```text
    # Phase 1: batch encode all per-image cache misses in ONE ViT call
```

（`python/sglang/srt/managers/mm_schedule.py:666-671`。）这与 decoder 的
continuous batching 是同一个思想，只是作用在 encoder 上：把多个请求的 patch 拼成
一个 `[total_patches, dim]`，用 `cu_seqlens`（每张图的 patch 数）隔开，一次 forward
算完。已经命中 embedding cache 的图不会进这个 batch。

ViT CUDA Graph 以 S 为 key，是因为一次 encoder batch 的总 patch 数随"几张图、每张
多大"变化，想 replay 就必须固定 S。

### 4.3 独立服务：EPD 中的 encoder

当 `--encoder-only` / `--language-only` 启用时，encoder 从"prefill 进程里的一段
代码"变成独立服务：encoder server 只跑视觉编码，接收图片、返回 embedding；
language server 只加载语言模型，通过 `--encoder-urls` 拿到 embedding。这就是
Encoder-Prefill-Decode（EPD）三段式（`docs/docs/advanced_features/` 下的 `epd_disaggregation.mdx`）。

这条路径的意义是**独立扩缩容**：图片多时加 encoder 副本，长文本多时加 prefill/
decode 副本。代价是 embedding 要跨进程/跨机传输；`--encoder-transfer-backend`
控制传输方式（`zmq_to_scheduler`、`zmq_to_tokenizer`、`mooncake`）。

### 4.4 encoder cache 的键与淘汰

这里有**三层**不同的缓存，键与淘汰策略各不相同：

| 层 | 键 | 存储 | 淘汰 |
|---|---|---|---|
| 预处理缓存 | 媒体内容摘要 + processor fingerprint | CPU，按字节计费 | LRU，每 worker 分预算 |
| embedding 缓存 | 完整内容身份（`mm_hash`） | GPU/CPU 分页池 + 可选 Mooncake 全局存储 | 每池 LRU + `ref_count` 引脚 |
| KV cache | token id（含占位符身份）+ `extra_key` | RadixAttention | 见第 8 章 |

embedding 缓存的条目结构是"分页 + 引脚"：

`python/sglang/srt/mem_cache/embedding_cache_controller.py:214-237`

```python
class EmbeddingCacheEntry:
    hash: str
    modality: object
    num_tokens: int
    dim: int
    page_runs: List[PageRun]
    state: EntryState
    ref_count: int = 0

    @property
    def page_ids(self) -> List[int]:
        return [page_id for run in self.page_runs for page_id in run.page_ids()]

    def pin(self):
        self.ref_count += 1

    def unpin(self):
        if self.ref_count <= 0:
            logger.warning("unpin called with ref_count=0 for %s", self.hash)
            return
        self.ref_count -= 1

    def is_evictable(self) -> bool:
        return self.state == EntryState.READY and self.ref_count == 0
```

它按"页"分配（`TARGET_PAGE_BYTES = 256 KiB`，`page_size` 由 hidden dim 反推），
vision（含视频）与 audio 各一个池，vision 占 80%（`VISION_POOL_RATIO = 0.8`）。淘汰队列是
每池一个 `EvictableLRU`（同文件 `128-160`），`pop_oldest()` 取最久未用；正在被
请求引用的条目 `ref_count > 0`，不可淘汰。条目状态是 `FILLING`/`READY`，只有
`READY` 才可淘汰——避免把"正在写入"的页回收。

全局存储层（`--enable-mm-global-cache`）用 Mooncake 存同样的条目，键是
`emb_<mm_hash>`（`embedding_store.py:58-59`）。本地池承载当前实例的副本，所以
"命中全局缓存"仍要占据本地页，只是省掉了 ViT 计算。

## 五、LoRA：加载、缓存与多适配器执行

### 5.1 加载：配置、校验、切分

`LoRAManager` 的构造参数包括基础模型、`max_loras_per_batch`、`lora_backend`、
初始 `lora_paths`（`lora/lora_manager.py:69-151`）。加载一个适配器的路径是：

1. `LoRAConfig(path)` 读 `adapter_config.json`，取出 `r`、`lora_alpha`、
   `target_modules`、`use_dora`（`lora/lora_config.py:25-60`）。
2. `validate_new_adapter` 检查 pool 能否支持这个 shape（rank 在 `max_lora_rank`
   内、target modules 在允许集合内）、名字是否重复；**带新增词表的 adapter 与
   DoRA adapter 会被直接拒绝**（`lora_manager.py:339-347`）。
3. `load_lora_weights` 把权重读进 CPU 的 `LoRAAdapter`（`lora_manager.py:919-939`），
   按 `target_modules` 切分；真正进显存池是之后 `fetch_new_loras` →
   `memory_pool.prepare_lora_batch` 按需拷贝。

`LoRAConfig` 会先过滤 `added_tokens.json` 中小于基础词表大小的 token
（`lora_config.py:47-56`）；过滤后若仍有新增 token，第 2 步就会拒绝加载。

### 5.2 适配器缓存：显存池 + 淘汰策略

"缓存"在这里不是字典，而是一个**固定大小的显存池**：`max_loras_per_batch` 个
slot，每个 slot 存一整套 A/B 权重。池满时要淘汰一个 adapter：

`python/sglang/srt/lora/mem_pool.py:794-845`

```python
        def get_available_buffer_slot():
            # 1. Prioritize empty slots
            for buffer_id in range(self.max_loras_per_batch):
                if self.buffer_id_to_uid[buffer_id] == EMPTY_SLOT:
                    return buffer_id

            # 2. Memory pool is full, need to evict using policy
            candidates = set()
            for buffer_id in range(self.max_loras_per_batch):
                uid = self.buffer_id_to_uid[buffer_id]
                # Skip if this adapter is needed by current batch
                if uid in cur_uids:
                    continue
                # Skip if this adapter is pinned
                if uid is not None:
                    lora_ref = lora_refs.get(uid)
                    if lora_ref and lora_ref.pinned:
                        continue
                candidates.add(uid)
            ...
            victim_uid = self.eviction_policy.select_victim(candidates_to_use)
            ...
            return victim_buffer_id
```

三条不变量：

- **当前 batch 需要的 adapter 不能被淘汰**（`uid in cur_uids` 直接跳过）；
- **pinned adapter 不能被淘汰**（`--lora-paths` 里 `pinned: true`，用于常驻的热点）；
- **优先淘汰 LoRA，其次才淘汰 base（`None`）**。`None` 代表基础模型那一份权重；
  只有整个 batch 全是 LoRA 请求、没有别的 adapter 可淘汰时，才会动 base。

淘汰策略由 `--lora-eviction-policy` 选（`lora/eviction_policy.py`），默认 LRU：
`mark_used` 在每次 `prepare_lora_batch` 时刷新时间戳，`select_victim` 取最久未用。
`buffer_id_to_uid` 与 `uid_to_buffer_id` 是双向表，`load_lora_weight_to_buffer`
负责把权重拷进 slot；拷之前会清理该 slot 的旧残值（注释明确提到"避免被淘汰的
高 rank adapter 的残值污染新 adapter"）。

### 5.3 一个 batch 多个适配器：weight_indices + 分段 GEMM

Pure LoRA 的数学是 `y = xW + (x·A)·B * scaling`；一个 batch 里每个请求的
`lora_id` 可能不同，所以
`A`/`B` 是"按行不同"的。SGLang 的做法不是循环每个请求，而是：

1. 给每个请求分配一个 `weight_indices[i]`（它在池里的 slot）；
2. 把所有 token 按 slot 排序，得到 `permutation`；
3. 按 slot 切出 `segments`（每段的 token 数、起始偏移）；
4. 一次 segmented GEMM，kernel 在段内读同一个 slot 的 A/B。这套做法即 Punica 的
   batched segmented GEMM（`lora_manager.py:16` 的版权注释引用了该论文）。

排序与分段在 triton 后端的 `_build_sgemm_routing` 里（`csgmv` 的 chunked 版本思路
相同，只是把段再按 `max_lora_chunk_size` 切小）：

`python/sglang/srt/lora/backend/triton_backend.py:469-509`

```python
    def _build_sgemm_routing(
        self,
        batch_info: LoRABatchInfo,
        out: Optional[LoRABatchInfo] = None,
    ) -> LoRABatchInfo:
        """Sort tokens by adapter and build merged segments for sgemm LoRA."""
        bs = batch_info.bs
        mlpb = self.max_loras_per_batch
        wi = batch_info.weight_indices[:bs]

        perm = torch.argsort(wi, stable=True).to(torch.int32)
        sorted_wi = wi[perm]
        adapter_ids = torch.arange(mlpb, device=wi.device, dtype=torch.int32)
        seg_starts = torch.searchsorted(sorted_wi, adapter_ids)
        seg_ends = torch.searchsorted(sorted_wi, adapter_ids, right=True)
        seg_lens = seg_ends - seg_starts
        ...
        seg_indptr = torch.zeros(mlpb + 1, dtype=torch.int32, device=wi.device)
        seg_indptr[1:] = torch.cumsum(seg_lens, dim=0)
        return LoRABatchInfo(
            bs=mlpb,
            use_cuda_graph=False,
            num_segments=mlpb,
            seg_lens=seg_lens,
            seg_indptr=seg_indptr,
            max_len=bs,
            weight_indices=adapter_ids,
            lora_ranks=batch_info.lora_ranks[:mlpb].clone(),
            scalings=batch_info.scalings[:mlpb].clone(),
            permutation=perm,
        )
```

manager 传给后端的是 `[bs]` 的 `weight_indices`（每行一个 slot）；routing 之后的
`LoRABatchInfo` 里，`weight_indices` 变成 `[max_loras_per_batch]` 的 adapter id，
`seg_lens`/`seg_indptr` 描述每段的长度与偏移。`permutation` 记录"排序后的第 j 个
token 原来在第 perm[j] 行"，输出时按它还原。

这三个数组就是 `LoRABatchInfo` 的核心字段（`lora/utils.py:53-110`）。`LoRAManager`
在每步 `prepare_lora_batch` 里填它们：

`python/sglang/srt/lora/lora_manager.py:534-558`

```python
        base_weight_index = self.memory_pool.uid_to_buffer_id.get(None, 0)
        weight_indices = [base_weight_index] * len(forward_batch.lora_ids)
        lora_ranks = [0] * self.max_loras_per_batch
        scalings = [0] * self.max_loras_per_batch
        for i, uid in enumerate(forward_batch.lora_ids):
            if uid not in self.memory_pool.uid_to_buffer_id:
                continue
            weight_indices[i] = self.memory_pool.get_buffer_id(uid)
        for uid in active_lora_ids:
            if uid is None:
                continue
            weight_index = self.memory_pool.get_buffer_id(uid)
            lora = self.loras[uid]
            lora_ranks[weight_index] = lora.config.r
            scalings[weight_index] = lora.scaling
        ...
        self.lora_backend.prepare_lora_batch(
            forward_batch,
            weight_indices,
            lora_ranks,
            scalings,
            use_decode_cuda_graph,
            use_prefill_cuda_graph=use_prefill_cuda_graph,
        )
```

注意 base 请求（`lora_ids[i] is None`）的 `weight_index` 是 `None` 的 slot，
`lora_ranks[base] = 0`、`scalings[base] = 0`。kernel 用 rank=0 表示"这一段跳过
LoRA 增量"，于是**同一个 kernel 同时处理带 adapter 和不带 adapter 的行**，不需要
把 batch 拆开。

### 5.4 层包装：先 base GEMM，再加低秩增量

`BaseLayerWithLoRA` 是 `nn.Module` 的薄包装，把原层挂在 `base_layer` 上；真正
做增量的是子类的 `apply_lora`：

`python/sglang/srt/lora/layers.py:494-503`

```python
    def apply_lora(self, base_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lora_a_output = self.lora_backend.run_lora_a_sgemm(x, self.A_buffer)
        lora_output = self.lora_backend.run_lora_b_sgemm(
            x=lora_a_output,
            weights=self.B_buffer,
            output_offset=self.output_offset,
            output_offset_cpu=self.output_offset_cpu,
            base_output=base_output,
        )
        return lora_output
```

`run_lora_a_sgemm` 是 `x @ A^T`（降维到 rank），`run_lora_b_sgemm` 是
`lora_a_output @ B^T`（升回输出维度）并**加到 `base_output` 上**。`output_offset`
用于 fused QKV / gate_up 这种"一个 base 层对应多个 LoRA 切片"的情况：B 的输出
要写到 `base_output` 的对应列区间。

包装层还负责"什么时候跳过"：

- `lora_active` 为假（无 adapter 且不在 capture adapter-capable graph）时直接走
  `base_fn()`；
- DP attention 的 idle forward 没有 batch metadata，`batch_info is None` 保证走
  base 路径；
- 有 adapter 时先 `start_lora_a_overlap`（若后端支持），让 A 的 GEMM 与 base GEMM
  重叠。

## 六、兼容性边界：能 / 不能 / 有条件

这一节全部以源码里的启动校验为准，不靠文档或经验。

| 组合 | 结论 | 依据 |
|---|---|---|
| LoRA + 前缀缓存 | **能，但有隔离** | `Req` 把 `lora_id` 拼进 `extra_key`，不同 adapter 不共享 KV 前缀 |
| LoRA + 量化 | **有条件** | dense LoRA 走 base 层的 `quant_method`；MoE LoRA 只支持 unquantized / FP8 / ModelOpt NVFP4（后者必须 `lora_marlin`） |
| LoRA + 投机解码 | **有条件** | 只允许 NGRAM / EAGLE / EAGLE3 / DFLASH / DSPARK；禁自适应、DSPARK 要求静态 ragged、禁 overlap plan stream |
| LoRA + chunked prefill | **能** | 每个 chunk 都是一次新的 extend forward，`prepare_lora_batch` 每步重填 `LoRABatchInfo` |
| LoRA + DP attention | **有条件** | backend 必须支持 DP attention、`--attn-dp-size == --tp-size`，且 adapter 必须 pinned |
| LoRA + DoRA | **不能** | `validate_new_adapter` 直接拒绝 `use_dora` |
| LoRA + CUDA Graph | **能** | decode graph 的 `weight_indices` 是静态 buffer，每步原地更新 |

前缀缓存的隔离值得展开。KV 里存的是"用 adapter 权重算出的 K/V"，所以两个不同
adapter 的同一段文本绝不能共享 KV。代码没有在 radix tree 上做特殊标记，而是在
请求层把命名空间拼进 key：

`python/sglang/srt/managers/req.py:443-452`

```python
        # Extra key for caller-defined request classification.
        if lora_id is not None:
            extra_key = (
                extra_key or ""
            ) + lora_id  # lora_id is concatenated to the extra key

        self.extra_key = extra_key
        self.cache_salt = cache_salt or None
        self._user_cache_salt = self.cache_salt
        self.lora_id = lora_id
```

`extra_key` 参与 radix key，所以"同文本 + 不同 lora"从第一层节点就不匹配；副作用
是**adapter 一换，缓存命中率归零**，这是正确性换来的代价。

投机解码的校验更细：

`python/sglang/srt/arg_groups/lora_hook.py:237-261`

```python
def check_lora_speculative_compatibility(server_args: Any):
    """Validate LoRA + speculative decoding combinations.

    Adapters apply to the target only; a shared draft runs unadapted.
    Matches resolved algorithm names (NEXTN has collapsed to EAGLE).
    """
    cfg = resolving_view(server_args)
    if cfg.speculative_algorithm in ["NGRAM", None]:
        return

    # These algorithms present a uniform per-request token width during
    # verify, which is what the LoRA segment layout assumes.
    lora_spec_algorithms = ("EAGLE", "EAGLE3", "DFLASH", "DSPARK")
    if cfg.speculative_algorithm not in lora_spec_algorithms:
        promoted = (
            " (NEXTN/EAGLE with a Gemma4 assistant draft is automatically "
            "promoted to FROZEN_KV_MTP, which does not support LoRA)"
            if cfg.speculative_algorithm == "FROZEN_KV_MTP"
            else ""
        )
        raise ValueError(
            "LoRA is only compatible with NGRAM, EAGLE, NEXTN, EAGLE3, "
            "DFLASH, or DSPARK speculative decoding, not "
            f"{cfg.speculative_algorithm}{promoted}."
        )
```

关键句是注释：**adapters 只作用于 target，draft 不带 adapter**。所以
`DSPARK`/EAGLE 这类"draft 也跑 target 权重"的算法要额外限制——例如
`--speculative-adaptive` 会换 draft 配置、但不重建 LoRA CUDA Graph 元数据，因此
被禁（同文件 `274-279`）。

## 七、算例：一张 1024×1024 的图要多少视觉 token

以 Qwen2-VL 系列的 processor 为例（`qwen_vl_media_processing.py`）：

- `IMAGE_FACTOR = 28`，即边长必须是 28 的倍数（`patch_size=14` ×
  `spatial_merge_size=2`）；
- `smart_resize` 先把 h/w 各自 `round` 到 28 的倍数（`qwen_vl_media_processing.py:57-88`）；
- ViT 用 14×14 的 patch（`Qwen2VisionPatchEmbed`，`models/qwen2_vl.py:155-177`）；
- merger 做 2×2 空间合并（`Qwen2VisionPatchMerger`，同文件 `180-200`），
  所以 4 个 patch 变 1 个视觉 token。

对 1024×1024：

```text
h_bar = round(1024 / 28) * 28 = 37 * 28 = 1036
w_bar = 1036
patches = (1036/14) * (1036/14) = 74 * 74 = 5476
visual_tokens = 5476 / (2*2) = 1369
```

也就是**一张 1024² 的图约等于 1369 个视觉 token**。注意这不是"一个像素一个
token"：token 数只取决于 resize 后的边长，公式是
`ceil(H/28) * ceil(W/28)`（边长已是 28 的倍数时就是整除）。

对 KV 的影响可以直接算。以 Qwen2-VL-7B 的公开 config（28 层、4 个 KV head、
head_dim 128）为例，bf16 下每个 token 的 KV 字节数是：

```text
per_token = 2(K,V) * 28(层) * 4(head) * 128(dim) * 2(字节) = 57,344 B = 56 KiB
1369 * 56 KiB ≈ 74.9 MiB
```

一张图就占掉约 75 MiB 的 KV，相当于 1369 个文本 token。对延迟的影响分两段：

- **TTFT**：多一次 ViT forward（约 5.5k patch 过 32 层）+ 1369 个 token 的 LM
  prefill。ViT 是主要增量，且随图片数量线性增长。
- **TPOT**：decode 每步的 KV 读取量与 batch 内 token 数成正比；图片把 context
  拉长，间接抬高每步 attention 成本。单张图下 TPOT 变化不大，但并发多图时 KV
  显存会显著压缩可并发的请求数。

若开 EVS（`multimodal/evs/`）做视觉 token 剪枝，实际 token 数会小于 1369。

## 八、边界、并发与错误路径

- **encoder 失败**：processor 侧异常被包成请求级错误；EPD 下
  `_MultimodalInputProcessingError` 在入口 rank 广播，避免各 rank 状态不一致。
- **特征搬运的生命周期**：CUDA IPC 的 buffer 由 `release_transport_proxies` 释放；
  `prepare_mm_inputs` 在 prefill 结束后把 GPU 特征 offload 回 CPU（
  `mm_utils.py:731-769`），给 chunked prefill 的后续 chunk 兜底——embedding cache
  是 best-effort，miss 时要能重算。
- **chunked prefill**：一个请求的 prefill 可能跨多个 batch，`embed_mm_inputs` 用
  `extend_prefix_lens`/`extend_seq_lens` 只处理落在当前 chunk 内的占位符；若
  embedding 长度与占位符数不一致，`_adjust_embedding_length` 会截断并 warning，
  而不是静默错位（`mm_schedule.py:740-768`）。
- **LoRA 池满**：`prepare_lora_batch` 找不到可淘汰的 slot 时抛 `ValueError`，
  提示"活跃（pinned）adapter 数必须小于 `max_loras_per_batch`"。这是启动配置
  错误，不是运行时可以恢复的状态。
- **LoRA + CUDA Graph**：decode graph 的 `weight_indices` 是静态 buffer，每步原地
  写；adapter 集合变化只更新内容，不重新 capture。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/multimodal/processors/base_processor.py` | 约 1700 行 | processor 基类、媒体加载、占位符展开、合并 |
| `python/sglang/srt/multimodal/processors/` | 75 个文件 | 各模型族的 processor |
| `python/sglang/srt/multimodal/cache/preprocess_cache.py` | 约 400 行 | 预处理缓存：字节计费 LRU + 单飞 |
| `python/sglang/srt/multimodal/transport/feature_transport.py` | 约 150 行 | cpu / cuda_ipc / cuda_vmm 特征搬运 |
| `python/sglang/srt/managers/mm_utils.py` | 890 行 | 占位符填充、mask、encoder 调用、embedding 拼接 |
| `python/sglang/srt/managers/mm_schedule.py` | 约 900 行 | 按请求切 chunk、批量 encoder、mask |
| `python/sglang/srt/managers/req_types.py` | 约 800 行 | `MultimodalDataItem`、`MultimodalInputs` |
| `python/sglang/srt/multimodal/vit_cuda_graph_runner.py` | 476 行 | ViT 独立 CUDA Graph |
| `python/sglang/srt/mem_cache/embedding_cache_controller.py` | 约 1100 行 | embedding 分页池、LRU、pin、预取/插入 |
| `python/sglang/srt/lora/lora_manager.py` | 1252 行 | 加载/校验/卸载、每步 batch 准备 |
| `python/sglang/srt/lora/mem_pool.py` | 1609 行 | slot 分配、淘汰、权重搬运 |
| `python/sglang/srt/lora/backend/triton_backend.py` | 约 700 行 | 排序分段、sgemm 调用、CUDA Graph batch info |

## 常见误读

1. **"多模态 token 就是 `<image>` 这个特殊 token"** → prompt 里是一串占位符，
   数量由分辨率决定；它们的 id 是内容哈希派生的哨兵，不是词表里的 `<image>`。
2. **"图片 embedding 在 decode 每步都重新算"** → 只在 prefill/extend 且
   `contains_mm_inputs()` 时算；decode 与 verify 都跳过（`mm_utils.py` 的
   `is_mm_extend`）。
3. **"encoder 和 decoder 共用一张 CUDA Graph"** → 两套图、两套静态 buffer；
   ViT 图以 patch 数 S 为 key，默认关闭。
4. **"LoRA 适配器是每步从 CPU 加载的"** → 常驻显存池的 slot；池满才按 LRU/
   pinned 规则淘汰，每步只更新 `weight_indices` 等元数据。
5. **"batch 里每个 adapter 都要单独跑一遍 GEMM"** → 排序 + 分段，一个 segmented
   GEMM 覆盖所有 adapter；base 行用 rank=0 混在同一 kernel 里。
6. **"LoRA 和前缀缓存天然兼容"** → 能一起用，但 `lora_id` 进 `extra_key`，
   不同 adapter 不共享前缀；换 adapter 命中率归零是正确性要求，不是 bug。
7. **"LoRA 可以配任意投机算法"** → 只允许 NGRAM/EAGLE/EAGLE3/DFLASH/DSPARK，
   且 draft 不带 adapter；自适应、DSPARK 非静态 ragged 等组合会被启动校验拒绝。
8. **"1024×1024 的图就是 1024 个视觉 token"** → Qwen2-VL 的 28 像素合并粒度下是
   1369 个；换模型/patch/merge 配置数字就变。

## 自测

1. 一张图从 `image_url` 到 `input_embeds` 经过哪几个进程、哪几个数据结构？哪些
   步骤只在入口 rank 执行？
2. 为什么多模态占位符要用内容哈希派生的哨兵，而不是统一的 `<image>` id？如果用
   统一 id，前缀缓存会出什么问题？
3. `mm_inputs` 里的 `pixel_values` 是怎么跨进程到 worker 的？`cpu` 与 `cuda_ipc`
   两种模式差在哪？
4. encoder 为什么不在 decode 步重新执行？代码里靠哪个条件保证？
5. ViT 的 CUDA Graph 为什么不能和 decoder 共用？它的 graph key 是什么？
6. embedding 缓存的三层结构分别是什么？哪一层用 `ref_count` 防止淘汰？
7. 一个 batch 里混了 3 个 adapter 和若干 base 请求，`weight_indices`、`segments`、
   `permutation` 分别长什么样？kernel 怎么知道某一行不做 LoRA？
8. LoRA 与投机解码、量化、前缀缓存分别能不能一起用？各举一条源码依据。

<details>
<summary>参考答案</summary>

1. HTTP → tokenizer 进程的 processor（解码媒体、展开占位符）→ ZMQ 送
   `TokenizedGenerateReqInput.mm_inputs` → scheduler 入口 rank
   `from_processor_output` 并广播 → worker 在 prefill 时 `embed_mm_inputs` 调
   encoder → scatter 进 `input_embeds` → decoder。materialize 只在入口 rank。
2. 前缀匹配只看 token id；统一 id 会让"同 prompt 不同图"命中同一段 KV，而复用的
   KV 是用另一张图算出来的。哈希哨兵让不同图从第一个占位符就分叉，同图仍可命中。
3. 特征被 `wrap_object_fields_as_pickle` 换成共享内存/CUDA IPC 句柄，随
   `mm_inputs` 走 ZMQ；worker 侧 `from_processor_output` 重建。`cpu` 模式特征在
   主机内存、需要 H2D；`cuda_ipc`/`cuda_vmm` 让特征留在 GPU，省掉这次拷贝。
4. 视觉 token 的 KV 已在 prefill 写入；decode 只需要文本位置。条件是
   `is_mm_extend = not decode and not target_verify and contains_mm_inputs()`。
5. 输入形状与 key 都不同：decoder 图以 batch/token 数为 key，ViT 图以 patch 数 S
   与 `cu_seqlens` 分段为 key；共用既没有共同 key，也会互相撑大静态 buffer。
6. 预处理缓存（CPU，内容摘要+fingerprint）、embedding 缓存（GPU/CPU 分页池，
   内容身份，`ref_count` 引脚）、KV cache（token id + extra_key）。第二层用
   `ref_count` 防止正在被引用的条目被淘汰。
7. `weight_indices` 长度 = batch 行数，每行是 slot（base 行是 base slot）；
   `segments` 按 slot 排序后切段，`seg_idx` 是段偏移前缀和；`permutation` 是
   "排序后行号 → 原始行号"。rank=0 的段表示 base，kernel 跳过 LoRA 增量。
8. 投机：有条件（NGRAM/EAGLE/EAGLE3/DFLASH/DSPARK，`lora_hook.py:237-261`）；
   量化：有条件（MoE LoRA 只支持 unquantized/FP8/NVFP4）；前缀缓存：能，但
   `lora_id` 进 `extra_key`（`req.py:443-452`）。

</details>

## 延伸阅读

- `docs/docs/advanced_features/` 下的 `epd_disaggregation.mdx`（EPD 三段式）、
  `cuda_graph_for_multi_modal_encoder.mdx`（ViT CUDA Graph 的设计与限制）、
  `lora.mdx`（LoRA 参数与后端选择）。
- 回到[第 6 章](../06-input-processing/README.md)看 `TokenizerManager` 如何在
  tokenize 之前插入 processor；回到[第 8 章](../08-radix-cache/README.md)看
  `extra_key` 如何参与 radix key 的构造。
- 读 `lora/utils.py` 的 `LoRABatchInfo` 与 `lora/dense/plan.py`，理解 dense 与
  MoE 两条 LoRA 执行路径在 batch 元数据上的差异。
