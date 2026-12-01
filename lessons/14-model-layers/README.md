# 第 14 章：量化与模型层

一个 HuggingFace checkpoint 里只有两样东西：`config.json` 里的一行
`architectures`，和一堆 `*.safetensors` 权重。SGLang 要把这行字符串变成一个
能按张量并行（tensor parallel，TP）执行的 `nn.Module`，还要让权重以
FP8/INT4 之类的低精度格式落在每张 GPU 上。这条链路由四个部件拼成：注册表负责"名字 → 类"，模型文件负责"类 → 层"，
线性层负责"层 → 每卡权重形状"，量化层负责"权重 → scale/zero point 与 GEMM"。

这一章要回答的问题是：换了模型为什么有时只改 `config.json` 就能跑，有时要
写一个新文件；TP=2 时每个 rank 上到底存了多大一张矩阵；`--quantization fp8`
这个字符串是怎样变成某一层的 `Fp8LinearMethod` 的；以及 MoE 模型的专家在
多卡上是怎么切的。不读这些，读模型文件时会在 `quant_config=quant_config`
这种反复出现的参数上卡住，也解释不了"为什么 TP 从 2 改到 4 以后权重形状报错"。

与第 10 章的分工：第 10 章讲 forward 如何被 ModelRunner 驱动，本章只讲
forward 之前模型对象与权重怎么建出来；attention 后端见第 11 章。

## 本课定位

### 你将学会

- 读懂 `models/registry.py` 的扫描规则，说出一个 HF 架构名是怎样匹配到
  `EntryClass` 的，并按同一约定新增一个模型文件。
- 说清模型构造函数的当前签名（`config, quant_config=None, prefix=""`）以及
  `quant_config` 从 loader 传到每个线性层的完整路径。
- 对 Llama-3.1-8B 这样的具体配置，手算 TP=2 时 `qkv_proj`、`o_proj`、
  `gate_up_proj`、`down_proj`、`embed_tokens`、`lm_head` 在每张卡上的形状。
- 从 `quantization/__init__.py` 的方法表出发，说明 `--quantization` 如何选择
  配置类，配置类又如何为每一层选择量化方法。
- 读懂 FP8 的 `weight/weight_scale` 与 AWQ INT4 的
  `qweight/qzeros/scales` 的创建代码，并指出各自 GEMM 分派到哪个入口。
- 描述 `model_loader/` 的权重迭代顺序，列举加载失败时最常见的四类错误。
- 描述 MoE 层 router → top-k → experts 的数据流，以及专家并行（expert
  parallel，EP）下 `num_local_experts` 的计算方式。

### 前置知识

- [第 5 章 启动参数](../05-server-args/README.md)：`ModelConfig`、
  `LoadConfig` 从哪里来。
- [第 9 章 KV cache 与内存池](../09-kv-memory-pool/README.md)：本章只提
  `token_to_kv_pool_allocator` 与权重的区别，细节在前一章。
- [第 10 章 ModelRunner](../10-model-runner/README.md)：`load_model()` 的调用者。
- [第 13 章 分布式并行](../13-distributed/README.md)：`tp_size`、`tp_rank`、
  `moe_tp_size`、`moe_ep_size` 的定义。

### 本章不深入

- attention 后端如何选 kernel、如何写 KV cache：见
  [第 11 章](../11-attention-backends/README.md)。
- 采样与 logits 处理：见 [第 12 章](../12-sampling/README.md)。
- MoE 各 runner 后端（Triton、DeepGEMM、FlashInfer）的 kernel 细节与 EPLB
  负载均衡：见 [第 13 章](../13-distributed/README.md)。
- 多模态 encoder 与 LoRA 适配器：见 [第 17 章](../17-multimodal-lora/README.md)。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 模型架构名 | architecture | `config.json` 里 `architectures` 列表中的字符串，注册表的键 | `python/sglang/srt/models/registry.py:20-22` |
| 入口类 | `EntryClass` | 模型文件模块级变量，注册表只认这个名字 | `python/sglang/srt/models/registry.py:134-148` |
| 量化配置 | `QuantizationConfig` | 一次加载共享的量化配置对象，负责给每层发方法 | `python/sglang/srt/layers/quantization/base_config.py` |
| 量化方法 | quant method | 绑定到单个层实例的对象，管 `create_weights`/`apply` | `python/sglang/srt/layers/linear.py:244-278` |
| 方案对象 | scheme | 新式量化把权重布局再委托一层，挂在 `layer.scheme` | `python/sglang/srt/layers/linear.py:236-241` |
| 列并行 | column parallel | 按输出维切权重，输入每卡完整 | `python/sglang/srt/layers/linear.py:390` |
| 行并行 | row parallel | 按输入维切权重，输出需要 all-reduce | `python/sglang/srt/layers/linear.py:1544` |
| 打包模块 | packed module | checkpoint 里分开的 `q/k/v` 或 `gate/up` 在内存里合成一个参数 | `python/sglang/srt/models/llama.py:591-598` |
| 权重加载器 | weight loader | 挂在 `Parameter` 上的函数，知道该取哪一片 | `python/sglang/srt/layers/linear.py:523` |
| 逐张量 scale | per-tensor scale | 整个权重矩阵共用一个 FP8 反量化系数 | `python/sglang/srt/layers/quantization/fp8.py:709-715` |
| 分块 scale | block scale | 每 128×128 一块一个 scale，存为 `weight_scale_inv` | `python/sglang/srt/layers/quantization/fp8.py:693-708` |
| 零点和分组 | zero point / group | INT4 权重量化里每组一份偏移与 scale | `python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py:67-89` |
| 路由 | router / gate | MoE 里把 token 映射到专家分数的小线性层 | `python/sglang/srt/models/qwen3_moe.py:281-287` |
| 专家并行 | expert parallel | 把不同专家放到不同 rank，token 需要 all-to-all | `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:439-466` |

## 一、模块总览：它在系统里的位置

模型层位于 `ModelRunner` 之下、attention 后端之上。`ModelRunner.__init__`
调用 `self.load_model()`（`python/sglang/srt/model_executor/model_runner.py:827`），
后者最终走到 `python/sglang/srt/model_loader/__init__.py:23` 的 `get_model()`。
`get_model()` 做两件事：按 `LoadFormat` 选一个 loader，再调用 loader 的
`load_model()`。真正的构造发生在 `DefaultModelLoader.load_model()`：先解析
量化配置，再在目标 device 上 `_initialize_model()`，最后把 checkpoint 的权重
迭代出来灌进模型。

图 14-1 把四层关系画在一起：checkpoint 的架构名进入 `ModelRegistry`，
`quantization_config` 进入 `QUANTIZATION_METHODS`，两条线在
`LlamaForCausalLM(config, quant_config=...)` 汇合，之后 `quant_config` 被逐层
传下去，每个线性层向自己的量化方法要参数与 GEMM。

![图 14-1 模型层与量化层的层次关系](img/fig-1-arch.svg)

图 14-1 模型层与量化层的层次关系。

这个模块负责：架构名解析、模块树搭建、每卡权重形状、权重的加载与后处理、
量化方法的选择与调用。它不负责：KV cache 的分配（第 9 章）、batch 的拼装
（第 7 章）、kernel 的自动调优（第 11 章）。换句话说，模型层决定"参数长什么
样、放在哪张卡上"，不决定"一次 forward 处理哪些 token"。

## 二、关键数据结构

### 2.1 注册表 `_ModelRegistry`

| 字段/方法 | 类型 | 谁写 | 谁读 |
|---|---|---|---|
| `models` | `Dict[str, Type[nn.Module]]` | `register()`、`import_model_classes()` | `resolve_model_cls()`、`is_arch_supported()` |
| `_default_models_loaded` | `bool` | `register()` / 模块尾部 | `_load_default_models()` |
| `register(package, overwrite, strict)` | 方法 | 模块尾部或插件 | 启动流程 |
| `resolve_model_cls(architectures)` | 方法 | — | `get_model_architecture()` |

不变量：`models` 的键是**类的 `__name__`**，不是任意别名。原因在
`import_model_classes()` 里——它拿 `entry.__name__` 当键。因此 HF
`config.json` 的 `architectures[0]` 必须与类名逐字一致，否则解析不到。

### 2.2 线性层的公共字段

`LinearBase.__init__`（`python/sglang/srt/layers/linear.py:244-278`）保留五个会
影响形状的字段：

| 字段 | 含义 | 谁写 |
|---|---|---|
| `input_size` / `output_size` | 未切分的逻辑形状 | 模型文件构造时 |
| `output_size_per_partition` | 列并行后本 rank 的输出维 | `ColumnParallelLinear._initialize_partition` |
| `input_size_per_partition` | 行并行后本 rank 的输入维 | `RowParallelLinear.__init__` |
| `quant_method` | 本层的量化方法实例 | `quant_config.get_quant_method(self, prefix)` |
| `tp_group` | 本层使用的并行组（可与全局 TP 不同） | 构造参数 `parallel_group` 解析 |

`quant_method` 在 `LinearBase.__init__` 里就确定；`quant_config is None` 时
默认 `UnquantizedLinearMethod`。这是"逐层量化"的根：**量化不是加载后统一
转换，而是建层时就把参数形状定成量化后的形状**。

### 2.3 量化契约

`QuantizationConfig` 与 `LinearMethodBase` 是两份不同的职责：

| 类 | 生命周期 | 关键方法 | 说明 |
|---|---|---|---|
| `QuantizationConfig` | 一次加载一个 | `from_config()`、`get_quant_method(layer, prefix)`、`get_supported_act_dtypes()` | 读 checkpoint 的量化元数据，按层发方法 |
| `LinearMethodBase` | 每个线性层一个 | `create_weights()`、`apply()`、`process_weights_after_loading()` | 决定参数名/形状与 GEMM |
| `FusedMoEMethodBase` | 每个 MoE 层一个 | 同上，但签名多了 `num_experts`、`intermediate_size_per_partition` | 专家权重的形状 |

`get_quant_method()` 返回 `None` 表示"这层不量化"，返回
`UnquantizedLinearMethod()` 表示"显式回退到未量化路径"——FP8 的
`ignored_layers` 走后者（`python/sglang/srt/layers/quantization/fp8.py:381-392`）。

### 2.4 MoE 层的形状字段

`FusedMoE.__init__` 先算清三组数
（`python/sglang/srt/layers/moe/fused_moe_triton/layer.py:439-478`）：
`moe_ep_size`/`moe_tp_size` 来自并行状态，`_num_global_routed` 是去掉融合共享
专家后的全局路由专家数，`num_local_experts` 是本 rank 持有的专家数；
`intermediate_size_per_partition = intermediate_size // moe_tp_size` 决定每个
专家自身的宽度。它们共同决定 `w13_weight`/`w2_weight` 的三维形状。

## 三、主流程逐步拆解

### 3.1 第一步：架构名 → 类

`get_model_architecture()` 最终调用注册表的 `resolve_model_cls()`。它有一条
快速路径：如果 `architectures[0]` 已经在 `models` 里，直接返回，不导入全部
模型。这条快速路径是给外部模型包和插件用的。

`python/sglang/srt/models/registry.py:93-114`：

```python
def resolve_model_cls(
    self,
    architectures: Union[str, List[str]],
) -> Tuple[Type[nn.Module], str]:
    # Fast startup path: resolve registered models without importing defaults.
    if architectures:
        first_arch = (
            architectures if isinstance(architectures, str) else architectures[0]
        )
        model_cls = self.models.get(first_arch)
        if model_cls is not None:
            return model_cls, first_arch

    self._load_default_models()
    architectures = self._normalize_archs(architectures)

    for arch in architectures:
        model_cls = self._try_load_model_cls(arch)
        if model_cls is not None:
            return (model_cls, arch)

    return self._raise_for_unsupported(architectures)
```

`_normalize_archs()` 有一个容易忽略的行为：凡是**不在** `models` 里的架构名都
被过滤掉，过滤后如果列表变短，就追加 `TransformersForCausalLM` 兜底
（`python/sglang/srt/models/registry.py:83-91`）。所以一个拼错的架构名不会
立刻报"不支持"，而是先尝试 HF Transformers 后端；只有在兜底也不可用时，才会
在 `_raise_for_unsupported()` 里报错。

### 3.2 第二步：扫描模型包，建立 `EntryClass` 映射

默认路径下，模块尾部直接 `ModelRegistry.register("sglang.srt.models")`
（`python/sglang/srt/models/registry.py:153-159`）。`register()` 调
`import_model_classes()`，后者用 `pkgutil.iter_modules` 遍历
`sglang.srt.models` 下的每个**非包**模块，逐个 `import_module`，然后只看
模块级变量 `EntryClass`。

`python/sglang/srt/models/registry.py:117-150`（省略导入异常分支的日志细节）：

```python
@lru_cache()
def import_model_classes(package_name: str, strict: bool = False):
    model_arch_name_to_cls = {}
    package = importlib.import_module(package_name)
    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            # …（SGLANG_DISABLED_MODEL_ARCHS 命中的模块直接跳过）
            try:
                module = importlib.import_module(name)
            except Exception as e:
                if strict:
                    raise
                logger.warning(f"Ignore import error when loading {name}: {e}")
                continue
            if hasattr(module, "EntryClass"):
                entry = module.EntryClass
                if isinstance(
                    entry, list
                ):  # To support multiple model classes in one module
                    for tmp in entry:
                        assert tmp.__name__ not in model_arch_name_to_cls, (
                            f"Duplicated model implementation for {tmp.__name__}"
                        )
                        model_arch_name_to_cls[tmp.__name__] = tmp
                else:
                    assert entry.__name__ not in model_arch_name_to_cls, (
                        f"Duplicated model implementation for {entry.__name__}"
                    )
                    model_arch_name_to_cls[entry.__name__] = entry

    return model_arch_name_to_cls
```

三个硬约束：`EntryClass` 可以是单个类或列表
（`python/sglang/srt/models/llama.py:941-946` 把四个类放进同一文件）；键是
类名，同名类在 `assert` 处失败；导入失败只记 warning 就跳过——某些模型依赖
可选包，不能因为一个模型装不上就让服务起不来。代价是"模型在仓库里却报不
支持"时要先看这条 warning。

扫描是 `@lru_cache` 的，只发生一次；上百个模型模块全部 import 的启动开销因此
只付一次。`SGLANG_EXTERNAL_MODEL_PACKAGE` 可以推迟这次扫描：模块尾部把
`_default_models_loaded` 置为 `False`，先只导入外部包
（`python/sglang/srt/models/registry.py:154-157`）。

### 3.3 第三步：构造模型，把 `quant_config` 传下去

`DefaultModelLoader.load_model()` 在 `target_device` 上下文和
`set_default_torch_dtype()` 里调用 `_initialize_model()`。后者只做一件事：
把 `config` 与 `quant_config` 作为关键字参数传给模型类。

`python/sglang/srt/model_loader/loader.py:311-338`（省略 sparse head 分支）：

```python
def _initialize_model(
    model_config: ModelConfig,
    load_config: LoadConfig,
    quant_config: Optional[QuantizationConfig] = None,
) -> nn.Module:
    """Initialize a model with the given configurations."""
    model_class, _ = get_model_architecture(model_config)
    shared_experts = resolve_shared_experts_config(
        model_class, model_config.hf_config, quant_config
    )
    kwargs = {
        "config": model_config.hf_config,
        "quant_config": quant_config,
    }

    # …（SGLANG_EMBEDDINGS_SPARSE_HEAD / draft_model_idx 的额外 kwargs）

    with get_model().override(shared_experts=shared_experts):
        model = model_class(**kwargs)
        check_stage_producers(model)
    model.shared_experts_config = shared_experts
    return model
```

注意参数名是 `config`，不是 `hf_config`。因此每个模型类的第一个位置参数必须
叫 `config`（或者至少接受 `config=` 关键字）。`quant_config` 是第二个约定参数。
`prefix` 不在 kwargs 里，由模型内部逐层拼接，用于把参数名对齐到 checkpoint。

以 Llama 为例，`LlamaForCausalLM.__init__` 把 `quant_config` 原样交给
`LlamaModel`，后者再交给每一层（`python/sglang/srt/models/llama.py:566-589`，
省略 `logits_processor` 等非形状字段）：

```python
def __init__(
    self,
    config: LlamaConfig,
    quant_config: Optional[QuantizationConfig] = None,
    prefix: str = "",
) -> None:
    super().__init__()
    self.pp_group = get_parallel().pp_group
    self.config = config
    self.quant_config = quant_config
    self.model = self._init_model(config, quant_config, add_prefix("model", prefix))
    # Llama 3.2 1B Instruct set tie_word_embeddings to True
    # Llama 3.1 8B Instruct set tie_word_embeddings to False
    if self.config.tie_word_embeddings:
        self.lm_head = self.model.embed_tokens
    else:
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
```

`tie_word_embeddings` 为真时，`lm_head` 直接复用 `embed_tokens`，这会影响权重
加载：`_legacy_load_weights` 里显式跳过 `lm_head.weight`
（`python/sglang/srt/models/llama.py:713-714`），否则会和一个共享参数冲突。

### 3.4 第四步：建层时决定每卡形状

`LlamaAttention` 先算 head 数，再交给 `QKVParallelLinear`。GQA 模型里 KV head
可能少于 TP 数，这时 KV head 会被复制而不是切分。

`python/sglang/srt/layers/linear.py:1138-1158`：

```python
self.num_heads = divide(self.total_num_heads, tp_size)
if kv_tp_size >= self.total_num_kv_heads:
    self.num_kv_heads = 1
    self.num_kv_head_replicas = divide(kv_tp_size, self.total_num_kv_heads)
else:
    self.num_kv_heads = divide(self.total_num_kv_heads, kv_tp_size)
    self.num_kv_head_replicas = 1
self.q_proj_shard_size = self.num_heads * self.head_size
self.kv_proj_shard_size = self.num_kv_heads * self.head_size
self.v_proj_shard_size = self.num_kv_heads * self.v_head_size
input_size = self.hidden_size
output_size = (
    self.num_heads * self.head_size
    + self.num_kv_heads * self.head_size
    + self.num_kv_heads * self.v_head_size
) * tp_size
self.output_sizes = [
    self.num_heads * self.head_size * tp_size,  # q_proj
    self.num_kv_heads * self.head_size * tp_size,  # k_proj
    self.num_kv_heads * self.v_head_size * tp_size,  # v_proj
]
```

把 `output_size` 乘以 `tp_size` 再在父类里除以 `tp_size`，看起来绕，实际是
为了复用 `ColumnParallelLinear` 的通用切分：父类只认"逻辑总输出维"，
`QKVParallelLinear` 把每卡的 head 数先乘回去，得到逻辑总维，再让父类切。
`output_sizes` 的三个分量则用于 `weight_loader` 计算 q/k/v 各自的偏移。

`ColumnParallelLinear._initialize_partition` 里的关键几行
（`python/sglang/srt/layers/linear.py:476-508`）：

```python
# Divide the weight matrix along the last dimension.
assert self.quant_method is not None
self.output_size_per_partition = divide(self.output_size, tp_size)
self.output_partition_sizes = [self.output_size_per_partition]
# If QKV or MergedColumn, use output size of each partition.
if hasattr(self, "output_sizes"):
    self.output_partition_sizes = [
        divide(output_size, tp_size) for output_size in self.output_sizes
    ]

if output_sizes is None:
    output_sizes = [output_size]

self.quant_method.create_weights(
    layer=self,
    input_size_per_partition=self.input_size,
    output_partition_sizes=self.output_partition_sizes,
    # …（input_size/output_size/params_dtype，以及 weight_loader 的
    #   legacy/v2 选择：看 WEIGHT_LOADER_V2_SUPPORTED 与 scheme）
)
```

`create_weights()` 是量化方法真正分配参数的地方。列并行传进去的是
`input_size_per_partition=self.input_size`（输入不切）和
`output_partition_sizes`（输出按 q/k/v 分别切）；行并行则相反，传
`input_size_per_partition=input_size // tp_size`、`output_partition_sizes=[output_size]`
（`python/sglang/srt/layers/linear.py:1601-1620`）。

### 3.5 第五步：TP=2 的每卡权重形状（Llama-3.1-8B）

取 Llama-3.1-8B 的公开配置：`hidden_size=4096`、`num_attention_heads=32`、
`num_key_value_heads=8`、`head_dim=128`、`intermediate_size=14336`、
`vocab_size=128256`、`num_hidden_layers=32`、`tie_word_embeddings=False`。
按上面的公式，TP=2 时：

| 层 | 全量逻辑形状 | 每卡形状（rank 0 与 rank 1 相同） | 切分依据 |
|---|---|---|---|
| `qkv_proj.weight` | `[6144, 4096]` | `[3072, 4096]` = q `[2048, 4096]` + k `[512, 4096]` + v `[512, 4096]` | 输出维按 head 切 |
| `qkv_proj.bias`（若 `attention_bias`） | `[6144]` | `[3072]` | 同上 |
| `o_proj.weight` | `[4096, 4096]` | `[4096, 2048]` | 输入维切，输出 all-reduce |
| `gate_up_proj.weight` | `[28672, 4096]` | `[14336, 4096]` = gate `[7168, 4096]` + up `[7168, 4096]` | 两个 packed 输出各自切半 |
| `down_proj.weight` | `[4096, 14336]` | `[4096, 7168]` | 输入维切 |
| `embed_tokens.weight` | `[128256, 4096]` | `[64128, 4096]` | 词表维切 |
| `lm_head.weight` | `[128256, 4096]` | `[64128, 4096]` | 词表维切 |

推导只用了 q/k/v 的 head 公式（`python/sglang/srt/layers/linear.py:1138-1158`）、
列并行的 `divide(output_size, tp_size)`（`python/sglang/srt/layers/linear.py:478`）与行并行的
`divide(input_size, tp_size)`（`python/sglang/srt/layers/linear.py:1603`）。词表维不是简单 `128256 // 2`：
`VocabParallelEmbedding` 先把词表补齐到 `padding_size`（默认 64）的整数倍再
除（`python/sglang/srt/layers/vocab_parallel_embedding.py:320-324`）；128256
已是 64 的倍数，故每卡 64128，否则多出的 padding 行会在 forward 时被 mask。

如果 TP 加到 16，`num_key_value_heads=8 < 16`，代码走
`self.num_kv_heads = 1; self.num_kv_head_replicas = 2`：每卡仍是 1 个 KV head，
但 2 个 rank 持有同一份——这就是"KV head 复制"，也是 qkv 输出维不能无脑除 16 的原因。

### 3.6 第六步：加载权重

`DefaultModelLoader` 从 safetensors 迭代 `(name, tensor)`，交给
`model.load_weights(weights)`。

![图 14-2 权重从 checkpoint 到 GPU 的旅程](img/fig-2-load.svg)

图 14-2 权重从 checkpoint 加载、按 TP 切分、量化并常驻 GPU 的过程。

`python/sglang/srt/model_loader/loader.py:1101-1119`：

```python
quant_config = getattr(model, "quant_config", None)
is_nvfp4_online = getattr(quant_config, "is_nvfp4_online", False)
is_mxfp8 = quant_config is not None and quant_config.get_name() == "mxfp8"
if is_mxfp8:
    weights = (
        (
            f"{name}_inv" if name.endswith(".weight_scale") else name,
            loaded_weight,
        )
        for name, loaded_weight in weights
    )

weights = monokernel_weights_iterator(model=model, weights=weights)
model.load_weights(weights)
```

模型侧拿到的是一个生成器，不是字典。以 Llama 的 legacy 路径为例
（`python/sglang/srt/models/llama.py:721-748`）：先按
`stacked_params_mapping` 把 `q_proj/k_proj/v_proj/gate_proj/up_proj` 映射成
fused 参数名并带上 `shard_id`，再调用参数的 `weight_loader`；映射不上的走
`default_weight_loader`；参数名不在 `named_parameters()` 里的，只记一条
`Parameter ... not found` warning。

`ColumnParallelLinear.weight_loader` 的切片逻辑是整条链路的核心
（`python/sglang/srt/layers/linear.py:534-577`，省略 GGUF 与 CPU 分支）：

```python
tp_rank, tp_size = get_group_rank_size(self.tp_group)
# …（GGUF 的 UninitializedParameter materialize）

use_bitsandbytes_4bit = getattr(param, "use_bitsandbytes_4bit", False)
if output_dim is not None and not use_bitsandbytes_4bit:
    shard_size = param_data.shape[output_dim]
    start_idx = tp_rank * shard_size

    # …（CPU 分支调用 narrow_padded_param_and_loaded_weight；GPU 分支如下）
    if not self.use_presharded_weights:
        loaded_weight = loaded_weight.narrow(
            output_dim, start_idx, shard_size
        )

# Special case for loading scales off disk, which often do not
# have a shape (such as in the case of AutoFP8).
if len(loaded_weight.shape) == 0:
    loaded_weight = loaded_weight.reshape(1)

assert param_data.shape == loaded_weight.shape, (
    f"param_data.shape={param_data.shape} != loaded_weight.shape={loaded_weight.shape}"
)
param_data.copy_(loaded_weight)
```

`shard_size` 取的是**本 rank 参数**在该维的长度，`start_idx = tp_rank * shard_size`。
所以 rank 0 取 `[0:3072]`，rank 1 取 `[3072:6144]`，正好覆盖全量 qkv。最后那个
`assert` 是加载失败最常见的报错点：只要 checkpoint 的形状和本卡参数对不上，就会
在这里炸，而不是等到 forward。

加载完成后还有一次后处理。`DefaultModelLoader.postprocess_weights()` 遍历所有带
`quant_method` 的模块，调用 `process_weights_after_loading()`
（`python/sglang/srt/model_loader/loader.py:1134-1146`）。FP8 在这里把
`weight_scale` 规范化、把 scale 重排成某个后端要的布局；AWQ 在这里做 repack；
有的方法在这里把权重搬到 GPU。**这一步不是可选的**：跳过它，量化层可能拿到
未整理的 scale，数值全错但不一定报错。

### 3.7 第七步：量化方法的选择

`--quantization fp8` 的字符串先被 `get_quantization_config()` 换成配置类，
再由配置类的 `from_config()` 读 checkpoint 元数据，最后每层调用
`get_quant_method()`。

`python/sglang/srt/layers/quantization/__init__.py:67-97` 是方法表（保留原表）：

```python
BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {
    "inkling2": Inkling2QuantConfig,
    "fp8": Fp8Config,
    "mxfp8": Fp8Config,
    "minimax_m3_nvfp4": MiniMaxM3Nvfp4Config,
    "blockwise_int8": BlockInt8Config,
    "modelopt": ModelOptFp8Config,  # Auto-detect, defaults to FP8
    "modelopt_fp8": ModelOptFp8Config,
    "modelopt_fp4": ModelOptFp4Config,
    "nvfp4_online": NvFp4OnlineConfig,
    "modelopt_mixed": ModelOptMixedPrecisionConfig,
    "w8a8_int8": W8A8Int8Config,
    "w8a8_fp8": W8A8Fp8Config,
    "awq": AWQConfig,
    "awq_marlin": AWQMarlinConfig,
    "bitsandbytes": BitsAndBytesConfig,
    "gguf": GGUFConfig,
    "gptq_marlin": GPTQMarlinConfig,
    "moe_wna16": MoeWNA16Config,
    "compressed-tensors": CompressedTensorsConfig,
    "w4afp8": W4AFp8Config,
    "petit_nvfp4": PetitNvFp4Config,
    "quark": QuarkConfig,
    "quark_mxfp4": QuarkConfig,
    "auto-round": AutoRoundConfig,
    "auto-round-int8": W8A8Int8Config,
    "modelslim": ModelSlimConfig,
    "quark_int4fp8_moe": QuarkInt4Fp8Config,
    "humming": HummingConfig,
    "mxfp_w4a8": Mxfp4W4A8Config,
}
```

这张表只收"基础"方法，后面还有几段平台相关的 `update()`：CPU/CUDA/XPU/
gfx95 上补 `mxfp4`（`__init__.py:104-109`），NPU 上把 `gptq`、`mxfp4`
换成 NPU 专用配置（112-121），CPU 补 `gptq`（124-133），HIP 补 `gptq`
（136-141），XPU 补 `gptq`/`awq`（144-150），MPS 补 `mlx_q4`/`mlx_q8`
（153-159）。所以同一行 `--quantization gptq` 在 CUDA 与 NPU 上会得到不同类，
这就是 `AWQConfig` / `GPTQConfig` 有 `CPU/XPU/Ascend/Marlin` 多个子类的原因。

`get_quantization_config()` 本身没有查表以外的逻辑，只有两条额外分支
（`python/sglang/srt/layers/quantization/__init__.py:175-199`）：CPU 且支持
AMX 时，把方法再限制到 `CPU_QUANTIZATION_METHODS` 子集；平台是 out-of-tree
时先问平台自己的实现，平台没有才回落到通用表。

### 3.8 第八步：FP8 的权重与 GEMM

FP8 的 `Fp8LinearMethod.create_weights()` 委托给静态方法
`create_fp8_weight_()`，因为其它方法（例如把 FP8 checkpoint 再量化成 MXFP4）
也要复用这段。核心是：权重类型取决于 checkpoint 是否已经是序列化的 FP8；
scale 的类型取决于逐张量还是分块。

`python/sglang/srt/layers/quantization/fp8.py:644-715`（省略形状校验与
MXFP8 分支）：

```python
layer.logical_widths = output_partition_sizes
layer.input_size_per_partition = input_size_per_partition
layer.output_size_per_partition = output_size_per_partition
layer.orig_dtype = params_dtype

if block_quant:
    block_n, block_k = quant_config.weight_block_size
    # …（validate_block_quant_shapes：每卡输出/输入必须能被 block_n/block_k 整除）
else:
    block_n, block_k = None, None

# Create the weight
weight_dtype = (
    torch.float8_e4m3fn if is_checkpoint_fp8_serialized else params_dtype
)
weight = ModelWeightParameter(
    data=torch.empty(
        output_size_per_partition, input_size_per_partition, dtype=weight_dtype
    ),
    input_dim=1,
    output_dim=0,
    weight_loader=weight_loader,
)
layer.register_parameter("weight", weight)

if is_checkpoint_fp8_serialized:
    if block_quant:
        # …
        scale_dtype = torch.uint8 if use_mxfp8 else torch.float32
        scale_init = torch.zeros if scale_dtype == torch.uint8 else torch.empty
        scale = BlockQuantScaleParameter(
            data=scale_init(
                (output_size_per_partition + block_n - 1) // block_n,
                (input_size_per_partition + block_k - 1) // block_k,
                dtype=scale_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        scale.format_ue8m0 = use_mxfp8
        if scale_dtype != torch.uint8:
            scale[:] = torch.finfo(torch.float32).min
        layer.register_parameter("weight_scale_inv", scale)
    else:
        scale = PerTensorScaleParameter(
            data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
            weight_loader=weight_loader,
        )
        scale[:] = torch.finfo(torch.float32).min
        layer.register_parameter("weight_scale", scale)
```

三个细节：`torch.empty(...)` 分配的是**本 rank** 的形状，FP8 在 TP=2 下每卡
只存一半；逐张量 scale 长度为 `len(output_partition_sizes)`，对 `qkv_proj`
是 3；分块 `weight_scale_inv` 是向上取整的块表，每卡 `3072×4096` 的 qkv
即 `24×32`。

GEMM 分派在 `apply()` 里（`python/sglang/srt/layers/quantization/fp8.py:1392-1412`）：

```python
def apply(
    self,
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if self.use_marlin:
        return torch.ops.sglang.apply_fp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )

    if _is_hip and self.block_fp8_as_mxfp8 and self.mxfp8_dense_backend.is_gfx95():
        return fp8_hip.apply_dense(self, layer, x, bias)
```

`use_marlin` 是构造时根据 GPU 能力和层形状决定的；后面的长分支还会按
`mxfp8_dense_backend` 选 FlashInfer CUTLASS、DeepGEMM、Halops 等。**同一个
`Fp8LinearMethod` 在不同 GPU 上走不同 GEMM**，这是 `apply()` 里分支这么多的
原因。选路失败通常不是数值问题，而是"这个形状/后端组合没被支持"。

### 3.9 第九步：INT4（AWQ）的权重、零点与 GEMM

AWQ 是 4-bit 权重量化，`pack_factor = 32 // 4 = 8`，也就是 8 个 4-bit 权重
打包进一个 int32。它的参数不是 `weight`，而是 `qweight`、`qzeros`、`scales`
三个。

`python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py:54-93`
（省略 `PackedvLLMParameter` 的字段换行）：

```python
qweight = PackedvLLMParameter(
    data=torch.empty(
        input_size_per_partition,
        output_size_per_partition // self.quant_config.pack_factor,
        dtype=torch.int32,
    ),
    input_dim=0,
    output_dim=1,
    packed_dim=1,
    packed_factor=self.quant_config.pack_factor,
    weight_loader=weight_loader,
)

# …（qzeros 形状 [input/group, output/pack]，打包方式与 qweight 相同）

scales = GroupQuantScaleParameter(
    data=torch.empty(
        input_size_per_partition // self.quant_config.group_size,
        output_size_per_partition,
        dtype=params_dtype,
    ),
    input_dim=0,
    output_dim=1,
    weight_loader=weight_loader,
)

layer.register_parameter("qweight", qweight)
layer.register_parameter("qzeros", qzeros)
layer.register_parameter("scales", scales)
```

同一个 `qkv_proj`（每卡 `3072×4096`）在 AWQ 下是
`qweight [4096, 384]`、`qzeros [32, 384]`（`group_size=128`）、
`scales [32, 3072]`。`input_dim=0`、`output_dim=1` 与 FP8 正相反：AWQ 是
"输入维在前"的转置布局，所以 `weight_loader` 必须读参数的
`input_dim`/`output_dim`，不能写死维度。

AWQ 的 `apply()` 只有一行 `return layer.scheme.apply_weights(layer, x, bias)`，
真正的 kernel 在 scheme 里。`AWQLinearMethod.create_weights()` 同样只是
`layer.scheme.create_weights(...)` 的转发（`python/sglang/srt/layers/quantization/awq/awq.py:565-587`）。这层
`scheme` 间接是新式量化的统一做法：同一套 `qweight/qzeros/scales` 布局，在
CUDA、XPU、Ascend 上可以换不同的 kernel 实现，而 `LinearBase` 不需要知道。

两个硬性约束写在 `create_weights()` 开头：`input_size_per_partition` 必须被
`group_size` 整除，`output_size_per_partition` 必须被 `pack_factor` 整除，
否则直接 `ValueError`，错误信息明确写了 "can be caused by too large tensor
parallel size"（`python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py:39-52`）。
所以 AWQ 模型把 TP 开到 8 以上时，先算 `hidden_size / tp` 是否还能被 128 整除。

### 3.10 第十步：MoE 的 router → top-k → experts

MoE 层不是一个大 `nn.Linear`，而是"一个小 router + 一个 `FusedMoE`"。以
Qwen3-MoE 为例，`Qwen3MoeSparseMoeBlock.__init__` 建三样东西：`experts`、
`gate`、`topk`。

`python/sglang/srt/models/qwen3_moe.py:281-292` 建 `gate`（`ReplicatedLinear`，
`hidden → num_experts`，无 bias）与 `topk`（`TopK(top_k=num_experts_per_tok,
renormalize=norm_topk_prob)`）。`gate` 每个 rank 都持有完整的 `[hidden, num_experts]`
权重，因为路由决策必须全局一致。`topk` 是 `TopK` 模块，负责 softmax（或
sigmoid）、选 top-k、可选 renormalize，并产出 `TopKOutput`。

`python/sglang/srt/models/qwen3_moe.py:344-358` 是 forward 的全部：

```python
def forward_normal(
    self,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    num_tokens, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)

    if hidden_states.shape[0] > 0:
        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
    else:
        topk_output = self.topk.empty_topk_output(hidden_states.device)
    final_hidden_states = self.experts(hidden_states, topk_output)
    return final_hidden_states.view(num_tokens, hidden_dim)
```

`self.experts` 的 `forward` 做三件事：dispatch（按 top-k 把 token 送到专家所在
rank）、`run_moe_core`（分组 GEMM）、combine（把专家输出按权重加回）
（`python/sglang/srt/layers/moe/fused_moe_triton/layer.py:1756-1793`）。EP 的
切分发生在构造函数：

`python/sglang/srt/layers/moe/fused_moe_triton/layer.py:453-478`：

```python
self._num_global_routed = num_experts - num_shared_slots
# Offset > 0: launch-cohort storage so DeepGEMM cache and MoE shapes match.
if get_parallel().ep_join_rank_offset > 0:
    storage_ep_size = get_parallel().elastic_ep_initial_size
    assert storage_ep_size is not None
    self._expert_storage_rank = (
        get_parallel().ep_join_rank_offset + self.moe_ep_rank
    )
else:
    storage_ep_size = self.moe_ep_size
    self._expert_storage_rank = self.moe_ep_rank
assert self._num_global_routed % storage_ep_size == 0
self._num_local_routed = self._num_global_routed // storage_ep_size
self.num_local_experts = self._num_local_routed + num_fused_shared_experts
self._has_fused_shared = num_fused_shared_experts > 0
# …（MegaMoE 的 repack 标记）

assert intermediate_size % self.moe_tp_size == 0
self.intermediate_size_per_partition = intermediate_size // self.moe_tp_size
```

例如 `num_experts=128`、`moe_ep_size=8`、没有融合共享专家：每个 rank 持有
`128/8 = 16` 个路由专家。每个专家的 `w13` 形状是
`[2 * intermediate_size_per_partition, hidden_size]`，`w2` 是
`[hidden_size, intermediate_size_per_partition]`
（`python/sglang/srt/layers/quantization/unquant.py:1381-1423`）。如果
`moe_tp_size` 也大于 1，专家的中间维再按 TP 切。EP 与 TP 是正交的两个维度：
EP 切"哪些专家在哪个 rank"，TP 切"一个专家自身多宽"。

## 四、实现细节与设计取舍

### 4.1 为什么用"类名 + 扫描"而不是显式字符串表

显式表每加一个模型要改两处，且容易写错模块路径。扫描模块 + `EntryClass` 让
新增模型只加文件，代价是首次解析要把上百个模块 import 一遍；两个环境变量
`SGLANG_DISABLED_MODEL_ARCHS` / `SGLANG_EXTERNAL_MODEL_PACKAGE` 就是为此准备。

### 4.2 为什么 QKV 要"先乘 `tp_size` 再除"

`ColumnParallelLinear` 只接受"逻辑总输出维"再 `divide(tp_size)`。
`QKVParallelLinear` 要在 q/k/v 的三段边界上切，就得让父类看到的逻辑总维等于
`sum(每卡分段) * tp_size`；`output_sizes` 再把各段长度带给 `weight_loader`。

### 4.3 `weight_loader` vs `weight_loader_v2`

legacy 路径在模型侧遍历参数名，切片形状由 `param.data.shape[output_dim]` 反推；
v2 路径走 `AutoWeightsLoader` 与 `Param` 子类，把切分信息编码进参数类型。
选择条件见 `python/sglang/srt/layers/linear.py:497-507`：方法类名在
`WEIGHT_LOADER_V2_SUPPORTED` 里，或 `scheme.requires_weight_loader_v2` 为真。

### 4.4 为什么量化参数在 `create_weights` 而不是加载后

先按 bf16 分配全量、加载完再量化，峰值要有"bf16 全量 + 量化后"两份，8B 模型在 FP8 下多占约 16GB。SGLang 建层时就直接分配目标 dtype 的参数，加载时逐片
`copy_`，峰值只有一份。代价是在线量化（bf16 checkpoint 运行时转 FP8）不能走
这条路，只能先分配 bf16，再在 `process_weights_after_loading()` 里转，
`is_nvfp4_online` / `is_modelopt_fp4_online` 这些分支就是为此存在。

### 4.5 MoE 为什么复制 router、切分专家

router 的输出要覆盖所有专家，top-k 又必须在全局专家编号上做；router 若按 EP
切，每个 rank 只看到部分分数，无法独立算出全局 top-k。复制 router 是最简单
的正确做法，128 专家、hidden=4096 时每 rank 多约 1MB（bf16），相对专家权重
可忽略。专家权重必须切，否则 EP 没有意义；于是 `w13/w2` 第一维是 `num_local_experts`，dispatch/combine 搬 token。

### 4.6 流水线并行下的 `PPMissingLayer`

`LlamaModel.__init__` 用 `get_pp_indices()` 算出本 stage 的
`[start_layer, end_layer)`，非首 stage 的 `embed_tokens`、非末 stage 的 `norm`
都是 `PPMissingLayer`（`python/sglang/srt/models/llama.py:440-455`），
`load_weights` 跳过不在本 stage 的层（`python/sglang/srt/models/llama.py:696-714`）。每个 rank 只加载
自己那一段，显存按 PP 份数下降；代价是中间 stage 要传 `PPProxyTensors`。

## 五、边界、并发与错误路径

**架构名不存在。** 先尝试 `TransformersForCausalLM` 兜底，兜底也不可用才抛
`ValueError`，消息里带完整支持列表（`python/sglang/srt/models/registry.py:54-66`）。
若日志同时有 "Ignore import error when loading ..." 的 warning，说明模型文件
在但 import 失败（缺依赖），应修依赖而不是改架构名。

**同名 `EntryClass`。** 同名类在 `assert` 处抛
`Duplicated model implementation for X`；常见于复制模型文件后忘了改类名。

**权重形状不匹配。** `assert param_data.shape == loaded_weight.shape` 是最常见
的失败点。典型原因：checkpoint 是 fused 的而模型按分离的 `q/k/v` 映射；TP
改大后每卡形状变了但 checkpoint 是 presharded 的；量化 checkpoint 的 scale
形状与当前量化配置不一致（例如把 block-FP8 当 per-tensor FP8 加载）。

**TP 整除性。** 列并行要求 `output_size % tp_size == 0`，行并行要求
`input_size % tp_size == 0`；AWQ 还要求每卡输入能被 `group_size` 整除、输出
能被 `pack_factor` 整除；FP8 分块量化要求每卡输出/输入能被 `block_n/block_k`
整除（`python/sglang/srt/layers/quantization/fp8.py:608-629`）。这些检查都在
建层时做，错误信息通常写 "too large tensor parallel size"。

**MoE 的 EP 整除性。** `assert self._num_global_routed % storage_ep_size == 0`
要求专家数能被 EP 整除；`Qwen3MoeSparseMoeBlock` 另外在
`tp_size > num_experts` 时直接 `ValueError`
（`python/sglang/srt/models/qwen3_moe.py:248-252`）。

**显存与通信。** 多线程 safetensors 迭代器最多让 `max_workers + 1` 个 shard
同时在内存里，峰值 CPU RAM 约为 `(max_workers + 2) × shard 大小`
（`python/sglang/srt/model_loader/weight_utils.py:1567-1571`）；
`process_weights_after_loading()` 还可能临时分配与权重同样大的缓冲区。
EP 的 dispatch/combine 依赖 all-to-all：token 数为 0 的 rank 会走
`empty_topk_output`（`python/sglang/srt/models/qwen3_moe.py:355-356`）避免空
张量进集合通信，但缺一个 rank 仍会挂住而不是报错。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/models/registry.py` | 159 行 | 架构名 → 模型类；`EntryClass` 扫描；外部模型包 |
| `python/sglang/srt/models/llama.py` | 946 行 | Llama 模型、attention、MLP、`load_weights` |
| `python/sglang/srt/models/qwen3_moe.py` | 1286 行 | Qwen3-MoE 的 sparse block：router、top-k、experts |
| `python/sglang/srt/layers/linear.py` | 1955 行 | 列/行/merged/QKV 并行的形状与 weight loader |
| `python/sglang/srt/layers/vocab_parallel_embedding.py` | 619 行 | 词表并行 embedding / LM head 的 padding 与切分 |
| `python/sglang/srt/layers/quantization/__init__.py` | 199 行 | 量化方法注册表与平台分支 |
| `python/sglang/srt/layers/quantization/fp8.py` | 3807 行 | FP8 配置、权重创建、GEMM 分派 |
| `python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py` | 119 行 | INT4 的 qweight/qzeros/scales 与 kernel 转发 |
| `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` | 2052 行 | `FusedMoE`：EP/TP 切分、dispatch/combine |
| `python/sglang/srt/layers/moe/topk.py` | 3251 行 | `TopK` 与各种路由变体 |
| `python/sglang/srt/model_loader/loader.py` | 4361 行 | `DefaultModelLoader`、权重迭代、后处理 |
| `python/sglang/srt/model_loader/weight_utils.py` | 2339 行 | safetensors 迭代器与量化配置读取 |

## 常见误读

**误读 1：注册表的键是 `config.json` 里的任意字符串。**
实际是类的 `__name__`。`architectures[0]` 必须等于类名，否则要走
`TransformersForCausalLM` 兜底或直接报不支持。

**误读 2：`quant_config` 是全局单例，层里直接 import。**
实际是显式参数，从 loader 一路传到每个层。这样同一个进程里 target 模型与
draft 模型可以用不同的量化配置（投机解码场景），测试里也能单独构造一层。

**误读 3：TP=2 时 `o_proj` 的权重是 `[2048, 4096]`。**
反了。`o_proj` 是行并行，输入维切：`[4096, 2048]`。`qkv_proj` 才是输出维切：
`[3072, 4096]`。

**误读 4：`weight_scale` 一定是一个标量。**
逐张量 FP8 的 `weight_scale` 形状是 `[len(output_partition_sizes)]`，对
`qkv_proj` 是 3 个值，q/k/v 各一个。分块量化的 `weight_scale_inv` 是二维块表。

**误读 5：量化就是加载后乘一个 scale。**
权重在 `create_weights()` 时就是目标 dtype 的空张量，量化方法同时决定参数名
（`weight` vs `qweight/qzeros/scales`）和 GEMM 入口；加载后还有一次
`process_weights_after_loading()` 做 repack/搬移。

**误读 6：MoE 的专家并行等于张量并行。**
EP 切"哪些专家在哪个 rank"，TP 切"一个专家内部多宽"。两者可以同时开，
`num_local_experts` 与 `intermediate_size_per_partition` 分别由这两个维度决定。

**误读 7：`EntryClass` 只能是一个类。**
可以是列表，把同一文件的多个兼容类一起导出，注册表逐个用类名登记。

## 自测

1. `config.json` 的 `architectures` 是 `["Qwen2ForCausalLM"]`，但仓库里没有
   同名类，只有一个类叫 `Qwen2ForCausalLMV2`。会发生什么？
2. 新增一个模型文件时，除了写 `nn.Module`，还必须提供哪两个模块级约定？
3. Llama-3.1-8B、TP=4 时，`qkv_proj` 每卡形状是多少？KV head 是否被复制？
4. `gate_up_proj` 的 `output_partition_sizes` 为什么是两项，而不是一项？
5. FP8 逐张量量化下，`down_proj` 的 `weight_scale` 形状是什么？分块量化
   （`weight_block_size=[128,128]`）下 `weight_scale_inv` 呢？
6. AWQ 的 `qweight` 为什么是 `[input, output/8]` 而不是 `[output, input]`？
7. 说出 `process_weights_after_loading()` 至少两个具体职责。
8. 128 个专家、`moe_ep_size=8`、`moe_tp_size=2`、`intermediate_size=1408` 时，
   每个 rank 的 `w13_weight` 形状是什么？

<details>
<summary>参考答案</summary>

1. 快速路径找不到；`_normalize_archs()` 过滤掉不认识的
   `Qwen2ForCausalLM` 并追加 `TransformersForCausalLM`。后端可用就用它加载，
   否则抛 `ValueError` 并列出支持列表。
2. 模块级 `EntryClass`（类或类列表），以及类名与 HF `architectures` 一致；
   另外构造签名要接受 `config`、`quant_config`、`prefix`，并提供
   `load_weights(weights)`。
3. q 每卡 8 个 head = 1024 列，k/v 各 8/4=2 个 head = 256 列，合计
   `[1536, 4096]`。`num_key_value_heads=8 >= tp_size=4`，所以 KV head 被切分，
   不复制；`num_kv_head_replicas=1`。
4. 因为它是 `MergedColumnParallelLinear(hidden, [intermediate]*2)`，把 gate 与
   up 两个逻辑输出打包进一个参数；`output_sizes` 有两项，父类对每一项分别
   除以 `tp_size`，得到 `[7168, 7168]`（TP=2）。
5. 逐张量 `[1]`（行并行，`output_partition_sizes=[4096]`）；分块
   `32 × 56`（每卡 `4096×7168`，按 128 向上取整）。
6. 因为 4-bit 权重按"输入维优先"的转置布局打包，8 个 4-bit 值塞进一个
   int32，所以输出维要除以 `pack_factor=8`；`input_dim=0`、`output_dim=1`
   也与此对应。
7. 例如：把 FP8 的 scale 规范化/重排成后端要的布局；把 bf16 在线量化的权重
   转成 FP8；对 AWQ 做 repack；把参数搬到 GPU 或做 padding。
8. 每 rank 路由专家 `128/8=16` 个；`intermediate_size_per_partition=1408/2=704`；
   `w13_weight` 形状 `[16, 2*704, hidden]`，`w2_weight` 形状
   `[16, hidden, 704]`。

</details>

## 延伸阅读

- `python/sglang/srt/models/registry.py` 文件头：说明它改编自 vLLM 的
  registry，以及为什么保留 `EntryClass` 约定。
- `python/sglang/srt/layers/quantization/base_config.py`：`QuantizationConfig`
  与 `LinearMethodBase` 的抽象方法清单。
- `python/sglang/srt/layers/quantization/fp8.py` 的
  `process_weights_after_loading()`：FP8 在不同后端上的权重布局差异。
- `python/sglang/srt/layers/moe/topk.py` 的 `TopKConfig`：grouped top-k、
  renormalize、shared expert slot 等路由变体。
- `docs/` 下的量化文档（若存在）：按 `docs/` 目录检索 "quantization"。
- 论文：AWQ（arXiv:2306.00978）、GPTQ（arXiv:2210.17323）、
  FP8 Formats for Deep Learning（arXiv:2209.05433）。
