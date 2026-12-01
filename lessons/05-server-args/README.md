# 第 5 章：配置系统：ServerArgs、参数组与模型配置

读 SGLang 的人几乎都在同一处卡住：想确认某个行为由哪个参数控制，打开
`python/sglang/srt/server_args.py`，却发现它不是"几千行的 dataclass 字段清单"，而是
一个 993 行的**记录骨架**——字段散在 `arg_groups/fields/` 的 12 个文件里，默认值
大多写成 `None`，真正的数值由 `arg_groups/*_hook.py` 在启动时算出来。

本章回答四个问题：配置表面为什么这么大；字段按什么维度分组；一个 `--flag` 如何从
shell 变成运行时组件手里的值；`ModelConfig` 为什么要在 `ServerArgs` 之外再造一层
HF 配置适配。不读它的典型症状：改了参数但行为没变（被 hook 覆盖）；报错提到某字段
却搜不到定义（在 `fields/`）；两个参数冲突而不知谁让路（解析顺序决定）；换台机器
就 OOM（`--mem-fraction-static` 按显存算）。**急着查字段的读者可以直接跳到 §4.5**
那张 8 行速查表。分工：第 4 章讲 HTTP 协议如何变成一次 `Engine.generate`，本章讲那次
调用携带的**配置**从哪来、被谁改写；组件怎么用这些参数工作，从第 6 章开始展开。

## 本课定位

### 你将学会

- 说清 `ServerArgs` 的形态：为什么 `server_args.py` 只有 993 行而配置表面有 5.5k 行。
- 按"谁读它"给 22 个命名空间归类，并在 `arg_groups/fields/` 里定位字段。
- 复述 `--flag` → `prepare_server_args` → `resolve_once` → `publish` → 构造实参链路。
- 解释大量字段为何声明为 `None`，以及 `mem_fraction_static` / `page_size` /
  `attention_backend` 三个默认值的真实来源；读懂 `declare_resolution` 的"输入不可变、
  决策带来源"约定，并举出两个真实校验例子（一硬冲突、一静默推导）。
- 说明 `ModelConfig` 从 `ServerArgs` 拿到什么、把 HF config 改写成什么，以及
  `context_len` / `dtype` / `head_dim` 在运行时被谁读。

### 前置知识

- [第 2 章 架构亮点](../02-architecture-highlights/README.md)：TokenizerManager /
  Scheduler / ModelRunner 三段式运行时；本章默认你知道 Scheduler 是每个 `(pp_rank, tp_rank)` 一个
  子进程。
- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：`PortArgs` 在启动时分配。
- Python `argparse` 与 `multiprocessing`：知道 `mp.Process(target, args=...)` 会把
  `args` pickle 给子进程即可。
- `msgspec` 的最小知识（本章不解释它的全部，但下面三点必须提前有）：
  `msgspec.Struct` 是"带 slots、字段顺序固定"的类型化记录，比 `dataclass` 更省内存、
  序列化更快；`msgspec.defstruct(name, fields)` 在**运行时**造出这样一个类并返回；
  `__reduce__` 只在把对象交给 `pickle`（也就是 `mp.Process` 的 `args`）时才被调用。
  本章 §2.1 会用它解释 `ServerArgs` 的形态。

### 本章不深入

- 单个参数的**性能含义**（page size 与 KV 池布局、chunked prefill 与 TTFT）留给
  [第 7 章](../07-scheduler/README.md)、[第 9 章](../09-kv-memory-pool/README.md)、
  [第 11 章](../11-attention-backends/README.md)。
- 命名空间读权限审计（`SGLANG_ROLE_NAMESPACES`）与全量 40 多个 hook 的条件分支：
  前者是运维话题，后者会变成源码复述，本章只挑能说明机制的例子。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 字段命名空间 | namespace | 一组同主题字段的类，如 `Schedule` | `python/sglang/srt/arg_groups/fields/schedule.py:20` |
| 输入记录 | raw record | 只承载操作者输入的 `ServerArgs`，解析前不可变 | `python/sglang/srt/server_args.py:253` |
| 解析 | resolution | 按依赖顺序补默认值、做推导、做校验的一次性过程 | `python/sglang/srt/server_args.py:266` |
| hook | handler | 一个只做一件事的解析步骤，如 `handle_hicache` | `python/sglang/srt/arg_groups/hicache_hook.py` |
| 声明 | declare | 把解析决策记进 `_resolved_overrides`，附来源名 | `python/sglang/srt/arg_groups/overrides.py:111` |

## 一、模块总览：配置系统在启动链上的位置

配置系统不是"一个文件"，而是四层，每层解决一个不同的问题：

1. **声明层**（`arg_groups/fields/*.py`）：591 个字段写下类型、帮助、别名、可解析性、
   回退值——只描述"有什么可配"。
2. **装配层**（`server_args.py`）：摊平成一张 `msgspec` 记录、生成 CLI、塞回记录——管进出。
3. **解析层**（`arg_groups/pipeline.py` + 各 hook）：补默认值、推导、校验——管互相约束。
4. **发布层**（`runtime_context.py`）：按命名空间切开、发布成**默认只读**的视图
   （运行期唯一的写入口是显式 `get_context().override(...)`）——管运行时怎么取值。

![图 5-1 参数从输入到运行时组件](img/fig-1-args-to-components.svg)

图 5-1 参数从输入到运行时组件

图 5-1 有两条互不替代的通道：记录被 pickle 进每个 `mp.Process`（虚线），进程内代码读
`publish` 之后的命名空间包（绿色）。前者让子进程拿到完整输入，后者让热路径不必带着 591
个字段到处跑。组件各读自己的包：HTTP 读 `serving`，TokenizerManager 读
`serving`/`model`/`schedule`/`mm`，Scheduler 几乎全读，ModelRunner 读 `model`/`memory`/`exec`。

## 二、关键数据结构

### 2.1 `ServerArgs`：一张记录 + 22 个命名空间

`python/sglang/srt/server_args.py` 的规模错觉来自目录重构：文件现在只有 993 行，
字段声明搬到 `arg_groups/fields/`（4527 行）。大纲说的"4k 行"是这份声明面在旧布局
里的量级，拆开之后连 `server_args.py` 一起算要到 5.5k。文档字符串写明了新约定：

`python/sglang/srt/server_args.py:253-261`

```python
class ServerArgs:
    """Raw server configuration, sealed when resolution starts.

    Add fields to the matching namespace in ``arg_groups/fields/`` using
    ``A[T, help]`` or ``A[T, Arg(...)]``; see ``arg_utils.Arg`` for CLI metadata.
    Only dynamic choices, removed flags, and ``--config`` need manual
    registration in ``add_cli_args``. ``POSITIONAL_FIELD_ORDER`` preserves
    the positional constructor signature when these namespaces are assembled.
    """
```

三句话各对应一个设计决定：字段必须写进命名空间；只有动态 choices、被删除的
flag、`--config` 要手写 argparse；位置参数顺序由 `python/sglang/srt/arg_groups/field_order.py` 固定，因为
`Engine(**kwargs)` 与 `ServerArgs(...)` 共用签名。

摊平在模块级完成（`python/sglang/srt/server_args.py:523-565`）。它做三件事，可以
用下面的"重绑定前/后"看明白（示意，不是源码）：

```text
# 重绑定前：只有一个"空壳"类，方法在类体里，字段还没进来
class ServerArgs:                  # resolve_once / __setattr__ / __reduce__ …
    def resolve_once(self): ...

# ① 把 22 个命名空间的字段收集成三张表
annotations, defaults, namespaces = collect_input_fields(_INPUT_NAMESPACES)
#   {字段名: 类型} / {字段名: 默认值} / {字段名: "schedule"} ← 审计与"谁改它"靠第三张

# ② 用三张表造新类，③ 把旧方法搬进新类的 namespace，再让模块名指向新类
ServerArgs = msgspec.defstruct("ServerArgs", fields, namespace={...方法...}, dict=True)
```

三个参数各解决一个问题。`fields` 是"591 个字段从哪来"——没有它，字段就得手写进类体，
命名空间文件也就失去意义。`namespace=` 把原类体的方法（`resolve_once` /
`__setattr__` / `check_server_args`）搬过去，所以重绑定之后 `ServerArgs.resolve_once`
仍然存在。`dict=True` 让这个 Struct 实例额外带一个 `__dict__`：`_raw_input`、
`_resolved_overrides`、`_resolution_finished` 这些**账本**因此存在字段之外，既不会
被序列化进"配置"，也不会让 591 个字段的布局变长。

`collect_input_fields` 负责合并与查重：两个命名空间声明同名字段就抛 `ValueError`
（"a field belongs to exactly one namespace"，
`python/sglang/srt/arg_groups/fields/__init__.py:29-37`）。`namespace_of()` 因此对
任意字段有唯一答案，读权限审计才有确定含义。

### 2.2 字段按什么维度分组

分组维度不是"数据类型"，而是**谁在运行时读它**，以及**它的默认值依赖什么**。
12 个文件、22 个类，按主题归成四簇：

| 簇 | 命名空间类 | 回答的问题 | 典型字段 |
|---|---|---|---|
| 模型 | `Model`、`Mm`、`UocrDocumentConfig`、`Lora` | 加载哪个模型、怎么加载 | `model_path`、`dtype`、`quantization`、`context_length` |
| 拓扑 | `Parallel`、`Disagg` | 几个进程、怎么连 | `tp_size`、`dp_size`、`pp_size`、`disaggregation_mode` |
| 执行 | `ExecKernel`、`ExecGraph`、`ExecOverlap`、`ExecMoe`、`ExecComm`、`ExecMamba`、`ExecDeterministic`、`ExecDllm`、`ExecOffload`、`ExecFeatures` | 用哪个 kernel / 图 / 并行通信 | `attention_backend`、`cuda_graph_config`、`disable_overlap_schedule` |
| 资源与服务 | `Schedule`、`Memory`、`Spec`、`Serving`、`Observability`、`Device` | 显存怎么分、调度多激进、对外暴露什么 | `mem_fraction_static`、`page_size`、`max_running_requests`、`tokenizer_worker_num` |

`exec` 拆成 10 个子类的原因写在 `python/sglang/srt/arg_groups/fields/exec_.py` 的类名
上：`ExecGraph` 的默认值依赖显存与 batch size，`ExecKernel` 依赖硬件与模型架构，
`ExecDeterministic` 与前两者冲突（确定性推理会关掉一批非确定性 kernel）。合在一起，
管线就无法只对其中一组按需排序。

![图 5-3 本章点名的 5 个命名空间（共 22 个）](img/fig-3-namespaces.svg)

图 5-3 本章点名的 5 个命名空间（共 22 个）

### 2.3 字段元数据：`A[T, Arg(...)]`

字段的 CLI 元数据不是一个平行字典，而是塞进类型注解里，`python/sglang/srt/arg_groups/arg_utils.py:65-84`：

```python
class Arg(msgspec.Struct, frozen=True):
    """CLI argument metadata attached to a field via ``Annotated``."""

    help: str = ""
    choices: list | None = None
    aliases: list[str] | None = None
    cli_name: str | None = None
    type_parser: Callable | None = None
    # …（nargs / required / action / action_kwargs / const 略）
    # Skip automatic CLI registration.
    no_cli: bool = False
    # Allow resolution passes to declare a value for this field.
    resolvable: bool = False
    # Scalar fallback when neither resolution nor input supplies a value.
    # Machine- or config-dependent defaults belong in resolution hooks.
    fallback: Any = None
```

`resolvable` 与 `fallback` 是理解整章的钥匙。`resolvable=True` 是"允许解析阶段替
操作者决定"的白名单（`resolvable_fields()` 靠它计算）。`fallback` 只允许**标量**：
`fallbacks_of()` 断言拒绝 list/dict/set（可变对象会被每个读者共享），并断言它只出现
在默认值为 `None` 的字段上。

与它并列的是 `Derived`：那不是配置，而是"从配置算出来、运行时才填"的字段
（如 `attn_tp_size`），`fn` 是延迟解析的点分路径。分工很清楚：`Arg` 管输入与 CLI，
`Derived` 管派生值与运行时占位。

### 2.4 形态：`msgspec.Struct` 与写保护

`ServerArgs` 是 `Struct` 而非 `dataclass`：字段访问走结构体偏移，没有 `__dict__`
查找；代价是 `__setattr__` 要显式处理。序列化要分两条路径看——跨进程（`mp.Process`
的 `args`）走 `pickle`，`__reduce__` 因此生效；进程内或消息通道用 msgspec 的
msgpack，与 `__reduce__` 无关。`python/sglang/srt/server_args.py:480-502` 借
`__setattr__` 做了两层封印：解析中禁止写输入字段，解析后整条记录只读，报错直接
给出替代做法（`declare_resolution` 或 `get_context().override`）。

## 三、从 `--flag` 到构造实参

### 3.1 三条入口，一条主干

三条入口最终都在 `resolve_once` 汇合，但前半段不同：`sglang serve`
（`python/sglang/cli/serve.py:99-108`，先剥掉 `--model-type`）与
`python -m sglang.launch_server`（`python/sglang/launch_server.py:55-71`）都先调
`prepare_server_args(argv)`；离线 `Engine(**kwargs)`
（`python/sglang/srt/entrypoints/engine.py:289-330`）直接把 kwargs 交给
`msgspec.Struct` 构造器。共同起点是 `Engine._launch_subprocesses` 里那次
`resolve_once()`（`python/sglang/srt/entrypoints/engine.py:1202`）——图 5-1 里 Engine
直指记录的蓝色旁路画的就是这件事。`run_server` 的第一件事同样不是起服务而是解析
（`python/sglang/launch_server.py:19-27`）：

```python
def run_server(server_args):
    """Start the server server_args selects: encoder (HTTP or gRPC), Ray, or HTTP."""
    # `prepare_server_args` returns raw input. Resolve it before any server
    # starts, so that its checks, among them that `--grpc-mode` requires
    # `--encoder-only`, run first.
    server_args.resolve_once()
    cfg = resolving_view(server_args)
```

注释里那句"returns raw input"是整章的约定：`prepare_server_args` 只做 argparse，
不做任何默认值补全。这样"操作者要什么"与"引擎决定用什么"始终是两个可分辨的
东西——报错时能说清是用户输入冲突，还是引擎推导冲突。

### 3.2 CLI 是怎么自动生成的

`add_cli_args_from_dataclass` 遍历字段、按注解形态分派（`python/sglang/srt/arg_groups/arg_utils.py:316-331`）：

```python
    for field in record_fields(cls):
        if fields is not None and field.name not in fields:
            continue

        hint = hints.get(field.name)
        if hint is None:
            continue

        raw_type, arg_meta = _unwrap_annotated(hint)
        if arg_meta is None:
            continue
        if arg_meta.no_cli:
            continue

        cli_name = arg_meta.cli_name or _field_to_cli_name(field.name)
        names = [cli_name] + (arg_meta.aliases or [])
```

后面按类型分派：`bool` 用 `store_true`，`Literal` 变成 `choices`，`List[X]` 用
`nargs="+"`，其余走标量 `type=`。最易忽略的是 `dest` 对齐：`tp_size` 的别名是
`--tensor-parallel-size`，但 argparse 命名空间里必须有 `tp_size` 这个键。
反向映射是 `from_cli_args`（`python/sglang/srt/server_args.py:451-457`）：按
`record_fields` 逐个 `hasattr` 取值，跳过没有 CLI 表面的字段（如 `stat_loggers`），
于是字段可以只存在于 Python API、不出现在命令行。

`from_cli_args` 是反向映射，`python/sglang/srt/server_args.py:451-457`；它按
`record_fields` 逐个 `hasattr` 取值，刻意跳过没有 CLI 表面的字段（如
`stat_loggers`），让 dataclass 默认值生效。这是"字段可以只存在于 Python API、
不出现在命令行"的实现方式。

### 3.3 `prepare_server_args`：CLI 的完整入口

`python/sglang/srt/server_args.py:769-779`：

```python
    parser = argparse.ArgumentParser(prog="sglang serve")
    ServerArgs.add_cli_args(parser)

    # Check for config file and merge arguments if present
    if "--config" in argv:
        # Import here to avoid circular imports
        from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger

        # Extract boolean actions from the parser to handle them correctly
        config_merger = ConfigArgumentMerger(parser)
        argv = config_merger.merge_config_with_args(argv)
```

两点值得记住：`--config` 的合并发生在 `parse_args` **之前**，靠重写 `argv` 实现，
所以 YAML 与命令行的优先级完全由 args 顺序决定；"某个 flag 是不是显式给的"无法从
字段反推（`None` 既可能是没给，也可能是解析后为空），所以用
`_radix_eviction_policy_explicitly_set` 这类下划线字段单独记，
`fields/schedule.py` 的 `_max_running_requests_explicitly_set` 是同一套路。
`_launch_command` 同样不是配置，而是"配置怎么被要求的"——于是 `/get_server_info`
在子进程里也能回答同样的问题。

### 3.4 解析：一次、按顺序、带来源

`resolve_once` 保证幂等与不可重试，`python/sglang/srt/server_args.py:266-278`：

```python
    def resolve_once(self) -> None:
        """Resolve once, preserving declarations across pickling to child processes.

        Handlers are not idempotent over their own output. A failed resolution
        cannot be retried on the same record.
        """
        if getattr(self, "_resolution_finished", False):
            return
        if getattr(self, "_resolution_failed", False):
            raise RuntimeError(
                "resolution already failed on this ServerArgs; the handlers that "
                "ran left their writes on the record, and a second pass would "
                "read that partial output as fresh input. Build a new record "
                "from the corrected arguments."
            )
```

"不能重试"不是偷懒：hook 会写字段，跑到一半失败时记录已被部分改写，第二遍会把
改过的值当成输入。所以第二次调用直接抛错——这也解释了 `TokenizerManager` 为什么
是 `assert_published(...)` 而不是自己再解析一遍。

管线是一个长相朴素的长函数，`python/sglang/srt/arg_groups/pipeline.py:38-49`：

```python
    # What the caller asked for, before any handler runs; this plus the
    # stash is the resolution result the projection reads.
    server_args._raw_input = {
        field.name: getattr(server_args, field.name)
        for field in record_fields(type(server_args))
    }

    # Preserve launcher-stage declarations made before Engine starts. They are
    # part of the same resolution result as the declarations accumulated below.
    server_args._resolved_overrides = list(
        getattr(server_args, "_resolved_overrides", ())
    )
```

三个对象从此固定：`_raw_input`（输入快照）、`_resolved_overrides`（决策清单，每项
带来源名）、记录里声明处的默认值。`resolving_view()` 的优先级写死在
`python/sglang/srt/arg_groups/overrides.py:179-195`：最后一条声明 → 快照 → `fallback`。

"我现在读 `server_args.x` 会拿到什么"取决于所处阶段：

| 阶段 | 读 `server_args.x` 得到 | 写 `server_args.x` | 读 `get_schedule().x` |
|---|---|---|---|
| resolve 前 | 操作者输入，没给就是 `None` | 允许 | 抛"not published" |
| resolve 中 | 声明里看得见的那份输入（hook 读的是 `resolving_view`） | 禁止，提示改用 `declare_resolution` | 抛"not published" |
| publish 后 | 操作者输入（**不是**解析结果） | 禁止，提示改用 `get_context().override` | 解析结果（只读） |

最后一行最容易搞错：解析结果不在记录里，而在发布出去的命名空间包里。拿
`--page-size` 走一遍：输入 `None` → hook `declare_resolution(..., page_size=1)`
（`python/sglang/srt/arg_groups/overrides.py:1728-1739` 的返回值交给 post-process
pass）→ publish 之后 `get_schedule().page_size == 1`，而 `server_args.page_size`
仍是 `None`。

顺序不是随意的，注释密度就是证据：`handle_gpu_memory_settings` 必须在
`handle_model_specific_adjustments` 之前（模型默认值要影响显存估算），
`_sampling_backend_default` 要在 `handle_attention_backend_compatibility` 之前；
末尾 `handle_kv_cache_sharding` 被调用**两次**——能力调整可能晚到地改掉 backend，
幂等的分片闸门要按最终值再跑一遍。

![图 5-2 一次启动里参数的解析与发布](img/fig-2-resolution-pipeline.svg)

图 5-2 一次启动里参数的解析与发布

### 3.5 声明：为什么 hook 不直接写字段

`python/sglang/srt/arg_groups/overrides.py:111-120` 与 `132-136`：

```python
def declare_resolution(server_args: Any, source: str, **fields: Any) -> None:
    """Append field decisions without changing raw inputs.

    Reject unknown fields and declarations on the published record. After
    publication, use ``RuntimeContext.override`` to update config bags.
    """
    if is_record(server_args):
        unknown = sorted(set(fields) - field_names(type(server_args)))
        if unknown:
            raise AttributeError(f"{source}: {unknown} are not ServerArgs fields")
    # …（121-131：若这份记录正是已发布的那一份，抛 ValueError）
    stash = getattr(server_args, "_resolved_overrides", None)
    if stash is None:
        stash = []
        server_args._resolved_overrides = stash
    stash.append((source, dict(fields)))
```

代价是每次读都要过一遍 `resolving_view`；换来三件事：`/get_server_info` 能列出
"这个值是谁定的"；失败记录可整份丢弃；发布后写入立刻报错
（`python/sglang/srt/arg_groups/overrides.py:125-131`）。

### 3.6 发布：`publish` 与命名空间包

`python/sglang/srt/runtime_context.py:1352-1370` 是一排几乎一样的访问器：

```python
def get_model() -> _ConfigBag:
    return _CONTEXT.config_bag("model")
# …（schedule / exec / memory / spec / lora / mm / disagg / serving / observability）
```

`publish` 的文档字符串（`python/sglang/srt/runtime_context.py:1531-1560`）写明三条不变量：一个进程
同时只有一份活配置；重发布是 last-publish-wins；`role` 既是溯源也是读权限的键。
Scheduler 在子进程入口发布，`python/sglang/srt/managers/scheduler.py:7533-7541`：

```python
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=pp_rank),
            dp_rank=dp_rank,
            gpu_id=gpu_id,
        ),
    )
```

`ranks` 不是配置而是 launcher 的放置结果：`gpu_id` 由 `compute_local_gpu_id` 算、
`dp_rank` 由控制器指定，二者写进 `parallel` 与 `device` 包——运行时代码读
`get_parallel().tp_rank` 即可，不必知道自己被放在哪。

### 3.7 三个组件的构造实参

**TokenizerManager**：实参就是两个对象，`python/sglang/srt/entrypoints/engine.py:207-214`：

```python
def init_tokenizer_manager(
    server_args: ServerArgs,
    port_args: PortArgs,
    TokenizerManagerClass: Optional[TokenizerManager] = None,
) -> Tuple[TokenizerManager, TemplateManager]:
    TokenizerManagerClass = TokenizerManagerClass or TokenizerManager
    tokenizer_manager = TokenizerManagerClass(server_args, port_args)
```

`TokenizerManager.__init__` 第一件事是存档并断言发布关系
（`tokenizer_manager.py:700-703`：`assert_published(server_args, role="tokenizer")`），
随后它并不读 `server_args.xxx`，而是读 `get_serving()`、`get_model()`、
`get_schedule()`（`tokenizer_manager.py:706-724`）——**构造期拿对象，运行期读包**。

**Scheduler**：`mp.Process` 的 `args` 带整份记录，`python/sglang/srt/entrypoints/engine.py:947-962`（节选）：

```python
                    with maybe_reindex_device_id(gpu_id) as gpu_id:
                        if prelaunch_dp_schedulers:
                            target = run_scheduler_process_with_init_pipe
                            args = (run_scheduler_process_func, writer)
                        else:
                            target = run_scheduler_process_func
                            args = (
                                server_args,
                                port_args,
                                gpu_id,
                                tp_rank,
                                pp_rank,
                                None,
                                writer,
                            )
                        proc = mp.Process(target=target, args=args)
```

pickle 一个 591 字段的记录并不便宜，但只发生一次；换来的是子进程**独立**发布，
不依赖父进程的全局状态。`ServerArgs.__reduce__`（`python/sglang/srt/server_args.py:504-512`）
就是为这条路径存在的：字段与解析账本一起走，反序列化时先恢复字段、最后重新上锁。

**ModelRunner**：构造实参是 `TpModelWorker` 里的 `server_args` 加 `ModelConfig`，
长度上限在 `python/sglang/srt/managers/tp_worker.py:588-596`：

```python
        max_req_len, max_req_input_len = get_request_length_limits(
            self.model_config.context_len,
            kv_capacity,
            dllm_block_size=(
                self.dllm_algorithm.block_size if self.dllm_algorithm is not None else 0
            ),
            num_reserved_tokens=compute_num_reserved_tokens(),
        )
```

这两个数经 `get_init_info()` 冒泡回父进程，写进 `tokenizer_manager.max_req_len`
（`python/sglang/srt/entrypoints/engine.py:1398`、`python/sglang/srt/entrypoints/http_server.py:298`），第 6 章的截断逻辑读的就是它——
**配置在 worker 里算、在 tokenizer 里用**。

## 四、默认值从哪里来

### 4.1 为什么大量字段声明为 `None`

`python/sglang/srt/arg_groups/fields/schedule.py:28-35` 就是典型写法：
`mem_fraction_static: A[Optional[float], "The fraction of the memory used for static
allocation …"] = None`，`max_running_requests` 同样是 `Optional[int] = None`。

`None` 是**三态**的第一态：没给；第二态是声明里的 `fallback`（标量）；第三态是
hook 算出的决策。写成"默认 0.88"会立刻失去区分度：用户显式给 0.88 却 OOM，该建议
改参数；引擎自动算出 0.88 却 OOM，该建议降 batch。

### 4.2 `--mem-fraction-static`：按显存算出来的

`python/sglang/srt/arg_groups/memory_hook.py:325-341`：

```python
        if post_capture_kv_sizing:
            # Post-capture sizing measures free memory after graph capture, so
            # skip the graph/activation reserve; keep only the floor + parallel slack.
            reserved_mem = 1536
            reserved_mem += cfg.tp_size * cfg.pp_size / 8 * 1024
        else:
            # Tokens the activation working set scales with (per serving mode).
            if cfg.disaggregation_mode == "decode":
                running_requests = (
                    cfg.max_running_requests or decode_cuda_graph_config.max_bs or 1
                )
                draft_tokens = cfg.speculative_num_draft_tokens or 1
                activation_tokens = max(running_requests * draft_tokens, 2048)
            elif cfg.chunked_prefill_size > 0:
                activation_tokens = max(cfg.chunked_prefill_size, 2048)
            else:
                activation_tokens = max(cfg.max_prefill_tokens, 2048)
```

之后按 `(gpu_mem - reserved_mem) / gpu_mem` 反推比例（三位小数），拿不到显存时用
0.95，VLM 再走 `adjust_mem_fraction_for_vlm`。用两个数字看"换台机器行为不同"：
80 GiB 卡、`reserved_mem` 估 6 GiB → `(81920-6144)/81920 ≈ 0.925`；24 GiB 卡、
`reserved_mem` 估 5 GiB → `(24576-5120)/24576 ≈ 0.792`——后者的静态区只有 19 GiB，
权重一样大时留给 KV 池的更少，原因在分母。

### 4.3 `--page-size`：两级默认

`python/sglang/srt/arg_groups/overrides.py:1728-1739`：

```python
    if (
        get_platform().is_hip
        and envs.SGLANG_AITER_KV_CACHE_LAYOUT.get().lower() == "vectorized_5d"
    ):
        logger.info(
            "Setting page_size=64 as default for "
            "SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d."
        )
        return {"page_size": 64}
    if not get_platform().is_musa:
        return {"page_size": 1}
    return {"page_size": 64}
```

默认 1；64 只见于 MUSA 与 ROCm 的 5D 向量化布局。这类平台相关默认只能放在
post-process pass——字段默认值不能读环境。

### 4.4 `--attention-backend`：探测出来的

`python/sglang/srt/arg_groups/overrides.py:1414-1427`：

```python
def _attention_backend_default(view: Any) -> dict:
    if view.prefill_attention_backend is not None and (
        view.prefill_attention_backend == view.decode_attention_backend
    ):  # override the default attention backend
        return {"attention_backend": view.prefill_attention_backend}
    if view.attention_backend is None:
        backend = get_default_attn_backend(
            view, use_mla_backend(view), model_config_of(view)
        )
        logger.info(
            f"Attention backend not specified. Use {backend} backend by default."
        )
        return {"attention_backend": backend}
    return {}
```

两条规则：prefill 与 decode 显式一致时提升为统一后端；否则按平台 + 是否 MLA +
模型配置探测。探测结果写日志，所以"我的后端是哪来的"总有答案，但答案在启动日志
里，不在命令行里。

### 4.5 8 个关键字段速查

| CLI | 字段（命名空间） | 默认值来源 | 谁读 | 一句话语义 |
|---|---|---|---|---|
| `--tp-size` | `tp_size`（parallel） | 声明默认 `1` | 所有进程 | 张量并行宽度；决定起几个 Scheduler |
| `--mem-fraction-static` | `mem_fraction_static`（schedule） | hook 按显存算 | Scheduler / KV 池 | 权重 + KV 池占显存的比例 |
| `--max-running-requests` | `max_running_requests`（schedule） | `None`，下游按图/池定 | Scheduler 准入 | 同时运行的请求上限，也换算成请求池行数 |
| `--chunked-prefill-size` | `chunked_prefill_size`（schedule） | `None`，按后端/模型定 | Scheduler | 一个 prefill chunk 的 token 上限，`-1` 关闭 |
| `--page-size` | `page_size`（schedule） | `1`（MUSA / ROCm 5D 为 64） | KV 池 / 分配器 | 一个 page 覆盖多少 token |
| `--attention-backend` | `attention_backend`（exec.kernel） | 探测（4.4） | 每个 attention 层 | prefill / decode 的 attention kernel 族 |
| `--enable-hierarchical-cache` | `enable_hierarchical_cache`（memory） | 声明默认 `False` | HiCache 层 | 是否启用 host/disk 分层 KV |
| `--speculative-algorithm` | `speculative_algorithm`（spec） | `None` | Scheduler / draft worker | 投机解码算法（EAGLE/NGRAM/DFLASH/…） |

`--enable-hierarchical-cache` 的别名是 `--enable-hicache`
（`python/sglang/srt/arg_groups/fields/memory.py:109-111`）。`--speculative-algorithm`
是 `Optional[str]` 而非 `Literal`，因为插件可 `SpeculativeAlgorithm.register` 注册
算法——"choices 动态化"必须手写 argparse。`--max-running-requests` 留 `None` 也不只是
调度语义：它最终变成请求池行数（`python/sglang/srt/mem_cache/kv_cache_configurator.py:191-201`）。

## 五、校验与推导的两个真实例子

### 5.1 静默推导：MIS 关掉 chunked prefill 与 radix cache

先解释缩写：MIS（multi-item scoring）是"一次请求里给多个候选各打一个分"的模式
（`--enable-mis`）。它需要一条覆盖**整段** prompt 的自定义 attention mask，而
chunk 会把 prompt 切成前后两段、mask 也就断了，所以开了 MIS 就不能再分块 prefill，
前缀缓存里的分段复用也失去意义。

`python/sglang/srt/arg_groups/attention_hook.py:581-596`：

```python
    if not cfg.disable_radix_cache:
        logger.warning("Radix cache is disabled because --enable-mis is set.")
        declare_resolution(
            server_args,
            "_handle_multi_item_scoring",
            disable_radix_cache=True,
        )

    if cfg.chunked_prefill_size != -1:
        logger.warning("Chunked prefill is disabled because --enable-mis is set.")
        declare_resolution(
            server_args,
            "_handle_multi_item_scoring",
            chunked_prefill_size=-1,
        )
```

紧随其后是另一种强度（`attention_hook.py:598-603`）：它比较
`attention_backends_of(resolved_view(server_args))` 的两个返回值，只要不是
`flashinfer` 就抛一条"MIS 需要 flashinfer 才能支持自定义 attention mask"的断言。

同一个 hook 里两种处理：前两个是**可推导**的（MIS 需要整段 mask，chunk 会切断它），
引擎直接改并打 warning；第三个是**不可推导**的（后端取决于部署者的显存与精度取舍），
所以让人改。判断标准一句话：引擎能否唯一确定正确值。

### 5.2 硬冲突：两个开关会导到 O(max_batch_size) 次编译

`python/sglang/srt/arg_groups/validation_hook.py:328-334`：

```python
    assert not (cfg.disable_cuda_graph_padding and cfg.enable_torch_compile), (
        "--disable-cuda-graph-padding is incompatible with --enable-torch-compile. "
        "With padding disabled, every distinct batch size gets its own torch.compile + "
        "Triton autotune cycle (O(max_batch_size) compilations) instead of the small fixed "
        "set of padded bucket sizes, causing engine initialisation to stall for many minutes. "
        "Remove --disable-cuda-graph-padding or --enable-torch-compile."
    )
```

这条错误信息值得模仿：说清冲突是什么、机制为什么冲突、后果是什么、两个可选修法。
相比之下 `chunked_prefill_size % page_size == 0`（`validation_hook.py:404-407`）只需
一句断言，因为修法唯一。

`check_server_args` 在 `resolve_once` 之后、`publish` 之前被调用
（`python/sglang/srt/entrypoints/engine.py:1214`），看到的是最终值；而
`validate_removed_options` 这类"是否给了已删除 flag"的检查必须在管线最前面跑
（`pipeline.py:55`），因为后面的 hook 会改掉这些值。

## 六、环境变量闸门

`--flag` 与 `SGLANG_*` 环境变量是两套开关，方向是**命令行写入环境变量**，
`python/sglang/srt/arg_groups/serving_hook.py:336-344`：

```python
def handle_environment_variables(server_args: Any):
    cfg = resolving_view(server_args)
    handle_multimodal_feature_transport(server_args)
    envs.SGLANG_ENABLE_TORCH_COMPILE.set("1" if cfg.enable_torch_compile else "0")
    if cfg.mamba_ssm_dtype is not None:
        envs.SGLANG_MAMBA_SSM_DTYPE.set(cfg.mamba_ssm_dtype)
    envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.set(
        "1" if cfg.enable_deterministic_inference else "0"
    )
    if cfg.enable_deterministic_inference:
        envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.set("0")
```

为什么要绕一道？因为要读这些开关的代码常常拿不到 `ServerArgs`：`torch.compile` 的
封装层、Triton kernel 的选择函数、甚至 fork 之前的第三方库。环境变量是唯一能跨过
这些边界的通道；"命令行优先"的语义必须显式写出来，否则子进程读到的值会不一致。

闸门本身是描述符（`python/sglang/srt/environ.py:103-117` 的 `EnvField._read`）：
先 `os.getenv`，没设就返回 `_resolve_default()`（可以是 callable，支持平台相关
默认），设了就 `parse()`，解析失败抛带变量名的 `ValueError`。它还有两个特性：
类型化（`EnvBool`/`EnvInt`/`EnvTuple` 各有 `parse`）与可冻结
（`freeze_env_reads()` 之后同名变量只解析一次，热循环不再 `getenv`）。
直接 `if envs.YOUR_FLAG` 会抛错，强制写 `.get()`——让"环境变量读在热路径上"
这件事显式化。

## 七、`ModelConfig`：HF 配置的适配层

`ServerArgs` 回答"怎么起服务"，`ModelConfig` 回答"这个 checkpoint 长什么样"，后者
由前者构造（`python/sglang/srt/configs/model_config.py:1099-1116`，节选）：

```python
        for record_type in type(server_args).__mro__:
            factory = _MODEL_CONFIG_FACTORIES.get(record_type)
            if factory is not None:
                return factory(
                    server_args,
                    # …（model_path / model_revision / is_draft_model / context_length）
                )

        cfg = resolving_view(server_args)
        quantization = (
            cfg.speculative_draft_model_quantization
            if is_draft_model
            else cfg.quantization
        )
```

第一个 `for` 是插件挂载点：`_MODEL_CONFIG_FACTORIES` 允许注册自定义 `ModelConfig`
子类，按 MRO 匹配。下面那段是 `is_draft_model` 分支：草稿模型复用同一套字段，但把
`speculative_draft_model_quantization` / `speculative_draft_config_file` 换成
`quantization` / `config_file`（`model_config.py:1120-1130`），再逐个传进 `ModelConfig(...)`。

### 7.1 三件被改写的事

**(1) dtype**（`python/sglang/srt/configs/model_config.py:2598-2609`，节选）：

```python
    # NOTE: getattr(config, "torch_dtype", torch.float32) is not correct
    # because config.torch_dtype can be None.
    if isinstance(config, dict):
        config_dtype = config.get("dtype", None) or config.get("torch_dtype", None)
        model_type = config.get("model_type", "")
    else:
        config_dtype = getattr(config, "dtype", None)
        model_type = getattr(config, "model_type", "")
    if isinstance(config_dtype, str):
        config_dtype = _STR_DTYPE_TO_TORCH_DTYPE.get(config_dtype, None)
    if config_dtype is None:
        config_dtype = torch.float32
```

`auto` 不是"照抄 config"，而是"照抄，但对 float32 降一次精度"，且对 Gemma 家族
改用 bf16（`model_config.py:2613-2631`）。注释那句 "getattr(config, torch_dtype,
torch.float32) is not correct" 点出一个真实 bug 源：`torch_dtype` 存在但为 `None`
时，`getattr` 的默认值不生效。

**(2) context length**（`model_config.py:1518-1556`）：`_derive_context_length` 先取
`get_context_length(hf_text_config)`；用户给的更大时先拼一条 message，再用
`SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN`（或 CI 标志）决定怎么用它——放行就
`logger.warning(message)` 并采用，否则 `raise ValueError(message)`。规则是"只许往下
调"，因为位置编码按 `max_position_embeddings` 训练过，超限会算错而不是报错。末尾 `self.hf_config.context_len = self.context_len` 把结果
反写回 HF config——适配层的典型动作：不只读，还补齐。

**(3) shape**：`_derive_model_shapes()`（`model_config.py:1565`）用
`hidden_size // num_attention_heads` 补 `head_dim`，`v_head_dim` 缺失时等于
`head_dim`，再给 SWA 兜底，全部 `setattr` 回 `hf_text_config`——这些值随后被
attention 层、KV 池与 CUDA Graph 的静态形状同时使用。

### 7.2 运行时读它做什么

| `ModelConfig` 字段 | 读取者 | 用途 |
|---|---|---|
| `context_len` | `TpModelWorker`（`python/sglang/srt/managers/tp_worker.py:588`） | 算 `max_req_len`，决定第 6 章的截断 |
| `dtype` | ModelRunner / 权重加载 | 参数与激活 dtype |
| `head_dim` / `v_head_dim` | attention 后端、KV 池 | KV 单元大小与 page 布局 |
| `get_num_kv_heads(tp_size)` | KV 池 | TP 后每 rank 的 KV head 数 |
| `is_generation` / `is_multimodal` | TokenizerManager | 走 embedding 还是 generate、是否建 mm processor |

它在 TokenizerManager 与每个 Scheduler 里各构造一次
（`python/sglang/srt/managers/tokenizer_manager.py:772-786`、ModelRunner 的 `__init__`），
两侧必须一致——前提是同一个 `ServerArgs` 与同一份 HF config。这也是
`ModelConfig.__init__` 对 `hf_config` 做 `copy.deepcopy`（`model_config.py:751-760`）
的原因：`get_config()` 有缓存，而 `ModelConfig` 会就地改写它，共享一份会串味。

## 八、边界、并发与错误路径

- **解析只跑一次且不可重试**：失败后同一记录再 `resolve_once` 抛 `RuntimeError`
  （`python/sglang/srt/server_args.py:271-278`），只能重建记录。
- **两层写保护**：解析中写非下划线字段会报错并提示用 `declare_resolution`
  （`python/sglang/srt/server_args.py:480-502`）；解析后整条记录只读，提示用 `get_context().override(...)`。
- **重发布与一致性**：`publish` 可再来一次（last-publish-wins），会 warning 丢掉上次
  以来的 override（`python/sglang/srt/runtime_context.py:1583-1594`）；记录与账本经
  `__reduce__` 到子进程，子进程不再解析，父子默认值必然相同。
- **端口与非法输入**：`PortArgs.init_new` 在解析与发布之后才分配端口
  （`python/sglang/srt/entrypoints/engine.py:1234`，偏移见 `server_args.py:815-816`），
  冲突即启动失败；`validate_env_values()` 拒掉非法环境变量。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/server_args.py` | 993 行 | `ServerArgs` 骨架、CLI 装配、`prepare_server_args`、`PortArgs` |
| `python/sglang/srt/arg_groups/fields/*.py` | 4527 行 | 12 文件、591 个字段声明 |
| `python/sglang/srt/arg_groups/validation_hook.py` | 1107 行 | `check_server_args` 与冲突校验 |

## 常见误读

- **"`ServerArgs` 就是个 dataclass"** → 它是 `msgspec.defstruct` 造的 `Struct`。
- **"默认值写在字段旁边"** → 多数默认值是 `None`，真实数值由 hook 算出（`arg_groups/*_hook.py`
  与 `python/sglang/srt/arg_groups/overrides.py`）；**"解析失败可以重试"** → 不能，
  失败记录已被部分改写。
- **"`resolve_once` 之后 `server_args.x` 就是运行时读到的值"** → 运行时读 `publish`
  投影出的包（§3.4 的表）；直接给 `server_args.x` 赋值会被拒绝。
- **"`--mem-fraction-static` 默认 0.88 / `--page-size` 默认 16"** → 前者按显存算（拿不到才是 0.95），后者默认 1，64 只见于 MUSA/ROCm 5D。
- **"`ModelConfig` 只是把 HF config 读一遍"** → 它改写 dtype、补齐 shape、裁剪或
  放行 context length，并反写回 `hf_config`；命令行 flag 也会写回环境变量，供拿不到
  `ServerArgs` 的代码读取。

## 自测

**1.** `server_args.py` 只有 993 行，为什么说配置表面有 5.5k 行？

<details><summary>答案</summary>

993 行是装配层（记录骨架 + CLI + 端口）；5.5k 行是声明层
`arg_groups/fields/*.py` 的 4527 行、591 个字段。
</details>

**2.** `--tensor-parallel-size` 与 `tp_size` 是怎么对上的？

<details><summary>答案</summary>

字段名 `tp_size`，`Arg(aliases=[...])` 给别名，`add_cli_args_from_dataclass` 用
`dest_kwarg = {"dest": field.name}` 把 argparse 的键锚到字段名。
</details>

**3.** 解析时 hook 为什么不直接 `server_args.x = ...`？

<details><summary>答案</summary>

解析期间输入被冻结（`_input_frozen`），赋值会报错；hook 必须用
`declare_resolution(server_args, source, x=...)`，把决策连同来源写进
`_resolved_overrides`。这既能回答"值是谁定的"，也能在发布后拒绝写入。
</details>

**4.** `server_args` 是怎么到达 Scheduler 子进程的？为什么不是"父进程解析好、
子进程只读"？

<details><summary>答案</summary>

`mp.Process(..., args=(server_args, ...))` 把它 pickle 过去
（`python/sglang/srt/entrypoints/engine.py:947-962`），`__reduce__` 连带解析账本；
子进程在 `run_scheduler_process` 里 `publish(role="scheduler")`，它需要自己的
`SpawnRanks`（`gpu_id`/`dp_rank`）——这些只有被放置之后才知道。
</details>

**5.** `max_req_len` 在 `TpModelWorker` 里算、却在 `TokenizerManager` 里用，为什么？

<details><summary>答案</summary>

`max_req_len = min(context_len, kv_capacity)`，而 `kv_capacity` 要等 KV 池建好
（`python/sglang/srt/managers/tp_worker.py:570-600`）；TokenizerManager 要在此之前
拒绝超长请求，所以必须等 worker 把 `get_init_info()` 送回父进程。
</details>

**6.** 举一个"应该推导"和一个"应该报错"的参数冲突，并说明判断标准。

<details><summary>答案</summary>

推导：`--enable-mis` 时关掉 chunked prefill 与 radix cache（值唯一）。报错：
`--disable-cuda-graph-padding` + `--enable-torch-compile`（取决于部署者取舍）。
判断标准：引擎能否唯一确定正确值。
</details>

## 延伸阅读

- 全量参数说明：`docs/docs/advanced_features/` 目录下的 `server_arguments`（3773 行，mdx）。
- 解析顺序的"为什么"：`python/sglang/srt/arg_groups/pipeline.py` 里每个 hook 上方的注释，是这套
  设计最集中的文档；读权限审计见 `python/sglang/srt/runtime_context.py` 的 `ROLE_NAMESPACE_SETS`。
- 参数对性能的影响：[第 7 章 调度器](../07-scheduler/README.md)、
  [第 9 章 KV 内存池](../09-kv-memory-pool/README.md)。
