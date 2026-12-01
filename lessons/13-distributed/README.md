# 第 13 章：分布式并行

单卡上的 `model.forward()` 是一次函数调用；多卡上的同一次 forward 是一组进程在约定的
时刻交换张量。SGLang 把这件事拆成三层：**进程布局**（哪个 GPU 跑哪个 rank）、
**通信组**（哪些 rank 能一起做 collective）、**forward 里的通信点**（哪一层调
all-reduce、all-gather、all-to-all 或 send/recv）。

这一章回答五个问题。第一，`TpModelWorker` 和 `BaseTpWorker` 是什么关系，每个 rank
持有什么，`rank` / `tp_rank` / `tp_size` 怎么换算。第二，`parallel_state.py` 按什么
顺序建 TP/PP/DP/EP 组，world rank 与 local rank 为什么不是一回事，8 卡
TP=2×PP=2×DP=2 的具体映射是什么。第三，一次 forward 里到底有哪些通信点，量级多大。
第四，EPLB 与弹性 EP 各自解决什么问题、边界在哪。第五，rank 不同步或超时时，代码
怎么发现、会不会自己恢复。

不读这一章，读第 10 章时 `ForwardBatch` 的 `global_num_tokens`、`pp_proxy_tensors`
会没有解释；读第 18 章时 P/D 分离的 rank 与 KV 传输会接不上；遇到 NCCL hang、
"只有一个 rank 输出乱码"、扩缩容卡住时也没有排查坐标。

## 本课定位

### 你将学会

- 画出 DP controller → 每 replica 的 Scheduler → `TpModelWorker` → `ModelRunner`
  的进程树，并说出每个 rank 持有什么。
- 用 `rank = tp_size * pp_rank + tp_rank` 与 `local_rank = gpu_id` 解释同一个
  `GroupCoordinator` 里 `rank` / `local_rank` / `rank_in_group` 的区别。
- 按源码顺序列出 `initialize_model_parallel` 建的组：TP → DCP → ATTN_CP →
  ATTN_TP → shared experts → MOE_DP → MOE_EP → MOE_TP → PP → SELF_PP。
- 给出 8 卡 TP=2×PP=2×DP=2 的 GPU/rank/组映射表。
- 指出 Column/Row parallel linear、MoE、PP 各自的通信原语与调用点，并估算一次
  decode step 的通信量级。
- 说明 EPLB 的"逻辑专家 / 物理专家"两张表，以及弹性 EP 的 `active_ranks` 与
  joiner/retiree 机制。
- 说出 rank 不同步的三种表现（hang、token 分叉、布局分叉）和对应的检测代码。

### 前置知识

- [第 10 章 模型执行](../10-model-runner/README.md)：`ModelRunner`、`ForwardBatch`、
  `ForwardMode`。
- [第 7 章 调度器](../07-scheduler/README.md)：每个 TP rank 都有一个 Scheduler，
  batch 是各 rank 各自构造的。
- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：TokenizerManager /
  Scheduler / Detokenizer 的进程划分。
- 分布式基础：process group、NCCL、all-reduce / all-gather / reduce-scatter /
  all-to-all、ring 算法。

### 本章不深入

- attention 后端内部的 head 切分与 kernel：见第 11 章《Attention 后端与算子层》。
- MoE 的 router、grouped GEMM 与各 A2A 后端的协议：只讲到 dispatcher 的调用边界。
- 调度算法、PD 分离、HiCache：分别见第 7、18 章。
- EPLB 的放置算法（LPLB solver）与弹性 EP 的编排器：本章只讲机制与状态机。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| world | WORLD | 一个 torch.distributed 进程组里的全部 rank | `init_world_group` |
| world rank | global rank | 进程在 WORLD 里的编号 | `GroupCoordinator.rank` |
| local rank | local rank | 进程所在节点的 GPU 编号，用来选 device | `GroupCoordinator.local_rank` |
| rank in group | rank in group | 进程在某个子组里的编号 | `GroupCoordinator.rank_in_group` |
| TP | tensor parallel | 把单层权重按列/行切到多卡 | `tp_size` / `tp_rank` |
| PP | pipeline parallel | 把层按 stage 切到多卡 | `pp_size` / `pp_rank` |
| DP | data parallel | 多份完整模型副本，各跑各的请求 | `dp_size` / `num_dp_ranks` |
| EP | expert parallel | 把 MoE 专家分散到多卡 | `ep_size` / `moe_ep_rank` |
| CP / DCP | context / decode context parallel | 把序列或 KV 维切到多卡 | `attn_cp_size` / `dcp_size` |
| all-reduce | all-reduce | 所有 rank 求和，结果广播回所有 rank | `GroupCoordinator.all_reduce` |
| all-gather | all-gather | 收集所有 rank 的分片，拼成完整张量 | `all_gather_into_tensor` |
| all-to-all | all-to-all | 每个 rank 向每个 rank 发不同的分片 | `buffer.dispatch` / `buffer.combine` |
| EPLB | expert parallel load balance | 在物理槽位间搬移/复制逻辑专家 | `eplb/eplb_manager.py` |
| elastic EP | elastic expert parallel | 不重启服务地增减 EP rank | `elastic_ep/elastic_ep.py` |

## 一、模块总览：进程与组的全貌

SGLang 的运行时不是"一个引擎进程"，而是：

- 1 个 HTTP server + 1 个 TokenizerManager + 1 个 DetokenizerManager；
- 每个 DP replica 一个 torch world；每个 world 有 `tp_size * pp_size` 个 Scheduler
  进程；
- 每个 Scheduler 进程内有一个 `TpModelWorker`，它持有一个 `ModelRunner`；
- `ModelRunner` 里是模型分片、KV pool 分片、CUDA Graph、sampler。

`BaseTpWorker` 是抽象接口，`TpModelWorker` 是默认实现。`TpModelWorker` 不只管
forward：它还持有 tokenizer/processor、权重更新组、LoRA 加载、KV pool 的分配入口。
`BaseTpWorker` 只声明"调度器需要什么"：`forward_batch_generation`、`model_runner`、
`last_shared_read_runner`、`sliding_window_size` 等。

```python
python/sglang/srt/managers/tp_worker.py:89-110
class BaseTpWorker(ABC):
    @abstractmethod
    def forward_batch_generation(self, forward_batch: ForwardBatch):
        pass

    @property
    @abstractmethod
    def model_runner(self) -> ModelRunner:
        pass

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        """No-op mirror of BaseSpecWorker's hook: PP+spec non-last stages
        process relayed spec results through a plain worker."""

    @property
    def last_shared_read_runner(self):
        # The runner that runs the step's LAST shared-buffer-reading phase --
        # it owns the read-done event the scheduler's WAR barrier waits on.
        # For a plain worker that's its own runner.
        return self.model_runner
```

抽象类存在的理由不是"以后换实现"，而是给投机解码的 `BaseSpecWorker`、PP 的非
last stage、Ray worker 一个共同类型；Scheduler 只依赖这几个方法，不关心背后是
普通 worker 还是 draft worker。

图 13-1 给出 8 卡 TP=2×PP=2×DP=2 的布局：上面是 GPU 归属，中间是 TP 组与 PP 组，
下面是进程。注意 **DP 不是 `parallel_state.py` 里的一个 NCCL 组**：两个 DP 副本
各自是一个 torch world，DP controller 只在请求分发层把它们串起来。

![图 13-1 8 卡 TP=2 × PP=2 × DP=2 的进程与通信组](img/fig-1-groups.svg)

图 13-1 8 卡 TP=2 × PP=2 × DP=2 的进程与通信组

每张 GPU 上有一个 Scheduler 进程，Scheduler 内有一个 `TpModelWorker`。TP 组做
collective（all-reduce/all-gather），PP 组做点对点（send/recv）。同一个 Scheduler
进程里，`TpModelWorker` 与 Scheduler 共享地址空间，不需要 IPC。

## 二、rank、进程与"每个 rank 持有什么"

### 2.1 三个 rank 不是一回事

`GroupCoordinator` 的注释把区别写得很清楚：

```python
python/sglang/srt/distributed/parallel_state.py:311-340
class GroupCoordinator:
    """
    PyTorch ProcessGroup wrapper for a group of processes.
    ...
    """

    # available attributes:
    rank: int  # global rank
    ranks: List[int]  # global ranks in the group
    world_size: int  # size of the group
    # difference between `local_rank` and `rank_in_group`:
    # if we have a group of size 4 across two nodes:
    # Process | Node | Rank | Local Rank | Rank in Group
    #   0     |   0  |  0   |     0      |       0
    #   1     |   0  |  1   |     1      |       1
    #   2     |   1  |  2   |     0      |       2
    #   3     |   1  |  3   |     1      |       3
    local_rank: int  # local rank used to assign devices
    rank_in_group: int  # rank inside the group
    cpu_group: ProcessGroup  # group for CPU communication
    device_group: ProcessGroup  # group for device communication
    ...
```

- `rank`：在**本 world** 里的全局编号，由
  `rank = ep_join_rank_offset + tp_size * pp_rank + tp_rank` 算出；
- `local_rank`：节点内的 GPU 编号，来自启动参数 `gpu_id`，用来 `torch.cuda.set_device`；
- `rank_in_group`：在某个子组（TP/PP/EP）里的编号，`GroupCoordinator` 初始化时用
  `ranks.index(self.rank)` 得到。

难点在 DP：DP=2 时两个 replica 各有自己的 WORLD，world size 都是 `tp*pp`，所以
DP0 的 g3 与 DP1 的 g7 的 `rank` 都可能是 3，但 `local_rank` 分别是 3 和 7。**看日志里
的 `rank` 不能定位物理 GPU，必须看 `local_rank` / `gpu_id`。**

`rank` 在 `TpModelWorker` 里还被用来做随机种子的 broadcast：

```python
python/sglang/srt/managers/tp_worker.py:395-403
        else:
            self.random_seed = broadcast_pyobj(
                [get_device().random_seed],
                get_parallel().tp_size * get_parallel().pp_rank
                + get_parallel().tp_rank,
                self.world_group.cpu_group,
                src=self.world_group.ranks[0],
            )[0]
        set_random_seed(self.random_seed)
```

`src=self.world_group.ranks[0]` 是 rank 0（通常是 pp0/tp0）；`broadcast_pyobj` 的
第二个参数是本进程的 global rank，必须与 `src` 在同一个 WORLD 里。PP>1 时每个 stage
都有自己的 rank 0（`tp_size*pp_rank`），但这里 src 仍是 WORLD 的第一个 rank，所有
stage 都从同一个种子源同步。draft worker 在 PP 下只存在于 last stage，直接做 WORLD
broadcast 会死锁，所以上面还有 `tp_group` 分支（`tp_worker.py:377-394`）。

### 2.2 每个 rank 持有什么

| 资源 | 每个 TP rank 一份？ | 每个 PP stage 一份？ | 说明 |
|---|---|---|---|
| 模型权重 | 是，按 TP 切分 | 是，按层切分 | `ColumnParallelLinear` / `RowParallelLinear` 的分片 |
| KV cache | 是，按 TP/head 切分 | 是，只存本 stage 的层 | `MHATokenToKVPool` 等 |
| `ReqToTokenPool` | 是，全量副本 | 是 | 请求 → KV slot 的映射，需要全局一致 |
| `SamplingParamsPool` | 是，全量副本 | 是 | 按 `req_pool_idx` 存采样参数 |
| Scheduler 状态 | 是，全量副本 | 是 | 每个 rank 独立跑同样的调度逻辑 |
| tokenizer / processor | 是（除非 `skip_tokenizer_init`） | 是 | 用于 chat template、多模态预处理 |
| CUDA Graph | 是 | 是 | 每 rank 捕获自己的图 |
| IPC socket | 只有 IO rank | 只有 pp_rank 0 | `is_scheduler_io_rank()` |

"每个 rank 持有一份 Scheduler 状态"听起来浪费，但这是 SGLang 的设计前提：调度是
确定性的，所有 TP rank 用同样的输入跑同样的代码，因此不需要把 `ScheduleBatch`
序列化后再广播。请求本身由 IO rank 从 TokenizerManager 收下，再通过
`tp_group` 的 `broadcast_pyobj` 广播给同组其他 rank
（`scheduler_components/request_receiver.py:232-241`）。

`is_scheduler_io_rank` 的定义是 `pp_rank == 0 and attn_tp_rank == 0 and attn_cp_rank == 0`
（`runtime_context.py:511-520`）。也就是说：**PP stage 0 的 attention-TP rank 0 是
IO rank，每个 attention-DP 组各有一个**；不是"全局只有 rank 0"。

### 2.3 `TpModelWorker` 的构造

`TpModelWorker.__init__` 的顺序是：解析参数 → 建 `ModelConfig` → 建 `ModelRunner`
→ 建 tokenizer/processor → 取 PP/WORLD 组 → 同步随机种子
（`tp_worker.py:313-335`）。



`_init_model_runner` 只是把 `ModelConfig`、`gpu_id`、`nccl_port`、pool 等传给
`ModelRunner`（`tp_worker.py:505-521`）。真正的并行组初始化不在 worker 里，而在
Scheduler 进程启动时的 `_init_parallel_groups`：

```python
python/sglang/srt/distributed/bootstrap.py:353-372
    init_distributed_environment(
        backend=backend,
        world_size=world_size,
        rank=rank,
        local_rank=gpu_id,
        distributed_init_method=dist_init_method,
        timeout=get_parallel().dist_timeout,
        moe_a2a_backend=get_exec().moe.moe_a2a_backend,
        recovered_rank=is_ep_joiner,
        max_world_size=get_parallel().max_ep_size,
    )
    initialize_model_parallel(
        enable_symm_mem=get_exec().comm.enable_symm_mem,
        recovered_rank=is_ep_joiner and not is_scale_joiner,
        rank_offset=rank_offset,
        max_world_size=None if is_scale_joiner else get_parallel().max_ep_size,
    )
```

`init_distributed_environment` 建 WORLD；`initialize_model_parallel` 建所有子组。
`rank` 与 `local_rank` 在这里第一次分道扬镳：`rank` 是 `tp*pp` 内的编号，
`local_rank` 是物理 GPU id。DP=2 时 DP1 的 `rank` 从 0 开始、`local_rank` 从 4 开始。

### 2.4 8 卡 TP=2×PP=2×DP=2 的映射

`compute_world_size(dp_size, tp_size, pp_size) = dp_size * tp_size * pp_size`
（`server_args.py:587-595`）。但每个 replica 的 `init_distributed_environment` 只拿
`tp_size * pp_size`，DP 维度由 DP controller 在进程层复制。GPU 分配也按 replica
递增：

```python
python/sglang/srt/managers/data_parallel_controller.py:486-509
        for dp_rank in range(get_parallel().num_dp_ranks):
            ...
            base_gpu_id += (
                get_parallel().tp_size
                * get_parallel().pp_size
                * get_device().gpu_id_step
            )
```

所以 8 卡、TP=2、PP=2、DP=2 时：

| GPU | replica | world rank | tp_rank | pp_rank | TP 组 | PP 组 |
|---|---|---|---|---|---|---|
| g0 | DP0 | 0 | 0 | 0 | TP0 [g0,g1] | PP0 [g0,g2] |
| g1 | DP0 | 1 | 1 | 0 | TP0 [g0,g1] | PP1 [g1,g3] |
| g2 | DP0 | 2 | 0 | 1 | TP1 [g2,g3] | PP0 [g0,g2] |
| g3 | DP0 | 3 | 1 | 1 | TP1 [g2,g3] | PP1 [g1,g3] |
| g4 | DP1 | 0 | 0 | 0 | TP2 [g4,g5] | PP2 [g4,g6] |
| g5 | DP1 | 1 | 1 | 0 | TP2 [g4,g5] | PP3 [g5,g7] |
| g6 | DP1 | 2 | 0 | 1 | TP3 [g6,g7] | PP2 [g4,g6] |
| g7 | DP1 | 3 | 1 | 1 | TP3 [g6,g7] | PP3 [g5,g7] |

验证方式：TP 组是连续的 `[0,1]`、`[2,3]`、`[4,5]`、`[6,7]`；PP 组是按 TP 宽度跨步
的 `[0,2]`、`[1,3]`、`[4,6]`、`[5,7]`。这与 `initialize_model_parallel` 里
`range(pp_group_idx, world_size, num_pipeline_model_parallel_groups)` 一致。g0 与
g4 的 `rank` 都是 0，但 `local_rank` 分别是 0 和 4；日志里区分它们要看
`local_rank` 或 `gpu_id`。

DP replica 内部的 `num_dp_ranks` 是 `dp_size * attn_dp_size`（`runtime_context.py:202-207`），
且注释说明"DP attention 在 replica 内运行，所以两者总有一个是 1"。如果开了
DP attention，`dp_size=1, attn_dp_size=2`，两个 attention-DP 组共享同一个
`tp_size=2` 的 TP 组，靠 `attn_tp_group` 做 attention 的 all-reduce，靠
`moe_dp_group` 做 token 的 all-gather/scatter。

## 三、`parallel_state.py` 的组初始化顺序

`initialize_model_parallel` 是一个很长的函数（2695-3118），但结构是线性的：
先读宽度，建 TP，再建由 TP 派生的 attention/MoE 组，最后建 PP 和 SELF_PP。顺序不能
乱，因为后面的组会复用前面的 `GroupCoordinator`（例如 `attn_tp_size == tp_size` 时
`_ATTN_TP = _TP`）。

### 3.1 先建 WORLD，再建 TP

`init_distributed_environment` 做三件事：`torch.distributed.init_process_group`、
确定 `local_rank`、建 `_WORLD`。之后 `initialize_model_parallel` 检查
`world_size == tp_size * pp_size`，并建 TP 组：

```python
python/sglang/srt/distributed/parallel_state.py:2800-2824
    # Build the tensor model-parallel groups.
    num_tensor_model_parallel_groups: int = world_size // tensor_model_parallel_size
    global _TP
    assert _TP is None, "tensor model parallel group is already initialized"
    group_ranks = []
    for tp_group_idx in range(num_tensor_model_parallel_groups):
        ranks = list(
            range(
                tp_group_idx * tensor_model_parallel_size,
                (tp_group_idx + 1) * tensor_model_parallel_size,
            )
        )
        group_ranks.append(ranks)

    # message queue broadcaster is only used in tensor model parallel group
    _TP = init_model_parallel_group(
        group_ranks,
        get_world_group().local_rank,
        backend,
        use_message_queue_broadcaster=_use_message_queue_broadcaster(),
        group_name="tp",
        recovered_rank=recovered_rank,
        rank_offset=rank_offset,
        max_world_size=max_world_size,
    )
```

`TP` 组是**连续**的 rank 块：`[0,1]`、`[2,3]`…… 这保证同一台机器内的 GPU 尽量
在同一个 TP 组里（注释在 `initialize_model_parallel` 的 docstring：相邻 rank 应在
同一台 DGX）。`use_message_queue_broadcaster` 只在 TP 组上用，因为 TP 组要做大量
Python 对象的 broadcast（请求、控制消息）。

### 3.2 派生组：DCP、ATTN_CP、ATTN_TP、shared experts

TP 之后依次是：

1. **DCP**（decode context parallel）：只有当 `dcp_size > 1` 时，把每个 TP 组再按
   `dcp_size` 切成连续子组（`_DCP`，2836）。
2. **ATTN_CP**：attention context parallel。`attn_cp_size == tp_size` 时直接复用
   `_TP`，否则按 `(dp, cp, tp)` 的 rank 布局新建（`_ATTN_CP`，2893）。
3. **ATTN_TP**：attention tensor parallel。`attn_tp_size == tp_size` 时复用 `_TP`，
   否则新建（`_ATTN_TP`，2925）。
4. **SHARED_EXPERTS_TP**：可选，宽度由 `--shared-experts-tp-size` 决定；`== attn_tp_size`
   时复用 `_ATTN_TP`，否则新建（2958）。
5. **MOE_DP**（2993）、**MOE_EP**（3021）、**MOE_TP**（3051）。三者由
   `moe_ep_size` / `moe_dp_size` / `moe_tp_size` 决定；`moe_ep_size == tp_size` 时
   `_MOE_EP = _TP`，`moe_tp_size == tp_size` 时 `_MOE_TP = _TP`。注意 NPU 例外：
   `moe_ep_size == tp_size` 时仍要建独立组（`parallel_state.py:3007-3009`）。
6. **PP**（3074）：`num_pipeline_model_parallel_groups = world_size // pp_size`，
   每组取 `range(pp_group_idx, world_size, num_groups)`，即按 TP 宽度跨步。
7. **SELF_PP**（3089）：每个 rank 一个单例组，给 one-layer draft 用；每个 rank 都要
   建，因为 `new_group` 是 collective。

PP 组的构造：

```python
python/sglang/srt/distributed/parallel_state.py:3063-3083
    # Build the pipeline model-parallel groups.
    num_pipeline_model_parallel_groups: int = world_size // pipeline_model_parallel_size
    global _PP
    assert _PP is None, "pipeline model parallel group is already initialized"
    group_ranks = []
    for pp_group_idx in range(num_pipeline_model_parallel_groups):
        ranks = list(
            range(pp_group_idx, world_size, num_pipeline_model_parallel_groups)
        )
        group_ranks.append(ranks)
    # pipeline parallel does not need custom allreduce
    _PP = init_model_parallel_group(
        group_ranks,
        get_world_group().local_rank,
        backend,
        use_custom_allreduce=False,
        group_name="pp",
        recovered_rank=recovered_rank,
        rank_offset=rank_offset,
        max_world_size=max_world_size,
    )
```

TP=2、PP=2、world=4 时，`num_pipeline_model_parallel_groups=2`：
`pp_group_idx=0` 取 `[0,2]`，`pp_group_idx=1` 取 `[1,3]`。`use_custom_allreduce=False`
是因为 PP 只做点对点，不需要 all-reduce 的自定义通信器。

### 3.3 DP 在哪里？

`initialize_model_parallel` 里没有 `_DP`。DP 有两种形态：

- **纯 DP（默认）**：`dp_size > 1`，每个 replica 是一个独立 torch world，
  `world_size = tp*pp`。DP controller 把请求分给各 replica 的 Scheduler，
  replica 之间不共享 NCCL 组，也不做 collective。`num_dp_ranks = dp_size`。
- **DP attention**：`attn_dp_size > 1`，DP 在 TP 组内部：同一个 TP 组的 rank 按
  `(dp, cp, tp)` 划分，attention 部分按 DP 分组，MoE 部分用 `moe_dp_group` 做
  all-gather/scatter。`num_dp_ranks = attn_dp_size`（因为 `dp_size=1`）。

所以"组初始化顺序（TP/PP/DP/EP）"更准确的说法是：**TP/PP/EP 是
`parallel_state.py` 的组，DP 是进程层（纯 DP）或 TP 内的派生组（DP attention）**。
8 卡 TP2×PP2×DP2 里没有跨 g0..g7 的 DP 组，只有两个 world_size=4 的副本。

## 四、forward 里的通信点

### 4.1 一张表

| 位置 | 原语 | 组 | 源码 |
|---|---|---|---|
| `ColumnParallelLinear`（qkv/gate_up） | 本地 GEMM；`gather_output=True` 时 all-gather | TP/attn_tp | `linear.py:619-631` |
| `RowParallelLinear`（o_proj/down_proj） | all-reduce（或 reduce-scatter） | TP/attn_tp | `linear.py:1796-1822` |
| lm_head | vocab-parallel，gather logits | TP | `logits_processor.py` 的 gather |
| MoE（non-EP） | 本地专家 GEMM + post-experts all-reduce | TP | `moe/utils.py:949-995` |
| MoE（EP，DeepEP） | `buffer.dispatch` / `buffer.combine`（all-to-all） | EP | `deepep.py:664-701` |
| PP stage 边界 | `send_tensor_dict` / `recv_tensor_dict` | PP | `scheduler_pp_mixin.py:1087-1160` |
| attention 的 CP/DCP | all-gather / reduce-scatter | CP/DCP | `layers/attention/` |

图 13-2 以 TP rank 0 为主视角，把一次 forward 里的通信点按时间排开：列并行 GEMM 是
本地计算，RowParallel 的两次 all-reduce 才是 TP 的主要通信；PP 的 send/recv 发生在
stage 边界，last stage 采样后结果再按环回传。

![图 13-2 TP=2 / PP=2 时一次 forward 的通信点](img/fig-2-tp-forward.svg)

图 13-2 TP=2 / PP=2 时一次 forward 的通信点

Column parallel 默认 `gather_output=False`（qkv、gate_up 的下游本来就是按列切的），
所以它通常**不通信**；只有需要完整输出时才 all-gather：

```python
python/sglang/srt/layers/linear.py:619-631
        # Matrix multiply.
        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self, input_, bias)
        if self.gather_output:
            # All-gather across the partitions.
            if self.parallel_group == "attn_tp":
                output = get_parallel().attn_tp_group.all_gather(output_parallel, -1)
            elif self.parallel_group == "tp":
                output = get_parallel().tp_group.all_gather(output_parallel, -1)
        else:
            output = output_parallel
```

Row parallel 是 TP 的主要通信点：每个 rank 用自己那一列权重算部分和，再 all-reduce：

```python
python/sglang/srt/layers/linear.py:1796-1822
        if (
            ((self.reduce_results and tp_size > 1) or self.use_decode_attn_tp)
            and not skip_all_reduce
            and not should_skip_mlp_all_reduce()
        ):
            if self.use_dp_attention_reduce:
                output = get_parallel().attn_tp_group.all_reduce(output_parallel)
            else:
                # … prefill 的量化通信分支省略
                if self.parallel_group == "tp":
                    output = get_parallel().tp_group.all_reduce(output_parallel)
                else:
                    output = tensor_model_parallel_all_reduce(output_parallel)
        else:
            output = output_parallel
```

几个分支值得注意：

- `reduce_results=False` 的层（如 o_proj/down）把 all-reduce 交给调用方或后续融合
  的 norm；`skip_all_reduce` 是显式覆盖；`should_skip_mlp_all_reduce` 是 decoder
  发布的 `mlp_reduce_scatter` 标志，用 reduce-scatter 代替 all-reduce。
- `use_dp_attention_reduce` 时组是 `attn_tp_group` 而不是 `tp_group`：DP attention
  下 attention 的 all-reduce 只在 attention-TP 内做。
- prefill 可以走 `tensor_model_parallel_quant_all_reduce`（量化通信），decode 不走。

MoE 的 EP 路径用 DeepEP 的 all-to-all：

```python
python/sglang/srt/layers/moe/token_dispatcher/deepep.py:669-692
        _deepep_precompile_tp_barrier()
        npu_quantization_opts = self._get_quantization_kwargs(buffer)
        (
            recv_x,
            recv_topk_ids,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            self.handle,
            event,
        ) = buffer.dispatch(
            x,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=(previous_event is not None) and self.async_finish,
            expert_alignment=128 if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM else 1,
            config=DeepEPConfig.get_instance().normal_dispatch_config,
            **npu_quantization_opts,
        )
```

`buffer.dispatch` 把 token 按 `topk_ids` 发到持有对应专家的 rank，`buffer.combine`
把专家输出按原路送回（`deepep.py:708-740` 的 `_combine_core`）。`handle` 是 dispatch
与 combine 之间的路由元数据，代码注释承认它被挂在成员变量上而不是随 token 传输，
这是一个已知的同步隐患。

### 4.2 PP 的 send / recv

PP 的通信不在 `model_runner.py` 里，而在 Scheduler 的 `scheduler_pp_mixin.py`：非
last stage 的 forward 结束后，把 hidden states（`PPProxyTensors`）发给下一 stage；
last stage 采样后，把输出按环回传给 stage 0。

```python
python/sglang/srt/managers/scheduler_pp_mixin.py:1087-1123
    def _pp_send_dict_to_next_stage(
        self: Scheduler,
        tensor_dict: Dict[str, torch.Tensor],
        async_send: bool = True,
        msg_type: str = "default",
        ready_event: Optional[torch.Event] = None,
    ):
        tensor_dict["__msg_type__"] = msg_type
        p2p_work = []
        with self.pp_comm_stream_ctx:
            if ready_event is not None:
                self.device_module.current_stream().wait_event(ready_event)
            p2p_work.extend(
                self.pp_group.send_tensor_dict(
                    tensor_dict=tensor_dict,
                    # … all_gather_group 省略
                    async_send=async_send,
                )
            )
        return p2p_work
```

接收侧 `_pp_recv_typed_dict` 用 `recv_tensor_dict`，并按 `__msg_type__` 把
"proxy"（hidden states）与 "output"（logits/结果）分开。重叠调度时还会用
`send_recv_tensor_dict` 把"发给下一 stage"和"从上一 stage 收"合成一次
`batch_isend_irecv`（`scheduler_pp_mixin.py:1925-1930`）。`send_tensor_dict` 内部用
`_split_tensor_dict` 把 tensor 与 metadata 分开，tensor 走 NCCL，metadata 走 CPU
group。

`TpModelWorker.forward_batch_generation` 的分支与这个配合：last rank 做 forward 后
直接 `model_runner.sample`，非 last rank 只把 `pp_hidden_states_proxy_tensors` 放进
`GenerationBatchResult` 返回（`tp_worker.py:304-309` 与 `407-423`）。

### 4.3 通信量量级

下面是一个**估算**，假设：hidden=4096、decode 每步 32 个 token、bf16（2 字节）、
TP=8、80 层、每层 2 个 RowParallel all-reduce（o_proj + down_proj）。

一次 all-reduce 的 payload：

```text
32 × 4096 × 2 B = 256 KiB
```

ring all-reduce 每个 rank 的收发量约为 `2 × (N-1)/N × payload`（N=8 时约 1.75×）：

```text
256 KiB × 2 × 7/8 ≈ 448 KiB / rank / all-reduce
```

每步 160 次 all-reduce（80 层 × 2）：

```text
448 KiB × 160 ≈ 70 MiB / rank / decode step
```

全组 fabric 总量约 `70 MiB × 8 ≈ 560 MiB`。这是**下界量级**：还没算 lm_head 的
logits gather、MoE 的 all-to-all、PP 的 send/recv、以及 attention 的 CP/DCP 通信。

MoE EP 的 all-to-all 按 `token × top_k × hidden × 2 B` 估算。32 token、top_k=8、
hidden=4096：dispatch 约 `32×8×4096×2 = 2 MiB`，combine 再 2 MiB。若 EP=8，平均每个
源 rank 只持有 4 个 token，发送量约 `4×8×4096×2 = 256 KiB`，但接收量取决于路由，
热点专家所在 rank 会明显高于平均值——这正是 EPLB 要解决的问题。

PP 的点对点是 `[T, H]` 的 hidden states：每跨一个 stage 边界发一次，32 token 时
`32×4096×2 = 256 KiB`，加 metadata；PP 层数越多，边界越多，但每次只发一个
microbatch 的激活，不随层数增长。

## 五、EPLB 与弹性 EP

### 5.1 EPLB：在固定 EP 宽度内搬专家

MoE 的负载天然不均：少数"热专家"会被大量 token 选中，持有它们的 rank 成为瓶颈。
EPLB（Expert Parallel Load Balance）的做法是**在物理槽位之间复制/搬移逻辑专家**，
让每个 rank 的负载接近平均。它不改变 EP 宽度，也不改变 TP/PP。

关键数据结构是两张映射表：

```python
python/sglang/srt/eplb/expert_location.py:84-112
@dataclass
class ExpertLocationMetadata:
    physical_to_logical_map: torch.Tensor  # (layers, num_physical_experts)
    physical_to_logical_map_cpu: torch.Tensor
    logical_to_all_physical_map: torch.Tensor  # (layers, num_logical_experts, X)
    logical_to_all_physical_map_cpu: torch.Tensor  # CPU copy for performance
    logical_to_all_physical_map_num_valid: torch.Tensor  # (layers, num_logical_experts)
    ep_size: int
    # (layers, num_logical_experts)
    logical_to_rank_dispatch_physical_map: Optional[torch.Tensor]
    # dispatch algorithm -> int32 (map, replica count), built on first use by mega_gate_maps
    _mega_gate_maps: dict = field(default_factory=dict, init=False, repr=False)
```

- `physical_to_logical_map[layer, slot]`：某个物理槽位上放的是哪个逻辑专家；
- `logical_to_all_physical_map[layer, expert, :]`：某个逻辑专家被复制到了哪些物理
  槽位（`num_valid` 给出有效个数）；
- `logical_to_rank_dispatch_physical_map`：路由时选哪个副本；
- `num_physical_experts >= num_logical_experts`：多出来的槽位就是 `--ep-num-redundant-experts`
  分配的冗余专家。

EPLB 的触发是周期性的：`EPLBManager` 每 `eplb_rebalance_num_iterations` 次 forward
（默认 1000）跑一次 `rebalance`。它先 dump 专家分布（`logical_count`），判断是否
超过 `eplb_min_rebalancing_utilization_threshold`，再算新的 `ExpertLocationMetadata`，
按 `eplb_rebalance_layers_per_chunk` 分块安装。安装不是改一张表就完事：物理槽位上的
权重必须真的搬过去，`ExpertLocationUpdater.update` 用 P2P 在 rank 之间发送专家权重，
然后更新映射。分块是为了控制一次搬移的显存峰值和停顿时间。



边界：EPLB 只对 MoE 有效；要复制热专家就需要冗余槽位（`ep_num_redundant_experts > 0`），
只搬移不复制时可以为 0；重平衡是**在线但非免费**的，会占用通信与显存带宽；
扩容/缩容中它会主动让路（`is_scale_pending()`），缩容后由 `reshuffle_for_scale` 重铺。
如果安装到一半失败，代码会把异常留到 chunk 循环结束后再抛，并可能触发
`ElasticLayoutFatal`，因为 cohort 的布局可能已经不一致。

### 5.2 弹性 EP：在服务中改变 EP 宽度

弹性 EP（elastic EP）解决的是另一个问题：**不重启服务，增加或减少 EP rank**。
它不改变模型结构，只改变"哪些 rank 参与 EP"以及专家在 rank 间的分布。实现依赖一个
容量固定的 `active_ranks` 位图：`max_ep_size` 是上限，扩容时把新 rank 的位从 0 置 1，
缩容时置 0。

```python
python/sglang/srt/elastic_ep/elastic_ep.py:134-181
@dataclass
class ElasticEPState:
    active_ranks: Optional[torch.Tensor]
    last_active_ranks: Optional[torch.Tensor]
    active_ranks_cpu: Optional[torch.Tensor]
    effective_ep_size: int = 0
    pending_ep_size: Optional[int] = None
    scale_phase: str = "idle"
    last_error: Optional[str] = None
    pending_since: Optional[float] = None
    original_ep_size: int = 0
    has_scaled: bool = False
    ep_join_rank_offset: int = 0
    # Ranks a pending grow must reactivate (grow-into-retired-slot). Empty for append.
    pending_recover_ranks: List[int] = field(default_factory=list)
    # True once mask flips are committed; blocks reset() from clobbering Mooncake state.
    mask_dirty: bool = False
    warmup_deadline: Optional[float] = None

    def is_active_equal_last(self) -> bool:
        return torch.equal(self.active_ranks, self.last_active_ranks)

    def reset(self):
        if self.active_ranks is not None:
            # Reserved slots stay inactive until their ranks join.
            self.active_ranks.zero_()
            self.active_ranks[: self.effective_ep_size] = 1
            self.snapshot_active_to_last()
            self.sync_active_to_cpu()
            self.mask_dirty = False
```

状态机由 `scale_phase` 串起来：`idle` → `waiting_for_cohort` → `pending` →
`warming_up` → `serving_expanded`（缩容是 `serving_shrunk`）；失败进 `failed`。
扩容的 rank 叫 joiner，缩容退出的叫 retiree；joiner 用 `ep_join_rank_offset` 把
自己的局部 rank 映射到全局 rank 空间，retiree 可以选择 `self_exit` 或 `external`
（由编排器杀进程，`exec_.py:1135-1140`）。通信后端只支持 Mooncake 或 NIXL
（`elastic_ep_backend`），因为它们支持动态成员/位图。

边界：

- 只能改 EP 宽度，不能改 attention 的 TP/CP 拓扑；`validate_scale_cohort_topology`
  检查 joiner 与 primary 的 `attn_tp_size` / `attn_cp_size` 一致
  （`elastic_ep.py:69-78`）。
- 需要预留 `max_ep_size`，并让 `world_size` 与 `max_world_size` 对齐；扩缩容期间
  请求可能被 drain 或重路由，EPLB 让路。
- 有超时：`elastic_ep_scale_timeout` 默认 600 秒（`exec_.py:1132-1134`），pending
  超时进 `failed` 并记录 `last_error`。它不是通用故障容错：retiree 的 KV 与请求
  状态要外部编排配合，`park_retired_rank` 只是停住进程，不迁移状态。

## 六、失败与超时：rank 不同步会怎样

### 6.1 三种不同步

1. **collective 参与不一致**：一个 rank 调了 all-reduce，另一个没调，或调的参数形状
   不同。NCCL 会一直等，直到 process group 的 timeout；表现是整个服务 hang。
2. **数值/token 分叉**：所有 rank 都调了 collective，但某个 rank 的 logits 或采样
   结果不同（numerical noise、非确定性 kernel）。表现是各 rank 的 KV/序列长度
   逐渐不一致，最终输出乱码或 crash。
3. **控制流分叉**：某个 rank 提前退出、少跑一个 batch、或多跑一个 PP send/recv。
   表现是 PP 的 `recv_tensor_dict` 等到错误的 `__msg_type__` 或永远等不到。

### 6.2 检测手段

**watchdog 超时。** Scheduler 有一个 `watchdog` 线程，主循环每步 `feed()` 一次；
如果 `watchdog_timeout` 内计数没变，就 dump pyspy、打印错误，然后给父进程发
`SIGQUIT`：

```python
python/sglang/srt/utils/watchdog.py:145-181
    def _watchdog_once(self):
        watchdog_last_counter = 0
        watchdog_last_time = time.perf_counter()
        while True:
            current = time.perf_counter()
            if self.is_active():
                current_counter = self.get_counter()
                if watchdog_last_counter == current_counter:
                    if current > watchdog_last_time + self.watchdog_timeout:
                        break
                else:
                    watchdog_last_counter = current_counter
                    watchdog_last_time = current
            time.sleep(self.watchdog_timeout / 2)

        pyspy_dump_schedulers()
        # … 错误日志与 soft/硬分支省略
        ...
        if not self.soft:
            ...
            time.sleep(5)
            self.parent_process.send_signal(signal.SIGQUIT)
```

`soft=True` 只打印不退出，用于排查；默认的硬 watchdog 会把整个进程树拉下来。这
比 NCCL 的 C++ `std::terminate` 更可控：Python 层还能 dump 栈。

**子进程 watchdog。** NCCL timeout 可能在 C++ 层直接 `std::terminate`，Python 的
异常处理不会运行，主进程会变成僵尸服务。`SubprocessWatchdog` 轮询子进程存活，
发现非零退出码就给父进程发 SIGQUIT 触发清理（`watchdog.py:183-201`，Engine 在
`engine.py:1021` / `1350` 启动它）。

**rank consensus checker。** 这是最直接的"控制流分叉"检测：给
`@rank_consensus` 装饰的函数或 `assert_same()` 事件算 hash，所有 rank 用独立的
gloo 组做 min/max all-reduce；hash 不一致就打印所有事件并以 `os._exit(1)` 杀掉
进程。

```python
python/sglang/srt/utils/rank_consensus_checker.py:412-437
def _check_for_consensus(events: list[str]) -> None:
    # Compute sha1 of concatenation of all msgs.
    hasher = hashlib.sha1()
    for msg in events:
        hasher.update(msg.encode("utf-8"))

    # Determine if some rank has a different value.
    value_bytes = hasher.digest()
    min_value = torch.tensor(list(hasher.digest()), dtype=torch.uint8)
    max_value = min_value.clone()
    for group in _sync_groups:
        dist.all_reduce(min_value, op=dist.ReduceOp.MIN, group=group)
        dist.all_reduce(max_value, op=dist.ReduceOp.MAX, group=group)
    if not torch.equal(min_value, max_value):
        # When divergence, all rank should output the following log.
        logger.critical(
            f"Found rank divergence for {len(events)} events(s)! local hash: {value_bytes.hex()}, events = {events}"
        )
        for handler in logger.handlers:
            handler.flush()

        # os._exit instead of sys.exit: this runs in a background thread, where
        # SystemExit would only kill the thread, not the process. os._exit tears
        # down the whole scheduler process so a TP/PP mismatch can never
        # silently keep serving.
        os._exit(1)
```

它默认关闭，由 `SGLANG_ENABLE_RANK_CONSENSUS_CHECKER` 打开；打开后
`Scheduler.init_rank_consensus_checker` 把 `tp`/`pp`（或 `attn_cp`/`attn_tp`）组传给
checker（`scheduler.py:2942-2950`）。代价是每个事件一次 gloo all-reduce，只适合
调试/回归，不适合生产常开。

**token 同步。** 对"数值/token 分叉"，`Sampler._sync_token_ids_across_tp` 用 MIN
all-reduce 强制 TP 各 rank 选同一个 token（第 12 章步骤 8）。这只解决采样层，不解决
logits 分叉；如果 lm_head 或 attention 已经错了，MIN 只是让错误一致。

**EP 布局分叉。** 弹性 EP 的 `ElasticEPState` 用 `last_active_ranks` 记录上一次提交的
位图，`is_active_equal_last()` 判断是否需要同步；`_set_active_bits` 每次改位图都
`mask_dirty=True`，防止 `reset()` 覆盖 Mooncake 已提交的状态。布局不一致时
`ExpertLayoutDivergence` / `ElasticLayoutFatal` 会把异常抛到 scheduler 层。

### 6.3 超时参数

- `--dist-timeout`：`init_process_group` 与子组创建的默认超时
  （`parallel.py:33-36`，`parallel_state.py:2629-2635`）；太小会在加载大模型时误杀，
  太大则 hang 时发现得晚。
- `--watchdog-timeout`：Scheduler 主循环无进展的硬超时；`--soft-watchdog-timeout`
  只打印。`--elastic-ep-scale-timeout` 默认 600s。
- NCCL 自身的 `NCCL_TIMEOUT` / `TORCH_NCCL_ASYNC_ERROR_HANDLING` 仍生效；SGLang 的
  watchdog 是补充，不是替代。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/managers/tp_worker.py` | 842 行 | `BaseTpWorker`、`TpModelWorker`、PP 分支 |
| `python/sglang/srt/distributed/parallel_state.py` | 3704 行 | `GroupCoordinator`、所有并行组 |
| `python/sglang/srt/distributed/bootstrap.py` | 500+ 行 | `init_distributed_environment` / `initialize_model_parallel` 的调用 |
| `python/sglang/srt/layers/linear.py` | 1800+ 行 | Column/Row/QKV parallel linear |
| `python/sglang/srt/layers/moe/utils.py` | 1000+ 行 | post-experts all-reduce、MoE 归约 |
| `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` | 1000+ 行 | DeepEP dispatch/combine |
| `python/sglang/srt/managers/scheduler_pp_mixin.py` | 2000+ 行 | PP send/recv、microbatch |
| `python/sglang/srt/managers/data_parallel_controller.py` | 1000+ 行 | DP 副本的 GPU 分配与请求分发 |
| `python/sglang/srt/eplb/eplb_manager.py` | 400+ 行 | EPLB 周期与 rebalance |
| `python/sglang/srt/eplb/expert_location.py` | 700+ 行 | 逻辑/物理专家映射 |
| `python/sglang/srt/elastic_ep/elastic_ep.py` | 700+ 行 | 弹性 EP 状态机与 active ranks |
| `python/sglang/srt/utils/rank_consensus_checker.py` | 440 行 | rank 分叉检测 |
| `python/sglang/srt/utils/watchdog.py` | 230 行 | 主循环与子进程 watchdog |

## 常见误读

**误读 1：DP 是一个跨所有 GPU 的 NCCL 组。**
纯 DP 下每个 replica 是独立的 torch world，DP controller 只在请求层分发；没有跨
replica 的 all-reduce。DP attention 才有 `attn_dp` / `moe_dp` 组，且它们在 TP 组
内部。

**误读 2：`rank` 就是 GPU 编号。**
`rank` 是 replica 内的 world rank，`local_rank` 才是 GPU 编号。DP=2 时两个 replica
都有 rank 0，但 local_rank 分别是 0 和 4。

**误读 3：ColumnParallelLinear 一定做 all-gather。**
默认 `gather_output=False`，qkv/gate_up 的下游接受分片，不通信；只有需要完整输出
时才 all-gather。

**误读 5：EPLB 会改变 EP 宽度。**
EPLB 只在固定宽度内搬移/复制专家；改变宽度的是弹性 EP。EPLB 在扩缩容期间会让路。

**误读 6：弹性 EP 可以任意改 TP/PP。**
它只改 EP 宽度，且要求 joiner 与 primary 的 attention TP/CP 拓扑一致；`max_ep_size`
必须预留。

**误读 7：rank 不同步一定会被 NCCL 检测到。**
NCCL 只能检测 collective 参与不一致；token 分叉、控制流分叉需要 `MIN` token 同步
或 rank consensus checker 才能发现。

## 自测

1. 写出 `world rank = ?` 的公式，并解释 `rank` / `local_rank` / `rank_in_group`
   的区别。
2. TP=2、PP=2、world=4 时，TP 组和 PP 组分别是什么？如果再加 DP=2，8 张卡怎么分？
3. 按顺序列出 `initialize_model_parallel` 建的组，并解释为什么 PP 组是跨步的。
4. ColumnParallelLinear 在什么条件下通信？RowParallelLinear 通信几次、在哪些层？
5. EPLB 的 `physical_to_logical_map` 与 `logical_to_all_physical_map` 各解决什么
   问题？为什么需要冗余槽位？
6. 弹性 EP 的 `active_ranks` 位图与 `max_ep_size` 的关系？扩容时 joiner 怎么进入？


<details>
<summary>答案</summary>

1. `rank = ep_join_rank_offset + tp_size * pp_rank + tp_rank`。`rank` 是 replica 内
   的 world rank；`local_rank` 是节点内 GPU 编号（`gpu_id`）；`rank_in_group` 是
   在某个子组里的下标（`ranks.index(rank)`）。
2. TP 组 `[0,1]`、`[2,3]`；PP 组 `[0,2]`、`[1,3]`。8 卡 DP=2 时，DP0 用 g0-g3、
   DP1 用 g4-g7，每个 replica 各自 world_size=4；TP 组为
   `[0,1],[2,3],[4,5],[6,7]`，PP 组为 `[0,2],[1,3],[4,6],[5,7]`。
3. TP → DCP → ATTN_CP → ATTN_TP → SHARED_EXPERTS_TP → MOE_DP → MOE_EP → MOE_TP
   → PP → SELF_PP。PP 组跨步是为了让同一 TP 位置（同一 tensor 分片）的层落在同
   一个 pipeline 里：`range(pp_group_idx, world_size, world_size // pp_size)`。
4. ColumnParallel 只有 `gather_output=True` 时 all-gather；RowParallel 在
   `reduce_results=True`（或 `use_decode_attn_tp`）且不跳过时 all-reduce，每层
   attention 的 o_proj 与 MLP 的 down_proj 各一次。
5. `physical_to_logical_map` 回答"这个物理槽位上是哪个专家"，用于执行；
   `logical_to_all_physical_map` 回答"这个逻辑专家有哪些副本"，用于路由选副本。
   冗余槽位让热专家可以多放几份，从而把负载摊开。
6. `active_ranks` 的长度是 `max_ep_size`，1 表示该 rank 参与 EP，0 表示预留/已退出。
   扩容时 joiner 以 `ep_join_rank_offset` 进入全局 rank 空间，把自己的位置 1，
   等 cohort 提交后 `effective_ep_size` 增大。


</details>

## 延伸阅读

- `python/sglang/srt/distributed/parallel_state.py` 的
  `initialize_model_parallel` docstring：TP/CP/EP 组的布局示例。
- `python/sglang/srt/layers/moe/utils.py` 的 `post_experts_all_reduce`：EP 与
  MoE-TP 归约如何合并成一次 all-reduce。
- `python/sglang/srt/eplb/expert_location.py` 的 `init_by_eplb`：从 `logical_count`
  算物理布局。
- [第 10 章 模型执行](../10-model-runner/README.md)：`ForwardBatch` 如何携带
  `global_num_tokens` 与 PP proxy。
- 第 18 章《分离式 P/D 与 HiCache》：跨实例的 KV 传输与 rank 协作。
