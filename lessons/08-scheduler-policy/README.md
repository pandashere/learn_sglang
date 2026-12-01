# 第 8 章：调度策略——预算、chunked prefill 与抢占

第 7 章把调度器拆成了"初始化 → 组 batch → forward → 收结果 → 回收"的循环，并讲了
overlap 如何把 CPU 与 GPU 叠起来。但那个循环每次只回答"这一步怎么跑"，没有回答
**"这一步为什么是这些请求、每个人分多少 token"**。这一章补的就是决策部分：三份预算
如何同时约束一次准入、chunked prefill 的切点由谁定、策略枚举各是什么、以及 KV 不够时
两条完全不同的抢占路径。

读完你应当能拿着配置和队列，手算出"下一步准入谁、切多少、不够时撤谁"。

## 本课定位

### 你将学会

- 说出约束一次 prefill 准入的**三份预算**：本步 token 上限、单请求块上限、请求行数，
  以及它们分别由哪个配置/函数提供。
- 解释 `PrefillAdder.add_one_req` 的四种返回（`CONTINUE/NO_TOKEN/OTHER/UNSCHEDULABLE`）
  分别意味着什么，以及"装不下"与"永远装不下"的区别。
- 区分**缓存感知**（lpm、shortest-prefill-first…）与**缓存无关**（fcfs、lof…）两类策略，
  知道默认是哪个、入口函数是哪个。
- 复述优先级抢占与 KV 不足撤回两条路径的触发点、选择顺序与回滚动作。
- 用一组具体数字（第 7 节的算例）对账"本步分配 / 累计分配 / 步末存活"，并指出峰值。

### 前置知识

[第 7 章 调度器](../07-scheduler/README.md)：事件循环、`ScheduleBatch`、请求行与 KV 槽位。
[第 9 章 RadixAttention](../09-radix-cache/README.md) 只需知道"命中前缀能省 token"。

### 本章不深入

`alloc_for_extend` 的分配细节在第 10 章；radix 树的 match/insert 在第 9 章；overlap 的
`FutureMap` 在第 7 章。本章只讲"决策"。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 准入 | admission | 判断一个等待请求这一步能不能开始/继续算 | `PrefillAdder.add_one_req` |
| 预算 | budget | 本步允许花掉的 token 数与行数 | `scheduler.py:1477`、`max_prefill_tokens` |
| 分块预填充 | chunked prefill | 长 prompt 切成多步算，切点由剩余预算决定 | `chunked_prefill_size` |
| 切块请求 | chunked req | 上一步没算完、被暂存下来继续的请求 | `chunked_req` |
| 请求行 | request row | `ReqToTokenPool` 里的一行，存该请求的 token→KV 槽映射 | 第 10 章 |
| 抢占 | preemption | 为了腾资源把运行中的请求踢回等待队列 | `preempt_to_schedule` / `retract_decode` |
| 撤回 | retraction | decode 前发现 KV 不够，把请求撤回等待 | `retract_decode` |
| 回滚 | rollback | 被抢占请求的状态复位（前缀、槽位、标记） | `Req.reset_for_retract` |

## 一、三份预算同时约束一次准入

一次 prefill 准入要同时满足三个上限，缺一不可：

| 预算 | 来源 | 约束什么 |
|---|---|---|
| 本步 token 上限 | `max_prefill_tokens`（`scheduler.py:1323`） | 这一步所有请求加起来最多算多少 token |
| 单请求块上限 | `chunked_prefill_size`（`scheduler.py:1477`） | 一个请求这一块最多算多少 token（分块预填充的块长） |
| 请求行数 | `get_num_allocatable_reqs`（`scheduler.py:4602`） | 还能再接纳几个请求（受 `ReqToTokenPool` 行数与 `pp_max_micro_batch_size` 约束） |

三份预算在 `PrefillAdder` 里汇合。它的构造参数就是这三份预算加上"已混入多少 decode
token"：

```python
# python/sglang/srt/managers/schedule_policy.py:1105-1118
class PrefillAdder:
    def __init__(
        self,
        page_size: int,
        tree_cache: BasePrefixCache,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        running_batch: ScheduleBatch,
        new_token_ratio: float,
        rem_input_tokens: int,
        rem_chunk_tokens: Optional[int],
        num_mixed_decode_tokens: int = 0,
        priority_scheduling_preemption_threshold: int = 0,
        max_prefill_bs: int = 0,
```

`rem_input_tokens` 来自本步 token 上限，`rem_chunk_tokens` 来自块上限，`max_prefill_bs`
来自行数。每加一个请求都会从这三份里各扣一点，扣不动了就返回一个结果码：

```python
# python/sglang/srt/managers/schedule_policy.py:1025-1031
class AddReqResult(Enum):
    CONTINUE = auto()  # Continue to add requests
    NO_TOKEN = auto()  # No token left
    OTHER = auto()  # Other reasons to stop adding requests
    # No memory comes back for a request no chunk of which fits now
    # (`PrefillBudget.unschedulable`): it is aborted, not queued.
    UNSCHEDULABLE = auto()
```

四个码的区别很重要，它决定了请求的命运：

- `CONTINUE`：加进去了，继续看下一个；
- `NO_TOKEN`：本步预算花完了，**剩下的排队等下一步**；
- `OTHER`：其他原因停（例如行数满），排队；
- `UNSCHEDULABLE`：连一个最小块都放不下，**它不是排队而是被 abort**——这是"永远装不下"
  与"这一步装不下"的分界。

### 1.1 手算一次扣减

设本步预算 2048 token、块上限 1024、剩余请求行 2。队列里依次是 X（需要 1500 个新 token）
和 Y（需要 800 个）：

| 动作 | `rem_input_tokens` | `rem_chunk_tokens` | 行数 | 结果 |
|---|---|---|---|---|
| 初始 | 2048 | 1024 | 2 | — |
| 加 X：`extend_len = min(1500, 1024, 2048) = 1024` | 1024 | 0 | 1 | `CONTINUE` |
| 加 Y：本请求块预算已被 X 用掉，`rem_chunk_tokens = 0` | 1024 | 0 | 1 | `NO_TOKEN` |

所以下一步只会跑 X 的前 1024 个 token，Y 留到再下一步（那时块预算重新按 1024 计）。
两个数要分清：`rem_input_tokens` 是"这一步还能算多少"，`rem_chunk_tokens` 是"当前这个
请求还能拿多少"；X 拿满 1024 后，块预算对同一步的其他请求就归零了。

### 1.2 决策长什么样

![图 8-2 一次准入决策的路径](img/fig-2-admission.svg)

图 8-2 把一次准入画成一条路径：取队首 → 查前缀与行/槽 → 扣三份预算 → 返回结果码。
`CONTINUE/NO_TOKEN` 都留在队列，只有 `UNSCHEDULABLE` 会走到 abort。

## 二、策略：谁先被准入

策略是 `SchedulePolicy` 的一个枚举字段，默认 `fcfs`（`arg_groups/fields/schedule.py:95-111`）。
枚举本身分两类（`schedule_policy.py:191-207`）：

| 类 | 取值 | 含义 |
|---|---|---|
| cache-aware | `lpm` | 最长前缀匹配优先，尽量填满 radix 命中 |
| | `dfs-weight` | 按树深度优先给权重 |
| | `hrrn` | 最高响应比优先，用已处理 token 数做 aging |
| | `shortest-prefill-first` | 未缓存 token 少的优先 |
| | `uniboost` | 尾部感知的准入加权 |
| cache-agnostic | `fcfs` | 先来先服务（默认） |
| | `lof` | 长输出优先 |
| | `random` | 随机 |
| | `routing-key` | 按 routing key 在 running batch 中的频次 |

入口只有一个：`SchedulePolicy.calc_priority(...)`（`schedule_policy.py:281`），返回排好序的
列表；`get_new_batch_prefill` 把等待队列 `reorder` 成这个顺序后按序准入。

优先级是**正交**的另一维：`--enable-priority-scheduling` 打开后，`calc_priority` 在 FCFS
排序前先按 `req.priority` 排（`_sort_by_priority_and_fcfs`，`schedule_policy.py:901`），
`priority` 的数值方向由 `--schedule-low-priority-values-first` 决定。

### 2.1 优先级与策略的关系

| 场景 | `--enable-priority-scheduling` | 排序依据 | 抢占 |
|---|---|---|---|
| 默认 | 关 | 策略枚举（默认 fcfs） | 只有"KV 不足撤回"一条路 |
| 开优先级 | 开 | 先按 `req.priority`，同优先级再看 fcfs | 多出"优先级抢占"（阈值默认 10） |
| 开优先级 + `--disable-priority-preemption` | 开 | 同上 | 退回只有 KV 撤回 |

优先级只改**顺序**，不改**预算**：一个高优先级请求进来，仍然要受 2048/1024/行数三份预算
约束，只是它排到队首、能先扣到预算。

## 三、抢占：两条完全不同的路径

**路径 A：优先级抢占**，发生在 prefill 准入时。判断式是
`priority_diff > priority_scheduling_preemption_threshold`，阈值默认 **10**
（`arg_groups/fields/schedule.py:160-162`）。方向由"数值大优先还是小优先"决定：默认数值大
优先，所以新请求 priority=25、运行中=10 时差值 15 > 10，会抢占；新请求=15 时差值 5，不抢。

`PrefillAdder.preempt_to_schedule` 把低优先级请求踢出 running batch，腾出 KV 给新请求：

```python
# python/sglang/srt/managers/schedule_policy.py:2569-2587
        # Preempt running requests. Release allocated resources for immediate usage.
        preemptible_reqs = set(preemptible_reqs)
        keep_indices = []
        release_counter = 0
        for i, running_req in enumerate(self.running_batch.reqs):
            if running_req in preemptible_reqs:
                self.memory_budget.total_offset -= (
                    self._get_running_request_total_token_offset(running_req)
                )
                release_counter += 1
                self.running_batch.release_req(
                    i,
                    len(self.running_batch.reqs) - release_counter,
                    self.request_retirer,
                )
            else:
                keep_indices.append(i)
        self.running_batch.filter_batch(keep_indices=keep_indices)
        self.preempt_list.extend(preemptible_reqs)
        return True
```

它默认是关的：`enable_priority_preemption = enable_priority_scheduling and not
disable_priority_preemption and not enable_unified_memory`（`scheduler.py:1637-1640`）。

**路径 B：KV 不足撤回**，发生在 decode 前。`update_running_batch` 发现
`check_decode_mem()` 为假时调用 `retract_decode`。撤回顺序由 `_get_decode_retraction_order`
决定：默认按 `(输出长度, -输入长度)` 排序，输出越短、输入越长的越先撤
（`schedule_batch.py:1521-1559`）；`--retraction-policy priority` 时先按优先级。

`retract_decode` 在循环里一直撤到 `check_decode_mem` 为真为止；如果只剩一个请求还是放不下，
就 abort 它而不是让调度器崩掉（`schedule_batch.py:1488-1505`）。beam group 不能被撤回，
所以直接 abort（同一个循环里的分支）。

## 四、回滚：KV 与请求状态各自回到哪

两条路径最终都调到 `release_req`（`schedule_batch.py:228-240`）：它先 `request_retirer.retract`
释放内存，再按"剩余请求数 × `SGLANG_RETRACT_DECODE_STEPS`"从树里额外淘汰一批，让释放出来的
槽位立刻可用。

`request_retirer.retract` 里最关键的一行是 `checkpoint=False`：

```python
# python/sglang/srt/managers/scheduler_components/request_retirer.py:134-139
        # TODO (csy): for preempted requests, we may want to insert into the tree
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
        return resumable
```

回滚的具体状态：

| 对象 | 回滚动作 | 结果 |
|---|---|---|
| KV 槽位 | `release_kv_cache(..., checkpoint=False)` → `tree_cache.free_kv_row(...)` | 槽位可被立即重用；**不**插入 radix tree |
| 请求行 | `ReqToTokenPool.free(req)` | 行回到 `free_slots` |
| `req.prefix_len` | `reset_for_retract()` 置 0 | 重新准入时要重新匹配前缀 |
| `req.extend_end` | 置 `None` | 下一次由 `init_next_round_input` 重新算 |
| 计数 | `retraction_count += 1`、`is_retracted = True`、`retracted_stain = True` | 统计与"曾被撤回"的标记 |
| 队列 | `_add_request_to_queue(req, is_retracted=True)` | 回到等待队列，重新走准入 |

`checkpoint=False` 意味着**被抢占请求已经算过的 KV 不会进前缀缓存**（源码 TODO 也承认），
所以它通常要从头重算 prompt，唯一能省的是"别的请求已经缓存过的前缀"；撤回代价因此与 prompt
长度成正比，而不是与已生成长度成正比。

## 五、一个可算的例子

配置：3 个请求 A/B/C，prompt 长度 3000/1500/500，`max_new_tokens` 2/3/2；
`--chunked-prefill-size 2048`、`--max-running-requests 2`、`page_size=1`、KV 池足够大
（峰值存活 4502，累计分配 5004）、无共享前缀、`--enable-mixed-chunk` 关闭。单卡 `pp_size=1`，
故 `pp_max_micro_batch_size=2`；`--max-prefill-tokens` 默认 16384，不构成约束。

两列必须分开看：**本步分配**是这步新写的 KV；**本步末存活**是该释放的都释放后还占着的量。
`累计分配` 只是各步之和，用来和"三个请求结束时的长度之和"对账，**不是**任何时刻的占用。

| 步 | batch（模式） | 准入 / 切分 | 本步分配 | 累计分配 | 本步末存活 | 请求行 | 输出 |
|---|---|---|---|---|---|---|---|
| S1 | A `[0,2048)`（EXTEND） | A 要 3000 > 2048，切 2048，成为 `chunked_req` | +2048 | 2048 | **2048**（A 2048） | A=1 | 无（中间块） |
| S2 | A `[2048,3000)` + B `[0,1096)`（EXTEND） | A 续 952 收尾；本步剩 1096，B 的 1500 被切到 1096 | +2048 | 4096 | **4096**（A 3000 + B 1096） | A、B=2 | A：a1；B 无 |
| S3 | B `[1096,1500)`（EXTEND） | B 续 404 收尾；C 要新行但 2 行都占着，拒绝；A 本步不 decode | +404 | 4500 | **4500**（A 3000 + B 1500） | A、B=2 | B：b1 |
| S4 | A、B（DECODE） | 无新 prefill | +2 | 4502 | **1501**（A 释放前 4502） | A 完成→释放 1 行，B=1 | A：a2（完成）；B：b2 |
| S5 | C `[0,500)`（EXTEND） | A 的行空出，C 准入（500 一次装下） | +500 | 5002 | **2001**（B 1501 + C 500） | B、C=2 | C：c1；B 本步不 decode |
| S6 | B、C（DECODE） | 无新 prefill | +2 | 5004 | **0**（B、C 释放前 2003） | B、C 完成，全部释放 | B：b3（完成）；C：c2（完成） |
| S7 | 空（idle） | waiting 空 | 0 | 5004 | **0** | 0 | — |

先读表，再看图 8-1：它把同一组数字画成"每步 2048 的预算条 + 三个请求的请求行占用"。

![图 8-1 chunked prefill 的预算与请求行](img/fig-1-chunking.svg)

图 8-1 每步的 2048 token 预算条与请求行占用（编号 S1-S6 同下表）；灰段是没用掉的预算，
红叉是 C 在 S3 因两行都满被拒；右侧"存活"是步末还真实占着的 KV。

## 六、怎么观察这些决策

| 现象 | 看哪里 | 说明 |
|---|---|---|
| 队列越来越长 | `num_requests_waiting`、`num_skipped_waiting_reqs` | 预算不够或行数不够，先看 `get_num_allocatable_reqs` |
| 频繁撤回 | 撤回日志 + `num_retracted_reqs` | KV 不够，看第 10 章的容量与 page_size |
| 请求被 abort | `UNSCHEDULABLE` 日志 | 连最小块都放不下；通常是单请求长度超过池容量 |
| 前缀命中率低 | 第 9 章的树统计 | 策略为 `shortest-prefill-first`/`lpm` 时更敏感 |

这些计数在 `srt/observability/` 里汇总，第 20 章讲指标定义与排查表。

## 源码坐标

| 文件 | 规模 | 本章用到的内容 |
|---|---|---|
| `python/sglang/srt/managers/schedule_policy.py` | 2,587 行 | `AddReqResult`（1025）、`PrefillAdder`（1105）、`add_one_req`（2142）、`preempt_to_schedule`（2510）、`calc_priority`（281） |
| `python/sglang/srt/managers/scheduler.py` | 7,614 行 | `max_prefill_tokens`（1323）、`chunked_prefill_size`（1477）、优先级抢占开关（1637）、`get_num_allocatable_reqs`（4602） |
| `python/sglang/srt/managers/schedule_batch.py` | 2,135 行 | `check_decode_mem`（1400）、`retract_decode`（1423）、`release_req`（228） |
| `python/sglang/srt/managers/scheduler_components/request_retirer.py` | 191 行 | `retract`（117） |
| `python/sglang/srt/managers/req.py` | 1,637 行 | `reset_for_retract`（1402） |
| `python/sglang/srt/arg_groups/fields/schedule.py` | — | 策略枚举（95-111）、抢占阈值（160-162） |

## 常见误读

**误读 1：chunked prefill 把 prompt 平均切成 N 段。**
切点由"本步剩余预算"决定，预算会被同批其他请求花掉（例子里的 1096）；同一个请求在不同步
可能拿到完全不同的块长。

**误读 2：prefill 和 decode 总是在一个 batch 里混跑。**
默认 `--enable-mixed-chunk` 关闭，有 prefill 就整步跑 prefill，decode 顺延；开了才会
`mix_with_running`，且不能要 logprob、不能有 `input_embeds` 或 beam（`scheduler.py:5140-5148`）。

**误读 3：抢占把请求放回队列就能接着跑，KV 还在。**
`release_kv_cache(checkpoint=False)` 释放槽位且不入 radix tree；`prefix_len` 归零、
`extend_end` 置空（`req.reset_for_retract`）。重新准入时只会命中"别的请求已经缓存的前缀"。

**误读 4：`max_prefill_tokens` 就是块长。**
不是。块长是 `chunked_prefill_size`（单请求上限），`max_prefill_tokens` 是本步所有请求
加起来的上限；一个请求这一块多大，是两者与"本步已用"三者取小。

## 自测

1. 一个 prompt 长 5000、`chunked_prefill_size=2048`、没有其他请求、`page_size=1`，
   需要几个调度步跑完 prefill？每一步的 `extend_len`、`prefix_len`、`extend_end` 是多少？

2. 默认配置下，算例 S3 的 A 为什么没有 decode？要让它在同一步 decode，需要开什么参数、
   代价是什么？

3. 一个请求被优先级抢占后，哪些状态被清零？为什么它已经算过的 KV 不能从 radix tree 命中？

4. `max_running_requests=2` 时，第 3 个请求被拒的判定发生在哪个函数、依据哪两个数的最小值？

5. `AddReqResult.UNSCHEDULABLE` 与 `NO_TOKEN` 对请求的后果有什么不同？

<details><summary>参考答案</summary>

1. 三步：`[0,2048)`、`[2048,4096)`、`[4096,5000)`；`prefix_len` 0/2048/4096，
   `extend_end` 2048/4096/5000。前两步是中间块，第三步才采样并进入 decode。
2. 因为 `new_batch is not None` 时整步跑 prefill（`scheduler.py:4568-4569`）。要同步 decode
   需开 `--enable-mixed-chunk`，代价是 forward 变成 prefill/decode 混合 batch 且不能要 logprob。
3. `prefix_len=0`、`extend_end=None`、`last_node=None`、`is_retracted=True`、
   `retracted_stain=True`，KV 释放且**不**入树；只有别的请求已缓存的前缀能被重新命中。
4. 在 `_get_new_batch_prefill_raw` 的候选循环里（`scheduler.py:4907-4950`），依据
   `len(adder.can_run_list) >= get_num_allocatable_reqs(...)`，即 `pp_max_micro_batch_size -
   running_bs` 与 `req_to_token_pool.available_size()` 的较小值（`:4611-4623`）。
5. `NO_TOKEN` 只是这一步预算花完，请求留在等待队列下一步再试；`UNSCHEDULABLE` 是连一个
   最小块都放不下，请求会被 abort（源码注释：it is aborted, not queued）。

</details>

## 延伸阅读

- `schedule_policy.py` 的 `shortest-prefill-first` 排序展示了"策略"与"准入"是两层。
- [第 7 章 调度器](../07-scheduler/README.md)：本章的决策发生在那个循环的哪一步。
- [第 9 章 RadixAttention](../09-radix-cache/README.md)：命中的前缀如何改变"未缓存 token 少"
  这个排序指标。
- [第 10 章 KV 内存池](../10-kv-memory-pool/README.md)：`alloc_for_extend` 如何把预算变成槽位。
