# 第 9 章：RadixAttention 与前缀缓存

同一个 system prompt 被一万个请求复用，如果每个请求都为它在显存里单独存一份 KV，这一万份
字节是完全相同的。前缀缓存（prefix caching）要做的事只有一句：**把"某段 token 序列的 KV"
变成可以用内容寻址的对象，让后来的请求直接借用前一个请求写好的显存**。SGLang 实现它的数据
结构是 radix tree（基数树），对外名字叫 RadixAttention。

这一章回答四个问题：一棵树怎么把 token 序列映射到显存 slot 号、让节省真正发生；命中判定的
语义边界在哪——为什么 token 相同还不够；一次命中怎么"切"在已有节点中间，而插入、分裂、淘汰
三者互不破坏；`page_size`、`lock_ref`、分叉形态怎么把"理论上能命中"变成"实际命中多少"。

不读它会卡在三处：第 7 章的 `prefix_lens`、`num_matched_prefix_tokens`、cache-aware 排序
（LPM）看起来只是数字，不知道它们来自一次树上游走；第 10 章的 `free_segment`、`lock_ref` 保护
的是哪块显存说不清；第 19 章"设备层树 + 主机层树"会被当成两个不相干的东西。

和上一章的分工：第 7 章讲**谁决定跑哪些请求**，本章讲**这些请求的 KV 从哪来、算完存哪**；和第
10 章的分工：本章只关心"树里存 slot 号"，slot 怎么映射到显存、容量怎么算是下一章。

## 本课定位

### 你将学会

- 说清 `RadixKey` 五个槽位各解决什么问题，尤其 `extra_key` / `cache_salt` 为什么必须参与
  命中判定，而不是事后过滤。
- 列出 `TreeNode` 的字段，指出 `lock_ref`、`last_access_time`、`hit_count` 各由谁写、谁读。
- 读懂 `MatchResult`：`device_prefix_len` 是长度、`last_device_node` 是位置，KV 索引要另外
  用 `path_device_indices` / `prefix_device_indices` 取。
- 解释 `_split_node` 为什么必须克隆 `value` 并切分 `hash_value`，以及为什么分裂不贵。
- 说明 `evict` 的堆、`evictable_leaves`、`lock_ref` 如何共同保证"正在被读的 KV 不被回收"。
- 判断 `page_size` 变大之后命中率会在哪三个环节下降，并区分 `RadixCache` /
  `UnifiedRadixCache` / `PureSWARadixCache` 的适用场景。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：`Req`、`ScheduleBatch`、
  `ForwardBatch` 的位置。
- [第 7 章 调度器](../07-scheduler/README.md)：`extend` 与 `decode`、`prefix_len` 在准入时
  怎么用。
- KV cache 概念：每层每 token 一对 K/V 向量，attention 的读取位置由索引表给出。

### 本章不深入

- slot 号到显存偏移的换算、池容量怎么定：第 10 章。
- HiCache 主机层、L3 存储、`load_back` 全流程：第 19 章；本章只在 §四 点名接口。
- 淘汰策略的细节（TLRU / SLRU / state_cost 的动机与调参）：本章只讲接口与优先级语义。
- 投机解码、结构化输出对树的特殊要求：第 15、16 章。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 前缀缓存 | prefix caching | 把算过的 token 前缀的 KV 留给后来的请求复用 | `mem_cache/radix_cache.py` |
| 基数树 | radix tree | 每条边带一段 token 序列的树，公共前缀只有一条路径 | `RadixCache.root_node` |
| 逻辑键 | `RadixKey` | 一次匹配/插入的键：token 序列 + 命名空间 | `radix_cache.py:60` |
| 节点 | `TreeNode` | 树的一个结点，持有 `key` 与 `value` | `radix_cache.py:251` |
| 分裂 | split | 命中结束在节点中间时把它切成两段 | `RadixCache._split_node` |
| 锁引用 | `lock_ref` | 该节点（及其祖先）正被运行中的请求读取，不许淘汰 | `inc_lock_ref` / `dec_lock_ref` |
| 可淘汰叶子 | evictable leaf | 无子节点、`lock_ref == 0`、value 还在的节点 | `evictable_leaves` |
| 命名空间 | `extra_key` | 区分 LoRA 适配器 / 不同缓存域，参与建树与匹配 | `RadixKey.extra_key` |
| 页 | page | KV 分配与树粒度的对齐单位，`page_size` 个 token | `CacheInitParams.page_size` |
| 逻辑页宽 | `logical_page_size` | 分配器实际页宽，CP/DCP 下比 `page_size` 更宽 | `radix_cache.py:303-314` |
| slot | slot | KV 池里"一行"的编号，`out_cache_loc` 的元素；一行多大、谁分配见第 10 章 | `token_to_kv_pool_allocator` |
| 缓存盐 | `cache_salt` | 请求携带的第二个隔离维度，与 `extra_key` 同级但由请求设置 | `RadixKey.cache_salt` |

## 一、模块总览：它在系统里的位置

前缀缓存是 Scheduler 手里的一件数据结构。它对外只有五个动词：匹配（`match_prefix`）、插入
（`insert`）、检查点（`checkpoint`）、淘汰（`evict`）、加减锁（`inc_lock_ref` /
`dec_lock_ref`）。它自己**不分配任何显存**——所有 slot 来自第 10 章的 `TokenToKVPoolAllocator`，
树只记"哪段 token 用了哪些 slot"。

它也不决定"要不要用缓存"：是否启用由 `--disable-radix-cache`（落到 `CacheInitParams.disable`）
在启动时定死；命中多少只影响本次预填充要算多少 token。

图 9-1 是树的形状。注意三件事：节点的 `key` 是**一段** token 而不是一个 token；`value` 是与
这段等长的 slot 号序列，图里用 `v[a:b]` 标出该段占的区间（长度即 token 数，全树互不重叠）；
根节点 `key` 为空、`lock_ref` 恒为 1，黄色节点表示它正被某个运行中的请求读着。

![图 9-1 Radix tree 的节点、边与公共前缀](img/fig-1-tree.svg)

图 9-1 Radix tree 的节点、边与公共前缀

图 9-2 把"未命中 → 插入 → 另一个请求命中"的回路画成时序，对应 §三 的六个步骤，圆点的移动
方向就是数据（`RadixKey`、`MatchResult`、slot 张量）的流动方向。

![图 9-2 一次 match_prefix → insert → 命中的完整回路](img/fig-2-hit-flow.svg)

图 9-2 一次 match_prefix → insert → 命中的完整回路

### 省 KV 到底省在哪里

一句话：**多个请求的 `req_to_token` 行指向同一批 slot**。树节点的 `value` 是 slot 号，请求
表的行也是 slot 号；新请求命中前缀时，`alloc_for_extend` 把这些 slot 号直接写进它的行，而
不是重新分配。

`python/sglang/srt/mem_cache/allocation.py:353-361`

```python
def _prefix_kv_indices(batch: ScheduleBatch, req: Req) -> torch.Tensor:
    # A request holding its row (a later chunk, a borrowed session record)
    # already has its prefix there; a new one reads its match off the tree.
    if req.kv.holds_kv:
        row = batch.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        return row[: req.prefix_len].to(torch.int64)
    if req.prefix_len == 0:
        return _EMPTY_PREFIX
    return batch.tree_cache.prefix_device_indices(req)
```

于是"省"有两层：省**算力**（命中的 `prefix_len` 个 token 不进本次 `extend`）、省**显存**
（这批 slot 只分配过一次）。第二层才是难点——它要求"一段 KV 可被多个请求同时读到"，于是
必须有引用计数，于是有了 `lock_ref`。

图 9-2 的最后一步 `free_segment` 不是"插入时总会退一段"。`alloc_for_extend` 只为
`extend_num_tokens` 分配（`python/sglang/srt/mem_cache/allocation.py:425-433`）：命中前缀的 slot
是从树里读来写进行里的，从不重新分配。真正会退的是**同批并发**——同一批里两个请求算出同一段新
前缀，先插的那个让树接管，后插的 `insert` 会发现这段已在树里，于是把自己重复的那份还回池；
`_insert_cache` 的 docstring 原话就是 "free the duplicates it exposed"。正常单请求路径上这段区间
为空（第 10 章 §三 第 5 步会再对一次账）。

可退回的区间就是 `[cache_protected_len, result.prefix_len)`
（`python/sglang/srt/mem_cache/radix_cache.py:509-512`）：左端是树已接管的长度，右端是插入时树
实际拥有的长度；两者相等时无事发生。

## 二、关键数据结构

### RadixKey：一次匹配用的键

`RadixKey` 用 `__slots__` 声明了五个槽位，没有一个是装饰性的。

`python/sglang/srt/mem_cache/radix_cache.py:60-83`

```python
class RadixKey:
    """is_bigram=True: token_ids holds raw tokens (N+1 for N bigrams); slices share one boundary token."""

    __slots__ = ("token_ids", "extra_key", "cache_salt", "is_bigram", "limit")

    def __init__(
        self,
        token_ids: array[int],
        extra_key: Optional[str] = None,
        is_bigram: bool = False,
        limit: Optional[int] = None,
        cache_salt: Optional[str] = None,
    ):
        # token ids sequence (raw ints in both modes)
        self.token_ids = token_ids
        # Namespaces the tree and storage; KV events see only its LoRA name.
        self.extra_key = extra_key
        # Namespaces the tree, storage and KV events.
        self.cache_salt = cache_salt or None
        # bigram view over token_ids: length = max(0, len(token_ids) - 1)
        self.is_bigram = is_bigram
        # Optional cap on raw tokens: behave as if token_ids were sliced to
        # token_ids[:limit], without the O(n) copy. None = use all tokens.
        self.limit = limit
```

`token_ids` 是键的本体（`array("q")`，由 `_req_radix_key` 从请求里取），`extra_key` 与
`cache_salt` 是两级命名空间（分别来自 `Req.extra_key` 与请求的 salt 字段），`is_bigram` 由
`maybe_to_bigram_view` 在 EAGLE 下翻成真（让 token 两两成对），`limit` 由 `_req_radix_key`
按 SWA 的窗口地板设置，让 `_raw_len` 在不复制数组的前提下"假装被截断"。

三个不变量。其一，**`__len__` 不等于 `len(token_ids)`**：`limit` 生效时 `_raw_len()` 更小，
bigram 再减 1；直接写 `len(key.token_ids)` 会在 SWA / EAGLE 场景算错。其二，**`__getitem__`
返回新键、切片 step 只能是 1**，非 1 抛 `ValueError`，让"切片"在语义上就是"取一段前缀/后缀"。
其三，**`match` 只在同命名空间内有意义**：`_check_compatible` 在 `extra_key` 或 `cache_salt`
不等时抛 `ValueError` 而不是返回 0——把"不同域误比较"变成崩溃，而不是静默的假命中。

`extra_key` 必须参与建树而不是查完再过滤，看 `child_key_at` 的返回就明白：它把命名空间编进
了字典键。

`python/sglang/srt/mem_cache/radix_cache.py:227-248`

```python
    def child_key_at(self, offset: int, page_size: int = 1):
        """Hashable child key at ``offset`` without slicing token storage."""
        if offset < 0 or offset + page_size > len(self):
            raise IndexError(
                f"RadixKey child range out of bounds: offset={offset}, "
                f"page_size={page_size}, len={len(self)}"
            )
        t = self.token_ids
        if self.is_bigram:
            # …
            plain = (t[offset], t[offset + 1])
        else:
            plain = (
                t[offset] if page_size == 1 else tuple(t[offset : offset + page_size])
            )
        if self.cache_salt is not None:
            return ((self.extra_key, self.cache_salt), plain)
        return plain if self.extra_key is None else (self.extra_key, plain)
```

三点。**子键按页取**：`page_size > 1` 时一个子键是 `page_size` 元组，于是树的每条边至少是完整
一页，页内不可能出现分叉点——这是 §四 命中率讨论的根因。**`cache_salt` 存在时把
`(extra_key, cache_salt)` 打成二元组当命名空间**，否则先看 `extra_key`，都没有才用裸 `plain`：
无命名空间时字典键就是 `int` 或 `tuple[int, ...]`，哈希最便宜。**`page_size == 1` 时返回标量
而非一元组**，少一层嵌套与一次分配。

`cache_salt` 与 `extra_key` 的区别在**谁设置**：`extra_key` 由部署/适配器给（LoRA id、缓存
域），请求进来时已经带好；`cache_salt` 由**请求自己**携带（`Req.cache_salt`），用于"同一个部署
里这两个请求不该共享"的场景（带检索上下文的请求、按租户隔离）。两者都进 `child_key`，所以隔离
是"建树时就不共享"，不是"查完再过滤"。

匹配热路径 `match_at`（`python/sglang/srt/mem_cache/radix_cache.py:183-221`）用倍增 + 二分找第一个不同的 token：`array("q")`
的切片比较在 C 层进行，一次比一个倍增窗口、不等再二分收敛，最坏 `O(log n)` 次切片比较而非
`O(n)` 次 Python 迭代。返回值**向下取整到 `page_size` 的倍数**，保证匹配长度落在页边界。

### TreeNode：树的一个结点

`python/sglang/srt/mem_cache/radix_cache.py:251-279`

```python
class TreeNode:
    counter = 0

    def __init__(self, id: Optional[int] = None, priority: int = 0):
        self.children = defaultdict(TreeNode)
        self.parent: TreeNode = None
        self.key: RadixKey = None
        self.value: Optional[torch.Tensor] = None
        self.lock_ref = 0
        self.last_access_time = time.monotonic()
        self.creation_time = time.monotonic()

        self.hit_count = 0
        # store hash values of each pages
        self.hash_value: Optional[List[str]] = None
        # Namespace-aware hashes used only for external KV events.
        self.event_hash_value: Optional[List[str]] = None
        # priority for priority-aware eviction
        self.priority = priority

        self.id = TreeNode.counter if id is None else id
        TreeNode.counter += 1

    @property
    def evicted(self):
        return self.value is None

    def __lt__(self, other: TreeNode):
        return self.last_access_time < other.last_access_time
```

| 字段 | 谁写 | 谁读 | 不变量 |
|---|---|---|---|
| `children` | `_insert_helper`、`_split_node`、`_delete_leaf` | 匹配、遍历、`_update_leaf_status` | 键是 `child.key.child_key(page_size)` |
| `parent` | `_split_node`、`_insert_helper` | `inc/dec_lock_ref`、`_delete_leaf` | 根节点为 `None`，其余非空 |
| `key` | 构造点、分裂时重写 | 匹配、长度统计、`child_key` | 页对齐后 `len(key) == len(value)` |
| `value` | 插入时 `clone()`、分裂时两段各 clone | `evict` 的 `free_segment`、`path_device_indices` | 元素是 **KV slot 号**，不是 token id |
| `lock_ref` | `inc/dec_lock_ref`、分裂时继承 | `_update_leaf_status`、`evict` 的父节点判断 | 非负；0 才可能进 `evictable_leaves` |
| `last_access_time` | 匹配/插入时批量刷新 | LRU 策略 | 单调不减（`time.monotonic()`） |
| `hit_count` | `_inc_hit_count` | LFU 策略 | 只统计"新"命中（§三 第 3 步） |
| `priority` | 插入沿路 `max` 传播 | `PriorityStrategy` | 沿路径单调不减 |
| `hash_value` | 懒计算（发 KV 事件时） | 事件记录、分裂时切分 | 与 `value` 等长；`None` 表示未算 |

`evicted` 等于 `value is None`。纯设备树里 `evict` 是**把叶子从父节点的 children 摘掉**
（`_delete_leaf`），所以树上节点的 `value` 一直不是 `None`，它真正用武之地是第 19 章的分层树
（设备值被搬走、节点留作"主机层地址簿"，那时才为真）。

### RadixCache 的字段与四个总不变量

`python/sglang/srt/mem_cache/radix_cache.py:283-314`（节选）

```python
    def __init__(self, params: CacheInitParams):
        self.disable = params.disable
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.page_size = params.page_size
        self.is_eagle = params.is_eagle
        self.eviction_policy = params.eviction_policy.lower()
        # …
        if self.token_to_kv_pool_allocator:
            self.logical_page_size = self.token_to_kv_pool_allocator.page_size
        else:
            self.logical_page_size = self.page_size
        if is_cp_sharded_padded():
            self.logical_page_size *= get_cp_strategy().cp_size
```

`page_size` 与 `logical_page_size` 是两个量：前者是**树粒度**（键对齐、子键取几元组由它决
定），后者是**分配器页宽**（CP/DCP 下等于 `page_size × cp_size`）。释放路径用后者
（`free_segment` 要求 `start_pos % logical_page_size == 0`），建树路径用前者；把两者当一个数
是读这段最常见的错误。CP 是上下文并行、DCP 是解码上下文并行（[第 14 章](../14-distributed/README.md)）：
它们把一条序列切到多个 rank 上算，于是一个逻辑页在分配器眼里有 `cp_size` 个物理页那么宽，释放
必须按加宽后的页对齐。`page_size` 的三种角色（树粒度 / 分配器页宽 / 释放单位）在第 10 章 §4.3 的
表里一次对齐。

1. **`evictable_size_ + protected_size_ == total_size()`**：`total_size()` 从根开始累加每段
   `len(value)`，而根是空列表（`python/sglang/srt/mem_cache/radix_cache.py:348-356`），所以根不
   贡献计数；前两项由 `_insert_helper` / `_delete_leaf` / `inc/dec_lock_ref` 维护。
2. **一个节点要么在 `evictable_leaves` 里，要么不在**，且只有"无子节点、`lock_ref == 0`、
   `value` 非 None"时才在；这是 `_update_leaf_status` 的唯一职责。
3. **树里所有 `value` 元素在整个池中互不重叠**（每个 slot 只属于一个节点），由"插入前先 free
   重复段"+"淘汰时 free 整段"保证。
4. **`disable=True` 时树不持有任何东西**：三个写动词直接返回空结果，让"关掉前缀缓存"不需要在
   调用侧写分支。

### 参数与返回值对象

`CacheInitParams` 字段很多，本章相关的是前四个（`disable`、两张表、`page_size`）与两个淘汰
策略字段（`eviction_policy` / `eviction_policy_config`）；`is_eagle` 决定第 4 个槽位的语义。

返回值 `MatchResult` 字段比名字看起来多，因为统一树要在一份结构里同时容纳 FULL / SWA /
Mamba 三种组件。本章只需要四个：`device_prefix_len`（命中长度）、`last_device_node`（命中
终点）、`best_match_node`（分层加载锚点）、`cache_protected_len`（树接管到哪里）。

`python/sglang/srt/mem_cache/base_prefix_cache.py:380-396`

```python
    device_prefix_len: int
    last_device_node: Any
    last_host_node: Any
    best_match_node: Any
    # … host_hit_length / swa_branching_seqlen / mamba_* 供分层与 SWA 使用 …
    cache_protected_len: Optional[int] = None
    # Actions the Controller applies: CacheActions itself, ComponentActions routed to the owning component.
    cache_actions: Sequence[CacheAction | ComponentAction] = ()
    # … last_visited_node_id / full_device_match_len 供校验与诊断 …
```

**注意 `MatchResult` 里没有 KV 索引张量**。索引另外取：`prefix_device_indices`
（`python/sglang/srt/mem_cache/base_prefix_cache.py:729-734`）断言 `len(path) >= req.prefix_len` 后沿 `last_node` 上行到
根、把每段 `value` 拼成一条路径再截断。

这是有意的：匹配时刻**不**拼大张量（可能几万 token），只在真要写请求行时拼一次。代价是
`last_node` 到根这条路径在拼接前必须有效——这就是 `lock_ref` 存在的直接原因。

## 三、主流程逐步拆解

### 第 1 步：调度期匹配（决定本次算多少）

调度器给等待队列排序时就调 `match_kv_cache`（`python/sglang/srt/mem_cache/common.py:195-220`），因为 cache-aware 策略
（LPM 等）需要"这个请求现在能命中多少"；它把 `token_ids` 包成 `MatchPrefixParams` 交给
`tree_cache.match_prefix`，再把 `device_prefix_len` 写进 `req.prefix_len`。

三个细节。键里带 `origin_input_ids + output_ids`：多轮对话里上一轮输出也是这一轮输入，同样可
命中。`SGLANG_RADIX_FORCE_MISS` 是调试开关，强制命中清零，A/B 对比不用改代码。**匹配会改树**
（刷 `last_access_time`、必要时分裂），所以它不是纯读操作：只有 Scheduler 的事件循环线程会碰它
（§五 说并发）。

`RadixCache.match_prefix` 本体只有十几行有效代码。

`python/sglang/srt/mem_cache/radix_cache.py:405-422`

```python
        key = params.key
        key, _ = key.maybe_to_bigram_view(self.is_eagle)

        if self.disable or len(key) == 0:
            return self._empty_match_result

        key = key.page_aligned(self.page_size)

        if len(key) == 0:
            return self._empty_match_result

        value, last_node = self._match_prefix_helper(self.root_node, key)
        return MatchResult(
            device_prefix_len=sum(len(v) for v in value),
            last_device_node=last_node,
            last_host_node=last_node,
            best_match_node=last_node,
        )
```

`_empty_match_result` 在 `reset()` 里构造好，无命中时直接返回同一对象，省一次 `NamedTuple`
构造。`device_prefix_len` 是 `sum(len(v) for v in value)`：命中长度等于路径上所有段长之和，
这印证了"节点多长，`value` 就多长"。

### 第 2 步：走树，必要时分裂

`python/sglang/srt/mem_cache/radix_cache.py:658-682`

```python
    def _match_prefix_helper(self, node: TreeNode, key: RadixKey):
        access_time = time.monotonic()
        node.last_access_time = access_time

        child_key = key.child_key(self.page_size)

        value = []
        while len(key) > 0 and child_key in node.children.keys():
            child = node.children[child_key]
            child.last_access_time = access_time
            prefix_len = child.key.match(key, page_size=self.page_size)
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                value.append(new_node.value)
                node = new_node
                break
            else:
                value.append(child.value)
                node = child
                key = key[prefix_len:]

                if len(key):
                    child_key = key.child_key(self.page_size)

        return value, node
```

**`child_key` 只取待查键的前 `page_size` 个逻辑单元**去父节点 children 里查——这就是"按页
分叉"的落点：同一父节点下首页相同的子节点只可能有一个。**`prefix_len < len(child.key)` 就是
"切在节点中间"**：`_split_node` 把 child 切成"前 `prefix_len`"（新节点，成为父节点的子）和
"剩下的"（原 child，成为新节点的子），然后 `break`，因为剩下的部分与本次查询无关。**`value`
里放的是各段 value 张量本身而不是拷贝**，后面 `sum(len(v))` 只读长度。**用 `child_key in
node.children.keys()` 而不是 `in node.children`**：后者是 `defaultdict(TreeNode)`，`[]` 访问
会插入空节点、污染树。

`python/sglang/srt/mem_cache/radix_cache.py:684-707`

```python
    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int):
        # new_node -> child
        # New node inherits child's priority (represents shared prefix)
        new_node = TreeNode(priority=child.priority)
        new_node.hit_count = child.hit_count
        new_node.children = {key[split_len:].child_key(self.page_size): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len].clone()
        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:].clone()
        new_node.parent.children[key.child_key(self.page_size)] = new_node

        # Split hash_value if it was already computed, otherwise leave as None
        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.page_size
        )
        new_node.event_hash_value, child.event_hash_value = split_node_hash_value(
            child.event_hash_value, split_len, self.page_size
        )

        return new_node
```

**`clone()` 不是多余的**：切片是视图，后续某段被 free 或被 KV 事件序列化时，视图与底层存储
的耦合会带来麻烦；clone 成两段独立小张量，语义最干净，成本是 `O(len)` 的拷贝、只在分裂时付
一次（复制的是 `int64` slot 号，见 §四 4.3）。**`lock_ref` 继承到新节点**，因为新节点代表原来
那段被锁住的前缀，这里写 0 就会让正在读它的请求在下一秒被淘汰。**`hit_count` 与 `priority`
也继承**：它们是"这段前缀的历史"，与分段方式无关。**`hash_value` 按页切**——这也是它按"每页
一个 hash"存而不是每 token 一个的原因。

匹配完成后 `prefix_lens` 就是各请求的 `req.prefix_len`。分配时只为自己未命中的部分要 slot：
无页模式是 `alloc_token_slots(num_tokens)`（`num_tokens` 已是 `sum(seq_len - prefix_len)`），
有页模式是 `alloc_extend`（读 `prefix_lens` 与 `last_loc`，从每个请求最后一个已分配页继续）。
细节在第 10 章，这里只需记住：**命中长度决定了本次要分配多少 slot，也决定了本次 forward 要
算多少 token**。

### 第 3 步：插入（把这次算的挂上树）

`insert` 是薄壳，工作都在 `_insert_helper`；命中长度如何变成分配量见第 10 章的
`alloc_for_extend`——它只为自己没命中的那段要 slot。

`python/sglang/srt/mem_cache/radix_cache.py:433-453`

```python
    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)

        key = params.key
        value = params.value
        priority = params.priority
        inserted_len = params.inserted_len

        key, value = key.maybe_to_bigram_view(self.is_eagle, value)
        key = key.page_aligned(self.page_size)
        # … value 截到 len(key)；None 时退回用 token id 本身（调试用）
        value = value[: len(key)]

        prefix_len, last_node = self._insert_helper(
            self.root_node, key, value, priority, inserted_len
        )
        return InsertResult(prefix_len=prefix_len, last_device_node=last_node)
```

`page_aligned` 与 `value[: len(key)]` 必须成对出现：截断键后不截断 value，
`len(key) != len(value)` 的不变量立刻破掉，后续 `_split_node` 的 `value[:split_len]` 就错位。

`_insert_helper` 的主循环与匹配很像，区别是"不匹配也要建节点"。

`python/sglang/srt/mem_cache/radix_cache.py:712-767`

```python
    def _insert_helper(
        self,
        node: TreeNode,
        key: RadixKey,
        value,
        priority: int = 0,
        inserted_len: int = 0,
    ):
        access_time = time.monotonic()
        node.last_access_time = access_time
        # Update priority along the path (take max to propagate higher priority)
        node.priority = max(node.priority, priority)
        if len(key) == 0:
            return 0, node

        child_key = key.child_key(self.page_size)

        total_prefix_length = 0
        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key]
            node.last_access_time = access_time
            prefix_len = node.key.match(key, page_size=self.page_size)
            total_prefix_length += prefix_len
            key = key[prefix_len:]
            value = value[prefix_len:]

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                new_node.priority = max(new_node.priority, priority)
                node = new_node
            # …
            if len(key):
                child_key = key.child_key(self.page_size)

        if len(key):
            new_node = TreeNode(priority=priority)
            # …
            node.children[child_key] = new_node
            self.evictable_size_ += len(key)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            node = new_node
        return total_prefix_length, node
```

四点。**`priority` 沿路径 `max` 传播**，后续淘汰晚于低优先级分支。**`inserted_len` 防止重复计
命中**：请求可能分多个 chunk 预填充、每次 `checkpoint` 插一段，`cache_inserted_len` 记录"已插过
多少"，只有超过它的节点才算被别的请求命中，否则 `hit_count` 变成"算过几次"。**插入时也分裂**，
与匹配共用 `_split_node`，拓扑一致。**新节点 value 是 `clone()`**：传进来的可能是请求行切片，
请求结束后那行会被复用，不 clone 等于把悬空视图挂进树。

### 第 4 步：checkpoint——把"已算完的部分"回写

这是"请求 → 树"的唯一写入口，做四件事：插入、重新匹配拿精确节点边界、把请求行改成"指向树
的 slot"、把锁换到新节点。

`python/sglang/srt/mem_cache/radix_cache.py:515-550`

```python
    def checkpoint(self, req: Req, *, up_to: int):
        if self.disable:
            return
        token_ids = req.full_untruncated_fill_ids[:up_to]
        # Pure-SWA trees never cache what the window already evicted.
        # … key_limit = ceil_align(window_evict_floor, self.page_size) …
        radix_key, _, _ = self._insert_cache(
            req, token_ids, key_limit=key_limit, split_prompt=True
        )

        # The prefix indices could be updated, reuse it
        match_result = self.match_prefix(MatchPrefixParams(key=radix_key))
        new_last_node = match_result.last_device_node
        new_indices = self.path_device_indices(new_last_node)
        assert len(new_indices) == len(radix_key), (
            f"{len(new_indices)=}, {len(radix_key)=}"
        )

        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
            new_indices[req.kv.cache_protected_len :],
        )
        # … 半页留在请求自己的行里，cache_protected_len 标记树拥有的那一段 …
        req.kv.protect_prefix(len(new_indices))

        self.unlock(req.lock)
        req.lock = self.lock(new_last_node)
        req.last_node = new_last_node
```

插完为什么还要再 `match_prefix`？因为插入可能触发分裂，"这段前缀现在挂在哪个节点"变了；再匹配
一次（必然走到底）能拿到精确的 `last_node` 与完整索引，再断言 `len(new_indices) ==
len(radix_key)` 自洽。**这次重写请求行是关键**：把行里"自己的" slot 换成"树里的" slot，从此
请求行与树节点指向同一批显存，请求结束时只需释放 `[cache_protected_len, owned_kv_len)`。

### 第 5 步：请求结束，释放与淘汰

`release_kv_cache` 是请求退出的统一出口：先（可选地）checkpoint，再把剩下的行还给分配器，
最后解锁。

`python/sglang/srt/mem_cache/common.py:420-434`

```python
    owned_kv_len = req.owned_kv_len()
    checkpoint = checkpoint and not req.skip_radix_cache_insert
    if checkpoint:
        # …
        req.refresh_fill_ids()
        tree_cache.checkpoint(req, up_to=owned_kv_len)
    # The protected prefix is not this req's to free.
    tree_cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, owned_kv_len)])
    tree_cache.unlock(req.lock)
    req.lock = None
```

顺序不能换：先 checkpoint（把 KV 交给树），再释放请求自己那段，最后解锁。先解锁就可能在其间
被别的路径淘汰掉刚交出去的节点。

`python/sglang/srt/mem_cache/radix_cache.py:559-587`

```python
    def evict(self, params: EvictParams) -> EvictResult:
        if self.disable:
            return EvictResult()

        start_time = time.perf_counter()
        num_tokens = params.num_tokens
        leaves = list(self.evictable_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)

            # Tree values are page-aligned copies of a kv row: page-exact segment.
            self.token_to_kv_pool_allocator.free_segment(x.value, start_pos=0)
            num_evicted += len(x.value)
            # … _delete_leaf(x) …

            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            self.kv_events.record_remove(x)

        self.update_eviction_metrics(num_evicted, start_time)
        return EvictResult(num_tokens_evicted=num_evicted)
```

**只有叶子能被淘汰**，这是必然而非简化：节点的 `value` 只覆盖自己那段，后代仍需要它（attention
读的是根到叶的整条路径），扒掉祖先等于连带废掉没准备淘汰的后代。**父节点变空后重新入堆**：
`len(x.parent.children) == 0 and x.parent.lock_ref == 0` 缺一不可。**淘汰量可能超过请求量**：
循环在释放前检查，一次 `free_segment` 释放整段，最后一步常跨过目标值，所以调用方按
`EvictResult.num_tokens_evicted` 记账。

### 第 6 步：加锁与解锁——让"正在读"的路径不可回收

`lock_ref` 是逐节点整数，但语义是路径级的：加锁沿父链一路加到根。

`python/sglang/srt/mem_cache/radix_cache.py:589-623`

```python
    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 0:
                self.evictable_size_ -= len(node.key)
                self.protected_size_ += len(node.key)
                delta -= len(node.key)
            node.lock_ref += 1
            self._update_leaf_status(node)
            node = node.parent
        return IncLockRefResult(delta=delta)
```

`dec_lock_ref` 与之逐行对称：`lock_ref == 1` 时把账搬回、`delta` 取正，父链断在非根节点上时
断言失败。

三点。**循环到根之前停**：根的 `lock_ref` 在 `reset()` 里设为 1 且永不变，天然被保护。**只有
`lock_ref` 从 0 变 1 时才搬账**：两个尺寸统计的是被锁住的 **token 数**，一个 token 只该计一次，
嵌套加锁若每次都加减就会重复计数。**`dec_lock_ref` 的断言**把"跨树解锁"变成崩溃：父链断在非根
节点上说明节点属于另一棵树，继续走会把计数搞乱。

对外层，`BasePrefixCache.lock` / `unlock` 把结果包成 `TreeLock` 收据，解锁时把收据传回去，
这样统一树（§四 4.5）才有地方放"分段解锁"的额外信息。

七步走完，图 9-3 把"谁调哪个动词"收成一张图。caller 两格是调度侧的 `schedule_policy`（排序时预
匹配，只为算 `num_matched_prefix_tokens`）与退出路径的 `release_kv_cache`（它依次调 `checkpoint`
→ `free_kv_row` → `unlock`）；蓝色虚线那条就是本步的 `req_to_token_pool.write`——命中的 slot 被
写进请求行。

![图 9-3 RadixCache 在请求路径上的三个接口面](img/fig-3-interfaces.svg)

图 9-3 RadixCache 在请求路径上的三个接口面

## 四、实现细节与设计取舍

### 4.1 为什么用"页"而不是"token"做分叉粒度

`child_key(page_size)` 决定树的每条边至少一页。这把"树的精度"与"分配器精度"绑在一起，换来
**淘汰按页整段释放**：`free_segment(x.value, start_pos=0)` 不用 `torch.unique` 去重、不用做页对
齐检查，因为树里每段起点都在页边界。代价是命中率：`page_size=1` 时任意 token 边界都能分叉，
`page_size=16` 时只有 16 的倍数处能分叉——共享很长 system prompt 的负载差异很小，共享前缀只有几
个 token 的负载差异明显。

### 4.2 页面化后尾部的半页去哪了

`checkpoint` 的注释直接给了答案：半页留在请求自己的行里，不进树（`radix_cache.py:543-546`）。

`python/sglang/srt/mem_cache/radix_cache.py:543-546`

```python
        # With page_size > 1 the partial page stays in the request's row but not
        # in the tree; cache_protected_len marks the tree-owned part so the next
        # checkpoint or release_kv_cache frees the rest.
        req.kv.protect_prefix(len(new_indices))
```

所以 decode 新生成的几个 token 在页模式下要攒够一页才进树。这解释了"长上下文 + 多轮"的命中率
为何明显高于"短对话 + 频繁新会话"：前者每轮增量往往能填满页。

### 4.3 分裂的成本与"分裂不算复制数据"

`_split_node` 会 `clone()` 两段 `value`，看起来像"复制 KV"。其实复制的是 **slot 号**
（`int64`）：一段 4096 token 的前缀，value 是 4096 × 8 B = 32 KiB；对应 KV 以 8 KV 头 /
head_dim 128 / 32 层 / bf16 计是 4096 × 128 KiB = 512 MiB。所以分裂代价可忽略，真正贵的是
树高与遍历。

注意的是**分裂频率**：若负载"共享极长前缀、然后逐 token 分叉"，树会在最后一段被反复切分，
产生很多只有一个孩子的中间节点；它们不占 KV，但让 `path_device_indices` 的 `torch.cat` 变多。
SGLang 没有做压缩（不合并单孩子链），这是当前版本的已知取舍。

### 4.4 淘汰策略可插拔，但接口极小

`evict_policy.py` 里的策略类都只实现一个方法 `get_priority(node)`（下面五个之外还有 TLRU /
StateCost / SLRU，语义各不相同，本章不展开）：`LRUStrategy` 返回
`last_access_time`，`LFUStrategy` 返回 `(hit_count, last_access_time)`，`FIFOStrategy` 返回
`creation_time`，`MRUStrategy` 返回 `-last_access_time`，`FILOStrategy` 返回 `-creation_time`。

返回值"越小越先被淘汰"（`evict` 用小顶堆），所以 `MRU` 返回 `-last_access_time`：最近访问的
排最前，适用于"扫一遍不会再回来"的负载。元组优先级 `(hit_count, last_access_time)` 表示"先
比命中次数、再比时间"，正好是"LFU 为主、LRU 为副"。`get_eviction_strategy` 在构造时调一次，
`--disable-radix-cache` 时强制成 `lru` 并传 `None` 配置：禁用的树 `evict` 直接返回空结果，
`get_priority` 永远不会被调用，策略对象只是占位。

### 4.5 页面化与两个变体

先纠正一个默认值：**普通模型今天默认走的其实是 `UnifiedRadixCache`**——`default_radix_cache_factory`
的兜底分支就是 `return create_unified_radix_cache(ctx)`
（`python/sglang/srt/mem_cache/registry.py:154`），只有全 SWA 模型走 `PureSWARadixCache`。本章用
`RadixCache` 讲语义，因为它把"一棵树 + 一个 slot 段"抽得最干净；统一树只是把同一套动词按组件
复制了几份。

三个类解决三个不同问题。**`RadixCache`**：只有一种 KV（全注意力层），一棵树，节点 value
是一个 slot 段，`page_size` 决定粒度。

**`PureSWARadixCache`**：适用于"每层都是滑动窗口注意力"的模型。它继承 `RadixCache`，只重写
"哪一侧的记账算数"。

`python/sglang/srt/mem_cache/pure_swa_radix_cache.py:14-58`（节选）

```python
class PureSWARadixCache(RadixCache):
    """Radix cache for all-SWA models (no full attention layers).

    Extends RadixCache with SWA semantics. Only caches the prefill portion
    [0, evict_floor) on request completion. Window-range KV is freed.
    """
    def _keeps(self, sub_pool: str) -> bool:
        # Every layer is a window layer: the tree's one pool is the window's.
        return sub_pool in self.token_to_kv_pool_allocator.window_pool_names()

    def window_evictable_size(self, sub_pool: str) -> int:
        return self.evictable_size_ if self._keeps(sub_pool) else 0
    # … full_evictable_size 恒返回 0 …
    def evict(self, params: EvictParams) -> EvictResult:
        # … docstring: 全 SWA 模型只有一个池，窗口 token 与普通 token 一起淘汰 …
        num_tokens = max(params.num_tokens, *params.window_num_tokens.values(), 0)
        return super().evict(EvictParams(num_tokens=num_tokens))
```

它解决"记账口径"问题：上层分别问"全注意力侧可淘汰多少"和"每个窗口子池可淘汰多少"，而在全 SWA
模型里这两个问法是同一块内存。于是 `full_*` 返回 0、`window_*` 返回总数、`evict` 把各种口径取
`max` 合成一个数；键的截断则在 `checkpoint` 里用 `req.kv.window_evict_floor` 当 `key_limit`。

**`UnifiedRadixCache`**：解决"一个模型有多种 KV"——全注意力层、滑窗层、Mamba / 线性注意力的
循环状态要挂在同一个前缀上，还要考虑 HiCache 主机层。它的做法是把"树"抽成可替换的
`TreeCore`，节点里每个组件各存一份 value。

`python/sglang/srt/mem_cache/unified_radix_cache.py:802-820`

```python
    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)
        # Fail fast on re-entrancy without touching the in-flight walk.
        assert not self.tree_core.has_ongoing_insert(), "re-entrant insert"
        # … 泵式推进：每步 apply(step.actions)，直到 step.result 非空（resume_insert）…
        step = self.tree_core.begin_insert(params)
        return step.result
```

三个新东西露头。**`tree_core`**：树的实现被抽到接口后面，默认后端是 Rust（源码在
`rust/sglang-radix-tree/`），`unified_tree_core.py` 是回退；`create_tree_core` 按能力判断——
"多个窗口 slot"、"自定义组件"、"启用 session 缓存"等情形退回 Python。**协程式插入**：插入中途
可能要在屏障上做异步工作（主机层写回、外部 linker 卸载），于是一次插入被拆成可恢复的若干步，
每步带一批 `CacheAction` 让外层执行。**`@rank_consensus`**：插入/淘汰必须在 TP/PP 各 rank 上
一致，否则各 rank 前缀长度不同、后续 allocation 错位。

不必理解这些机制的内部（第 19 章），只需知道：**`RadixCache` 是单组件单后端基线实现，
`UnifiedRadixCache` 是面向多组件 + 分层存储的通用实现**，两者对外五个动词一样，调度器无需分支。

### 4.6 命中率的五个影响因素

1. **命名空间是否一致**。`extra_key` / `cache_salt` 不同就必然不命中，而且它们参与
   `child_key`，连共享节点都不会发生；多 LoRA 部署时这是主要损耗来源。
2. **`page_size` 与尾部对齐**。见 4.1、4.2：不足一页的增量不进树。
3. **锁住的节点**。被锁的节点不被淘汰，这**提高**了下一次还能命中的概率；但它把可回收池变小，
   紧张时会逼出"提前淘汰未锁分支"甚至拒绝新请求（第 10 章）。
4. **分叉形态**。树按"首页相同"分桶，一个大 prompt 下挂几百个分支时匹配先在根的 children 里查
   一次（字典查找）；真正成本是 `path_device_indices` 的 `torch.cat` 与切点数。
5. **淘汰压力**。LRU 下"最久未访问的叶"先走，`last_access_time` 的刷新时机决定周期性负载是否
   还活着；`touch_prefix`（`radix_cache.py:424-431`，只刷时间戳、丢掉返回值）是给"还在等待队列"
   的请求准备的轻量刷新。

## 五、边界、并发与错误路径

**`disable=True`**：每个方法第一行都检查它，让"关闭前缀缓存"不必在调用侧写 `if`；
`evictable_size()` 仍返回 0，`available_and_evictable_str` 打印"可回收 0"。

**空键 / 短于一页的键**：`match_prefix` 在 `page_aligned` 之后若长度为 0 就直接返回
`_empty_match_result`，所以 3 token 的请求在 `page_size=16` 下必然全量预填充——不是 bug，是粒度
决定的。

**跨树解锁与状态不一致**：`dec_lock_ref` 的断言在"树实例被替换、请求还持有旧树节点"时命中；
`_check_compatible` 对不同命名空间抛 `ValueError`（正常路径走不到，`child_key` 已把命名空间编
进去）；`checkpoint` 里 `len(new_indices) == len(radix_key)` 的断言常开，
`_print_helper` 的 `key == child.key.child_key(page_size)` 只在 `pretty_print` 时跑。

**OOM**：树自己不抛 OOM。分配失败由分配器返回 `None`，再由 `alloc_token_slots`
（`python/sglang/srt/mem_cache/allocation.py:197-216`）抛 `RuntimeError`；在那之前调度器已试过
`tree_cache.evict_for_alloc(...)`，淘汰完还不够才抛错。细节在第 10 章。

**并发**：树不是线程安全的——`last_access_time`、`evictable_leaves`、`children` 都在无锁情况下
被改写，而它只在 Scheduler 的事件循环（§三 第 1 步点过名）里被调用。TP 各 rank 有自己的
Scheduler 和树，一致性由 `@rank_consensus`（统一树）或"输入相同 → 结果相同"的确定性保证。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/mem_cache/radix_cache.py` | 839 行 | `RadixKey`、`TreeNode`、`RadixCache` 全部逻辑 |
| `python/sglang/srt/mem_cache/base_prefix_cache.py` | 966 行 | 五个动词的参数/结果类型、抽象基类、分层缓存默认空实现 |
| `python/sglang/srt/mem_cache/unified_radix_cache.py` | 5248 行 | 多组件树、`TreeCore` 后端、HiCache 与 session |
| `rust/sglang-radix-tree/` | — | `UnifiedRadixCache` 默认的 Rust 树后端 |

## 常见误读

**"前缀缓存就是把 prompt / KV 索引存起来"**。存的是 **KV slot 号**：token 只是查找键，而
`match_prefix` 返回的是长度 + 节点，索引要另外沿父链拼（避免在匹配阶段拼出几万长度的张量）。

**"`lock_ref` 加到节点上就只保护那个节点"**。它沿父链加到根（根除外），因为
`path_device_indices` 需要整条路径都在；只锁叶子会让祖先被淘汰、路径断掉。

**"`evictable_leaves` 就是所有叶子"**。还要满足 `lock_ref == 0` 且 `value` 非 None；这是"正在
被读的 KV 不会被回收"的唯一保证。

## 自测

**1.** `RadixKey.__len__` 与 `len(key.token_ids)` 在什么情况下不同？为什么要有这个区别？

<details>
<summary>答案</summary>

两种情况：`limit` 被设置且小于 `token_ids` 长度（SWA 需要"假装被截断"而不复制）；以及
`is_bigram=True`（长度 = 原始 token 数 - 1）。混用会在 SWA / EAGLE 场景算错长度与 value 的对应。
</details>

**2.** 在 `page_size=1` 下匹配命中了 20 个 token，但树上那个节点有 32 个 token。接下来发生什么？
`last_device_node` 是哪个节点？（`page_size>1` 时会先把 20 向下对齐到页，再判断落在哪个节点里。）

<details>
<summary>答案</summary>

走树时 `prefix_len(20) < len(child.key)(32)`，于是 `_split_node(child.key, child, 20)`：新节点持有
前 20 个 token 及其 value 前 20 个 slot，`lock_ref` 与 `hit_count` 继承；原 child 变成它的子节点、
持有后 12 个 token。`last_device_node` 是**新建的那个节点**，`device_prefix_len` 是 20。
</details>

**3.** 为什么 `evict` 只从 `evictable_leaves` 挑节点，而不是遍历全树找优先级最低的？

<details>
<summary>答案</summary>

一个节点的 `value` 只覆盖自己那段，后代仍需这段 KV（attention 读根到叶的整条路径）；淘汰祖先会
连带废掉没准备淘汰的后代。合法顺序只能"从叶往根剥"：每次摘一个叶子，父节点若因此变空且未上锁
才成为新候选。堆里因此只有叶子。也正因按整段释放，实际淘汰量常大于请求量：调用方按
`EvictResult.num_tokens_evicted` 记账。
</details>

**4.** `inc_lock_ref` 为什么只在 `lock_ref == 0` 时搬 `evictable_size_` / `protected_size_` 的
账？若每次都搬会怎样？

<details>
<summary>答案</summary>

账目统计"被锁住的 token 数"，一个 token 只该计一次。嵌套加锁（多请求共享同一前缀、或同一请求
多次 checkpoint）下若每次都加减，同一段会被重复计入 `protected_size_`，
`evictable_size_ + protected_size_` 就会超过实际总量，准入预算随之算错——表现为"明明有可回收
空间却拒绝请求"或反之。
</details>

**5.** `checkpoint` 插入之后为什么还要再 `match_prefix` 一次？

<details>
<summary>答案</summary>

插入可能触发分裂，导致"这段前缀现在落在哪个节点"与插入前不同；插入也可能只吃掉键的一部分。再匹配
一次能拿到精确的 `last_device_node` 与完整索引，用来重写请求行并把锁换到正确节点，随后的
`assert` 是这次自洽性的检查。
</details>

**6.** `page_size` 从 1 改成 16，除了 `--disable-radix-cache` 之外还有哪些行为变了？至少说三个。

<details>
<summary>答案</summary>

（1）子键从标量变成 16 元组，分叉点只能在 16 的倍数上；（2）匹配长度向下取整到 16 的倍数，不足
一页的尾部不进树、不命中；（3）淘汰按整页段释放（`free_segment` 要求 `start_pos` 页对齐）；
（4）分配走 `alloc_extend` 而不是逐 token 分配；（5）`logical_page_size` 可能因 CP/DCP 再放大。
</details>

**7.** 一个请求持有 `req.lock`，此时另一个请求把它前缀的全部节点淘汰掉——可能吗？为什么？

<details>
<summary>答案</summary>

不可能。持锁意味着 `inc_lock_ref` 已把从 `last_node` 到根（不含根）的每个节点 `lock_ref` +1，
`_update_leaf_status` 把它们移出 `evictable_leaves`，"叶子形态"的父节点也会被
`x.parent.lock_ref == 0` 这一条拦住。
</details>

## 延伸阅读

- SGLang 官方文档：`docs/docs/advanced_features/` 下与前缀缓存、HiCache 相关的篇目。
- 论文：*Efficient Memory Management for Large Language Model Serving with PagedAttention*
  （分页与块表的来源）。
- 论文：*SGLang: Efficient Execution of Structured Language Model Programs*（radix tree 与
  前缀共享的原始描述）。
- 源码里的历史线索：`base_prefix_cache.py` 中 `resolve_node_handle` 的
  `TODO(Jialin): Remove after the Unified Radix Cache split`——统一树迁移尚未收尾。
- 相邻章节：[第 10 章 KV 内存池与分配](../10-kv-memory-pool/README.md)（slot 从哪来）、
  第 19 章 分离式与 HiCache（主机层树）。