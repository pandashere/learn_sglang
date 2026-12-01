# 第 10 章：KV 内存池与分配

第 9 章的树里存的是"某段 token 用到了哪些 slot 号"。这一章回答那些 slot 号**从哪来、落在哪
块显存、什么时候还回去**。

具体分三层。第一层是**请求表**（`ReqToTokenPool`）：一行一个请求，第 `i` 列是这个请求第 `i`
个位置的 KV 在池子里的 slot 号。它是一张索引表，不是 KV 本身。第二层是**分配器**
（`allocator/`）：维护"哪些页空闲"，把请求要的 token 数换成一批 slot 号，并在请求/树释放时
把它们收回来。第三层是**KV 池**（`TokenToKVPool` 家族）：真正占显存的张量，每层一对 K/V
缓冲，第 `loc` 行对应 slot `loc`。

不读这章会卡在四个地方。第 9 章里 `free_segment` 为什么要求 `start_pos` 页对齐、树淘汰时为什么
能"整段释放"；第 7 章调度器为什么要提前算 `available_size`、为什么要抢占（retraction）；
第 11 章 `ForwardBatch.out_cache_loc` 是怎么被 attention 后端消费的；第 19 章 HiCache 从主机
搬数据时 `get_cpu_copy` / `load_cpu_copy` 操作的是什么。

和上一章的分工：上一章讲"谁在用 slot"，这一章讲"slot 是什么"。和下一章的分工：这一章只讲到
"slot 号被写进请求表、KV 被写进缓冲"为止，attention 怎么按这张表读、kernel 怎么分块，是第 10、
11 章。

## 本课定位

### 你将学会

- 说清三类池（请求表 / 分配器 / KV 池）各存什么、谁持有、生命周期多长。
- 算出 `MHATokenToKVPool` 每层 K/V 缓冲的形状，并解释 `rows = size + page_size` 里那个
  `page_size` 为什么省不掉。
- 从一个 token 的 `out_cache_loc` 推出它在显存里的字节偏移，以及 `page_id` 与 `slot` 的换算。
- 用 `mem_fraction_static`、`cell_size` 手算一台机器的 KV 容量，并给出具体 token 数。
- 走通 `alloc_for_extend` → 写请求表 → `free_segment` → `free` 的完整回收路径。
- 说清 `lock_ref` 与分配器的关系：为什么"树里还有"和"池里还空着"是两件事。
- 指出 KV 不足时三条防线（准入预算 / 抢占 / 抛错）分别在哪。

### 前置知识

- [第 7 章 调度器](../07-scheduler/README.md)：`ScheduleBatch`、`prefix_lens`、`alloc_for_extend`
  的调用时机、抢占。
- [第 9 章 RadixAttention 与前缀缓存](../09-radix-cache/README.md)：`value` 是 slot 号、
  `lock_ref`、`evictable_leaves`。本章会反复引用这些概念。
- PyTorch 张量的 `shape` / `stride` / `data_ptr` 与 `int64` 索引的基本用法。

### 本章不深入

- attention kernel 如何消费 `req_to_token` 与 `k_buffer`：第 10、11 章。
- 抢占（retraction）的调度策略：第 7 章。
- HiCache 的主机池、L3 存储、`load_back`：第 19 章；本章只点名接口。
- 量化 KV（FP4/FP8/MXFP8）的 buffer 布局与 scale：第 11、14 章；本章只在 `store_dtype` 处
  提一句。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 请求表 | `ReqToTokenPool` | 每行一个请求，记录它每个位置的 KV slot 号 | `memory_pool.py:458` |
| slot | slot / index | KV 池里"一行"的编号，池内最小的分配单位（页大小为 1 时） | `out_cache_loc` 的元素 |
| 页 | page | `page_size` 个连续 slot；分配与释放的实际单位 | `CacheInitParams.page_size` |
| 分配器 | allocator | 维护空闲页表、把 token 数换成 slot 号的组件 | `mem_cache/allocator/` |
| 空闲表 | `free_pages` | 当前可分配的页号（`int64` 张量），用切片消费 | `TokenToKVPoolAllocator.clear` |
| 填充槽 | padding slot | slot 0 专供 CUDA Graph 的哑写入，永不分配 | `memory_pool.py:492-497` |
| 池 | `TokenToKVPool` | 真正占显存的 K/V 缓冲，每层一对 | `MHATokenToKVPool` |
| 单元字节 | `cell_size` | 一个 token 在所有层上占的 KV 字节数 | `pool_configurator.py:650` |

## 一、模块总览：三类池各管什么

图 10-1 是这一章的地图，从上到下四层：索引（请求表）、分配器（页级空闲表 + 展开出的 slot 号）、
显存（每层一份 K/V 缓冲）、以及由它们推出来的"每 token 字节数"。前三层之间只有一种数据在流动：
**slot 号**；最底下那层把"H × D × itemsize"乘成一个 token 的 KV 字节数。

![图 10-1 KV 内存池的三层布局与每 token 字节链](img/fig-1-layout.svg)

图 10-1 KV 内存池的三层布局与每 token 字节链

- **请求表不存 KV**。它是 `int32`，形状 `(rows, row_width)`，所以**一行 = 4 B × `row_width`**：
  4k 上下文一行 16 KB，32k 上下文一行 128 KB，128k 上下文一行 512 KB。它是 attention 与池子之间
  唯一的间接层。
- **分配器不存 KV，也不存 token**。它只存"哪些页空着"（`free_pages`）和一段页的元信息
  （`page_size`、`need_sort`、`free_group`）。
- **池不关心请求**。它只知道 `k_buffer[layer][loc]`，`loc` 从哪来、属于谁，它一律不问。

"三层各自只认编号"带来一个直接好处：**前缀共享几乎是免费的**——两个请求的行里写同样的 slot
号即可，池子与分配器都不需要知道这件事（第 9 章的 `checkpoint` 做的就是这个）。

一个请求的 row 在 `alloc_for_extend` 里分配、在 `release_kv_cache` 里还（§三 第 3、5 步）；池里
的 slot 则由分配器在"树松手"之后回收。

图 10-2 是一次完整的分配 → 写入 → 释放 → 复用。注意第 4、5 步之间：`checkpoint` 把 slot 交给树
之后，**只有"这段已被同批请求插入"时**请求自己那份重复的才退回，正常路径第 5 步为空；树持有的
那份则等淘汰或请求退出才退。`alloc_for_extend` 只为 `extend_num_tokens` 分配
（`python/sglang/srt/mem_cache/allocation.py:425-433`），命中前缀的 slot 不重新分配。

![图 10-2 一次分配 → 写入 → 释放 → 复用](img/fig-2-alloc-flow.svg)

图 10-2 一次分配 → 写入 → 释放 → 复用

图 10-3 把 `out_cache_loc` 到显存偏移的换算链画成四层。关键在第二层：**`page_id` 只活在分配器
里**，一旦变成 `out_cache_loc` 就已经是展开后的 slot 号，池子只看 slot 号。

![图 10-3 out_cache_loc 到显存偏移的换算链](img/fig-3-addressing.svg)

图 10-3 out_cache_loc 到显存偏移的换算链

## 二、关键数据结构

### 2.1 ReqToTokenPool：请求 → slot 号

`python/sglang/srt/mem_cache/memory_pool.py:480-503`

```python
    def __init__(
        self,
        size: int,
        row_width: int,
        device: str,
        enable_memory_saver: bool,
    ):
        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )

        self.size = size
        # +1 padding row at index 0: cuda-graph padded batches default
        # req_pool_indices to 0, so dummy reads/writes land here harmlessly.
        self._alloc_size = size + 1
        self.device = device
        with memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.req_to_token = torch.zeros(
                (self._alloc_size, row_width), dtype=torch.int32, device=device
            )
        self.free_slots = list(range(1, self._alloc_size))
        self.req_generation = torch.zeros(self._alloc_size, dtype=torch.int64)
        self._aux_cache: Any = None
```

四个细节：

- **`size + 1` 行、第 0 行永不分配**。CUDA Graph 捕获的批会补 padding，padding 的
  `req_pool_indices` 默认取 0；让这些哑读哑写落在第 0 行，比在 kernel 里加分支便宜得多。
  `free_slots = list(range(1, self._alloc_size))` 是同一件事的另一半。
- **`int32`**。slot 号上限是池的 token 数，`int32` 足够，而且 attention 后端读索引表时带宽减半。
- **`free_slots` 是 Python `list`，从尾部 pop**。`alloc_rows` 里有注释解释：`free_slots[-n:]`
  是 O(n)，而从前缀 pop 是 O(len(free_slots))。
- **`req_generation` 单调递增**。读者用"我记下的 generation 是否还相等"判断这一行有没有被别的
  请求复用；`clear()` 里特意不把它清零，否则复用后可能撞上同一个值。

行宽由外面算好传进来，等于"模型上下文 + 过量分配余量"。

`python/sglang/srt/mem_cache/allocation_sizing.py:96-102`

```python
def get_req_to_token_row_width(context_len: int) -> int:
    """Row width for a model context: admission keeps the committed length
    within context_len, and the columns past it cover the furthest
    decode_alloc_targets reaches. Reads the same bag leaves as the pools beside
    the row, so the two agree after a post-publish override.
    """
    return context_len + get_max_decode_ahead(get_alloc_page_size())
```

为什么行宽大于上下文长度：投机解码一次要写多个草稿 token、页模式下最后一个不满页也要占列、
CUDA Graph 的批还会补 padding。这些"超出上下文"的位置必须有列可写，否则越界。`memory_pool.py`
里 `row_width` 的注释把这条写得很直接——"A speculative step can read past the model context,
so attention tables indexed by KV position are sized to this width"。

分配一行的入口是 `alloc_rows`。

`alloc_rows`（`memory_pool.py:536-552`）还有两个细节：`free_slots[-n:]` 从尾部取（O(n)，
前缀 pop 是 O(len)），以及 `need_size == 0` 必须单独早返回——`free_slots[-0:]` 在 Python 里是
整个列表而不是空列表。

### 2.2 KVCache / MHATokenToKVPool：一层 KV 的形状

`KVCache` 是抽象基类，定义 `get_key_buffer` / `get_value_buffer` / `set_kv_buffer` 三件套与
公共字段（`size`、`page_size`、`dtype`、`store_dtype`、`layer_num`、`start_layer`、
`end_layer`）。`MHATokenToKVPool` 是最常用的实现。

`python/sglang/srt/mem_cache/memory_pool.py:2432-2456`

```python
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        v_head_dim: Optional[int] = None,
        swa_head_num: Optional[int] = None,
        swa_head_dim: Optional[int] = None,
        swa_v_head_dim: Optional[int] = None,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        enable_alt_stream: bool = True,
        enable_kv_cache_copy: bool = False,
        kv_cache_layout: Optional[str] = None,
        quant_method=None,
        post_capture_active: bool = False,
        allocation_label: Optional[str] = None,
    ):
```

`size` 就是"这个池能装多少个 token"，等于 §三 第 1 步算出来的 `max_total_num_tokens`。
`head_num` 传的是 **KV 头数**（GQA 下远小于 Q 头数），不是 attention 头数。`v_head_dim`
可以不同于 `head_dim`（如 DeepSeek 系列的 MLA 走另一个池，而部分模型 V 维度不同）。

形状由 `_kv_buffer_shapes` 给出。

`python/sglang/srt/mem_cache/memory_pool.py:2815-2827`

```python
    def _kv_buffer_shapes(self):
        """(k_shape, v_shape)"""
        if self.use_hnd:
            return (
                (self.num_pages, self.head_num, self.page_size, self.head_dim),
                (self.num_pages, self.head_num, self.page_size, self.v_head_dim),
            )
        rows = self.size + self.page_size
        return (
            (rows, self.head_num, self.head_dim),
            (rows, self.head_num, self.v_head_dim),
        )
```

默认布局（NHD）下，**每层**的 K 是 `(size + page_size, head_num, head_dim)`，V 是
`(size + page_size, head_num, v_head_dim)`。`k_buffer` 是一个长度为 `layer_num` 的 **Python
list**，不是三维大张量——每层独立分配，这样层间可以有不同的 buffer 实现（量化、稀疏、HND）。

那个多出来的 `page_size` 是三件事叠加的结果，值得单独推一遍：

1. `PagedTokenToKVPoolAllocator.clear()` 里 `free_pages = arange(1, num_pages + 1)`，而
   `num_pages = size // page_size`。这里的整除是有前提的：`size` 已在 §三 第 1 步的
   `// page_size * page_size` 里取整到页。所以可分配的页号是 `1 .. num_pages`，共 `num_pages` 页。
2. 页号 `p` 覆盖 slot `[p*page_size, (p+1)*page_size)`，最大页号 `num_pages` 覆盖到
   slot `(num_pages+1)*page_size - 1 = size + page_size - 1`。
3. 所以缓冲至少要 `size + page_size` 行。第 0 页（slot `0 .. page_size-1`）就是填充页。

页大小为 1 时退化成 `size + 1` 行、slot 0 是填充槽，与请求表的 `size + 1` 对称。这条约束在
`_build_kv_buffer_descs` 里是硬断言：

`python/sglang/srt/mem_cache/memory_pool.py:2921-2941`（节选）

```python
        num_slots = self.size + self.page_size
        tokens_per_row = self._kv_tokens_per_row()
        expected_rows = num_slots // tokens_per_row
        for shape in (k_shape, v_shape):
            if shape[0] != expected_rows:
                raise ValueError(
                    # … "KV buffer shape … does not lead with N rows of M token(s)" …
                )
```

K 与 V 的物理分配还有一个值得注意的分支：形状相同时，它们被放进**同一块分配**的两半。

`python/sglang/srt/mem_cache/memory_pool.py:2878-2907`

```python
                    # Only CUDA's trtllm fmha_v2 prefill reads the fused layout,
                    # and same-node Mooncake PD on ROCm decodes garbage when V
                    # sits inside K's allocation, so ROCm allocates them apart.
                    # torch.compile also keeps them apart: the KV store op mutates
                    # k_cache and v_cache, and when they alias one allocation
                    # AOTAutograd functionalizes it through a synthetic base that
                    # clones the layer's whole KV allocation on every decode step.
                    if (
                        k_shape == v_shape
                        and not _is_hip
                        and not get_flags().capture.enable_torch_compile
                    ):
                        # … 块对齐的两半，paged kernel 用单基址 + 块偏移取 V
                        rows = k_shape[0]
                        padded = (
                            rows if self.use_hnd else ceil_align(rows, self.page_size)
                        )
                        fused = [
                            _zeros((2, padded, *k_shape[1:]))
                            for _ in range(self.layer_num)
                        ]
                        self.k_buffer = [buf[0, :rows] for buf in fused]
                        self.v_buffer = [buf[1, :rows] for buf in fused]
                    else:
                        self.k_buffer = [_zeros(k_shape) for _ in range(self.layer_num)]
                        self.v_buffer = [_zeros(v_shape) for _ in range(self.layer_num)]
```

融合的动机是**单基址分页 kernel**：把 K/V 放在一块分配里、V 起始于块对齐偏移，kernel 只需要
一个 base pointer 加偏移就能取到 V。但注释里同时列了两个反例：ROCm 上同节点 Mooncake PD 会
解码出垃圾；`torch.compile` 下 AOTAutograd 会因为 K/V 别名同一块分配而把整层 KV 分配在每个
decode step 复制一遍。这两个反例不是理论担忧，而是代码里明确写出的"为什么这里要分支"。

### 2.3 MLATokenToKVPool：一个 token 只存一个向量

MLA（multi-head latent attention）把 K/V 压成一个潜在向量，池的形状随之变成二维。

`python/sglang/srt/mem_cache/memory_pool.py:5160-5175`

```python
    def _create_buffers(self):
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                # The padded slot 0 is used for writing dummy outputs from padded tokens.
                self.kv_buffer = [
                    torch.zeros(
                        (self.layer_buffer_rows(i), 1, self.kv_cache_dim),
                        dtype=self.store_dtype,
                        device=self.device,
                    )
                    for i in range(self.layer_num)
                ]
```

`kv_cache_dim = kv_lora_rank + qk_rope_head_dim`（未做 FP8 打包时），中间那个 `1` 是"一个头"
的退化维度——MLA 所有头共享同一条潜在向量，所以头上没有并行。`get_value_buffer`
（`python/sglang/srt/mem_cache/memory_pool.py:5206-5214`）取的是 `[..., :kv_lora_rank]` 那一段，`get_key_buffer` 取整条：K 含 RoPE 部分，V 只是潜在部分。同一个
`kv_buffer` 被两个读接口切成两段用，这也是 MLA 池没有独立 `v_buffer` 的原因。

对照 MHA：一个 token 在 MHA 池里占 `head_num * (head_dim + v_head_dim)` 个元素/层，在 MLA 池里
占 `kv_lora_rank + qk_rope_head_dim` 个元素/层。以 8 头 128 维算，MHA 是 2048，MLA 典型值是
576（512 + 64）——这正是 MLA 省显存的来源，也是 §三 第 1 步 `cell_size` 里 `use_mla_backend` 走
另一条分支的原因。

### 2.4 分配器：页级空闲表

三个类构成一条继承链：`BaseTokenToKVPoolAllocator`（抽象）→ `TokenToKVPoolAllocator`（页大小
为 1）与 `PagedTokenToKVPoolAllocator`（页大小 ≥ 1）。

`python/sglang/srt/mem_cache/allocator/base.py:66-85`

```python
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self._kvcache = kvcache
        self.need_sort = need_sort

        self.free_pages = None
        self.release_pages = None
        # None: free right away. A list: hold frees until free_group_end().
        self.free_group: list[torch.Tensor] | None = None
```

分配器还持有池的引用（`self._kvcache`，转发 `get_cpu_copy`）；`need_sort` 决定释放是立刻并回空闲
表，还是先攒在 `release_pages` 里等下次分配不足时再排序合并。页大小为 1 的实现最简单：
`free_pages` 就是一个候选 slot 号数组，`alloc` 从头部切一片。

`python/sglang/srt/mem_cache/allocator/token.py:41-66`

```python
    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )
        self.free_group = None
        self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

    def available_size(self):
        # To avoid minor "len(free_pages) * 1" overhead
        return len(self.free_pages) + len(self.release_pages)

    def alloc(self, need_size: int):
        if self.need_sort and need_size > len(self.free_pages):
            self.merge_and_sort_free()

        if need_size > len(self.free_pages):
            return None

        select_index = self.free_pages[:need_size]
        self.free_pages = self.free_pages[need_size:]
        return select_index
```

`arange(1, size + 1)` 又一次确认 slot 0 永不分配。`available_size` 把两块加起来（空闲表 + 待合并
的释放表），这是 `--disable-radix-cache` 与调度器准入都读的数。

页模式的 `alloc` 多两步：页号 → slot 号的展开。

`python/sglang/srt/mem_cache/allocator/paged.py:196-217`

```python
    def alloc(self, need_size: int):
        # page-aligned allocation, returning contiguous indices of pages
        if self.debug_mode:
            assert need_size % self.page_size == 0, (
                "The allocation size should be page-aligned"
            )

        num_pages = need_size // self.page_size
        if num_pages > len(self.free_pages):
            self.merge_and_sort_free()
        if num_pages > len(self.free_pages):
            return None

        out_pages = self.free_pages[:num_pages]
        self.free_pages = self.free_pages[num_pages:]

        out_indices = (
            out_pages[:, None] * self.page_size
            + torch.arange(self.page_size, device=self.device)
        ).reshape(-1)
        return out_indices
```

`out_pages[:, None] * page_size + arange(page_size)` 就是图 10-3 的第二层：每个页号展开成
`page_size` 个连续 slot 号，再 `reshape(-1)` 摊平。所以 `out_cache_loc` 是一维 `int64` 张量，
元素是 slot 号，**连续的页给出的 slot 号也连续**——这正是第 9 章"树节点 value 是页对齐连续段"
的前提。

释放侧要严格得多。

`python/sglang/srt/mem_cache/allocator/paged.py:365-394`

```python
    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.free_group is None:
            self._release_page_ids(torch.unique(free_index // self.page_size))
        else:
            self.free_group.append(self._copy_for_free_group(free_index))

        if self.debug_mode:
            self._debug_check_no_duplicate_pages()

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        """Fixed-shape free(): page-aligned start plus contiguous per-page tokens
        make ``free_index[::page_size]`` hit each page once; no torch.unique sync."""
        if free_index.numel() == 0:
            return

        ps = self.page_size
        assert start_pos % ps == 0, f"segment start {start_pos} is not page-aligned"
        reps = free_index[::ps]
        # … debug_mode 下用 CPU 的 sort/unique 做参考校验 …
        self.free_page_ids(reps // ps)
```

两件事必须分清：

- **`free` 的语义是"这些 slot 所在的页都还给你"**。`torch.unique(free_index //
  page_size)` 会把**任何**被触碰到的页整页释放，包括只释放了其中几个 slot 的页。所以调用方
  必须保证"要释放的这段覆盖整页"，否则会把别的请求还在用的 slot 一起放回空闲表。
- **`free_segment` 是 `free` 的快速路径**，专为"页对齐起点 + 连续段"设计。`free_index[::ps]`
  取每页第一个元素，一次索引就得到每页的代表，省掉 `torch.unique`（在 CUDA 上那是一次
  排序 + 同步）。它的 `start_pos` 断言就是上面那条语义的守门人。

`torch.unique` 在 HIP 上第一次调用会 JIT 编译 rocPRIM 内核、耗时约 200 ms
（`python/sglang/srt/mem_cache/allocator/paged.py:159-168` 的预热注释），所以
`PagedTokenToKVPoolAllocator.__init__` 里有一段预热的代码（用一次 `unique` 把它编译掉），
避免第一个请求吃这个延迟。

释放还可以攒批。

`python/sglang/srt/mem_cache/allocator/base.py:322-329`

```python
    def free_group_begin(self):
        assert self.free_group is None, "free groups cannot be nested"
        self.free_group = []

    def free_group_end(self):
        pending, self.free_group = self.free_group, None
        if pending:
            self.free(torch.cat(pending))
```

作用是**把 N 次小释放合成一次大释放**：一个批里几十个请求各自释放一小段，逐次 `free` 会做几十
次 `cat` 与 `unique`；攒起来 `cat` 一次、`unique` 一次。`free_group` 不能嵌套（`assert`），
因为嵌套会让"什么时候真正生效"变得不可推理。页模式还额外缓存了页号（`free_page_ids_group`），
`free_group_end` 里一次性 `_release_page_ids`。

## 三、主流程逐步拆解

### 第 1 步：显存预算 → token 数

容量由三个数推出来：整卡显存、`mem_fraction_static`、以及归一化的"每 token 字节数"。

先看后者的定义。

`python/sglang/srt/model_executor/pool_configurator.py:650-657`

```python
        else:
            n = model_config.get_num_kv_heads(tp_size, dcp_size)
            cell_size = (
                n
                * (model_config.head_dim + model_config.v_head_dim)
                * effective_num_layers
                * kv_size
            )
```

`n` 是**本 rank 的** KV 头数（`get_num_kv_heads(tp_size, dcp_size)` 已经把 TP/DCP 切分算进去），
`kv_size` 是 KV dtype 的字节数（bf16 = 2）。`effective_num_layers` 在有 Mamba 混合层时只数全
注意力层。`cell_size` 的单位是"字节 / token"。

然后是真金白银的预算。

`python/sglang/srt/mem_cache/kv_cache_configurator.py:3381-3398`（节选）

```python
        # KV pool budget = currently-free GPU memory minus the non-static runtime
        # slack (pre_model_load_memory * (1 - mem_fraction_static)). Whatever is
        # already resident (model weights, etc.) is thus charged against it.
        # …
        available_gpu_memory = get_available_gpu_memory(
            self.device,
            self.gpu_id,
            distributed=not solo_join and get_parallel().launch_world_size > 1,
            cpu_group=get_parallel().world_group.cpu_group,
        )

        slack_gb = pre_model_load_memory * (1 - get_schedule().mem_fraction_static)
```

`pre_model_load_memory` 是**装权重之前**测到的可用显存（整卡减去驱动/上下文开销），于是
`KV 预算 ≈ (装权重后空闲) − pre_model_load_memory × (1 − mem_fraction_static)`，也就是
`≈ pre_model_load_memory × mem_fraction_static − 权重占用`。把 `mem_fraction_static` 理解成
"权重 + KV 池占整卡的比例"，剩下的 `1 − frac` 就是留给激活、CUDA Graph、通信缓冲的余量——这也
是它调大能多拿 KV、但太大会在别处 OOM 的原因。

最后一步是除法，并且**向下取整到页**。

`python/sglang/srt/model_executor/pool_configurator.py:843-853`

```python
    def calculate_pool_sizes(
        self, available_bytes: int, page_size: int
    ) -> MemoryPoolConfig:
        available_bytes = max(available_bytes - self._fixed_overhead_bytes, 0)
        max_total_num_tokens = (
            available_bytes // self._cell_size
            if self._cell_size
            else self._zero_kv_max_tokens
        )
        max_total_num_tokens = max_total_num_tokens // page_size * page_size
        return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)
```

`// page_size * page_size` 是页模式的关键：池的 token 数必须是页的整数倍，否则最后一页会越界。
`_fixed_overhead_bytes` 扣掉的是页分片（logical-page KV sharding）用的双缓冲拼装 scratch 等
固定开销。

### 第 2 步：一组具体数字

取一个典型 8B 级模型（GQA）：`head_dim = 128`、`v_head_dim = 128`、KV 头数 8、32 层、bf16、
`page_size = 1`、TP=1。按上面的公式：

```text
cell_size = 8 × (128 + 128) × 32 × 2 B
          = 8 × 256 × 32 × 2
          = 131 072 B = 128 KiB / token
```

也就是说**一个 token 在所有层上一共占 128 KiB**。换一张 80 GiB 的卡、`mem_fraction_static=0.85`、
权重约 16 GiB：

```text
KV 预算 ≈ 80 GiB × 0.85 − 16 GiB = 68 − 16 = 52 GiB
token 数 = 52 GiB ÷ 128 KiB
         = 52 × 1024 × 1024 KiB ÷ 128 KiB
         = 425 984
```

`425 984` 正好是 16 的整数倍（`425984 / 16 = 26624`），所以把 `page_size` 改成 16 不会因取整
掉 token；但每层缓冲会多出一页（`size + page_size` 行），`page_size=16` 时多 16 行，相对
42 万行可以忽略。

这组数是**按源码公式手算的**，不是实测日志；`_finalize_allocation_log`
（`python/sglang/srt/mem_cache/memory_pool.py:2198-2203`）会把 `#tokens`、`K size`、`V size`
三个数打出来。

启动日志里搜 `KV Cache is allocated` 就能对上手算结果。注意 K 与 V 各 26 GiB（`8 × 128 × 32 ×
2 B = 64 KiB` 每 token 每侧），合计 52 GiB。

### 第 3 步：分配（把"这次要算多少"换成 slot）

分配发生在 `alloc_for_extend` 里，按页大小分两条路。

`python/sglang/srt/mem_cache/allocation.py:197-216`

```python
def alloc_token_slots(
    tree_cache: BasePrefixCache,
    num_tokens: int,
):
    out_cache_loc = _storage(tree_cache).take_tokens(
        num_tokens, make_room=_room_in(tree_cache)
    )

    if out_cache_loc is None:
        error_msg = (
            f"Out of memory. Try to lower your batch size.\n"
            f"Try to allocate {num_tokens} tokens.\n"
            f"{available_and_evictable_str(tree_cache)}"
        )
        logger.error(error_msg)
        if tree_cache is not None:
            tree_cache.pretty_print()
        raise RuntimeError(error_msg)

    return out_cache_loc
```

页大小为 1 时走这里：`take_tokens` 先 `make_room(num_tokens)`（让树按需淘汰），再
`allocator.alloc(num_tokens)`。拿不到就**抛 `RuntimeError` 并把整棵树打印出来**——这是刻意的
"失败要响"：走到这里说明准入预算算错了，静默降级会让问题更难查。

页模式走 `alloc_paged_token_slots_extend`，它需要每个请求的 `prefix_lens` 与 `last_loc`（最后一
个已分配 slot），因为新分配要**接着上一页填**：

例如请求 A 的 `prefix_len=5`、`page_size=16`：上一次分配给了 slot 0..15（一页），本次
extend 20 个 token 就是"先填满 slot 16..31，再要新页 2（slot 32..47）"。

`alloc_extend_naive`（`python/sglang/srt/mem_cache/allocator/paged.py:38-87`）里的三段式
（`num1` / `num2` / `num3`）就是"补齐当前页 / 整页 / 最后一页的余下"的教科书写法。这里不展开，
只需记住：**页模式下分配是"按请求续页"而不是"按批切片"**，所以它必须知道每个请求的 `last_loc`。

分配结果写进请求表。这一步同样分两条路，非 Triton 后端的回退分支最能说明语义。

`write_cache_indices`（`allocation.py:71-121`）把一行分成两段写：`[0, prefix_len)` 来自**树的
命中索引**（`prefix_tensors[i]`），`[prefix_len, seq_len)` 来自**本次新分配的 slot**。第 9 章说的
"前缀共享落到请求行上"就是这两行 `write`；Triton 后端另有一条融合写法，语义相同。

### 第 4 步：写入 KV

写 KV 的入口是池的 `set_kv_buffer`，最终落到 `_store_kv_layer`。

`python/sglang/srt/mem_cache/memory_pool.py:3271-3320`（节选）

```python
    def _store_kv_layer(
        self,
        layer_idx: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ):
        # Per-layer physical write into K/V buffer ``layer_idx`` …
        # （原注释略）…
        _set_kv_buffer_impl(
            cache_k,
            cache_v,
            self.k_buffer[layer_idx],
            self.v_buffer[layer_idx],
            loc,
            row_dim=self.row_dim,
            store_dtype=self.store_dtype,
            device_module=self.device_module,
            # size + page_size = real slots + the reserved padding slot (padded /
            # dummy tokens write there); valid index range is [0, size + page_size).
            size_limit=self.size + self.page_size,
            alt_stream=self.alt_stream,
            v_row_dim=self.v_row_dim,
        )
```

三点。**`loc` 直接当行号用**（`k_buffer[layer_idx][loc]`），中间没有块表、没有页表——页表在
分配器里已经展开过了。**`size_limit` 是越界检测的边界**，注释把 `size + page_size` 的来历写在
了原地（与 §2.2 的推导一致）。**`alt_stream`** 让 KV 写入落在与 attention 不同的 stream 上，
写与算是可以重叠的；代价是同步点要显式管理。

图 10-3 的第三、四层就是这一步：`loc` 是行号，行内偏移 = `loc × (H × D) × itemsize`（K）与
`loc × (H × D_v) × itemsize`（V），每层各一份。所以一个 token 的 KV 在显存里**不是连续的**——
它分散在 `layer_num` 个分配里，这也是"取一个请求的 KV"要用 `get_cpu_copy` 遍历每层的原因。

### 第 5 步：释放

释放从请求退出开始，最终落到分配器的 `free` / `free_segment`。

`python/sglang/srt/mem_cache/common.py:431-434`

```python
    # The protected prefix is not this req's to free.
    tree_cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, owned_kv_len)])
    tree_cache.unlock(req.lock)
    req.lock = None
```

注意释放范围的左端是 `cache_protected_len` 而不是 0：那一段已经交给树了，由树在淘汰时释放。
这是"不 double free"的唯一保证。`free_kv_row` 在 `base_prefix_cache.py:593-610` 里把范围按页合并
后交给分配器：

即：从 `req.kv` 取出这一行的 `[start:end)` 切片，连同 `start` 一起交给
`allocator.free_segment(row_slice, start_pos=start)`。

树侧的释放发生在 `evict`：`allocator.free_segment(x.value, start_pos=0)`（第 9 章 §三 第 5 步）。
两处释放互斥：一个 slot 要么在请求行里被释放，要么在树淘汰时被释放，不会两边都放——因为
`checkpoint` 兑现时会把行里的 slot 换成树的 slot（同值），并把左端推进到
`cache_protected_len`。

### 第 6 步：复用

释放回 `free_pages` 的页不会清零。下一次 `alloc` 拿到同一个页时旧内容仍在，但写 KV 是**整行覆
盖**：新 token 的 K/V 覆盖旧值，attention 只按 `seq_len` 读有效前缀。省下的是 `memset` 带宽。

页模式还多一个守卫 `supports_reuse_guard`：源码 docstring 说的是"覆盖 scheduler 释放这些页时仍在
飞行中的 KV 写"，那些写与 PD 传输不在同一 stream 上排序，所以先"暂存"、等 CUDA event 完成后并入
空闲表（`paged.py:178-185`）；这就是 `staged_pages` 与 `_staged_guard_event` 的用途。

## 四、实现细节与设计取舍

### 4.1 为什么三层都要有"第 0 个特殊位置"

三处 padding 看起来重复，其实各修一个具体 bug：

| 位置 | 大小 | 谁踩到 | 修的问题 |
|---|---|---|---|
| `req_to_token` 第 0 行 | 1 行 | CUDA Graph padding 批 | `req_pool_indices` 默认 0 的哑写入 |
| KV 池 slot 0 | 1 个 slot（页模式 1 页） | 同上 | 哑写入落到合法地址而不是越界 |
| `free_pages` 从 1 开始 | — | 分配器 | 保证上面两个"0"永不被分配出去 |

只在 `req_to_token` 补一行而池里不补，padding 批会把 KV 写到 slot 0（可能是真请求的数据）；两处
都补了但 `free_pages` 从 0 开始，slot 0 又会被分配出去，等于白补。

### 4.2 页大小的三个连带效应

把 `page_size` 从 1 调到 16，连带变化不止"分配单位变大"：

1. **池多一页**（`size + page_size` 行）。因为 `free_pages` 的上界是 `num_pages` 而不是
   `num_pages - 1`。
2. **释放必须页对齐**。`free` 的 `unique(idx // ps)` 整页释放，`free_segment` 用断言挡住非对齐
   起点；错误的对齐会静默释放别人还在用的 slot，这是本章最危险的一类 bug。
3. **请求行里出现"半页"**：`prefix_len` 不必是页的整数倍（第 9 章 §4.2），于是 `[0, prefix_len)`
   与 `[prefix_len, seq_len)` 可能落在同一页；`free_kv_row` 的 `coalesce_ranges` 就是为此准备的。

### 4.3 `page_size` 的三种角色

同一个数在三处被当不同的东西用（第 9 章 §4.1 从树那边提过）：

| 角色 | 谁在用 | 取值 / 落点 |
|---|---|---|
| 树粒度 | `RadixKey.page_aligned`、`child_key` | `CacheInitParams.page_size`，`radix_cache.py:148-152` |
| 分配器页宽 | `free_pages` 的单位、`alloc` 的展开 | `--page-size`，默认 1，`paged.py:436-441` |
| 释放对齐单位 | `free_segment` 的 `start_pos` 断言 | 同上；DCP 下乘 `cp_size`，`base.py:389-399` |

默认值来自 `_page_size_default`（`python/sglang/srt/arg_groups/overrides.py:1717-1739`）：除 MUSA
与"HIP + `vectorized_5d`"两种情形（各取 64）外都是 **1**；MLA/MHA 后端还会反向强制（第 12 章）。

### 4.4 为什么"分配器不记录归属"

分配器只有一张空闲页表，没有"哪页属于哪个请求"的映射。归属信息完全在请求表（`req_to_token`）
与树（节点 `value`）里。这么做的代价是**没有任何调试用的反查**——想知道"slot 12345 属于谁"，
只能扫请求表或遍历树。收益是分配器可以极致简单：两个 `cat`、一个 `unique`、几次切片，没有锁、
没有元数据。

可观测性由别处补：`pretty_print()` 打整棵树（带 `r=lock_ref`）、`available_and_evictable_str()`
打"可用 + 可回收"、`debug_mode` 的 `_debug_check_no_duplicate_pages()` 查重复页
（`SGLANG_DEBUG_MEMORY_POOL=1` 时生效）。

### 4.5 与 radix cache 的引用关系

| 动作 | 谁做 | 分配器侧效果 | 树侧效果 |
|---|---|---|---|
| 分配 | `alloc_for_extend` | `free_pages` 减少 | 无 |
| 写入 | `set_kv_buffer` | 无 | 无 |
| 交树 | `checkpoint` | `free_segment` 退回重复段 | 新节点持有 slot 段，`evictable_size_` 增加 |
| 上锁 | `inc_lock_ref` | 无 | 路径上节点移出 `evictable_leaves` |
| 淘汰 | `evict` | `free_segment(x.value, 0)` | 叶子从父节点摘除，`evictable_size_` 减少 |
| 退出 | `release_kv_cache` | `free_kv_row` 释放 `[protected, owned)` | `unlock` 后节点可再被淘汰 |

关键推论：**`lock_ref > 0` 的节点不会被 `evict`，所以它的 slot 不会被释放**。分配器并不知道
"这段还被读着"，它只按树给的指令释放；正确性完全靠树保证"被锁的节点不进淘汰堆"。这也解释了
为什么 `evict` 里那条 `x.parent.lock_ref == 0` 的判断如此重要——它挡住的是"把父节点整段释放，
而子节点的请求还在读父节点那段 KV"。

### 4.6 其它池与变体（点名）

- **`SWAKVPool`**（`swa_memory_pool.py:53`）：全注意力层与滑窗层各一套池。**什么时候遇到**：模型
  配置里同时有 full 与 sliding 层（如 Qwen2.5-1M、Muse）。配套的
  `SWATokenToKVPoolAllocator`（`allocator/swa.py:37`）维护 `full_to_swa_index_mapping` 把全注意力
  slot 映射到窗口 slot。
- **`HybridReqToTokenPool`**（`memory_pool.py:1564`）：请求表上再挂 `MambaPool`。**什么时候遇到**：
  Mamba / 线性注意力混血模型，行里同时记 KV slot 与 state slot。
- **`MLATokenToKVPoolFP4` / `MHATokenToKVPoolFP4` / `DSATokenToKVPool`**：量化与稀疏变体，
  buffer 形状与 `scale` 缓冲不同，`cell_size` 计算也跟着走不同分支。
- **`NoOpMHATokenToKVPool`**（`memory_pool.py:3686`）：`--prefill-only-disable-kv-cache` 的空池。
- **unified pool / `kv/alloc/chain.py`**：把多个子池放进一块共享内存，用虚拟 id 与物理 id 的
  两级映射；它把 `pools_share_memory` 置真，让树可以按"整份需求"回收（第 9 章 §4.5）。

这些变体共享同一组语义：**slot 号是唯一货币，页是唯一释放单位，0 号永不用**。读懂基线实现，
变体只是换了形状与映射。

### 4.7 HiCache 的接口（细节留第 19 章）

池对主机层只暴露三个入口：`get_cpu_copy(indices)`（D2H）、`load_cpu_copy(cpu, indices)`（H2D）、
`get_contiguous_buf_infos()`（把每层 buffer 的 `data_ptr` / 长度 / 每项字节数交给传输引擎）。
分配器侧对应的入口是 `allocator.get_cpu_copy` / `load_cpu_copy`，它们只是转发给池。谁在什么时候
调、主机池怎么定容、L3 怎么接——第 19 章。

## 五、边界、并发与错误路径

**KV 不足**。三条防线，从软到硬：（1）**准入预算**——`check_decode_capacity` /
`create_prefill_budget` 在调度前判断"这批能不能装下"，装不下就不进批；（2）**淘汰**——
`evict_to_free_tokens` / `tree_cache.evict_for_alloc` 先从树里回收未锁的页；（3）**抢占与抛错**
——还不够时调度器抢占（第 7 章），最后 `alloc_token_slots` 抛 `RuntimeError`。前三个函数在
`python/sglang/srt/mem_cache/capacity.py:282-315`。

**double free**。`free` 的 `unique` 会去重，同一次调用里的重复 slot 不会重复释放页；但**跨调用**
的重复释放会让同一个页在 `free_pages` 里出现两次，之后被分给两个请求——这是最隐蔽的一类 bug。
自动检查只有 `debug_mode` 下的 `_debug_check_no_duplicate_pages`，生产上靠 `cache_protected_len`
的划分与 `free_segment` 的页对齐断言。

**释放一个不满页的尾部**。`free` 整页释放，所以"释放某页前 3 个 slot"会把同页后 5 个还属于别人
的 slot 一起放回空闲表；`free_segment` 的断言只挡起点不对齐，挡不住"长度不是页整数倍"——后者靠
约定：树节点的 `value` 永远页对齐且整页，请求行的释放左端永远在页边界。

**OOM 时打印整棵树**：`alloc_token_slots` 抛错前调 `tree_cache.pretty_print()`，逐节点输出
`(token 数, 前 10 个 token, lock_ref)`——几十万 token 的树上会刷屏，但这是排障时唯一能直接看到
"谁占着内存"的手段。

**多进程**。每个 TP rank 有自己的池与分配器，容量按 `get_num_kv_heads(tp_size, dcp_size)` 切分后
各自算一遍，所以各 rank 的 `cell_size` 与 `max_total_num_tokens` 必须一致（否则 all-reduce 的批
形状对不上）。DP attention 下 `req_pool_indices` 各 rank 不同，但 `out_cache_loc` 语义相同。

**memory saver**：`enable_memory_saver` 把池的分配放进可整体释放/恢复的 region
（`GPU_MEMORY_TYPE_KV_CACHE`），给"训练时把推理 KV 全释放"的 RL 场景用；它只改分配方式。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/srt/mem_cache/memory_pool.py` | 6890 行 | `ReqToTokenPool`、`KVCache` 家族、`MambaPool` |
| `python/sglang/srt/mem_cache/allocator/base.py` | 432 行 | 抽象分配器：容量钩子、`free_group`、`free_segment` 契约 |
| `python/sglang/srt/mem_cache/allocator/token.py` | 96 行 | 页大小为 1 的分配器 |
| `python/sglang/srt/mem_cache/allocator/paged.py` | 464 行 | 页分配器：`alloc` / `alloc_extend` / `alloc_decode` / `free` |
| `python/sglang/srt/mem_cache/allocation.py` | — | `alloc_for_extend`、`write_cache_indices`、`alloc_token_slots` |
| `python/sglang/srt/mem_cache/kv_cache_configurator.py` | 4137 行 | 显存预算、池的构造与装配 |
| `python/sglang/srt/model_executor/pool_configurator.py` | — | `cell_size` 与 `max_total_num_tokens` |

## 常见误读

**"`req_to_token` 里存的是 KV"**。存的是 slot 号（`int32`）；KV 在 `k_buffer` / `v_buffer`
里，请求表只是索引。

**"池的 `size` 就是缓冲行数"**。可用 token 数是 `size`，但缓冲行数是 `size + page_size`：多出
来的一页是填充页，`free_pages` 从 1 开始、以 `num_pages` 结尾，正好用到最后一行。

**"`free` 释放的是这些 slot"**。它释放的是这些 slot **所在的整页**：放开一个页中间的几个
slot，整页都会回到空闲表。

**"分配器知道哪页属于谁 / `lock_ref` 是它的计数"**。都不知道：归属只在请求表与树里，`lock_ref`
是树节点的计数；它只间接保护 slot——通过阻止 `evict` 释放那段。

## 自测

**1.** 一个 8B 模型：KV 头 8、`head_dim` 128、`v_head_dim` 128、32 层、bf16。一个 token 的 KV
占多少字节？如果 KV 预算 52 GiB，能装多少 token？

<details>
<summary>答案</summary>

`cell_size = 8 × (128+128) × 32 × 2 B = 131 072 B = 128 KiB`。`52 GiB ÷ 128 KiB = 52 × 8192 =
425 984` 个 token（再按 `page_size` 向下取整）。
</details>

**2.** 为什么 KV 缓冲要比 `size` 多 `page_size` 行？如果只分配 `size` 行，哪个访问会越界？

<details>
<summary>答案</summary>

因为 `free_pages = arange(1, num_pages+1)` 且 `num_pages = size // page_size`，可分配的最大页号
`num_pages` 覆盖到 slot `size + page_size - 1`。只分配 `size` 行时最后一页会越界——通常表现为
"偶发非法地址"或"最后一页 KV 被污染"。
</details>

**3.** `PagedTokenToKVPoolAllocator.free` 用 `torch.unique(free_index // page_size)`，而
`free_segment` 用 `free_index[::page_size]`。两者的语义差别在哪里？为什么后者更快？

<details>
<summary>答案</summary>

`free` 取"所有被触碰到的页"去重后整页释放，允许任意 slot 集合；`free_segment` 假定"页对齐起点 +
连续段"，于是每页代表元素正好是 `free_index[::ps]`，一次跨步索引得到页号，省掉 `unique`（CUDA 上
是一次排序 + 同步）。后者是前者的快速路径，代价是必须页对齐且连续。
</details>

**4.** `release_kv_cache` 为什么从 `req.kv.cache_protected_len` 而不是 0 开始释放？

<details>
<summary>答案</summary>

因为 `[0, cache_protected_len)` 这段已经通过 `checkpoint` 交给树了，树节点持有这些 slot 并在淘汰时
负责释放。从 0 释放会让同一批 slot 被释放两次（一次由请求、一次由树），空闲表里出现重复页，之后
被分给两个请求。
</details>

**5.** `mem_fraction_static` 从 0.85 调到 0.90，KV 容量会怎么变？风险是什么？（沿用 §3.2 的
128 KiB/token。）

<details>
<summary>答案</summary>

KV 预算增加约 `0.05 × 整卡容量`（80 GiB 卡约 4 GiB，即约 32 768 个 token），因为余量
`pre_model_load_memory × (1 − frac)` 变小了。风险是留给激活、CUDA Graph、通信缓冲的运行时余量被
压缩，可能在 prefill 峰值或通信峰值时 OOM；这也是 `kv_cache_configurator` 在 `rest_memory <= 0`
时直接抛错并建议新值的原因。
</details>

**6.** 某请求的 `out_cache_loc` 里有个 slot = 24，层 0 的 K 在显存里的偏移是多少？（取 §3.2 的
`H=8`、`D=128`、bf16。）

<details>
<summary>答案</summary>

K 的行内偏移 = `slot × H × D × itemsize = 24 × 8 × 128 × 2 B = 49 152 B = 48 KiB`。这是"层 0 的 K
缓冲内部"的偏移；V 缓冲另算一份（同值但不同基址），层 `l` 要再加该层自己的基址——所以一个 token
的 KV 不是一段连续内存，而是 `layer_num` 段。
</details>

**7.** `lock_ref` 与分配器是什么关系？为什么说"树里还有"不等于"池里还空着"？

<details>
<summary>答案</summary>

没有直接关系：分配器不读 `lock_ref`。`lock_ref > 0` 的节点不会被 `evict`，于是它持有的 slot 不会
被 `free_segment` 退回空闲表——这是"树里还有 → 池里没空"的因果链。反过来，树里有的 slot 也可能
已经在空闲表里吗？不会：树只在持有期间不释放，释放时同时摘节点，两边由 `evict` 这一个地方对齐。
</details>

## 延伸阅读

- SGLang 官方文档 `docs/docs/advanced_features/` 下 HiCache / KV cache 相关篇目。
- 论文：*Efficient Memory Management for Large Language Model Serving with PagedAttention*
  （分页 KV 与块表）。
- 论文：*vAttention* / *PagedAttention* 的对比（连续虚拟地址 vs 显式页表），可帮助理解
  `kv_vmm_backing.py` 那类"post-capture VA 预留"的做法。
- 源码里的 TODO：`allocation.py` 中 `write_cache_indices` 的
  `TODO: some tensors can be reused for ForwardBatchInfo`——批元数据的复用尚未做完。
- 相邻章节：[第 9 章 RadixAttention 与前缀缓存](../09-radix-cache/README.md)（谁在用 slot）、
  [第 11 章 模型执行](../11-model-runner/README.md)（`out_cache_loc` 的消费方）。