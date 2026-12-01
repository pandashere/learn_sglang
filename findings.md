# 源码勘误与"旧认知 vs 当前实现"

写课程过程中发现的、与网上多数文章或旧版本印象不一致的地方。每条都给可复核坐标
（锚定 commit `be59d5659e8fbdea5bca75b4235db90dd409cf30`）。

## 1. 没有 `cuda_graph_runner.py` 这个文件

CUDA Graph 的实现已拆到 `python/sglang/srt/model_executor/runner/`：
`decode_cuda_graph_runner.py`（`DecodeCudaGraphRunner` 在 276 行）、
`prefill_cuda_graph_runner.py`（`PrefillCudaGraphRunner` 在 334 行）与
`cuda_graph_config.py`。

影响：搜 `cuda_graph_runner.py` 会扑空；按 `model_executor/runner/` 读。

## 2. KV 池、attention 后端、CUDA Graph 不在 `ModelRunner.__init__` 里初始化

`ModelRunner.__init__`（`model_runner.py:398`）只建 sampler（826 行）并
`load_model()`（827 行）；`alloc_memory_pool()`（1095）、
`init_attention_backends()`（1240）、`init_cuda_graphs()`（1327）由
`Scheduler.init_model_worker`（`managers/scheduler.py:1231`）按顺序调用。

影响：读"显存怎么算、图什么时候捕获"要从 Scheduler 的初始化序列进，而不是从
ModelRunner 构造函数进。

## 3. 采样是 forward 之后的一步，不在 `forward` 里

`ModelRunner.forward` 返回 logits；采样由 `ModelRunner.sample`（`model_runner.py:2286`）
完成，调用点在 `managers/tp_worker.py:793` 与 `:804`。

影响：想找"temperature/top-p 在哪生效"，要从 worker 的 sample 调用点进，而不是在
forward 里翻。

## 4. 仓库里没有 `sgl-kernel/` 目录

kernel 的 Python 封装在 `python/sglang/kernels/`（`registry.py`、JIT/AOT 两套）；
CUDA 实现由独立的 PyPI 包 `sgl-kernel` 提供，不在本仓库。

影响：不要在仓库里找 `sgl-kernel/`；读 kernel 调用从 `python/sglang/kernels/registry.py`
与 `layers/attention/` 的后端实现进。

## 5. Radix tree 有 Rust 实现

`rust/sglang-radix-tree/` 是"C++/Rust tree core for the Unified Radix Cache"
（`Cargo.toml` 描述），编译后通过 `python/sglang/srt/mem_cache/rust_tree_core/`
（`adapter.py`、`extension.py`）暴露给 `unified_radix_cache.py`。

影响：`radix_cache.py` 是经典 Python 实现；`unified_radix_cache.py` 可能走 Rust
core。判断读哪份要看调用点。

## 6. Rust server 是 sidecar 子进程

`entrypoints/engine.py` 通过 `sidecar.rust_server_sidecar`（`entrypoints/sidecar.py:145`）
启动 Rust server，并在进程信息里记录 `rust_server_pid`。

影响：Rust server 不是仓库里的 Python 模块，而是随 Engine 启动的伴生子进程；
路由/处理逻辑在 `rust/sglang-server` 与 `sgl-router/`。

## 7. 一个 Scheduler 对应一个 TP rank

`Engine._launch_subprocesses`（`entrypoints/engine.py:1178`）的 docstring 明确：
TokenizerManager 在主进程、Scheduler 在子进程、DetokenizerManager 在另一个子进程；
Scheduler 的数量 = TP rank 数。

影响："一个调度器管所有卡"是错的；TP=8 时有 8 个 Scheduler 进程，各自持有
`TpModelWorker`。

## 8. 三处 radix 实现并存

`mem_cache/radix_cache.py`（经典）、`unified_radix_cache.py`（统一/多种 KV 结构，
可能走 Rust core）、`pure_swa_radix_cache.py`（滑动窗口专用）。

影响：不要按文件名新旧猜实现；看 `CacheInitParams` 与调用点决定加载哪一个。
