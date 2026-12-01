# 进度

状态：**课程完成，并通过一轮“目标读者互审 + 作者修复”**（含图与动画专项）。

锚定源码：`/home/zhaochen/learning/.sglang-src`，commit
`be59d5659e8fbdea5bca75b4235db90dd409cf30`（2026-12-01，main）。

## 当前规模

| 项 | 数值 |
|---|---|
| 章节 | 21（0—20） |
| 课程正文 | 16,997 行 Markdown |
| 源码引用 | 1,258 条（含 54 张图、362 条内部链接），`check_refs` 全绿 |
| 图 | 54 张被正文引用（目录下 57 个 SVG，含 3 张示例），其中 **23 张带动画**；每章 ≥2 张 |
| 代码片段 | 约 300 个（每章 10—25 个，带 `路径:行号`） |
| 术语表 | 171 条，7 组 + 缩写表，743 行 |
| 勘误 | `findings.md` 8 条 |
| SVG 校验 | `diagram.py --validate`：57/57 可解析，0 clipped labels |

各章行数与图：

```text
00 reading-guide        330  figs 2 (anim 1)
01 project-map          290  figs 2
02 architecture         282  figs 3 (anim 1)
03 request-lifecycle    893  figs 3 (anim 2)
04 openai-server        900  figs 3 (anim 1)
05 server-args          850  figs 3 (anim 1)
06 input-processing     783  figs 3 (anim 1)
07 scheduler            950  figs 4 (anim 3)
08 radix-cache          950  figs 3 (anim 1)
09 kv-memory-pool       947  figs 3 (anim 1)
10 model-runner         950  figs 2 (anim 1)
11 attention-backends   897  figs 2 (anim 1)
12 sampling             899  figs 2 (anim 1)
13 distributed          900  figs 2 (anim 1)
14 model-layers         950  figs 2 (anim 1)
15 speculative          884  figs 2 (anim 1)
16 constrained          900  figs 2 (anim 1)
17 multimodal-lora      900  figs 2 (anim 1)
18 disagg-hicache       900  figs 2 (anim 1)
19 observability        783  figs 2 (anim 1)
20 engineering          683  figs 2 (anim 1)
```

## 与 vLLM 版的两处关键差异

1. **图代替字符画**：所有结构图/流程图由 `tools/diagram.py` 生成 SVG；正文禁止
   ASCII 框图。三种图：`flow`（数据流，带 SMIL 动画）、`arch`（分层/组件）、
   `tree`（基数树等）。
2. **动画表达数据流动**：51 张图里 23 张是 `flow` 动画——圆点沿箭头移动，表示
   请求/批次/KV 在组件之间的流动；每一步配静态标签，暂停动画也能读懂。

## 已完成

- [x] 按 SHA 下载并校验源码（tarball，避开浅克隆 `early EOF`）。
- [x] 源码地图、写作规范、图表规范、DSH 嵌入说明。
- [x] 21 章正文 + 150 条术语表 + 8 条勘误。
- [x] 阅读器：目录树、标签页、图（点击放大）、DSH iframe、`?doc=`/`?panel=off`。
- [x] `tools/diagram.py`（三种图 + 校验）与 `tools/check_refs.py`（引用 + 图 + 链接）。
- [x] 8 个并行子任务按模块撰写，逐章复核坐标与图。

## 已知限制

- `models/` 355 个文件、`layers/` 504 个文件，只讲骨架与代表实现。
- CUDA kernel 与 Rust 组件（router、radix tree core）只讲接口与边界。
- 部分章节行数贴在上限（950），继续加内容需先删减。
- 个别算例（KV 容量、P/D 传输耗时、视觉 token 数）是按公式推算并标注假设，
  不是实测日志。

## 下一步

- 上游更新后先跑 `SGLANG_SRC=... python3 tools/check_refs.py`，按越界坐标更新。
- 可补：`multimodal_gen/`（生成式多模态）、`lang/` DSL 专章、Router 专章。
- 阅读器可加：章内搜索、图库页（自动列出全部 51 张图）。

## 互审与修复（2026-12-01）

5 个评审 subagent 以"5 年 Python 后端 + 懂高层算子优化、无 infra 背景"的人设逐章通读，
并**把每张 SVG 用无头 Chromium 截成 PNG 目检**。报告在 `docs/reviews/2026-12-01-review-a..e.md`。

| 报告 | 范围 | 意见数 |
|---|---|---|
| a | 00—03 | 51 |
| b | 04—07 | 48 |
| c | 08—11 | 55 |
| d | 12—15 | 44 |
| e | 16—20 + 术语表 | 56 |
| 合计 | | **254**（另有图专项 126 条） |

修复由各章原作者完成（00—02 由主线修改），要点：

- **事实修正**：第 3 章算例（`stream=false` 66→5、decode token 64→63）、第 6 章 IPC 默认
  pickle、第 15 章 `accept_lens` 含 bonus、第 17 章 mm 哈希派生、第 19 章窗口指标语义。
- **口径统一**：Scheduler 数 = `(pp_rank, tp_rank)`；TPOT/TTFT 定义；前缀共享/锁引用；
  "每个 TP rank 一个"的旧说法在 5 处统一。
- **图与动画**：修掉裁切（第 3 章 abort 图、右侧自环）、压字（第 14/16/17 章）、
  反向箭头（第 1 章）、误导边（第 2 章 `Engine`）；第 7 章新增 Gantt 图与预算账本图，
  第 10 章新增三种 mode 图，第 20 章新增改动面图。工具层同时修了 note 换行、节点宽度
  计入 sub、自环镜像、`--validate` 增加文字包围盒检查（0 clipped）。
