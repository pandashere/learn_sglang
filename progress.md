# 进度

状态：**课程主体完成**（21 章 + 150 条术语表 + 阅读器 + 图表工具），等待部署验收。

锚定源码：`/home/zhaochen/learning/.sglang-src`，commit
`be59d5659e8fbdea5bca75b4235db90dd409cf30`（2026-12-01，main）。

## 当前规模

| 项 | 数值 |
|---|---|
| 章节 | 21（0—20） |
| 课程正文 | 16,830 行 Markdown |
| 源码引用 | 1,217 条（含 51 张图、334 条内部链接），`check_refs` 全绿 |
| 图 | 51 张 SVG，其中 **23 张带动画**；每章 ≥2 张 |
| 代码片段 | 约 300 个（每章 10—25 个，带 `路径:行号`） |
| 术语表 | 150 条，7 组 + 缩写表，650 行 |
| 勘误 | `findings.md` 8 条 |
| SVG 校验 | `diagram.py --validate`：54/54 可解析（含 3 张示例图） |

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
