# learn_sglang

SGLang 源码解读课程：自顶向下读一遍当前主线的 SGLang（`python/sglang/srt` 约 2,560
个 Python 文件 + 437 个 Rust 源文件），从三段式运行时讲到 RadixAttention 与算子层。

课程锚定同一份源码基线：

```text
commit be59d5659e8fbdea5bca75b4235db90dd409cf30
date   2026-12-01（main 分支）
构建   torch==2.14.1 / Python >=3.11
```

## 源码基线（Source baseline）

| 项 | 值 |
|---|---|
| 上游仓库 | <https://github.com/sgl-project/sglang> |
| 基线 commit | `be59d5659e8fbdea5bca75b4235db90dd409cf30` |
| commit 日期 | 2026-12-01（main 分支） |
| 构建依赖 | `torch==2.14.1`；Python `>=3.11`；`setuptools-rust`（`python/pyproject.toml`） |
| 规模 | `python/` 5,713 个 `.py`（`srt/` 2,560）；`test/` 3,432；`sgl-router/`+`rust/` 437 个 `.rs`；`docs/` 404 篇 |
| 课程默认路径 | `/home/zhaochen/learning/.sglang-src`（换机器用 `SGLANG_SRC` 覆盖） |

复现（GitHub 支持按 SHA 取 tarball；比浅克隆稳定，可续传）：

```bash
SHA=be59d5659e8fbdea5bca75b4235db90dd409cf30
curl -L --retry 5 -C - -o sglang.tar.gz \
  "https://codeload.github.com/sgl-project/sglang/tar.gz/$SHA"
mkdir .sglang-src && tar xzf sglang.tar.gz -C .sglang-src --strip-components=1
```

等价但更容易断的做法（仓库较大，网络不稳时浅克隆会 `early EOF`）：

```bash
git clone --depth 1 https://github.com/sgl-project/sglang.git .sglang-src
cd .sglang-src && git fetch --depth 1 origin be59d56… && git checkout FETCH_HEAD
```

换到相近版本后跑一遍：

```bash
SGLANG_SRC=/path/to/newer/sglang python3 tools/check_refs.py
```

越界的坐标就是要重新定位的地方——按正文给出的类名/函数名搜一下即可。

## 快速开始

```bash
# 1) 源码（默认 ../.sglang-src）
# 2) 阅读器（默认 0.0.0.0:8000）
python3 viewer/serve.py 8000
```

打开 `http://localhost:8000`。左侧是按目录分组的章节，右侧面板内嵌
DSH（DeepSeek Harness Web GUI），边读边问。

面板是**普通 iframe**，只依赖一个地址：

```bash
LEARN_SGLANG_DSH_URL="http://127.0.0.1:3080/" python3 viewer/serve.py 8000
```

DSH 需要登录时，把 `dsh web` 打印的带 `?token=` 的 URL 粘进面板齿轮图标即可。
版本兼容说明见 [`docs/embedding.md`](docs/embedding.md)。

深链与纯阅读：

```text
http://localhost:8000/?doc=lessons/07-scheduler/README.md
http://localhost:8000/?panel=off&doc=lessons/09-radix-cache/README.md
```

## 图：预渲染 SVG + 动画

本课程不使用字符画。全部结构图/流程图由 `tools/diagram.py` 生成 SVG：

- `flow`：数据流时序图，圆点沿箭头移动，表示数据在组件间流动（55 张图里 24 张动画）；
- `arch`：分层/组件图（静态）；
- `tree`：树结构（Radix tree、调度队列等）。

```bash
python3 tools/diagram.py lessons/09-radix-cache/img/fig-1.spec.json \
    -o lessons/09-radix-cache/img/fig-1.svg
python3 tools/diagram.py --validate
```

规则、调色板与 spec 格式见 [`docs/diagram-style.md`](docs/diagram-style.md)。

## 界面预览

![课程首页](docs/assets/overview.png)

![章节正文与图](docs/assets/chapter.png)

## 目录

```text
learn_sglang/
├── README.md               你在这里
├── AGENTS.md               在本仓库工作的 agent 约定
├── lessons/                22 章正文（一目录一章，含 img/ 图）
│   ├── README.md           课程总目录与阅读路径
│   ├── 00..03              全局：指南 / 全景 / 亮点 / 端到端
│   ├── 04..06              服务：入口 / 参数 / 输入
│   ├── 07..11              核心：调度 / 策略 / Radix / KV 池 / runner
│   ├── 12..15              执行：attention / 采样 / 并行 / 模型
│   ├── 16..18              特性：投机 / 约束 / 多模态与 LoRA
│   └── 19..21              部署：分离式与 HiCache / 可观测 / 工程
├── notes/                  术语表、提问归纳
├── docs/                   写作规范、源码地图、图表规范、嵌入说明、评审报告
├── viewer/                 阅读器（serve.py / mcp_server.py / static）
└── tools/                  diagram.py（SVG 生成）、check_refs.py（引用校验）
```

## 校验

```bash
python3 tools/check_refs.py                 # 引用坐标 + 内部链接 + 图是否存在
python3 tools/check_refs.py --stats         # 每章行数/引用数/图数
python3 tools/diagram.py --validate         # 所有 SVG 能否解析、哪些含动画
```

## 注意

- 右侧面板嵌入的是本机 DSH，它能执行命令；不要把阅读器暴露到不可信网络。
- 课程只读源码副本，不修改它；做实验请另建 venv（`pip install -e python/` 很重）。
- `docs/` 里的引用路径相对源码根，不是本仓库。
