# 第 4 章：服务与入口层

第 3 章把一条请求从 `POST` 追到 `[DONE]`，但刻意绕开了两端：请求怎么变成
HTTP 服务、响应怎么变回 HTTP 报文。这一章补上这两端。

具体要回答五个问题。第一，你敲下 `sglang serve` 之后，主进程里到底创建了
什么：几个进程、一个 FastAPI app、哪些中间件、什么顺序。第二，OpenAI 兼容层
是怎么把 `messages` 变成一个 `GenerateReqInput` 的——字段级映射，不是
"适配一下"。第三，出错的时候谁负责变成 HTTP 状态码，body 长什么样，流式
路径又怎么在已经发了 200 之后报错。第四，`Engine` 与 HTTP server 到底谁
持有谁，多引擎（DP、Rust router）时 HTTP 层怎么选后端。第五，除了 OpenAI
协议，这个进程还挂了哪些入口。

为什么单独一章？因为这一层是**唯一被外部依赖的契约层**：调度器可以重构、sampler
可以换 kernel，但只要 SSE 帧格式、错误 body、`finish_reason` 的取值变了，线上所有
OpenAI SDK 客户端都会挂。读这一层的正确姿势不是"看它怎么转发"，而是"看它替上游
承担了哪些兼容性义务"。

与其它章的分工：请求在进程之间的旅程是 [第 3 章](../03-request-lifecycle/README.md)；
进程为什么要拆成三段是 [第 2 章](../02-architecture-highlights/README.md)；
`ServerArgs` + `arg_groups/fields/` 的参数体系是 [第 5 章](../05-server-args/README.md)；分词与
模板渲染的细节是 [第 6 章](../06-input-processing/README.md)。本章只讲
"服务进程"这一层。

## 本课定位

### 你将学会

- 复述 `sglang serve` → `launch_server.py` → `http_server.launch_server` →
  `Engine._launch_subprocesses` → `_setup_and_run_http_server` → `uvicorn.Server`
  这条启动链，并说出每一步的产物。
- 说清 `app` 这个 FastAPI 对象上有哪些中间件、按什么顺序包、哪些路由是
  `include_router` 挂进来的。
- 把 `ChatCompletionRequest` 的常用字段逐个映射到 `GenerateReqInput` /
  `SamplingParams` 的字段上，并指出哪些字段被服务端改写。
- 解释流式路径为什么"先取第一帧再返回 200"，以及 `[DONE]`、`finish_reason`、
  usage 帧分别在哪个函数里产生。
- 给出异常 → HTTP 状态码 → error body 的映射表，并说清流式请求在 200 之后
  报错的两种处理方式。
- 说清 `Engine`、`TokenizerManager`、HTTP server 三者的持有关系，以及
  DP / Rust router 模式下 HTTP 层的位置变化。
- 说出这个进程里还挂着哪几套非 OpenAI 协议，以及它们的目录。

### 前置知识

- [第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)：本章默认你
  知道 `GenerateReqInput` 之后发生了什么。
- [第 2 章 架构亮点](../02-architecture-highlights/README.md)：三段式运行时。
- 写过 HTTP 服务即可；不需要用过 FastAPI。下面这张"Web 层最小词表"够用。

**Web 层最小词表**（本章全部 Web 词一次给完）：

| 词 | 一句人话 | 在本章代码里的样子 |
|---|---|---|
| ASGI | Python 的"异步 Web 应用接口"，就是一个 `async def app(scope, receive, send)` 函数；uvicorn 按这个协议调你的 app | `_ApiKeyASGIMiddleware.__call__` |
| uvicorn | 跑 ASGI 的服务器：监听端口、收 TCP、解析 HTTP、调 app | `uvicorn.Server(config).run(...)` |
| FastAPI app | 一张"路径 + 方法 → 处理函数"的路由表，加一堆钩子；它本身不是服务器 | `app = FastAPI(...)` |
| pydantic 模型 | 用类型标注声明请求体，解析时自动校验；不合法就抛 `RequestValidationError` | `ChatCompletionRequest` |
| 中间件 | 包在路由外面的 ASGI 层：请求进入函数**之前**依次经过，响应回来时倒序再经过 | `add_api_key_middleware(app, ...)` |
| 依赖（dependency） | 路由函数签名里的"前置小函数"，由 FastAPI 在调处理函数前执行 | `Depends(validate_json_request)` |
| lifespan | uvicorn 启动时进入、关闭时退出的异步上下文；放"必须建一次"的对象 | `@asynccontextmanager async def lifespan(...)` |
| SSE | `text/event-stream`：一个长连接上不断写 `data: <json>` + 空行；不是 WebSocket | `media_type="text/event-stream"` |

### 本章不深入

| 内容 | 去哪一章 |
|---|---|
| `ServerArgs` 每个参数的含义与解析 | [第 5 章 配置系统](../05-server-args/README.md) |
| chat template 渲染、多模态 processor | [第 6 章 输入处理](../06-input-processing/README.md) |
| 工具调用与结构化输出的解析 | [第 16 章 约束解码](../16-constrained-decoding/README.md) |
| `sgl-router` 的路由算法与 P/D 桶 | [第 13 章 分布式并行](../13-distributed/README.md) |
| 指标中间件采集了什么 | 第 19 章 可观测性与性能 |
| gRPC proto 与 Rust server 的实现 | `proto/sglang/api/`、`python/sglang/srt/rust_server/`（只点名） |

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码落点 |
|---|---|---|---|
| 入口脚本 | `launch_server` | 命令行 → 选后端（HTTP / Ray / encoder / gRPC）再启动 | `python/sglang/launch_server.py:18` |
| FastAPI 应用 | `app` | 模块级单例，路由和中间件都挂在它上面 | `python/sglang/srt/entrypoints/http_server.py:485` |
| 生命周期钩子 | lifespan | uvicorn 启动时建 serving 对象、起 warmup 线程 | `python/sglang/srt/entrypoints/http_server.py:314` |
| serving 对象 | `OpenAIServingChat` 等 | 协议层"服务对象"，持有 `TokenizerManager` 引用 | `python/sglang/srt/entrypoints/openai/serving_chat.py:395` |
| 协议模型 | `ChatCompletionRequest` | pydantic 模型，OpenAI 字段的唯一真相 | `python/sglang/srt/entrypoints/openai/protocol.py:976` |
| 错误体 | `ErrorResponse` | `{object,message,type,param,code}` 五字段 | `python/sglang/srt/entrypoints/openai/protocol.py:141-146` |
| 服务对象句柄 | `app.state` | 每个 app 一份运行期对象，不放模块全局变量 | `python/sglang/srt/entrypoints/http_server.py:344` |
| 中间件 | middleware | 包在路由外面的 ASGI 层：鉴权、CORS、指标 | `python/sglang/srt/utils/auth.py:199` |
| 鉴权级别 | `AuthLevel` | `NORMAL` / `ADMIN_OPTIONAL` / `ADMIN_FORCE` | `python/sglang/srt/utils/auth.py:40` |
| 结束原因 | `finish_reason` | 内部 `FINISH_*` 对象 → `{"type": ...}` → OpenAI 枚举 | `python/sglang/srt/managers/req_types.py:505` |
| 多引擎 | DP controller / Rust router | 前者按 `routed_dp_rank` 选 rank，后者是独立 Rust 服务 | `python/sglang/srt/entrypoints/engine.py:909` |

## 一、模块总览：`http_server.py` 启动了什么

### 1.1 分层结构

图 4-1 是这一层的结构图：从上到下是命令行 → **主进程 import 时就建好的 app 与它的中间件
栈** → 主进程的启动与 serve → 它 spawn 出去的子进程。注意 app 早于子进程存在（不是"子
进程之后才建 app"），这一点 1.2 的调用顺序会再确认一次；route class 的替换见 1.3。

![图 4-1 HTTP 入口层的分层结构](img/fig-1-arch.svg)

图 4-1 从 `sglang serve` 到路由函数：中间件栈**包住全部路由**，lifespan 只是给
`app.state` 挂对象（路由清单在 1.5，route class 见 1.3）。

### 1.2 启动链

第一步是选后端。`run_server` 只做分派，不做初始化：

`python/sglang/launch_server.py:17-52`

```python
def run_server(server_args):
    """Start the server server_args selects: encoder (HTTP or gRPC), Ray, or HTTP."""
    # `prepare_server_args` returns raw input. Resolve it before any server
    # starts, so that its checks, among them that `--grpc-mode` requires
    # `--encoder-only`, run first.
    server_args.resolve_once()
    cfg = resolving_view(server_args)

    if cfg.encoder_only:
        # …（encoder 分支：gRPC 走 serve_grpc_encoder，HTTP 走 encoder.http_server）
    elif cfg.use_ray:
        # …（Ray 分支：import 检查 sglang[ray]，再调 srt.ray.http_server.launch_server）
        launch_server(server_args)
    else:
        # Default mode: HTTP mode.
        from sglang.srt.entrypoints.http_server import launch_server

        launch_server(server_args)
```

四个后端（encoder+gRPC、encoder+HTTP、Ray、默认 HTTP）各有自己的
`launch_server`，共享同一份 `ServerArgs`。默认路径下面是：

`python/sglang/srt/entrypoints/http_server.py:3270-3311`

```python
def launch_server(
    server_args: ServerArgs,
    init_tokenizer_manager_func: Callable = init_tokenizer_manager,
    run_scheduler_process_func: Callable = run_scheduler_process,
    run_detokenizer_process_func: Callable = run_detokenizer_process,
    execute_warmup_func: Callable = _execute_server_warmup,
    launch_callback: Optional[Callable[[], None]] = None,
):
    """
    Launch SRT (SGLang Runtime) Server.

    The SRT server consists of an HTTP server and an SRT engine.

    - HTTP server: A FastAPI server that routes requests to the engine.
    - The engine consists of three components:
        1. TokenizerManager: Tokenizes the requests and sends them to the scheduler.
        2. Scheduler (subprocess): Receives requests from the Tokenizer Manager, schedules batches, forwards them, and sends the output tokens to the Detokenizer Manager.
        3. DetokenizerManager (subprocess): Detokenizes the output tokens and sends the result back to the Tokenizer Manager.

    Note:
    1. The HTTP server, Engine, and TokenizerManager all run in the main process.
    2. Inter-process communication is done through IPC (each process uses a different port) via the ZMQ library.
    """
    reserved_socket = _reserve_http_socket(server_args)
    # …
```

这段 docstring 是整章最重要的一句话：**HTTP server、Engine、TokenizerManager
都在主进程**。所以"HTTP 层调引擎"在同一台机器上是函数调用，不是 RPC。

`_reserve_http_socket`（`python/sglang/srt/entrypoints/http_server.py:2977-3007`）在加载模型**之前**就把
`host:port` 绑好，让端口冲突在启动第一秒暴露，而不是等 GPU 进程都起来、KV 池都分完
才报错。绑定失败只记一条 warning（`_reserve_http_socket` 的 `OSError` 分支，
`python/sglang/srt/entrypoints/http_server.py:3000-3007`），真正的 bind 仍由 uvicorn 做——因为端口
可能在加载模型那几分钟里被释放出来。

接着 `Engine._launch_subprocesses`（`python/sglang/srt/entrypoints/engine.py:1178`）拉进程，返回
`(tokenizer_manager, template_manager, port_args, scheduler_init_result, watchdog, …)`；
然后 `_setup_and_run_http_server`（`python/sglang/srt/entrypoints/http_server.py:3030` 起）把它塞进全局状态并跑 uvicorn。

图 4-2 是这段启动的时序，包含"什么时候才算真的可以接请求"。

![图 4-2 服务启动到第一个请求可以进来](img/fig-2-startup.svg)

图 4-2 启动时序：子进程先起来并回报 `scheduler_info`，uvicorn 才开始 serve；
lifespan 在真正 listen 之前执行完。

两个顺序细节值得单独记：

1. `set_global_state(...)`（`python/sglang/srt/entrypoints/http_server.py:3046`）发生在 uvicorn 之前：路由函数
   通过 `_global_state.tokenizer_manager` 拿引擎，晚设置就会拿到 `None`。
2. lifespan 在 **uvicorn 开始 listen 之前**执行：`uvicorn.Server.startup()` 先
   `lifespan.startup()` 再 `loop.create_server(...)`。所以 serving 对象一定早于
   第一个请求；但 lifespan 里起的 warmup 是**线程**，它活过 listen，所以"端口
   在听"仍不等于"模型已 warmup"——`/ready` 与 `/health` 补的是这个窗口
   （`python/sglang/srt/entrypoints/http_server.py:743-752`）。

### 1.3 `app` 对象：中间件与路由

`python/sglang/srt/entrypoints/http_server.py:485-530`

```python
app = FastAPI(
    lifespan=lifespan,
    openapi_url=None if get_bool_env_var("DISABLE_OPENAPI_DOC") else "/openapi.json",
    **fastapi_telemetry_disabled_kwargs(),
)
app.router.route_class = ORJSONRoute
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if envs.SGLANG_ENABLE_REQUEST_DECOMPRESSION.get():
    from sglang.srt.entrypoints.http_request_decompression import (
        RequestDecompressionMiddleware,
    )

    app.add_middleware(RequestDecompressionMiddleware)

# Registered at import so that tokenizer workers, which re-import this module, get it too.
add_http_request_metrics_middleware(app)

# Include routers
from sglang.srt.entrypoints.v1_loads import router as v1_loads_router

# route_class is per-router, so included routers need it set too.
v1_loads_router.route_class = ORJSONRoute
app.include_router(v1_loads_router)

# …（再 include elastic_ep router，并给它设同一个 route_class）


# Outermost, and registered at import so that tokenizer workers get it too.
add_api_key_middleware(
    app, get_keys=lambda: (get_serving().api_key, get_serving().admin_api_key)
)
```

四个可读的结论：

- **中间件栈与 route class 是两套东西**：中间件是 `add_middleware` 注册的 ASGI 层
  （api-key → CORS，按需还有反解压与指标），`ORJSONRoute` 只是替换了路由对象的
  解析实现（`python/sglang/srt/entrypoints/http_server.py:463-483`），不在中间件栈里。
  它把 `Request.json()` 换成 orjson，因为多模态 body 有几十 MB；副作用是对裸
  `NaN`/`Infinity` 更严格，会变成 400。
- 中间件的注册顺序与执行顺序相反（后注册的先执行）。所以最外层是
  `add_api_key_middleware`（注释写了 "Outermost"），鉴权在解析 body 之前。
- `include_router` 进来的两个 router（`v1_loads`、`elastic_ep`）要**单独**设
  `route_class`——FastAPI 的 route class 是 per-router 的，这是注释里那句
  "included routers need it set too" 的原因。
- 所有注册都写在**模块顶层**而不是函数里，因为 tokenizer worker 子进程会
  重新 import 这个模块自己建 app（多 tokenizer 模式）。

### 1.4 lifespan：唯一做初始化的地方

`python/sglang/srt/entrypoints/http_server.py:313-330`

```python
@asynccontextmanager
async def lifespan(fast_api_app: FastAPI):
    warmup_thread = None
    if getattr(fast_api_app, "is_single_tokenizer_mode", False):
        server_args = fast_api_app.server_args
        warmup_thread_kwargs = fast_api_app.warmup_thread_kwargs
        thread_label = "Tokenizer"
    else:
        # Initialize multi-tokenizer support for worker processes
        server_args = await init_multi_tokenizer()
        _set_uvicorn_worker_stop_hook(_global_state.tokenizer_manager)
        worker_id = os.getpid()
        warmup_thread_kwargs = _multi_tokenizer_warmup_kwargs(server_args, worker_id)
        thread_label = f"MultiTokenizer-{worker_id}"
```

lifespan 里有三类动作，顺序固定：

1. **可选的可观测性**：`enable_metrics` 时把 `/metrics` 挂到 app 上（函数名 `add_prometheus_middleware`
   其实是 append 一个 Mount，`python/sglang/srt/entrypoints/server_utils.py:59-69`）；`enable_trace` 时初始化 tracing
   （`python/sglang/srt/entrypoints/http_server.py:332-350`）。
2. **建 serving 对象**：`app.state.openai_serving_chat` 等 10 个对象
   （`python/sglang/srt/entrypoints/http_server.py:344-378`），然后 `ollama_serving`、`anthropic_serving`、
   `systemone_serving`（`380-395`），最后 `openai_serving_responses`
   （`412-420`，失败只记一条 WARNING，因为它是可选端点）。
3. **起 warmup 线程**并 `yield`（`python/sglang/srt/entrypoints/http_server.py:440-448`）。warmup 在**线程**里
   跑而不是在 lifespan 里 await，所以"服务已就绪"先于"warmup 完成"——
   这也是 `/health` 与 `/ready` 要分开的原因之一。

`finally` 里关工具服务器、join warmup 线程（`python/sglang/srt/entrypoints/http_server.py:451-456`）。

**为什么有两套状态**（`_global_state` 与 `app.state`）？这是读代码时最容易绕晕的一处：

| | `_global_state` | `app.state` |
|---|---|---|
| 谁写 | `_setup_and_run_http_server`（`python/sglang/srt/entrypoints/http_server.py:3046`）在 uvicorn 前写一次 | `lifespan` 里逐个赋值 |
| 作用域 | **进程级**模块全局量；多 tokenizer worker 时每个进程各一份，不跨进程共享 | 挂在 app 对象上 |
| 谁读 | 路由**函数体**里的 `_global_state.tokenizer_manager`（不依赖注入，因为同一个 app 可能被多进程复用） | 路由通过 `request.app.state.openai_serving_chat` 拿 serving 对象 |
| 为什么非得这么分 | `tokenizer_manager` 在 app 之外创建（它来自引擎启动），lifespan 只是拿到它 | serving 对象依赖 `tokenizer_manager`，所以只能在 lifespan 里建；而它又必须 per-app（worker 各建各的 app） |

一句话记法：**引擎是进程级的（`_global_state`），服务对象是 app 级的（`app.state`）**。

### 1.5 路由清单

这个文件注册了 80 多个路由。**只关心 chat 的话先读这 5 条**：`/v1/chat/completions`
（兼容面）→ `/generate`（native 面，同一件事的另一套协议）→ `/v1/responses`（另一套
兼容面）→ `/health` 与 `/ready`（探针）→ `/flush_cache`（控制面）。其余按用途列在
下面，**这张表用来查，不用记**：

| 分组 | 面 | 路由 | 处理位置 |
|---|---|---|---|
| 健康 | 控制 | `GET /health`、`/health_generate`、`/ready`、`/ping` | `python/sglang/srt/entrypoints/http_server.py:743-752`、`2211` |
| 信息 | 控制 | `GET /get_model_info`、`/model_info`、`/get_server_info`、`/server_info` | `python/sglang/srt/entrypoints/http_server.py:831-884` |
| 原生生成 | native | `POST/PUT /generate` | `python/sglang/srt/entrypoints/http_server.py:948` |
| 原生向量 | native | `POST/PUT /encode`、`/classify` | `python/sglang/srt/entrypoints/http_server.py:1032`、`1045` |
| OpenAI 兼容 | 兼容 | `/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/classify`、`/v1/tokenize`、`/v1/detokenize`、`/v1/models`、`/v1/score`、`/v1/rerank`、`/v1/decisions` | `python/sglang/srt/entrypoints/http_server.py:1879-2122` |
| OpenAI Responses | 兼容 | `POST /v1/responses`、`GET /v1/responses/{id}`、`POST /v1/responses/{id}/cancel` | `python/sglang/srt/entrypoints/http_server.py:2087-2114` |
| OpenAI 音频/实时 | 兼容 | `POST /v1/audio/transcriptions`、`WS /v1/realtime` | `python/sglang/srt/entrypoints/http_server.py:1963`、`2003` |
| Anthropic | 兼容 | `POST /v1/messages`、`/v1/messages/count_tokens` | `python/sglang/srt/entrypoints/http_server.py:2181`、`2191` |
| Ollama | 兼容 | `/api/chat`、`/api/generate`、`/api/tags`、`/api/show`（路径可用环境变量覆盖） | `python/sglang/srt/entrypoints/http_server.py:2152-2178` |
| 其它 | 兼容 | `POST /v1/systemone`、`POST /invocations`（SageMaker）、`GET /v1/loads`（router/DP 用，属 `v1_loads` router） | `python/sglang/srt/entrypoints/http_server.py:2202`、`2237`；`python/sglang/srt/entrypoints/v1_loads.py:96` |
| 会话/控制 | 控制 | `/flush_cache`、`/abort_request`、`/open_session`、`/close_session`、`/pause_generation`、`/continue_generation`、`/configure_logging` | `python/sglang/srt/entrypoints/http_server.py:1064-1874` |
| 权重热更新 | 控制 | `/update_weights_from_disk`、`/update_weights_from_tensor`、`/update_weights_from_distributed`、`/update_weights_from_ipc`、`/init_weights_update_group` 等 | `python/sglang/srt/entrypoints/http_server.py:1328-1560` |
| 缓存/分层存储 | 控制 | `/hicache/storage-backend`（PUT/DELETE/GET）、`/add_external_corpus`、`/list_external_corpora`、`/unified-cache/external-linker` | `python/sglang/srt/entrypoints/http_server.py:1081-1250` |
| 性能工具 | 控制 | `/start_profile`、`/stop_profile`、`/set_trace_level`、`/freeze_gc`、`/start_expert_distribution_record` | `python/sglang/srt/entrypoints/http_server.py:1256-1326` |

命名规律：**没有 `/v1` 前缀 + 改运行状态的 = 控制面**（`/generate` 例外，它是 native
推理面）；**`/v1/*` 是兼容面**（OpenAI / Anthropic / Responses）。根路径 `/` 返回
`"SGLang is running"`（`python/sglang/srt/entrypoints/http_server.py:2134-2148`）。

## 二、协议模型：字段从哪来到哪去

### 2.1 `ChatCompletionRequest` 与它的 SGLang 扩展

`ChatCompletionRequest`（`openai/protocol.py:976`）按官方 OpenAI 文档的字段顺序
排列（注释里就写了这句），然后追加一批 `return_*` 扩展。常用的：

| OpenAI 字段 | 类型 | 落到内部哪里 |
|---|---|---|
| `messages` | `List[ChatCompletionMessageParam]` | 经 chat template 渲染成 prompt 字符串或 token |
| `model` | `str` | 只用于 LoRA 选择（`base:adapter` 语法）与回包回显，不参与路由 |
| `stream` | `bool` | `GenerateReqInput.stream` → `Req.stream` |
| `max_tokens` / `max_completion_tokens` | `Optional[int]` | `SamplingParams.max_new_tokens`（前者已标 deprecated） |
| `temperature` / `top_p` / `top_k` / `min_p` | `float` | `SamplingParams` 同名字段 |
| `frequency_penalty` / `presence_penalty` | `float` | `SamplingParams` 同名 |
| `stop` | `str` 或 `List[str]` | `SamplingParams.stop` → `normalize()` 后变 `stop_strs` |
| `logprobs` / `top_logprobs` | `bool` / `int` | `GenerateReqInput.return_logprob` / `top_logprobs_num` |
| `n` / `seed` / `logit_bias` | `int` / `int` / `Dict[str,float]` | `SamplingParams.n` / `.sampling_seed` / `.logit_bias` |
| `tools` / `tool_choice` | 结构化工具 | 既进模板，也进 tool-call 解析器（第 16 章） |
| `response_format` | `ResponseFormat` | 约束解码的 grammar / structural tag |
| `stream_options.include_usage` | `bool` | 是否在流末尾多发一个 usage-only 帧 |
| `return_hidden_states` / `return_routed_experts` / `return_token_ids` 等 | SGLang 扩展 | 直通 `GenerateReqInput` 同名字段 |

一个容易误解的点：`model` 字段**不用于选模型**。SGLang 一个进程只服务一个
模型（或它的若干 LoRA），`model` 只用来解析 LoRA 后缀并原样回显到响应里
（`python/sglang/srt/entrypoints/openai/serving_chat.py:1308` 的 `_resolve_lora_path(request.model, request.lora_path)`）。
所以传一个不存在的模型名不会 404，只会得到默认模型 + 回显你的字符串。字段到采样
参数的合并规则是"user value > model generation_config > OpenAI defaults"。

`python/sglang/srt/entrypoints/openai/protocol.py:1316-1355`

```python
        def get_param(param_name: str):
            value = getattr(self, param_name)
            if value is None:
                return model_generation_config.get(
                    param_name, self._DEFAULT_SAMPLING_PARAMS[param_name]
                )
            return value

        # …（spaces_between_special_tokens 的推导略）

        sampling_params = {
            "temperature": get_param("temperature"),
            "max_new_tokens": self.effective_max_tokens,
            "min_new_tokens": self.min_tokens,
            "stop": stop,
            "stop_token_ids": self.stop_token_ids,
            "stop_regex": self.stop_regex,
            "top_p": get_param("top_p"),
            "top_k": get_param("top_k"),
            "min_p": get_param("min_p"),
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "repetition_penalty": get_param("repetition_penalty"),
            "n": self.n,
            "ignore_eos": self.ignore_eos,
            "logit_bias": self.logit_bias,
            "custom_params": self.custom_params,
            "sampling_seed": self.seed,
            "spaces_between_special_tokens": spaces_between_special_tokens,
            "watermark": self.watermark,
        }
```

注意它返回的是**字典**而不是 `SamplingParams` 对象——对象化发生在
`TokenizerManager._tokenize_one_request`（第 3 章第 3 步）。这一层只负责
"哪个值优先"。

### 2.2 回包模型

三个类覆盖全部回包：`ChatCompletionResponse`（`python/sglang/srt/entrypoints/openai/protocol.py:1478`，
`object="chat.completion"`）、`ChatCompletionStreamResponse`（`python/sglang/srt/entrypoints/openai/protocol.py:1543`，
`object="chat.completion.chunk"`）、以及共用的 `UsageInfo`（`python/sglang/srt/entrypoints/openai/protocol.py:256`）。

`finish_reason` 的取值是一个 `Literal`，共 7 个：`stop`、`length`、`tool_calls`、
`content_filter`、`function_call`、`abort`、`server_interrupted`
（`python/sglang/srt/entrypoints/openai/protocol.py:1449-1459`）。内部枚举的映射**不在协议层**，
而在调度器侧的结束原因对象里就做好了：

`python/sglang/srt/managers/req_types.py:546-573`

```python
class FINISH_LENGTH(BaseFinishReason):
    # …（__init__ 存 length 与 ignored_stop_position）

    def to_json(self):
        position = self.ignored_stop_position
        return {
            "type": "length",  # to match OpenAI API's return value
            "length": self.length,
            "ignored_stop": None if position is None else {"position": position},
        }


class FINISH_ABORT(BaseFinishReason):
    # …（__init__ 存 message / status_code / err_type）

    def to_json(self):
        return {
            "type": "abort",
            "message": self.message,
            "status_code": self.status_code,
            "err_type": self.err_type,
            # …（字段略）
        }
```

注释 "to match OpenAI API's return value" 就是设计意图：**兼容性在最底层
一次性解决，上层不再做映射**。所以 `python/sglang/srt/entrypoints/openai/chat_encoding_adapters.py:151-152` 的
`finish_reason` 实现是恒等函数——它存在只是为了给其它 wire（Kimi 等）留替换点。

`status_code` 字段是 SGLang 的扩展：同样是 `type == "abort"`，"服务端超时/校验
失败"带 `status_code`，"客户端断开"不带。HTTP 层据此决定是发一个错误帧还是
静默收尾（第 3 章 5.1）。

这个 dict 的旅程：`Req.finished_reason.to_json()` → `BatchTokenIDOutput.finished_reasons[i]`
→（detokenizer 原样搬）`BatchStrOutput` → `meta_info["finish_reason"]` →
`_build_chat_response`（`python/sglang/srt/entrypoints/openai/serving_chat.py:3112-3120`）直接塞进
`choices[].finish_reason`。中间三层都不改这个值。

## 三、主流程：一次 chat 请求在服务层内部

图 4-3 是这一层的分叉图。

![图 4-3 流式与非流式在服务层的分叉点](img/fig-3-branch.svg)

图 4-3 分叉只有一个判断点（`request.stream`），但两条路对"何时已经发出 200"
的假设不同，这决定了错误处理的写法。

### 3.1 路由与入参校验

`/v1/chat/completions` 的处理器只有 4 行（`python/sglang/srt/entrypoints/http_server.py:1889-1898`，第 3 章
引过），真正的工作是三个依赖：`validate_json_request` 检查 content-type，
pydantic 用 `ChatCompletionRequest` 解析 body，然后交给
`app.state.openai_serving_chat.handle_request`。

`validate_json_request`（`python/sglang/srt/entrypoints/http_server.py:724-742`）只做一件事：把 `content-type`
不是 `application/json` 的请求转成 `RequestValidationError`。注意它抛的是
`RequestValidationError` 而不是 `HTTPException`——为了让客户端看到和"字段不合法"一样的
400 body 而不是 415（415 在各类 SDK 里处理不一，统一成 400 更安全）。

### 3.2 派发与转换

`serving_base.handle_request`（`python/sglang/srt/entrypoints/openai/serving_base.py:80`）做三件事：`_validate_request`
（组合规则，比如 `stream` 与 `return_prompt_token_ids` 不能同开）、
`_convert_to_internal_request`（在**线程池**里跑，因为 jinja 渲染会阻塞事件
循环）、按 `request.stream` 分叉。第 3 章引过这段代码，这里只强调两点：

1. 转换是**同步函数**，用 `loop.run_in_executor(None, ...)` 丢到默认线程池。
   默认线程池的线程数有限（`min(32, cpu+4)`），所以高并发下的长 prompt 渲染
   会成为瓶颈——这是 `--tokenizer-worker-num > 1` 存在的原因之一。
2. `_convert_to_internal_request` 里对 `return_*` 与 `stream` 的非法组合是
   **在这里**拒绝的，报 `ValueError`，由 `handle_request` 的 `except` 转成
   400（`python/sglang/srt/entrypoints/openai/serving_base.py:119-121`）。它不在 pydantic 层，因为组合规则依赖
   serving 对象的配置（比如是否 multimodal）。

### 3.3 流式：先取第一帧，再返回 200

这是整章最值得抄下来的一段：

`python/sglang/srt/entrypoints/openai/serving_chat.py:2427-2458`

```python
    async def _handle_streaming_request(
        self,
        adapted_request: GenerateReqInput,
        request: ChatCompletionRequest,
        raw_request: Request,
    ) -> StreamingResponse | ErrorResponse:
        """Handle streaming chat completion request"""
        wire_response = self.chat_wire.new_response(request, created=int(time.time()))
        generator = self._generate_chat_stream(
            adapted_request, request, raw_request, wire=wire_response
        )

        # Kick-start the generator to trigger validation before HTTP 200 is sent.
        # If validation fails (e.g., context length exceeded), we can still return
        # a proper HTTP 400 error response instead of streaming it as SSE payload.
        try:
            first_chunk = await generator.__anext__()
        except ValueError as e:
            return self.create_error_response(str(e))

        async def prepend_first_chunk():
            try:
                yield first_chunk
                async for chunk in generator:
                    yield chunk
            finally:
                await generator.aclose()

        return _ClosingStreamingResponse(
            prepend_first_chunk(),
            media_type="text/event-stream",
            # The first chunk is out, so the wire has seen the first engine event.
            headers=wire_response.headers() or None,
            background=self.tokenizer_manager.create_abort_task(adapted_request),
        )
```

为什么要先 `__anext__()` 一帧？因为 HTTP 状态码只能在**响应头**里给一次。
一旦返回了 `StreamingResponse`，后面发生的错误（上下文超长、grammar 编译失败）
就只能塞进 SSE 帧里，很多 SDK 会把它当正文。先手动推进一帧，就把"第一步会
不会失败"移到了状态码还没定的时刻。副作用是首帧被缓存在内存里
（`prepend_first_chunk`），以及必须用 `_ClosingStreamingResponse` 保证
生成器被 `aclose()`——否则请求泄漏。

响应结束时挂的 background task 就是第 3 章的 `create_abort_task`：SSE 写完 2 秒后若 rid 还在就中止。

### 3.4 帧是怎么组装的

`_generate_chat_stream`（`python/sglang/srt/entrypoints/openai/serving_chat.py:2463`）是一个 async generator，
按顺序产出五类帧：

1. **role 首帧**：`role="assistant"`、`content=""`，在 `is_firsts[index]` 为真时
   发（`python/sglang/srt/entrypoints/openai/serving_chat.py:2655-2672`）。OpenAI 官方 SDK 靠它初始化 delta 累积器。
2. **内容帧**：每个引擎 chunk 一帧，`delta.content` 或 `delta.reasoning_content`。
3. **finish 帧**：`end_frames(...)`（`python/sglang/srt/entrypoints/openai/serving_chat.py:2507`）给每个 choice 发一帧
   带 `finish_reason` 的空 delta；有 tool call 且自然结束时改写成 `tool_calls`（同文件 `2519-2526`）。
4. **usage 帧**：只有 `stream_options.include_usage`（或服务端开了
   `--stream-response-default-include-usage`）才有，`choices=[]`、只带 `usage`（`python/sglang/srt/entrypoints/openai/serving_chat.py:2853-2861`）。
5. **`[DONE]`**：无条件在生成器末尾发一次（`python/sglang/srt/entrypoints/openai/serving_chat.py:2883`）。

出错时有两条截然不同的路（`python/sglang/srt/entrypoints/openai/serving_chat.py:2862-2880`）：

```python
        except Exception as e:
            if not stream_started or not (
                wire.errors_end_choices or isinstance(e, ValueError)
            ):
                raise
            if wire.errors_end_choices:
                logger.warning(
                    "Stream failed mid-response, ending its open choices: %s",
                    e,
                    exc_info=not isinstance(e, ValueError),
                )
                for chunk in end_frames(close_open_choices=True):
                    yield chunk
            else:
                error = self.create_streaming_error_response(str(e))
                yield f"data: {error}\n\n"
        finally:
            # Closing generate_request runs its cleanup, which aborts the
            # request only while this request still owns its rid.
            await stream.aclose()

        yield "data: [DONE]\n\n"
```

两种风格由 wire 决定：OpenAI 风格是"发一个 error 帧然后 `[DONE]`"；另一种是
"把还开着的 choices 用 `finish_reason=abort` 关掉"。不管哪种，`finally` 里
都要 `aclose()` 上游生成器——这就是"HTTP 层放弃读取"能传导成"引擎侧中止"的
唯一通道。

### 3.5 非流式：一次取完

非流式路径短得多：`_handle_non_streaming_request`
（`python/sglang/srt/entrypoints/openai/serving_chat.py:2885`）→ `_chat_completion_response`
（`python/sglang/srt/entrypoints/openai/serving_chat.py:2904`）→ `await generate_request(...).__anext__()` 取**唯一**
一帧 → `_build_chat_response`（`python/sglang/srt/entrypoints/openai/serving_chat.py:2934`）拼
`ChatCompletionResponse`。

"唯一一帧"是第 3 章那个 `% 50 == 0` 规则的直接后果：非流式请求在引擎内部仍然
按 50 token 的间隔产出中间帧，但 TokenizerManager 的 `_stream_one_response`
只把**最后一帧**（`finished=True` 的那帧）交给调用方，前面的中间帧被丢弃
（`python/sglang/srt/managers/tokenizer_manager.py:2620-2640` 附近的非增量分支）。所以非流式不是"没有
中间输出"，而是"中间输出被上层丢了"。

`_build_chat_response` 里还有一件兼容性工作：把 `meta_info` 里的
`prompt_tokens` / `completion_tokens` / `cached_tokens` 算成 `UsageInfo`，
并在 `include_usage` 未请求时保持 `usage` 字段存在（OpenAI 非流式响应里
`usage` 是必有的）。缓存的命中量放在 `prompt_tokens_details.cached_tokens`，
只在 `--enable-cache-report` 打开时填充。

## 四、错误处理

### 4.1 四层分工

| 层 | 捕获什么 | 变成什么 |
|---|---|---|
| pydantic（路由签名） | 字段类型/必填/范围 | `RequestValidationError` → 400 |
| 全局 exception handler | `HTTPException`、`RequestValidationError` | `ErrorResponse` JSON，状态码取自异常 |
| serving 层 | 业务校验失败（长度、组合规则） | `create_error_response(...)` → `ORJSONResponse` |
| 流式生成器内部 | 中途异常 | error 帧（SSE）或关掉未完成的 choices |

全局 handler 对 `RequestValidationError` 做了一件事：**把 FastAPI 默认的 422
改成 400**，并按路径换 body 形状：

`python/sglang/srt/entrypoints/http_server.py:688-716`

```python
    exc_str = str(exc)
    # …（拼上 exc.errors() 得到 message）

    if request.url.path.startswith("/v1/responses"):
        # adapt specially, for v1/responses API only (notice the error key is different)
        nested_error = {
            "message": message,
            "type": HTTPStatus.BAD_REQUEST.phrase,
            "param": None,
            "code": HTTPStatus.BAD_REQUEST.value,
        }
        return ORJSONResponse(status_code=400, content={"error": nested_error})

    chat_error = _chat_route_error_response(
        request, message, "BadRequest", HTTPStatus.BAD_REQUEST.value
    )
    if chat_error is not None:
        return chat_error

    err = ErrorResponse(
        message=message,
        type=HTTPStatus.BAD_REQUEST.phrase,
        code=HTTPStatus.BAD_REQUEST.value,
    )

    return ORJSONResponse(
        status_code=400,
        content=err.model_dump(),
    )
```

三种 body 形状并存，是按路径分派的：`/v1/messages` 用 Anthropic 的
`{"type":"error","error":{...}}`（`python/sglang/srt/entrypoints/http_server.py:601-629`）；`/v1/responses` 用
嵌套的 `{"error":{...}}`；其余用扁平的 `ErrorResponse`。这不是冗余，是三个
官方 SDK 的解析器各不相同。

`ErrorResponse` 的构造集中在 serving 基类：

`python/sglang/srt/entrypoints/openai/serving_base.py:200-216`

```python
    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: int = 400,
        param: Optional[str] = None,
    ) -> ORJSONResponse:
        """Create an error response"""
        # TODO: remove fastapi dependency in openai and move response handling to the entrypoint
        error = ErrorResponse(
            object="error",
            message=message,
            type=err_type,
            param=param,
            code=status_code,
        )
        return ORJSONResponse(content=error.model_dump(), status_code=status_code)
```

那句 TODO 说明了这一层的定位：它本来不该知道 FastAPI，但历史上为了省一次
转换直接返回了 `ORJSONResponse`。

### 4.2 状态码映射

**先把两种"状态码"分开**，这是本期最容易混的一处：

- **HTTP 状态码**：在响应头里，一次性，只在 200 之前可改。
- **流内 `status_code`**：`finish_reason` 里的一个字段，只在已经发出 200 之后用，
  出现在 SSE 帧（或非流式的 `meta_info`）里，**不是** HTTP 状态码。

| 场景 | HTTP 状态码（响应头） | body / 帧 |
|---|---|---|
| JSON 解析失败 / 字段非法 / content-type 不对 | 400 | `ErrorResponse`（type=`Bad Request`） |
| 业务校验失败（context 超限、`n` 越界、非法组合） | 400 | `ErrorResponse`（type=`BadRequestError`） |
| 鉴权失败（`api_key` 带错/没带） | 401 | `{"error": "Unauthorized"}` |
| 需要 admin key 的端点但没配 admin key | 403 | `{"error": ADMIN_API_KEY_MISSING_MESSAGE}` |
| 服务端超时中止（流式，200 之后） | 200（已发出） | SSE 错误帧 + `finish_reason.status_code=503` |
| 服务端超时中止（非流式） | 200 | `meta_info["finish_reason"]["status_code"]=503` |
| 引擎内部异常（未捕获） | 500 | uvicorn 默认纯文本 |

注意最后一行：SGLang 没有为未捕获异常注册 500 的 handler，所以真正的
"引擎崩了"是 uvicorn 默认的纯文本 500，不是 `ErrorResponse`。子进程崩溃则由
`SubprocessWatchdog` 处理（`python/sglang/srt/utils/watchdog.py:183`）：它在 daemon 线程里
`poll()` 每个 scheduler/detokenizer 子进程，发现有异常退出的，就向主进程发
`SIGQUIT` 走统一清理，而不是留一个"端口还在听、但永远超时"的半死服务。

### 4.3 鉴权

鉴权是一个 ASGI 中间件，不是依赖注入：

`python/sglang/srt/utils/auth.py:205-244`

```python
    class _ApiKeyASGIMiddleware:
        """ASGI-native middleware to preserve client disconnect events."""

        async def __call__(self, scope, receive, send):
            if scope["type"] not in ("http", "websocket"):
                await self.app(scope, receive, send)
                return

            api_key, admin_api_key = get_keys()
            decision = decide_request_auth(
                method=scope.get("method", "GET"),
                path=scope["path"],
                authorization_header=Headers(scope=scope).get("Authorization"),
                api_key=api_key,
                admin_api_key=admin_api_key,
                auth_level=_get_auth_level_from_app_and_scope(self.fastapi_app, scope),
            )

            if decision.allowed:
                await self.app(scope, receive, send)
                return

            # …（websocket 走 close 1008，http 返回 401/403 的 error body）
```

写成 ASGI 中间件而不是 FastAPI 依赖，理由在类注释里："preserve client
disconnect events"。BaseHTTPMiddleware 会缓冲 `receive`，SSE 场景下客户端断开
的事件会丢，导致 abort 探测失效。这是一个非常具体的踩坑记录。

鉴权分三级（`python/sglang/srt/utils/auth.py:129-140`）：

| 级别 | 行为 | 典型端点 |
|---|---|---|
| `NORMAL` | 配了 `api_key` 就要求 Bearer | `/generate`、多数 `/v1/*` |
| `ADMIN_OPTIONAL` | 没配任何 key 时可匿名；配了则要 key | 一部分控制面端点 |
| `ADMIN_FORCE` | 必须 `admin_api_key`；没配就一律 403 | 权重更新、内存释放等危险操作 |

健康检查与指标是**永远豁免**的，按路径前缀匹配：`/health*`、`/liveness`、
`/ready`、`/metrics`（`python/sglang/srt/utils/auth.py:145-151`）。这样 k8s 探针和 Prometheus 抓取
不需要嵌密钥。`OPTIONS` 也一律放行（CORS 预检）。

## 五、`Engine` 与 HTTP server 的关系

### 5.1 谁持有谁

一句话：**HTTP server 与 `Engine` 都只持有 `TokenizerManager`，两者互不知道对方存在**。

- 服务模式：`http_server.launch_server` → `Engine._launch_subprocesses`（类方法）
  → 返回 `tokenizer_manager` → `set_global_state(...)` → 路由用它。
- 离线模式：`Engine(**kwargs)` → `self._launch_subprocesses(...)` → 保存在
  `self.tokenizer_manager` → `Engine.generate` 用它。

`Engine` 只在服务路径上贡献了一个**类方法**（拉进程），它自己没有被实例化。
这也解释了为什么 `Engine.generate` 的 `stream` 参数实现是
`self.loop.run_until_complete(generator.__anext__())`（第 3 章引过）——离线
调用是同步的，而 HTTP 服务里同一个 generator 是被 `async for` 消费的。

### 5.2 多引擎时谁选

三种情况，复杂度递增：

1. **单实例单引擎**（默认）：一个 HTTP server、一个 TokenizerManager、每 TP
   rank 一个 Scheduler。HTTP 层不需要"选"。
2. **DP**（`--dp-size > 1` 或 DP attention）：`Engine._launch_subprocesses` 里
   `use_dp_controller` 为真时改由 DP controller 管进程
   （`python/sglang/srt/entrypoints/engine.py:909-916`）。请求可以带 `routed_dp_rank`（body 字段）或
   `X-Data-Parallel-Rank` 头来钉住某个 rank，头的优先级更高
   （`python/sglang/srt/entrypoints/openai/serving_base.py:262-293`）；不钉则由控制器按负载选。非法值在
   TokenizerManager 侧就被拒（`python/sglang/srt/managers/tokenizer_manager.py:2311-2325`）。三个可算的例子
   （`--dp-size 4`）：body 只给 7 → `_validate_routed_dp_rank` 抛 `ValueError` → 400；body 给 7 但
   头给 `1` → 用 1，正常；body 给 0、头和 body 都不给 → 控制器按负载选。
3. **Rust router / Rust server**：`SGLANG_RUST_SERVER=1` 时
   `http_server.launch_server` 走完全不同的分支——Python HTTP server 不再启动，
   由 Rust 侧同时承担 api-server、tokenizer、detokenizer
   （`python/sglang/srt/entrypoints/http_server.py:3306-3340`）。独立部署形态的 `sgl-router/` 则是另一个
   进程，放在 N 个 SGLang 实例前面做路由与 P/D 桶。

前两种在本章点到为止；第三种的路由算法与部署形态在
[第 13 章](../13-distributed/README.md)与 `sgl-router/ARCHITECTURE.md`。

### 5.3 其它协议入口

同一个进程里还挂着四套非 OpenAI 协议，它们的共同做法是"自己的 protocol.py +
自己的 serving 类，内部转调 `OpenAIServingChat` 或 `TokenizerManager`"：

| 协议 | 目录 | 路由 | 转换方式 |
|---|---|---|---|
| Anthropic Messages | `python/sglang/srt/entrypoints/anthropic/`（`protocol.py`、`serving.py`） | `/v1/messages`、`/v1/messages/count_tokens` | 先把 Anthropic 请求转成 `ChatCompletionRequest` 再复用 chat 服务（`AnthropicServing(openai_serving_chat)`，`python/sglang/srt/entrypoints/http_server.py:386-390`） |
| OpenAI Responses | `python/sglang/srt/entrypoints/openai/serving_responses.py`、`responses_adapters.py`、`responses_tools/` | `/v1/responses` 等三个 | 独立 serving，不经过 chat |
| Ollama | `python/sglang/srt/entrypoints/ollama/`（`protocol.py`、`serving.py`、`smart_router.py`） | `/api/chat`、`/api/generate`、`/api/tags`、`/api/show` | `OllamaServing(tokenizer_manager)`，自己拼回 Ollama 的 NDJSON 帧 |
| gRPC | `proto/sglang/api/`（proto）+ Rust server 侧实现 | `--grpc-port`/`SGLANG_GRPC_PORT` | 纯 Python 路径不支持，`__post_init__` 会拒绝（`python/sglang/srt/entrypoints/http_server.py:435-437` 的注释） |

另外还有一个 SageMaker 风格的 `/invocations`（`python/sglang/srt/entrypoints/http_server.py:2237`）与
System One 的 `/v1/systemone`（`2202`），都只是薄封装。

读这些入口的顺序：先看它的 `protocol.py`（外部契约），再看 `serving.py` 里转成哪套内部
请求（决定它复用了多少逻辑），最后看它怎么把 `BatchStrOutput` 拼回自己的帧格式。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `python/sglang/launch_server.py` | 71 行 | 命令行入口，四种后端的唯一分派点 |
| `python/sglang/srt/entrypoints/http_server.py` | 3358 行 | app、中间件、80+ 路由、lifespan、uvicorn |
| `python/sglang/srt/entrypoints/engine.py` | 2193 行 | 离线 API 与 `_launch_subprocesses`（服务模式只用后者） |
| `python/sglang/srt/entrypoints/openai/protocol.py` | 2728 行 | 全部 OpenAI 请求/响应模型与字段转换 |
| `python/sglang/srt/entrypoints/openai/serving_chat.py` | 4024 行 | chat 的流式/非流式两套实现与帧组装 |
| `python/sglang/srt/entrypoints/anthropic/`、`ollama/` | 3 + 4 文件 | Anthropic Messages 与 Ollama 协议 |
| `python/sglang/srt/utils/auth.py`、`managers/req_types.py` | 250+ / — | 鉴权中间件与级别判定；结束原因对象 `FINISH_*` |

## 常见误读

1. **"HTTP server 是通过 `Engine` 对象访问引擎的"**——不是。路由直接用
   `_global_state.tokenizer_manager`（`python/sglang/srt/entrypoints/http_server.py:3046` 设置）。`Engine`
   只贡献了 `_launch_subprocesses` 这个类方法。
2. **"`model` 字段决定用哪个模型"**——不决定。一个进程只服务一个模型，
   `model` 只用于解析 LoRA 后缀与回显。
3. **"流式请求出错会返回 400"**——只有返回 `StreamingResponse` **之前**的错误能返回 400
   （`python/sglang/srt/entrypoints/openai/serving_chat.py:2442-2446` 先取一帧就为此）；之后只能进 SSE 帧。
4. **"`[DONE]` 由 OpenAI SDK 生成"**——服务端生成，位置在
   `python/sglang/srt/entrypoints/openai/serving_chat.py:2883`；`/generate` 那条路的位置不同，在
   `python/sglang/srt/entrypoints/http_server.py:1005-1012`。
5. **"鉴权是 FastAPI 的依赖"**——是 ASGI 中间件，因为依赖注入会经过
   BaseHTTPMiddleware 的 body 缓冲，破坏 SSE 的断连检测（`python/sglang/srt/utils/auth.py:206`）。
6. **"`/health` 返回 200 就说明模型能推理"**——`/health` 会真的跑一次"生成
   1 token"的健康检查请求，但它可以被跳过；真正便宜的探针是 `/ready`
   （只看 `tokenizer_manager.is_ready()`）。
7. **"多个 DP rank 需要多个 HTTP server"**——不需要。一个 HTTP server +
   DP controller，用 `routed_dp_rank` 或头做定向；多 HTTP server 是多
   `tokenizer_worker_num`，那是另一回事。

## 自测

1. `sglang serve --model-path X` 之后，`app.state.openai_serving_chat` 是在哪个
   函数里创建的？为什么不能放在模块顶层？
2. `ORJSONRoute` 换掉了什么？它带来的一个行为差异是什么？
3. 为什么端口要在加载模型之前绑定？如果绑定失败会怎样？
4. `ChatCompletionRequest.model` 参与路由吗？它影响什么？
5. 流式请求为什么要在返回 `StreamingResponse` 之前先 `__anext__()` 一次？
   这个做法付出了什么代价？
6. `finish_reason` 的 `stop`/`length` 是在哪一层映射成 OpenAI 枚举的？
   `abort` 多带了一个什么字段，用来区分哪两种情况？
7. 客户端断开时，为什么鉴权中间件不能写成 FastAPI 依赖？
8. 一个请求带 `X-Data-Parallel-Rank: 7` 但 `--dp-size 4`，会在哪里被判失败，
   返回什么？

<details>
<summary>参考答案</summary>

1. 在 `lifespan`（`python/sglang/srt/entrypoints/http_server.py:344-349`）里创建并挂到 `app.state`。不能放模块
   顶层，因为那时 `_global_state.tokenizer_manager` 还不存在——它由
   `_setup_and_run_http_server` 在 uvicorn 启动前设置，而 serving 对象依赖它。
2. 换掉了 `APIRoute`，使 `Request.json()` 用 orjson 解析（`python/sglang/srt/entrypoints/http_server.py:463-483`）。
   行为差异：对裸 `NaN`/`Infinity` 与超过 64 位的整数更严格，会返回 400 而不是
   静默解析。
3. 为了在启动第一秒就暴露端口冲突（`_reserve_http_socket`，`python/sglang/srt/entrypoints/http_server.py:2977`），
   否则要等模型加载与 KV 池分配完成后才失败。绑定失败只记一条 warning 并让
   uvicorn 自己再 bind——因为端口可能在加载期间空出来。
4. 不参与。它只用于 `_resolve_lora_path(model, lora_path)`（`python/sglang/srt/entrypoints/openai/serving_chat.py:1308`）
   解析 `base:adapter` 形式的 LoRA，以及回包时原样回显。
5. 为了在状态码未定之前发现"第一次就会失败"的错误（上下文超长、grammar 编译
   失败），从而能返回真正的 400（`python/sglang/srt/entrypoints/openai/serving_chat.py:2442-2446`）。代价是首帧被缓存
   在内存里，并且必须用 `_ClosingStreamingResponse` 显式 `aclose()` 上游生成器。
6. 在调度器的结束原因对象里就映射好了（`python/sglang/srt/managers/req_types.py:546-573`，
   注释 "to match OpenAI API's return value"）；协议层不再映射。`abort` 额外带
   `status_code`：有值表示服务端主动中止（超时/校验失败），无值表示客户端断开。
7. 因为 FastAPI 依赖运行在 `BaseHTTPMiddleware` 之内时会缓冲 `receive`，SSE
   场景下客户端断开事件会丢，导致 abort 探测失效（`python/sglang/srt/utils/auth.py:206` 的类注释）。
8. 在 `TokenizerManager._validate_routed_dp_rank`（`python/sglang/srt/managers/tokenizer_manager.py:2311-2325`）
   被判失败：`routed_dp_rank` 越界时抛 `ValueError`，由 serving 层转成 400。
   注意头与 body 都给时头优先（`python/sglang/srt/entrypoints/openai/serving_base.py:262-293`）。

</details>

## 延伸阅读

- `docs/docs/developer_guide/` 里关于 server 启动与请求流程的官方说明。
- `sgl-router/ARCHITECTURE.md`、`sgl-router/REFERENCE.md`：多实例路由与 P/D 桶。
- `proto/sglang/api/`：gRPC 契约；OpenAI 官方 Chat Completions 文档的 `finish_reason` 与
  `stream_options` 定义——本章的 `Literal` 列表照它写的。
- 相关 PR 主题：validation 错误从 422 改成 400、`_ClosingStreamingResponse` 与生成器泄漏、
  ASGI 鉴权中间件替换 FastAPI 依赖、`--tokenizer-worker-num` 多 HTTP 进程模式。
- 上一站：[第 3 章 一次请求的完整旅程](../03-request-lifecycle/README.md)；
  下一站：[第 5 章 配置系统](../05-server-args/README.md) 解释本章所有
  `ServerArgs` 字段从哪来。
