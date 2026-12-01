# 第 21 章：工程实践：测试、CI 与读 PR

读懂一个推理引擎和改对它之间，隔着一段工程流程：你要知道一个测试放在哪个目录、
它会在哪台机器、哪个 stage、被切成几分之一跑；要知道加一个开关要改几个文件、
默认值写在哪、测试怎么让 CI 真的执行它；也要知道读一个 PR 时先看哪一层 diff，
才不会在 300 行格式化噪音里迷路。

本章回答四个问题。`test/registered/` 与 `test/manual/` 的边界是什么，
`run_suite.py` 如何从一个 Python 文件里的一个函数调用推导出"这个测试需要
2 张 GPU、属于 base-b、预计 740 秒"，CI 又如何把这些测试切到不同 shard 上；
一个功能从改代码到进 main，要经过哪些文件和哪些门；拿到一个 PR，怎样按"协议 →
调度 → 层"的顺序读，怎样从测试和默认值判断风险；最后是贡献者最常踩的坑。

不读这一章，你会在三个地方卡住：写了一个测试但 CI 永远不跑它（没注册，或没有
`__main__` 入口）；本地 `pytest` 全绿但 CI 红（CI 用 `python file.py -f`
逐文件跑）；加了一个 `ServerArgs` 字段却不知道它为什么没出现在 `--help` 里。

本章与[第 5 章 配置系统](../05-server-args/README.md)的分工：第 5 章讲
`ServerArgs` 的运行时结构；本章只讲**加一个字段要改哪里、怎么测**。CI 里的
性能回归判定不在本章展开，只在第 20 章的 benchmark 基础上点名。

## 本课定位

### 你将学会

- 区分 `test/registered/`、`test/registered/unit/`、`test/registered/kernels/`
  与 `test/manual/` 的职责，并把一个新测试放到正确目录。
- 用 `register_*_ci(est_time=..., stage=..., runner_config=...)` 注册测试，并
  解释 `run_suite.py` 如何用 AST 收集、按 suite 过滤、按 LPT 切分。
- 读懂 `pr-test.yml` / `_pr-test-stage.yml` / `_pr-test-detect-changes.yml`
  的分工：谁决定跑不跑、谁决定跑哪些、谁决定切几片。
- 按"字段 → 命名空间 → `ServerArgs` → 消费点 → 测试"的路径加一个 flag。
- 按"协议层 → 调度层 → 层实现 → 测试 → 默认值"的顺序读一个 PR，并给出风险点。
- 使用 `--log-level`、`--log-requests`、`SGLANG_TORCH_PROFILER_DIR`、`/start_profile`
  等调试入口。
- 避开五个高频坑：未注册、缺 `__main__`、`test/srt/`、非字面量 `est_time`、
  在测试里改 `argparse`。

### 前置知识

- [第 3 章 请求生命周期](../03-request-lifecycle/README.md)：知道一个测试通常要
  起几个进程、监听哪些端口。
- [第 5 章 配置系统](../05-server-args/README.md)：`ServerArgs` 与
  `arg_groups/fields/` 的关系。
- 用过 `unittest` 或 `pytest`，知道 fixture 与 `setUpClass` 即可。
- 读过任意一个 `test/registered/` 下的测试文件。

### 本章不深入

- 各硬件后端（AMD/NPU/XPU/MUSA）的 runner 配置细节，只在 suite 名里点名。
- CI 的权限模型与 slash command 全表，见 `docs/docs/developer_guide/contribution_guide`。
- 性能回归的阈值与 baseline 维护，属于 perf 子套件，本章只给入口。
- Mintlify 文档站的构建细节，见 `docs/AGENTS.md`。

## 术语先行

| 术语 | 英文 | 一句话解释 | 源码中的落点 |
|---|---|---|---|
| 注册 | registration | 在测试文件模块级声明成本与目标 suite | `register_cuda_ci` |
| 套件 | suite | 一组测试的调度单位，如 `base-b-test-1-gpu-small` | `CIRegistry.effective_suite` |
| 阶段 | stage | CI 的三段门：A 预检、B 基础、C 进阶 | `stage="base-b"` |
| runner 配置 | runner_config | 目标机器规格（GPU 数、型号） | `runner_config="2-gpu-large"` |
| 分片 | shard / partition | 把一个 suite 切成 N 份并行跑 | `--auto-partition-size` |
| 预估时间 | est_time | 单文件预计秒数，用于切分与超时 | `register_*_ci(est_time=...)` |
| 收集 | collect | 扫描 `registered/**/*.py` 并 AST 解析注册调用 | `collect_tests` |
| 门禁 | gate | PR 必须带 `run-ci` 且 commit 被批准才跑 | `pr-test.yml` |
| 开发者指南 | developer guide | `docs/docs/developer_guide/` 下的贡献文档 | `contribution_guide` |
| 特性开关 | feature flag | `ServerArgs` 上的一个字段 | `arg_groups/fields/` |

## 一、`test/` 的组织

### 1.1 四个目录，四种成本

`test/README.md` 把目录职责写得很直接：

- `registered/`：CI 测试，被 `run_suite.py` 自动发现；
- `manual/`：非 CI 测试，本地调试或特殊环境用；
- `test/srt/`：**已退役**，lint 会拒绝放文件进去；
- `run_suite.py`：CI runner，递归扫描 `registered/`。

`registered/` 内部再按"要不要起 server"分层（`test/registered/README.md`）：

| 目录 | 需要什么 | 典型内容 |
|---|---|---|
| `unit/<module>/` | 纯 CPU，镜像 `srt/` 的目录结构 | `radix_cache`、`sampling_params` 的单元测试 |
| `kernels/ops/<group>/` | GPU | 算子正确性 |
| `kernels/benchmark/<group>/` | GPU | 算子基准 |
| `models/`、`4-gpu-models/`、`8-gpu-models/` | GPU | 模型推理正确性 |
| `openai_server/`、`lora/`、`spec/`、`distributed/` | GPU + server | 特性 e2e |
| `disaggregation/`、`hicache/` | 多 GPU + server | P/D 与 HiCache 的 e2e |

一个重要的约定：**目录只表达主题，成本由注册调用表达**。`test/registered/README.md`
明确说 "What a test costs, which stage gates it and which runner it needs are
declared by its `register_*_ci` call -- including hardware"。所以不要为新硬件
建一个新的顶层目录，而是加一个 `register_npu_ci(...)` 调用。

### 1.2 注册：模块级的一次函数调用

`python/sglang/test/ci/ci_register.py:41-72` 定义收集结果的形状：

```python
@dataclass
class CIRegistry:
    backend: HWBackend
    filename: str
    est_time: float
    stage: Optional[str] = None
    runner_config: Optional[str] = None
    # Legacy single-string suite; kept for nightly/stress/weekly + AMD/CPU/NPU
    # suites whose names don't follow `{stage}-test-{runner_config}` shape.
    suite: Optional[str] = None
    nightly: bool = False
    disabled: Optional[str] = None

    @property
    def effective_suite(self) -> Optional[str]:
        if self.stage is not None and self.runner_config is not None:
            return f"{self.stage}-test-{self.runner_config}"
        return self.suite
```

注册函数本身是 **no-op**（`python/sglang/test/ci/ci_register.py:87-100`）：

```python
def register_cuda_ci(
    est_time: float,
    suite: Optional[str] = None,
    nightly: bool = False,
    disabled: Optional[str] = None,
    *,
    stage: Optional[str] = None,
    runner_config: Optional[str] = None,
):
    """Marker for CUDA CI registration (parsed via AST; runtime no-op)."""
    return None
```

它返回 `None`，运行时什么都不做；`run_suite.py` 用 `ast` 解析源文件里的这个
调用，把参数读出来。这就解释了为什么参数必须是**字面量**：

```python
register_cuda_ci(est_time=740, stage="base-b", runner_config="2-gpu-large")
```

如果写成 `est_time=SOME_CONST`，AST 解析拿不到数值，分片和超时都会失准。
`python/sglang/test/ci/ci_register.py:225-383` 的 `RegistryVisitor` 就是那个只认字面量的 AST 访问器。

`740` 这类数字怎么估：本地完整跑一次该文件（如 `python3 test/registered/core/test_srt_endpoint.py`）记
wall time，乘 1.3–1.5 的余量；没有历史数据时按同目录邻近文件估。`--timeout-per-file`
默认 1200 s，超过会被杀；定时任务还会用 `partition-model.json` 里的实测中位数
覆盖源码里的 `est_time`。

### 1.3 收集：从文件到 `CIRegistry[]`

`collect_tests`（`python/sglang/test/ci/ci_register.py:467-495`）做两件事：解析每个文件、做严格性检查。

```python
def collect_tests(files: list[str], sanity_check: bool = True) -> List[CIRegistry]:
    ci_tests = []
    for file in files:
        registries, has_main_entry = ut_parse_one_file(file)
        if len(registries) == 0:
            msg = f"No CI registry found in {file}"
            if sanity_check:
                raise ValueError(msg)
            else:
                warnings.warn(msg)
                continue
        # Every file with at least one enabled registry must have an
        # executable `if __name__ == "__main__":` block; otherwise
        # `python3 file.py -f` (how run_unittest_files invokes tests)
        # silently exits and the file shows green without running.
        has_enabled = any(r.disabled is None for r in registries)
        if sanity_check and has_enabled and not has_main_entry:
            raise ValueError(
                f'{file}: missing `if __name__ == "__main__":` entry. '
                # …
            )
        ci_tests.extend(registries)
    return ci_tests
```

注意 `sanity_check` 的两条规则：没有注册调用 → 报错；有启用的注册但没有
`__main__` → 报错。第二条是因为 CI 用 `python3 file.py -f` 逐文件跑，没有
`__main__` 的 pytest 文件会**静默退出并显示绿色**。这是本章第一个坑。

### 1.4 一个真实的注册例子

`test/registered/disaggregation/test_disaggregation_basic.py:34-37`：

```python
register_cuda_ci(est_time=740, stage="base-b", runner_config="2-gpu-large")


class TestDisaggregationAccuracy(PauseResumeInPlaceMixin, PDDisaggregationServerBase):
```

它声明了三件事：预计 740 秒、属于 `base-b` 阶段、需要 `2-gpu-large` 机器。
`effective_suite` 因此是 `base-b-test-2-gpu-large`。CI 的 `--suite` 就是按这个
字符串匹配的。

### 1.5 `run_suite.py`：过滤、切分、执行

`run_a_suite`（`test/run_suite.py:355-430`）是入口：

```python
def run_a_suite(args):
    hw = HW_MAPPING[args.hw]
    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    # …
    all_tests = collect_tests(
        registered_test_files(repo_root), sanity_check=sanity_check
    )
    validate_all_suites(all_tests)
    warn_unknown_suites(hw, suites)
    ci_tests, skipped_tests = filter_tests(all_tests, hw, suites, nightly)
    # …
    if auto_partition_size:
        live_est = load_live_est(args.partition_model_file, suites, repo_root)
        # …
        ci_tests = auto_partition(
            ci_tests, auto_partition_id, auto_partition_size, live_est=live_est
        )
    # …
    return run_unittest_files(
        ci_tests,
        timeout_per_file=timeout,
        continue_on_error=args.continue_on_error,
        enable_retry=args.enable_retry,
        # …
    )
```

关键在 `auto_partition`：它按 `est_time` 从大到小，依次放进当前最空的 shard
（LPT，longest processing time first），近似最优、不保证最优；最慢 shard 有
4/3 的近似比上界，`compute_partitions.py:96-105` 正是用这个界反推每片预算。`--partition-model-file`
可以覆盖在源码里写死的 `est_time`（用历史实测时间），所以同一个 suite 在
不同机器上可以有不同的切分。

`run_suite.py` 的 CLI（`442-560`）核心是 `--hw`、`--suite`、`--auto-partition-id`、
`--auto-partition-size`、`--timeout-per-file`、`--timeout-from-est-time`、
`--continue-on-error`、`--enable-retry`。本地复现 CI 的一个 shard：

```bash
python3 test/run_suite.py --hw cuda --suite base-b-test-1-gpu-small \
    --auto-partition-id 0 --auto-partition-size 4
```

本地跑 cuda suite 需要装好 sglang 且至少具备该 suite 要求的 GPU 数；纯 CPU 的
`base-a-test-cpu` 不需要 GPU。

图 21-1 把文件、注册、收集、workflow、shard 的关系画在一起。

![图 21-1 测试套件与 CI 分层](img/fig-1-ci.svg)

图 21-1 测试套件与 CI 分层。

图 21-2 换一个视角，把"一个改动从本地到 main"的流程画成时序：flag、测试、文档
在本地补齐，PR 过门禁后才进入 suite/shard 的调度。

![图 21-2 一个功能改动从本地到 main](img/fig-2-flow.svg)

图 21-2 一个功能改动从本地到 main。

### 1.6 CI 的三层：触发、检测、执行

`.github/workflows/` 下有 130 多个文件，PR 主链路是三个：

1. **`pr-test.yml`**：触发与门禁。它在 `pull_request_target` 上触发
   （`.github/workflows/pr-test.yml:15-18`），也就是说 workflow 文件来自**基分支**，PR 改不了自己
   的门。PR 必须带 `run-ci` 标签且不是 draft，并且 commit 被批准，测试才会真正
   执行；否则所有测试跳过，只有 `pr-test-finish` 失败，PR 不能合并。
   它还有 `schedule`（每天两次全量）和 `workflow_dispatch`。
2. **`_pr-test-detect-changes.yml`**：路径过滤。用 `dorny/paths-filter` 判断
   这次改动碰了 `python/`、`test/`、`sgl_kernel/` 还是文档，决定哪些子套件需要
   跑（`.github/workflows/_pr-test-detect-changes.yml:44-90`）。`run_all_tests=true`（定时或手动）
   时跳过过滤，跑全量。
3. **`_pr-test-stage.yml`**：执行一个 suite 的一个 shard。它声明 `matrix:
   partition`，在 job 里调用 `run_suite.py`（`.github/workflows/_pr-test-stage.yml:283-290`）：

   ```yaml
             cd test
             python3 run_suite.py --hw cuda --suite ${{ inputs.self_name }} \
               --auto-partition-id ${{ matrix.partition }} \
               --auto-partition-size ${{ fromJson(inputs.partitions)[inputs.self_name].size }} \
               --partition-model-file /tmp/partition-model.json \
               ${{ inputs.scheduled && '--timeout-from-est-time' || '' }} \
               ${{ inputs.timeout_per_file && format('--timeout-per-file {0}', inputs.timeout_per_file) || '' }} \
               $CONTINUE_ON_ERROR_FLAG
   ```

   shard 数来自 `partitions[suite].size`，由 `_pr-test-check-changes.yml:163-172`
   调用 `compute_partitions.py` 算好：`ceil(coeff × Σest_time / (0.75 ×
   stage_timeout − bias))`，`coeff`/`bias` 来自历史拟合
   （`scripts/ci/utils/compute_partitions.py:181-205`）。每个 shard 用同一个
   `partition-model.json`，保证切分一致、互不重叠。每个 shard 的 metrics JSON 是
   `test/metrics-<runner_config>-partition-<n>.json`，由 `_pr-test-stage.yml:293-320`
   上传为同名 artifact；失败日志在对应 job 的 Actions 日志里。

suite 的命名是 `{stage}-test-{runner_config}`，stage 是 `base-a`/`base-b`/
`base-c`，runner_config 是 `1-gpu-small`/`2-gpu-large`/`4-gpu-h100` 这类规格。
`test/run_suite.py:36-130` 的 `PER_COMMIT_SUITES` 列出每个硬件每个 stage 包含哪些
suite；`extra-*` 是标签触发的可选套件，`nightly-*` 是定时全量。

### 1.7 为什么这样切

三个约束共同决定了这个设计：

- **GPU 是稀缺资源**。一个 8-GPU 的 e2e 测试不能和 1-GPU 的单元测试放在同一个
  runner 上；`runner_config` 把"需要什么机器"变成调度键。
- **单文件失败要能定位**。`run_unittest_files` 每个文件起独立进程、独立超时，
  一个文件挂死不会拖垮整个 shard；`--enable-retry` 只重试失败文件。
- **PR 反馈要快**。stage A（预检，几分钟）先跑，失败就 fail-fast，不浪费 B/C
  的 GPU 时间；B/C 再按 `est_time` 切分并行。

## 二、一个功能改动的典型路径

### 2.1 加一个 flag：先找命名空间

`ServerArgs` 的类注释（`python/sglang/srt/server_args.py:253-261`）就是操作指南：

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

所有输入命名空间在 `python/sglang/srt/server_args.py:521-545` 组装：

```python
_INPUT_NAMESPACES = [
    Model,
    ExecDeterministic,
    # …
    Disagg,
    Spec,
    # …
    Observability,
    Device,
    Parallel,
    Memory,
    Schedule,
    ExecFeatures,
    Mm,
    UocrDocumentConfig,
    Serving,
]

_annotations, _defaults, _namespaces = collect_input_fields(_INPUT_NAMESPACES)
ServerArgs.__annotations__ = {**_annotations, **ServerArgs.__annotations__}
```

所以加一个 flag 的最小改动是：在 `arg_groups/fields/<namespace>.py` 的对应
`msgspec.Struct` 里加一个 `A[T, help]` 字段。比如 PD 的开关在
`python/sglang/srt/arg_groups/fields/disagg.py:55-62`：

```python
    disaggregation_mode: A[
        Literal["null", "prefill", "decode"],
        'Only used for PD disaggregation. "prefill" for prefill-only server, and "decode" for decode-only server. If not specified, it is not PD disaggregated',
    ] = "null"
```

加完之后：

1. **消费点**：在代码里读 `get_disagg().disaggregation_mode` 或
   `server_args.disaggregation_mode`，不要自己再解析环境变量。
2. **校验**：需要跨字段约束时，写到对应的 `arg_groups/*_hook.py`（例如
   `cp_tp_group_sharing_hook.py`、`kv_shard_hook.py`），而不是在
   `__post_init__` 里堆 if。
3. **文档**：`docs/docs/` 下对应的 advanced_features 页面补一段；`ServerArgs`
   的 help 文本就是 `--help` 的内容，别写"TODO"。
4. **测试**：至少一个单测验证默认值/校验，一个 e2e 验证行为。

把这条路径画成"改动面地图"就是图 21-3；最小改动通常落在这 6 处：

| 层 | 文件 | 改什么 | 对应测试 |
|---|---|---|---|
| 字段 | `python/sglang/srt/arg_groups/fields/<ns>.py` | `A[T, help]` 与默认值 | `unit/**/test_*args*.py` |
| 校验 | `python/sglang/srt/arg_groups/*_hook.py` | 跨字段约束、冲突拒绝 | 同上 |
| 消费点 | 功能实现文件（如 `disaggregation/prefill.py`） | 读 `get_*()`，按开关分支 | unit + e2e |
| 单测 | `test/registered/unit/<module>/` | 默认值、校验、纯函数 | `base-a-test-cpu` |
| e2e | `test/registered/<topic>/` | 起 server 验证行为 | 对应 GPU suite |
| 文档 | `docs/docs/advanced_features/...` | 参数、限制、迁移说明 | 链接检查 |

![图 21-3 一个 flag 的改动面：从字段到测试](img/fig-3-change-surface.svg)

图 21-3 一个 flag 的改动面：从字段到测试。

### 2.2 加测试：三步

以第 19 章的 PD 为例：

1. **选目录**。要起 server、要 2 张卡 → `test/registered/disaggregation/`。
2. **写注册**。文件顶部（imports 之后、测试类之前）：
   `register_cuda_ci(est_time=740, stage="base-b", runner_config="2-gpu-large")`。
3. **写 `__main__`**。文件末尾必须是 `unittest.main()` 或
   `sys.exit(pytest.main([__file__]))`，且**之前不能改 `sys.argv`**（CI 会追加
   `-f` 做 failfast）。

一个 e2e 测试的骨架（`test/registered/disaggregation/test_disaggregation_basic.py:37-52`）：

```python
class TestDisaggregationAccuracy(PauseResumeInPlaceMixin, PDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.pause_generate_url = cls.lb_url
        cls.pause_target_urls = [cls.prefill_url, cls.decode_url]
        cls.extra_prefill_args = [*ADMIN_LAUNCH_ARGS_FOR_TEST]
        cls.extra_decode_args = [*ADMIN_LAUNCH_ARGS_FOR_TEST]
        cls.launch_all()
```

它继承 `PDDisaggregationServerBase`，后者负责起 prefill/decode/router 三个进程
并等端口就绪；测试只写业务断言。**不要在每个测试里手写 subprocess**，fixture
已经把超时、清理、日志收集做好了。

### 2.3 加文档

两个位置：

- 用户文档：`docs/docs/advanced_features/` 或 `docs/docs/basic_usage/`，按功能
  归属选；如果是一个新开关，至少更新对应页面的参数表。
- 开发者文档：`docs/docs/developer_guide/`，如果改动影响贡献流程/测试方式。

文档站用 Mintlify，本地检查：

```bash
cd docs && mint broken-links --check-anchors --check-redirects
```

### 2.4 跑 CI 前的本地检查

```bash
pip3 install pre-commit
pre-commit install
pre-commit run --all-files
```

`.pre-commit-config.yaml` 里和本章相关的 hook：`ruff`/`ruff-format`/`isort`、
`codespell`、`forbid-test-srt-path`（禁止把测试放进 `test/srt/`）、
`check-chinese-characters`（源码里禁止中文注释/字符串）、
`sort-ci-permissions`。其中 `forbid-test-srt-path` 是硬约束：老路径已经退役，
新测试放进去会被 lint 拒绝。

### 2.5 CI 上要做什么

推 PR 后：

1. 等 `check-changes` 通过（它只读基分支和 GitHub API，不跑 PR 代码）；
2. 让有权限的人打 `run-ci` 并批准 commit（`/tag-and-rerun-ci` 或 `/approve-ci`）；
3. stage A 先跑，失败即停；
4. stage B/C 按 shard 并行；失败会留下每个 shard 的日志与 metrics artifact；
5. 用 `/rerun-failed-ci` 只重跑失败项（PR 作者也可用），用
   `/rerun-test <file>::<Class>.<method>` 精确重跑单个用例（需要仓库 write 权限，
   或 `CI_PERMISSIONS.json` 里 `cooldown_interval_minutes: 0`；见 contribution_guide
   的权限表）。

PR 标题也有格式检查：`[Type] scope: title`，Type 是 `Feat/Fix/Refactor/Perf/
Doc/Test/CI/Chore/Misc`，scope 是模块名（`contribution_guide` 的 "Pull request
titles" 一节）。

## 三、如何读一个 PR

### 3.1 先看 diff 的"层"，不要从第一行读

SGLang 的改动通常跨四层，读的顺序应该是从抽象到具体：

| 层 | 典型文件 | 要回答的问题 |
|---|---|---|
| 协议/接口 | `disaggregation/base/conn.py`、`io_struct.py`、`server_args` 字段 | 新增了什么概念？谁必须实现它？ |
| 调度/生命周期 | `scheduler.py`、`prefill.py`、`decode.py`、`schedule_batch.py` | 状态机多了哪条边？失败走哪？ |
| 层实现 | `layers/`、`mem_cache/`、`models/` | 数值/内存布局变了吗？ |
| 测试与文档 | `test/registered/`、`docs/` | 覆盖了哪条路径？默认值是什么？ |

先看接口 diff，能判断这个 PR 是"加一个可选能力"还是"改一个所有后端都要跟的
契约"。前者风险低，后者要检查每个实现是否都改了。

### 3.2 再看测试：它到底在测什么

读测试时问三个问题：

1. **它起服务了吗？** 单测（`unit/`）只测一个函数；e2e 起 server，覆盖协议/
   调度/层。一个只改 `layers/` 的 PR 如果只加了 e2e，可能缺少对数值边界的覆盖。
2. **断言的是行为还是形状？** `assertGreater(metrics["score"], 0.62)` 是行为；
   `assertEqual(len(x), 3)` 是形状。两者都需要，但只有行为断言能防回归。
3. **它在 CI 里真的会跑吗？** 看注册调用的 `stage`/`runner_config` 和
   `disabled`。一个 `disabled="flaky"` 的测试不会保护这个 PR。

### 3.3 最后看默认值：开关打开后谁受影响

一个 flag 的风险不在"打开时"，而在"默认值变化时"。检查：

- 默认值是不是保持旧行为？例如 `disaggregation_decode_allocation_policy`
  默认 `early`，新策略 `prefill_complete` 是 opt-in。
- 有没有"两边必须同时设置"的约束？PD 的很多开关要求 prefill 和 decode 一致，
  代码里会在握手时校验 layout/policy，不一致就拒绝。
- 有没有"旧版本不检查"的兼容窗口？文档里明确写"Older decode workers do not
  enforce this check"，这类 PR 要确认升级顺序。
- 默认值改变时，测试是否覆盖了旧默认路径？如果没有，回滚会很痛。

### 3.4 一个读 PR 的实例

假设 PR 标题是 `[Feat] disaggregation: add kv checksum`。按层读：

1. **接口**：`base/conn.py` 的 `KVArgs` 多了一个 `kv_checksum` 相关字段？
   `should_verify_kv_checksum` 是不是新加的虚方法？
2. **调度**：`prefill.py` 的 `send_kv_chunk(last_chunk=True)` 里多了一段
   `computer.compute(...)`；`decode.py` 的 `_verify_kv_checksums` 在
   `process_prebuilt` 之前调用。失败时 `prepare_abort` + `filter_batch`。
3. **层**：`checksum.py` 用 `adler32_strided_checksum` 对 `(ptr, len, indices)`
   三元组做校验，NPU 走 `sgl_kernel_npu` 的实现。
4. **测试**：`test/registered/disaggregation/test_disaggregation_kv_checksum.py`
   是否覆盖了 mismatch？`SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB` 是不是
   只在 CI 里注入？
5. **默认值**：`--disaggregation-enable-kv-checksum` 默认 `False`，所以对现有
   部署无影响；但一旦打开，TP 宽度不同的部署会被"跳过校验"而不是报错——这是
   一个需要文档说明的边界。

这样读一遍，你能在 10 分钟内判断：改动是否影响默认路径、失败是否安全、测试是否
覆盖、升级是否需要协调。

## 四、开发者文档与调试手段

### 4.1 文档入口

`docs/docs/developer_guide/` 下与日常开发最相关的几篇：

| 文档 | 用途 |
|---|---|
| `contribution_guide` | 安装、pre-commit、单测/CI 注册、PR 标题、CI 触发命令 |
| `benchmark_and_profiling` | 四个基准工具、PyTorch Profiler、Nsight、PD profiling |
| `bench_serving` | `bench_serving` 的参数与数据集 |
| `evaluating_new_models` | 新模型的 accuracy 评测流程 |
| `development_guide_using_docker` | 容器内开发 |
| `layer_boundary` | 层边界约定 |

本快照根目录没有 `CONTRIBUTING.md`/`AGENTS.md`：代码贡献指南是
`docs/docs/developer_guide/contribution_guide`，`docs/AGENTS.md` 只是文档站
（Mintlify）的写作指南。读之前先分清这一点，可以少走弯路。

### 4.2 日志级别与请求日志

- `--log-level`（默认 `info`）：全局 logger 级别；`--log-level-http` 单独控制
  HTTP server。
- `--log-requests`：记录每个请求的 metadata/输入/输出；详细程度由
  `--log-requests-level` 决定（0 只 metadata，3 全量）。长 prompt 下日志量很大。
- `--log-requests-format json`：结构化输出，便于日志系统解析。
- `--decode-log-interval`（默认 40）：decode stats 的打印间隔；调小更实时，
  但日志量线性上升。
- `--log-schedule-decisions`：每次 prefill 调度决策的细节（pick 了谁、留下谁、
  KV 余量），排查"为什么这个请求一直不调度"时非常有用，默认关闭。

### 4.3 Profiler

- `SGLANG_TORCH_PROFILER_DIR=/tmp` 设置输出目录；
- `POST /start_profile` / `POST /stop_profile` 控制采集窗口（`http_server.py:1256`
  起）；
- `bench_offline_throughput` 支持 `--profile --profile-steps N`，在进程内直接
  采一段；
- PD 模式下 prefill 和 decode 必须**分别** profile（torch profiler 的限制），
  文档 "Profile in PD Disaggregation Mode" 有命令。

### 4.4 环境变量

SGLang 的环境变量集中在 `python/sglang/srt/environ.py`，用 `envs.XXX.get()` 读，
不要在业务代码里直接 `os.environ`。常用的：

| 变量 | 作用 |
|---|---|
| `SGLANG_IS_IN_CI` | 标记 CI 环境，部分代码路径会 fail-fast 而不是 abort |
| `SGLANG_TORCH_PROFILER_DIR` | profiler 输出目录 |
| `SGLANG_DISAGGREGATION_*` | PD 的超时/线程池/后端选择 |
| `SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB` | 测试用：按概率注入校验失败 |
| `SGLANG_JIT_LOG_LEVEL` | JIT kernel 的日志级别（默认 WARNING） |

读环境变量时优先找 `envs` 里的定义，而不是搜 `os.environ` 的散落用法——前者有
类型和默认值，后者没有。

## 五、边界与常见坑

### 5.1 测试没注册 / 没有 `__main__`

CI 只扫描 `test/registered/**/*.py`，且要求模块级 `register_*_ci(...)` 和可执行
的 `__main__`。漏了任何一个，`collect_tests` 会直接报错（开了 sanity check）
或静默跳过。**表现**：本地 `pytest` 绿，CI 里根本看不到这个文件。

### 5.2 把测试放进 `test/srt/`

这个目录已退役，`pre-commit` 的 `forbid-test-srt-path` 会拒绝。正确位置是
`test/registered/<topic>/`（CI）或 `test/manual/<topic>/`（本地）。

### 5.3 `est_time` 写成非字面量

`RegistryVisitor` 用 AST 读参数，只认字面量。`est_time=BASE + 40` 会让解析失败
或拿到错误的数，进而让 LPT 分片失衡、超时不准。**表现**：某个 shard 总是超时，
但本地跑很快。

### 5.4 在测试里改 `sys.argv` / 加 `argparse`

CI 用 `python3 file.py -f` 跑，`-f` 是 failfast。测试文件如果在 `__main__` 之前
解析自己的参数，会把 `-f` 当未知参数，直接退出。文件末尾只留
`unittest.main()` 或 `sys.exit(pytest.main([__file__]))`。

### 5.5 默认值改了就提交

最常见的回滚原因：新 flag 默认打开、或旧字段默认值被改。CI 的测试大多只覆盖
"新行为"，默认路径没测，线上才炸。提交前问自己：这个默认值对**没读 PR 的人**
意味着什么？如果答案是"行为变了"，就要在 PR 描述和文档里显著标注。

### 5.6 只加 e2e，不加单测

e2e 起 server、加载模型，跑一次几分钟；单测毫秒级。一个纯函数（例如分片索引、
key 生成）如果只有 e2e 覆盖，CI 反馈慢且失败难定位。`test/registered/unit/`
的约定是"一个 srt 模块对应一个测试文件"，加新模块时顺手加单测。

## 源码坐标

| 文件 | 规模 | 内容 |
|---|---|---|
| `test/README.md` | — | 目录职责、注册、运行方式 |
| `test/registered/README.md` | — | 新测试放哪、单元测试约定 |
| `test/run_suite.py` | 592 行 | suite 过滤、LPT 切分、逐文件执行 |
| `python/sglang/test/ci/ci_register.py` | 530 行 | `CIRegistry`、AST 收集、分区 |
| `python/sglang/test/test_utils.py` | 3065 行 | `CustomTestCase`、模型常量、断言工具 |
| `test/registered/disaggregation/test_disaggregation_basic.py` | 884 行 | PD e2e 的注册与 fixture 用法 |
| `.github/workflows/pr-test.yml` | 541 行 | 触发、门禁、stage 编排 |
| `.github/workflows/_pr-test-stage.yml` | 326 行 | 单 suite 单 shard 的执行 |
| `.github/workflows/_pr-test-detect-changes.yml` | 225 行 | 路径过滤 |
| `python/sglang/srt/server_args.py` | 993 行 | `ServerArgs` 组装 |
| `python/sglang/srt/arg_groups/fields/disagg.py` | 197 行 | 一个命名空间的字段示例 |
| `.pre-commit-config.yaml` | 200+ 行 | lint/格式/路径约束 |
| `docs/docs/developer_guide/contribution_guide` | 312 行 | 贡献流程与 CI 命令 |

## 常见误读

**误读 1：`registered/` 里的文件会被 pytest 自动发现并跑。**
CI 是用 `run_suite.py` 逐文件 `python3 file.py -f` 跑的；pytest 只是本地调试
方式之一。没注册的文件不会被 CI 收集。

**误读 2：`est_time` 只是注释。**
它参与 LPT 切分、超时预算和 shard 负载均衡，必须是字面量数字。

**误读 3：CI 会在 PR 上自动跑全部测试。**
PR 需要 `run-ci` 标签 + commit 批准；默认只跑受改动影响的 suite，`extra-*` 还要
额外的硬件标签。

**误读 4：`test/srt/` 只是旧目录，还能用。**
已退役，lint 直接拒绝；新测试必须放 `registered/` 或 `manual/`。

**误读 5：加 flag 要改 `server_args.py` 的字段列表。**
字段加在 `arg_groups/fields/<namespace>.py`，`server_args.py` 只负责组装和
解析；直接改 `server_args.py` 会破坏 `POSITIONAL_FIELD_ORDER`。

**误读 6：PR 只要测试绿就能合。**
还要过标题格式、pre-commit、文档链接检查、路径过滤和 approval；测试绿只是其中
一环。

## 自测

1. `test/registered/` 和 `test/manual/` 的边界是什么？一个需要 8 卡、跑 20 分钟
   的 e2e 应该放哪？
2. 写出一个测试文件的注册调用与 `__main__` 骨架。`est_time` 为什么必须是字面量？
3. `run_suite.py --auto-partition-id 0 --auto-partition-size 4` 做了什么？LPT 的
   输入是什么？
4. CI 里 `pr-test.yml`、`_pr-test-detect-changes.yml`、`_pr-test-stage.yml`
   各负责什么？
5. 加一个 `ServerArgs` 字段要改哪几个文件？默认值应该怎么选？
6. 读一个 PR 的顺序是什么？每一层要回答什么问题？
7. 列出三个高频坑，并说明各自的症状。

<details>
<summary>参考答案</summary>

1. `registered/` 是 CI 自动发现的测试；`manual/` 是本地调试/特殊环境。8 卡
   20 分钟的 e2e 放 `registered/`，注册 `runner_config="8-gpu-..."`，由 CI 的
   GPU runner 跑；`manual/` 不会进 CI。
2. 顶部 `register_cuda_ci(est_time=740, stage="base-b", runner_config="2-gpu-large")`，
   末尾 `if __name__ == "__main__": unittest.main()`。字面量是因为 `run_suite.py`
   用 AST 解析，不执行文件；非字面量读不到数值。
3. 把匹配 suite 的测试按 `est_time` 做 LPT 装箱，取第 0 片（共 4 片）执行。
   LPT 输入是每个 `CIRegistry` 的 `est_time`（可被 `--partition-model-file`
   的实测值覆盖）。
4. `pr-test.yml` 触发与门禁（label/approval/schedule）；`_pr-test-detect-changes.yml`
   按改动路径决定哪些 suite 要跑；`_pr-test-stage.yml` 跑单个 suite 的单个
   shard，调用 `run_suite.py`。
5. 在 `arg_groups/fields/<namespace>.py` 加 `A[T, help]` 字段；必要时在
   `arg_groups/*_hook.py` 加校验；在消费点读 `get_*()`；补测试与文档。默认值
   应保持旧行为（opt-in），除非有明确的迁移计划。
6. 协议/接口 → 调度/生命周期 → 层实现 → 测试 → 默认值。分别回答：新增什么
   契约、状态机多了哪条边、数值/布局变没变、覆盖了哪条路径、默认打开后谁受影响。
7. 未注册/缺 `__main__`（CI 不跑或直接报错）；`test/srt/`（lint 拒绝）；
   `est_time` 非字面量（分片失衡/超时）；改 `sys.argv`（CI 的 `-f` 冲突）；
   默认值改动无测试（线上行为变化）。

</details>

## 延伸阅读

- `test/README.md`：CI 三段式、目录、注册、运行命令。
- `test/registered/README.md` 与 `test/registered/unit/README.md`：放哪、怎么写。
- `docs/docs/developer_guide/contribution_guide`：pre-commit、PR 标题、CI 触发。
- `docs/docs/developer_guide/benchmark_and_profiling`：基准与 profiler。
- `.github/workflows/pr-test.yml`、`_pr-test-stage.yml`：门禁与 shard 的真实配置。
- [第 5 章 配置系统](../05-server-args/README.md)：`ServerArgs` 的运行时解析。
- [第 20 章 可观测性与性能](../20-observability/README.md)：benchmark 与指标口径。
