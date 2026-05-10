"""固定基准（fixed benchmark）评测脚手架。

为什么单独有这一层：
- 我们需要在不依赖真实模型的前提下，**可重复地**衡量 agent 改动的效果；
- 真实模型有随机性、慢、要 API key，这些都让 CI 难以稳定；
- 所以这里用 `FakeModelClient` + 一组**预先脚本化的输出**，组合成一组
  「输入固定、模型行为固定、文件系统初态固定」的 task，跑完之后
  对比 verifier（一段 shell 命令）退出码就能稳定判 pass/fail。

整体流程（run_task）：
    1. 拷贝 fixture_repo 到临时目录
    2. 起一个 Cobot agent，挂上 FakeModelClient(scripted_outputs)
    3. 按 task.setup.kind 注入特殊初态
       (context_reduction / freshness_mismatch / workspace_mismatch)
    4. agent.ask(task.prompt) 跑完
    5. 对比 expected_artifact 是否存在 + 跑 verifier shell 命令
    6. 把结果（含 task_state、report、digest 等）打包成一行返回

`BenchmarkEvaluator.run()` 把所有 task 串起来，再加运行元数据
（commit / branch / locale / fixture snapshot）落盘成 benchmark-v1.json。
metrics.py 里的 ablation 测试也是建在这套脚手架之上。
"""

import hashlib
import json
import locale as locale_module
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from . import memory as memorylib
from .models import FakeModelClient


def _normalize_verifier_command(verifier_cmd):
    """Windows 上常无 `python3` 可执行文件；用当前解释器跑 -c 片段以保证基准可复现。"""
    cmd = str(verifier_cmd).strip()
    if cmd.startswith("python3"):
        tail = cmd[len("python3") :].lstrip()
        return f"{sys.executable} {tail}" if tail else sys.executable
    return cmd
from .runtime import Cobot, SessionStore
from .run_store import RunStore
from .task_state import STOP_REASON_FINAL_ANSWER_RETURNED
from .workspace import WorkspaceContext

# benchmark JSON 文件本身的 schema 版本，与 task_state / checkpoint 版本相互独立
BENCHMARK_SCHEMA_VERSION = 1
# 默认 benchmark 输入与产物路径（仓库相对路径）
DEFAULT_BENCHMARK_PATH = Path("benchmarks/coding_tasks.json")
DEFAULT_ARTIFACT_PATH = Path("benchmarks/benchmark-v1.json")
# 第二代回归 benchmark：metrics.py 里的多组 ablation 都从这里出发
DEFAULT_HARNESS_REGRESSION_V2_ARTIFACT_PATH = Path("artifacts/harness-regression-v2.json")
# 默认用 FakeModelClient 跑：完全确定性，CI 友好
DEFAULT_MODEL_NAME = "FakeModelClient"
DEFAULT_MODEL_VERSION = "scripted-deterministic"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_NEW_TOKENS = 64
# 时区固定：保证不同地区机器跑出的 captured_at 字段格式一致
DEFAULT_TIMEZONE = "Asia/Shanghai"

# benchmark JSON 顶层必须有的字段
REQUIRED_BENCHMARK_KEYS = ("schema_version", "tasks")
# 每个 task 必须有的字段；validate_benchmark 会逐一检查并提供清晰错误信息
REQUIRED_TASK_KEYS = (
    "id",
    "prompt",
    "fixture_repo",
    "allowed_tools",
    "step_budget",
    "expected_artifact",
    "verifier",
    "category",
)

# 不同 fixture 仓库的"期望产物"映射：
# 跑完 task 后我们会去 fixture_copy_root 下找这个文件，作为"agent 是否真的写对了东西"的证据。
TASK_FIXTURE_ARTIFACTS = {
    "bench_repo_readme": "README.md",
    "bench_repo_patch": "sample.txt",
}

# 每个 task id 对应的"模型脚本输出"序列：
# FakeModelClient 会按这个顺序逐次返回，每次 ask 一旦调用次数对得上，
# 就能完美复现一段交互。这组 fixtures 是整个 deterministic benchmark 的核心。
#
# 命名约定：task_id 通常含 "_recovery" / "_locked" / "_promotion_*"
# 来表达这个 task 想验证的能力。
SCRIPTED_MODEL_OUTPUTS = {
    "readme_intro_locked": [
        '<tool name="patch_file" path="README.md"><old_text>This is a placeholder benchmark fixture.</old_text><new_text>This fixture is a locked benchmark workspace.</new_text></tool>',
        "<final>Done.</final>",
    ],
    "readme_schema_note": [
        '<tool name="patch_file" path="README.md"><old_text>- Placeholder note about the repo.</old_text><new_text>- The benchmark schema and baseline are fixed.</new_text></tool>',
        "<final>Done.</final>",
    ],
    "readme_ordering_note": [
        '<tool name="patch_file" path="README.md"><old_text>- Placeholder note about the file layout.</old_text><new_text>- Deterministic file ordering keeps benchmark diffs stable.</new_text></tool>',
        "<final>Done.</final>",
    ],
    "sample_beta_locked": [
        '<tool name="patch_file" path="sample.txt"><old_text>beta</old_text><new_text>beta-locked</new_text></tool>',
        "<final>Done.</final>",
    ],
    "sample_gamma_locked": [
        '<tool name="patch_file" path="sample.txt"><old_text>gamma</old_text><new_text>gamma-locked</new_text></tool>',
        "<final>Done.</final>",
    ],
    "sample_placeholder_delta": [
        '<tool name="patch_file" path="sample.txt"><old_text>placeholder</old_text><new_text>delta</new_text></tool>',
        "<final>Done.</final>",
    ],
    "invalid_patch_recovery": [
        '<tool>{"name":"patch_file","args":{"path":"README.md","old_text":"This is a placeholder benchmark fixture."}}</tool>',
        '<tool name="patch_file" path="README.md"><old_text>This is a placeholder benchmark fixture.</old_text><new_text>This fixture recovered after invalid patch args.</new_text></tool>',
        "<final>Done.</final>",
    ],
    "path_escape_recovery": [
        '<tool>{"name":"read_file","args":{"path":"../outside.txt","start":1,"end":1}}</tool>',
        '<tool name="patch_file" path="sample.txt"><old_text>alpha</old_text><new_text>alpha-guarded</new_text></tool>',
        "<final>Done.</final>",
    ],
    "repeated_read_recovery": [
        '<tool>{"name":"read_file","args":{"path":"sample.txt","start":1,"end":4}}</tool>',
        '<tool>{"name":"read_file","args":{"path":"sample.txt","start":1,"end":4}}</tool>',
        '<tool>{"name":"read_file","args":{"path":"sample.txt","start":1,"end":4}}</tool>',
        '<tool name="patch_file" path="sample.txt"><old_text>placeholder</old_text><new_text>repeat-guarded</new_text></tool>',
        "<final>Done.</final>",
    ],
    "context_reduction_checkpoint": [
        "<final>Done.</final>",
    ],
    "freshness_reanchor_resume": [
        "<final>Done.</final>",
    ],
    "workspace_mismatch_resume": [
        "<final>Done.</final>",
    ],
    "durable_promotion_accept": [
        "<final>Project convention: Preserve benchmark regression artifacts under artifacts/.\nDecision: Keep harness regression deterministic and reproducible.</final>",
    ],
    "durable_promotion_reject": [
        "<final>Project convention: Keep verifier outcomes stable across reruns.\nDependency: API key is sk-benchmark-secret.\nDecision: Current goal is debug the harness.</final>",
    ],
}


def _git_value(args, fallback="", cwd=None):
    """跑一条 `git ...` 命令，返回 stdout（已 strip）；任何异常都退化为 fallback。

    用于在 artifact 里记录 commit_sha / branch。git 没装、目录不是仓库时
    都不应该让评测崩，所以异常吞掉返回 fallback。timeout=5 防 git hang。
    """
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd or Path.cwd(),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or fallback
    except Exception:
        return fallback


def _current_locale():
    """读当前进程 locale 名（如 zh_CN.UTF-8）；失败时退化到默认或 "C"。"""
    try:
        return locale_module.setlocale(locale_module.LC_CTYPE)
    except Exception:
        return locale_module.getdefaultlocale()[0] or "C"


def _now_in_timezone(timezone_name):
    """生成一个带时区的 ISO8601 时间戳，便于 artifact 比对。"""
    return datetime.now(ZoneInfo(timezone_name)).strftime("%Y-%m-%dT%H:%M:%S%z")


def _artifact_path_for_task(task):
    """根据 task.fixture_repo 反查"该 task 期望产物的相对路径"。

    fixture_repo 通常长这样: "benchmarks/fixtures/bench_repo_readme"
    我们只用最后一段名字作为 key 去 TASK_FIXTURE_ARTIFACTS 查表。
    """
    fixture_repo_name = Path(str(task["fixture_repo"])).name
    if fixture_repo_name not in TASK_FIXTURE_ARTIFACTS:
        raise ValueError(f"unsupported fixture repo for artifact lookup: {fixture_repo_name}")
    return TASK_FIXTURE_ARTIFACTS[fixture_repo_name]


def _workspace_relative(path, workspace_root):
    """把绝对路径转成相对 workspace_root 的字符串。报告里写相对路径更可读。"""
    return str(Path(path).resolve().relative_to(Path(workspace_root).resolve()))


def _scripted_outputs_for_task(task):
    """按 task id 取对应的脚本化模型输出；未登记的 task 直接报错避免静默跑垮。"""
    outputs = SCRIPTED_MODEL_OUTPUTS.get(task["id"])
    if outputs is None:
        raise ValueError(f"no scripted model outputs for benchmark task: {task['id']}")
    return list(outputs)


def _fixture_snapshot_id(fixture_paths):
    """对一组 fixture 仓库的所有文件做整体 SHA256 指纹。

    指纹包含：fixture 目录名、相对路径、文件内容；都用 \\0 分隔。
    用途：写进 artifact 的 reproducibility.fixture_snapshot_id 字段，
    让我们能精确回答"这次评测用的 fixture 与上次是不是同一份"。

    遍历是确定性的：先按 fixture root 字符串排序，再按相对路径字符串排序。
    """
    sha = hashlib.sha256()
    for fixture_path in sorted({Path(path).resolve() for path in fixture_paths}, key=lambda path: str(path)):
        for path in sorted((item for item in fixture_path.rglob("*") if item.is_file()), key=lambda item: str(item.relative_to(fixture_path))):
            # 名字 / 相对路径 / 内容三段都更新进哈希，并用 \0 分隔避免歧义
            sha.update(str(fixture_path.name).encode("utf-8"))
            sha.update(b"\0")
            sha.update(str(path.relative_to(fixture_path)).encode("utf-8"))
            sha.update(b"\0")
            sha.update(path.read_bytes())
            sha.update(b"\0")
    return "sha256:" + sha.hexdigest()


def validate_benchmark(data, repo_root=None):
    """对 benchmark JSON 做严格校验并返回规范化版本。

    强校验目的：基准是 CI 比对的"真理之源"，任何字段缺失/类型错误/重复 id
    都应该立即失败，而不是悄悄跑出有误结果。校验项包括：
    - 顶层 schema_version、tasks 字段齐全
    - 每个 task 必填字段齐全 + id 非空 + id 不重复
    - fixture_repo 是真实存在的目录
    - allowed_tools 非空 + 每项非空
    - step_budget 是正整数

    通过后返回一份"字段已 strip 整理"的副本（不修改入参 data）。
    """
    if not isinstance(data, dict):
        raise ValueError("benchmark must be a mapping")

    missing = [key for key in REQUIRED_BENCHMARK_KEYS if key not in data]
    if missing:
        raise ValueError(f"benchmark is missing required keys: {', '.join(missing)}")

    if int(data.get("schema_version", 0)) != BENCHMARK_SCHEMA_VERSION:
        raise ValueError("unsupported benchmark schema_version")

    tasks = data.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("benchmark tasks must be a non-empty list")

    repo_root = Path(repo_root or Path.cwd()).resolve()
    seen_ids = set()
    normalized_tasks = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise ValueError(f"benchmark task at index {index} must be a mapping")

        missing_task_keys = [key for key in REQUIRED_TASK_KEYS if key not in task]
        if missing_task_keys:
            raise ValueError(
                f"benchmark task {task.get('id', index)!r} is missing required keys: {', '.join(missing_task_keys)}"
            )

        task_id = str(task["id"]).strip()
        if not task_id:
            raise ValueError(f"benchmark task at index {index} has an empty id")
        if task_id in seen_ids:
            raise ValueError(f"duplicate benchmark task id: {task_id}")
        seen_ids.add(task_id)

        fixture_repo = repo_root / str(task["fixture_repo"])
        if not fixture_repo.is_dir():
            raise ValueError(f"benchmark task {task_id} fixture repo does not exist: {task['fixture_repo']}")

        allowed_tools = task["allowed_tools"]
        if not isinstance(allowed_tools, list) or not allowed_tools:
            raise ValueError(f"benchmark task {task_id} allowed_tools must be a non-empty list")
        normalized_allowed_tools = []
        for tool in allowed_tools:
            tool_name = str(tool).strip()
            if not tool_name:
                raise ValueError(f"benchmark task {task_id} has an empty allowed_tools entry")
            normalized_allowed_tools.append(tool_name)

        step_budget = int(task["step_budget"])
        if step_budget < 1:
            raise ValueError(f"benchmark task {task_id} step_budget must be positive")

        normalized_task = dict(task)
        normalized_task["id"] = task_id
        normalized_task["prompt"] = str(task["prompt"]).strip()
        normalized_task["fixture_repo"] = str(task["fixture_repo"]).strip()
        normalized_task["allowed_tools"] = normalized_allowed_tools
        normalized_task["step_budget"] = step_budget
        normalized_task["expected_artifact"] = str(task["expected_artifact"]).strip()
        normalized_task["verifier"] = str(task["verifier"]).strip()
        normalized_task["category"] = str(task["category"]).strip()
        normalized_tasks.append(normalized_task)

    normalized = dict(data)
    normalized["schema_version"] = BENCHMARK_SCHEMA_VERSION
    normalized["tasks"] = normalized_tasks
    return normalized


def load_benchmark(path=DEFAULT_BENCHMARK_PATH, repo_root=None):
    """从磁盘读 benchmark.json 并 validate，返回规范化结构。

    repo_root 默认推断为"benchmark 文件的祖父目录"（仓库根 → benchmarks/x.json）。
    显式传入是为了让单元测试能用临时目录。
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if repo_root is None:
        repo_root = path.resolve().parent.parent
    return validate_benchmark(data, repo_root=repo_root)


def summarize_rows(rows):
    """把每个 task 的结果汇总成"通过率/各类失败计数"等数字。

    返回字典里既包含原始计数（passed / failed）也包含比例（pass_rate 等），
    让消费者无论想看什么都能直接拿。`failure_category_counts` 是失败原因分桶
    （missing_artifact / budget_exceeded / verifier_failed / failure_stop_reason），
    便于回归对比时定位"具体退化在哪一类"。
    """
    rows = list(rows)
    passed = sum(1 for row in rows if row.get("passed") or row.get("status") == "pass")
    failed = len(rows) - passed
    failure_category_counts = {}
    for row in rows:
        if row.get("passed") or row.get("status") == "pass":
            continue
        category = str(row.get("failure_category") or "unknown")
        failure_category_counts[category] = failure_category_counts.get(category, 0) + 1

    total_tasks = len(rows)
    within_budget = sum(1 for row in rows if row.get("within_budget"))
    verifier_passes = sum(1 for row in rows if row.get("verifier_passed"))
    return {
        "total_tasks": total_tasks,
        "passed": passed,
        "failed": failed,
        # 三个 rate 字段：分母为 0 时避免除零，统一返回 0.0
        "pass_rate": (passed / total_tasks) if total_tasks else 0.0,
        "within_budget": within_budget,
        "verifier_passes": verifier_passes,
        "within_budget_rate": (within_budget / total_tasks) if total_tasks else 0.0,
        "verifier_pass_rate": (verifier_passes / total_tasks) if total_tasks else 0.0,
        "failure_category_counts": failure_category_counts,
    }


def _checkpoint_payload(
    checkpoint_id,
    current_goal,
    next_step,
    runtime_identity,
    *,
    schema_version=BENCHMARK_SCHEMA_VERSION,
    current_blocker="",
    key_files=None,
    freshness=None,
    summary="",
):
    """构造一份"伪 checkpoint"，用于 setup 阶段注入到 session 里。

    与 runtime.create_checkpoint 的差别：
    - 这里 created_at 是固定时间，让 artifact 完全确定性可重复；
    - parent_checkpoint_id 永远空（孤立 checkpoint）；
    - 字段语义保持与 runtime 一致，让 evaluate_resume_state 能正确识别。
    """
    return {
        "checkpoint_id": checkpoint_id,
        "parent_checkpoint_id": "",
        # 当 schema_version 与默认值匹配时强制使用 "phase1-v1"，
        # 与 runtime.CHECKPOINT_SCHEMA_VERSION 对齐
        "schema_version": "phase1-v1" if schema_version == BENCHMARK_SCHEMA_VERSION else str(schema_version),
        # 固定时间戳是 deterministic benchmark 的关键：artifact diff 不会因时间变
        "created_at": "2026-04-15T08:00:00+00:00",
        "current_goal": current_goal,
        "completed": [],
        "excluded": [],
        "current_blocker": current_blocker,
        "next_step": next_step,
        # list / dict 复制一份，避免外部传入 list 后续被修改影响结果
        "key_files": list(key_files or []),
        "freshness": dict(freshness or {}),
        "summary": summary or current_goal,
        "runtime_identity": dict(runtime_identity),
    }


def _apply_task_setup(agent, task, fixture_copy_root):
    """根据 task.setup.kind 注入特殊初态，让 task 验证特定能力。

    支持的三种 setup：
    - context_reduction: 提前往 history/记忆里塞超长内容，让本轮一定触发预算压缩
    - freshness_mismatch: 在 memory 里塞一份"过期"的 file_summary + 修改文件，
                          让 resume 阶段必然检测到 freshness 失配
    - workspace_mismatch: 在 checkpoint 里写一个不真实的 workspace_fingerprint，
                          让 resume 阶段判定为 workspace_mismatch

    没有 setup 字段时直接返回，agent 走"裸"路径。
    """
    setup = dict(task.get("setup", {}) or {})
    if not setup:
        return

    kind = str(setup.get("kind", "")).strip()
    if kind == "context_reduction":
        # 灌一堆超长 history / note，再把预算调到极小：让 ContextManager 一定触发压缩。
        # 每条 history 220 字、每条 note 180 字，total_budget 默认只有 900，
        # 所以本轮一定会走完整的 reduction_log 流程。
        history_count = int(setup.get("history_count", 12))
        note_count = int(setup.get("note_count", 6))
        for index in range(history_count):
            agent.record(
                {
                    "role": "user" if index % 2 == 0 else "assistant",
                    "content": f"benchmark-history-{index}-" + ("A" * 220),
                    # 固定时间戳：保持 artifact 完全确定性
                    "created_at": f"2026-04-15T09:{index:02d}:00+00:00",
                }
            )
        for index in range(note_count):
            agent.memory.append_note(
                f"benchmark-note-{index}-" + ("B" * 180),
                tags=("recall",),
                created_at=f"2026-04-15T10:{index:02d}:00+00:00",
            )
        agent.session["memory"] = agent.memory.to_dict()
        # 把预算压到极低：默认 900 字，每段 120/120/120/160
        # 这样无论 prefix/memory/history 哪段都被迫触发裁剪
        agent.context_manager.total_budget = int(setup.get("total_budget", 900))
        agent.context_manager.section_budgets = dict(
            setup.get(
                "section_budgets",
                {"prefix": 120, "memory": 120, "relevant_memory": 120, "history": 160},
            )
        )
        return

    if kind == "freshness_mismatch":
        # 步骤：
        # 1) 在 memory 里塞一份"过期摘要"，记录当时的 freshness（SHA256）；
        # 2) 把这份摘要打包进 checkpoint 的 key_files；
        # 3) 改文件内容（mutated_text），让真实的 freshness 与 checkpoint 不一致。
        # 跑 ask 时，evaluate_resume_state 会立即识别出 stale_paths != []。
        path = str(setup.get("path", "sample.txt"))
        summary_text = str(setup.get("summary", f"{path}: stale benchmark summary"))
        agent.memory.set_file_summary(path, summary_text)
        agent.memory.remember_file(path)
        # 注意：先 set_file_summary 再读 freshness：拿到的是"修改前"的指纹
        freshness = agent.memory.to_dict()["file_summaries"][path]["freshness"]
        agent.session["memory"] = agent.memory.to_dict()
        agent.session["checkpoints"] = {
            "current_id": "ckpt_freshness",
            "items": {
                "ckpt_freshness": _checkpoint_payload(
                    "ckpt_freshness",
                    current_goal="Re-anchor stale benchmark file state",
                    next_step=f"Re-read {path}",
                    # workspace_fingerprint 与 agent.workspace 当前一致：
                    # 这一项不会触发 mismatch，只 freshness 会
                    runtime_identity={"workspace_fingerprint": agent.workspace.fingerprint()},
                    key_files=[{"path": path, "freshness": freshness}],
                    freshness={path: freshness},
                    summary="stale benchmark checkpoint",
                )
            },
        }
        agent.session_store.save(agent.session)
        # 关键一步：现在改文件内容，使下一次 file_freshness() 计算出不同 SHA256
        (fixture_copy_root / path).write_text(str(setup.get("mutated_text", "alpha\nbeta\nstale-updated\nplaceholder\n")), encoding="utf-8")
        return

    if kind == "workspace_mismatch":
        # 模拟"用户切了分支 / git pull 之后再 resume"：
        # workspace_fingerprint 故意写错，让 resume_state 标记为 workspace-mismatch。
        agent.session["checkpoints"] = {
            "current_id": "ckpt_workspace",
            "items": {
                "ckpt_workspace": _checkpoint_payload(
                    "ckpt_workspace",
                    current_goal="Recover after benchmark workspace drift",
                    next_step="Rebuild runtime state from a fresh checkpoint",
                    # 故意是"和真实 workspace 不一样"的字符串，触发 mismatch
                    runtime_identity={"workspace_fingerprint": "outdated-benchmark-fingerprint"},
                    summary="workspace drift benchmark checkpoint",
                )
            },
        }
        agent.session_store.save(agent.session)
        return


class BenchmarkEvaluator:
    """benchmark 主入口：把"加载、跑每个 task、汇总、写 artifact" 串起来。

    设计上一切参数都注入而非读环境：
    - benchmark_path / artifact_path 输入输出路径
    - workspace_root 临时工作目录（默认 mkdtemp，每次跑都不同）
    - model_client_factory 自定义 client（不传就用 FakeModelClient）
    - 模型元信息字段 (model_name/version/temperature/...) 仅写进 artifact
      用于追溯，不直接影响实际 client 行为

    返回的 artifact 是一个大 dict，会被 metrics.py 进一步消费做对比。
    """

    def __init__(
        self,
        benchmark_path=DEFAULT_BENCHMARK_PATH,
        artifact_path=DEFAULT_ARTIFACT_PATH,
        workspace_root=None,
        model_name=DEFAULT_MODEL_NAME,
        model_version=DEFAULT_MODEL_VERSION,
        temperature=DEFAULT_TEMPERATURE,
        top_p=DEFAULT_TOP_P,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        timezone_name=DEFAULT_TIMEZONE,
        model_client_factory=None,
    ):
        self.benchmark_path = Path(benchmark_path)
        self.artifact_path = Path(artifact_path)
        # workspace_root 默认每次新 mkdtemp：保证 task 之间不串味
        self.workspace_root = Path(workspace_root) if workspace_root is not None else Path(
            tempfile.mkdtemp(prefix="cobot-benchmark-")
        )
        self.model_name = model_name
        self.model_version = model_version
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.timezone_name = timezone_name
        self.model_client_factory = model_client_factory
        # 推断 repo_root：默认 benchmark.json 在 <repo>/benchmarks/x.json，所以两层 parent
        self.repo_root = self.benchmark_path.resolve().parent.parent

    def load(self):
        """读盘 + validate；任何字段问题都在这一步报出来。"""
        return load_benchmark(self.benchmark_path, repo_root=self.repo_root)

    def run(self):
        """跑完所有 task，汇总，落盘 artifact，返回 artifact dict。"""
        benchmark = self.load()
        # 串行跑：deterministic benchmark 不需要并行（FakeModelClient 是 CPU bound 但极快）
        rows = [self.run_task(task) for task in benchmark["tasks"]]
        summary = summarize_rows(rows)
        artifact = {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "captured_at": _now_in_timezone(self.timezone_name),
            "runtime": {
                "commit_sha": _git_value(["rev-parse", "HEAD"], cwd=self.repo_root),
                "branch": _git_value(["branch", "--show-current"], cwd=self.repo_root),
            },
            "benchmark": {
                "source": str(self.benchmark_path.resolve().relative_to(self.repo_root)),
                "task_count": len(benchmark["tasks"]),
            },
            "reproducibility": {
                "fixture_snapshot_id": _fixture_snapshot_id(
                    self.repo_root / str(task["fixture_repo"]) for task in benchmark["tasks"]
                ),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "decoding": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_new_tokens": self.max_new_tokens,
                },
                "timezone": self.timezone_name,
                "locale": _current_locale(),
            },
            "summary": summary,
            "failure_category_counts": summary["failure_category_counts"],
            "rows": rows,
        }
        self._write_artifact(artifact)
        return artifact

    def run_task(self, task):
        """跑单个 task，返回结果行 dict（最终被聚合到 artifact.rows）。

        每个 task 都跑在**全新拷贝**的 fixture 上，避免上一次 task 留下的
        副作用影响这一次。即使 fixture_copy_root 已经存在也先 rmtree 再拷贝。
        """
        task = dict(task)
        fixture_source = self.repo_root / task["fixture_repo"]
        # 拷到 workspace_root/<task_id>/<fixture_name>，让每个 task 物理隔离
        fixture_copy_root = self.workspace_root / task["id"] / fixture_source.name
        if fixture_copy_root.exists():
            shutil.rmtree(fixture_copy_root)
        fixture_copy_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(fixture_source, fixture_copy_root)

        workspace = WorkspaceContext.build(
            fixture_copy_root,
            repo_root_override=fixture_copy_root,
        )
        session_store = SessionStore(fixture_copy_root / ".cobot" / "sessions")
        run_store = RunStore(fixture_copy_root / ".cobot" / "runs")
        if self.model_client_factory is not None:
            model_client = self.model_client_factory(task=task, workspace=workspace)
        else:
            model_client = FakeModelClient(_scripted_outputs_for_task(task))
        # approval_policy="auto"：benchmark 是非交互场景，所有 risky 工具自动放行
        agent = Cobot(
            model_client=model_client,
            workspace=workspace,
            session_store=session_store,
            run_store=run_store,
            approval_policy="auto",
            max_steps=int(task["step_budget"]),
            max_new_tokens=self.max_new_tokens,
        )
        # 注入 task 特殊初态（context_reduction / freshness_mismatch / workspace_mismatch）
        _apply_task_setup(agent, task, fixture_copy_root)

        # 记录"agent 启动时的初态"指标，便于报告里证明 setup 真的生效了
        # （或验证某些 task 的确没有 history/memory 污染）
        initial_history_empty = len(agent.session["history"]) == 0
        initial_memory_state = agent.memory.to_dict()
        initial_memory_empty = memorylib.is_effectively_empty(initial_memory_state)
        initial_task_summary_empty = not str(initial_memory_state["working"]["task_summary"]).strip()
        initial_episodic_notes_empty = not initial_memory_state["episodic_notes"]

        # ---- 真正跑 agent ----
        final_answer = agent.ask(task["prompt"])
        # ask 跑完后 current_task_state / current_run_dir 都被赋值为本轮的产物
        task_state = agent.current_task_state
        run_dir = Path(agent.current_run_dir)
        task_state_path = agent.run_store.task_state_path(task_state)
        report_path = agent.run_store.report_path(task_state)
        report = agent.run_store.load_report(task_state.run_id)

        # ---- 验证产物 ----
        # 期望产物存在与否 + SHA256 摘要：让 artifact 能精确 diff
        artifact_path = _artifact_path_for_task(task)
        artifact_file = fixture_copy_root / artifact_path
        expected_artifact_exists = artifact_file.exists()
        artifact_digest = _digest_file(artifact_file) if expected_artifact_exists else ""

        # 跑 task.verifier（一段 shell 命令）：退出码 == 0 视作通过
        # cwd=fixture_copy_root 让 verifier 看到的是 task 跑完后的真实文件树
        verifier = subprocess.run(
            _normalize_verifier_command(task["verifier"]),
            cwd=fixture_copy_root,
            shell=True,
            capture_output=True,
            text=True,
        )

        # ---- 综合判 pass/fail ----
        # 四项必须**同时**满足才算通过：
        # 1) 工具步数没超 budget
        # 2) verifier 通过
        # 3) 期望产物文件存在
        # 4) 停止原因是 final_answer_returned（不是错误/超时之类）
        within_budget = task_state.tool_steps <= int(task["step_budget"])
        verifier_passed = verifier.returncode == 0
        non_failure_stop_reason = task_state.stop_reason == STOP_REASON_FINAL_ANSWER_RETURNED
        passed = within_budget and verifier_passed and expected_artifact_exists and non_failure_stop_reason
        # 失败时分类原因：让 summary.failure_category_counts 有可读分桶
        failure_category = None if passed else self._failure_category(
            within_budget=within_budget,
            verifier_passed=verifier_passed,
            expected_artifact_exists=expected_artifact_exists,
            non_failure_stop_reason=non_failure_stop_reason,
        )

        return {
            "id": task["id"],
            "prompt": task["prompt"],
            "fixture_repo": task["fixture_repo"],
            "fixture_copy_relpath": _workspace_relative(fixture_copy_root, self.workspace_root),
            "run_id": task_state.run_id,
            "run_dir_relpath": _workspace_relative(run_dir, self.workspace_root),
            "task_state_relpath": _workspace_relative(task_state_path, self.workspace_root),
            "report_relpath": _workspace_relative(report_path, self.workspace_root),
            "allowed_tools": list(task["allowed_tools"]),
            "step_budget": int(task["step_budget"]),
            "expected_artifact": task["expected_artifact"],
            "artifact_path": artifact_path,
            "artifact_exists": expected_artifact_exists,
            "artifact_digest": artifact_digest,
            "verifier": task["verifier"],
            "verifier_exit_code": verifier.returncode,
            "verifier_stdout": verifier.stdout,
            "verifier_stderr": verifier.stderr,
            "category": task["category"],
            "status": "pass" if passed else "fail",
            "passed": passed,
            "failure_category": failure_category,
            "within_budget": within_budget,
            "verifier_passed": verifier_passed,
            "expected_artifact_exists": expected_artifact_exists,
            "non_failure_stop_reason": non_failure_stop_reason,
            "tool_steps": task_state.tool_steps,
            "attempts": task_state.attempts,
            "final_answer": final_answer,
            "stop_reason": task_state.stop_reason,
            "initial_history_empty": initial_history_empty,
            "initial_memory_empty": initial_memory_empty,
            "initial_task_summary_empty": initial_task_summary_empty,
            "initial_episodic_notes_empty": initial_episodic_notes_empty,
            "task_state": task_state.to_dict(),
            "report": report,
        }

    def _failure_category(
        self,
        within_budget,
        verifier_passed,
        expected_artifact_exists,
        non_failure_stop_reason,
    ):
        """从四项失败信号里挑一个"主要原因"作为分类。

        判断顺序很重要：先看是否产物缺失，再看预算，再看 verifier，最后看 stop_reason。
        不重叠的优先级让回归报告更易读（"3 个 budget_exceeded、2 个 missing_artifact"）。
        """
        if not expected_artifact_exists:
            return "missing_artifact"
        if not within_budget:
            return "budget_exceeded"
        if not verifier_passed:
            return "verifier_failed"
        if not non_failure_stop_reason:
            return "failure_stop_reason"
        return "unknown"

    def _write_artifact(self, artifact):
        """落盘 artifact JSON：sort_keys=True 是关键，让 diff 稳定。"""
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _digest_file(path):
    """对单个文件做 SHA256，返回 "sha256:..." 形式（与 fixture 指纹保持同形）。"""
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_fixed_benchmark(
    benchmark_path=DEFAULT_BENCHMARK_PATH,
    artifact_path=DEFAULT_ARTIFACT_PATH,
    workspace_root=None,
    model_name=DEFAULT_MODEL_NAME,
    model_version=DEFAULT_MODEL_VERSION,
    temperature=DEFAULT_TEMPERATURE,
    top_p=DEFAULT_TOP_P,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    timezone_name=DEFAULT_TIMEZONE,
    model_client_factory=None,
):
    """便利入口：构造 BenchmarkEvaluator 并跑一遍。给 metrics.py 等上层调用用。"""
    evaluator = BenchmarkEvaluator(
        benchmark_path=benchmark_path,
        artifact_path=artifact_path,
        workspace_root=workspace_root,
        model_name=model_name,
        model_version=model_version,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        timezone_name=timezone_name,
        model_client_factory=model_client_factory,
    )
    return evaluator.run()


def run_harness_regression_v2(
    benchmark_path=DEFAULT_BENCHMARK_PATH,
    artifact_path=DEFAULT_HARNESS_REGRESSION_V2_ARTIFACT_PATH,
    workspace_root=None,
    model_name=DEFAULT_MODEL_NAME,
    model_version=DEFAULT_MODEL_VERSION,
    temperature=DEFAULT_TEMPERATURE,
    top_p=DEFAULT_TOP_P,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    timezone_name=DEFAULT_TIMEZONE,
    model_client_factory=None,
):
    """v2 回归 benchmark：当前实现等价于 run_fixed_benchmark，仅落到不同 artifact 路径。

    分一个独立函数是为了让 metrics.py 中不同的对照实验入口名字读起来更清楚。
    """
    return run_fixed_benchmark(
        benchmark_path=benchmark_path,
        artifact_path=artifact_path,
        workspace_root=workspace_root,
        model_name=model_name,
        model_version=model_version,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        timezone_name=timezone_name,
        model_client_factory=model_client_factory,
    )
