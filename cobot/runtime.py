"""Agent 运行时核心逻辑。

Cobot 就是包在模型外面的控制循环：负责组 prompt、解析模型输出、
校验并执行工具、写 trace、更新工作记忆，以及在合适的时候停下来。

这是整个项目最重的一个文件，能力大致分成几块：
- 主循环 `ask()`：感知 → 决策 → 行动 → 记录 的循环
- 工具护栏 `run_tool()`：参数校验、审批、重复熔断、快照 diff、记忆更新
- prompt 装配 `_build_prompt_and_metadata()`：与 ContextManager 协作
- 模型解析 `parse()`：把自然语言文本变成 ("tool"/"final"/"retry", payload)
- checkpoint 体系：每次工具/超时/错误/完成都打点，支持 --resume
- 脱敏体系：env 名匹配 + 文本启发 + 长期记忆拒收
- session/run 持久化：与 SessionStore / RunStore 协作

阅读建议：从 `ask()` 开始顺着调用链向下读。
"""

import json
import os
import re
import textwrap
import uuid
import hashlib
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import memory as memorylib
from .context_manager import ContextManager
from .run_store import RunStore
from .task_state import TaskState
from . import tools as toolkit
from .workspace import IGNORED_PATH_NAMES, MAX_HISTORY, WorkspaceContext, clip, now

# ---------------------------------------------------------------------------
# 脱敏 / 审计相关常量
# ---------------------------------------------------------------------------
# 这些是「环境变量名后缀」的启发式标记：
# 任何形如 XXX_API_KEY / FOO_TOKEN 的变量都会被自动认作 secret，
# 即便没有显式加入 secret_env_names 名单。
SENSITIVE_ENV_NAME_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD")
# 写入 trace/report 时用的占位符。模型在历史里看到 <redacted> 也能理解。
REDACTED_VALUE = "<redacted>"
# run_shell 工具向子进程透传的环境变量白名单：
# 凡不在这个列表里的环境变量都会被丢掉（包括所有 secret），
# 这是除了 redaction 之外的第二道兜底。
DEFAULT_SHELL_ENV_ALLOWLIST = ("HOME", "LANG", "LC_ALL", "LC_CTYPE", "LOGNAME", "PATH", "PWD", "SHELL", "TERM", "TMPDIR", "TMP", "TEMP", "USER")

# 默认 feature flag 全开：每个 flag 关掉相当于一次 ablation。
# 测试里会反复构造「关掉某个 flag」的 Cobot 实例，验证特性的实际收益。
DEFAULT_FEATURE_FLAGS = {
    "memory": True,
    "relevant_memory": True,
    "context_reduction": True,
    "prompt_cache": True,
}

# 单次模型调用默认输出 token 上限；过小会在中文长答中途截断，过大徒增延迟与显存压力。
DEFAULT_MAX_NEW_TOKENS = 4096

# 单次用户消息内「工具调用」步数上限；过小容易在跑完命令后没额度再生成 final 总结。
DEFAULT_MAX_STEPS = 12

# ---------------------------------------------------------------------------
# Checkpoint 相关常量
# ---------------------------------------------------------------------------
# checkpoint 结构的版本号；schema 升级时改这个常量，
# 老 session 加载会被识别为 schema-mismatch，从而走"忽略 checkpoint"路径。
CHECKPOINT_SCHEMA_VERSION = "phase1-v1"
# resume_state.status 的 5 种取值，按"健康度"递减：
CHECKPOINT_NONE_STATUS = "no-checkpoint"                        # 没有 checkpoint
CHECKPOINT_FULL_VALID_STATUS = "full-valid"                     # 文件 + runtime 全部一致
CHECKPOINT_PARTIAL_STALE_STATUS = "partial-stale"               # 有文件 freshness 不匹配
CHECKPOINT_WORKSPACE_MISMATCH_STATUS = "workspace-mismatch"     # 模型/cwd/feature flag 等变了
CHECKPOINT_SCHEMA_MISMATCH_STATUS = "schema-mismatch"           # 版本不兼容

# ---------------------------------------------------------------------------
# 长期记忆触发条件
# ---------------------------------------------------------------------------
# durable memory 的提升必须满足两个条件：
# (1) 用户消息里出现"记住/保存/..." 这类意图词；
# (2) 模型最终回答里出现"项目约定: xxx"、"Decision: xxx" 这类格式行。
# 两者都满足时才会把对应行写进 .cobot/memory/topics/<topic>.md。
# 这是一种最小化的"显式确认"机制，避免把无关 chat 内容误存为长期记忆。
DURABLE_MEMORY_INTENT_PATTERN = re.compile(r"(?i)\b(capture|remember|save|store|persist|note)\b")
DURABLE_MEMORY_INTENT_ZH_PATTERN = re.compile(r"(记住|保存|记录|沉淀|长期记忆|持久记忆)")
# (主题, 匹配模式) 列表：每条匹配则把捕获组 1 作为 note 文本沉淀进对应主题。
DURABLE_MEMORY_LINE_PATTERNS = (
    ("project-conventions", re.compile(r"(?i)^Project convention:\s*(.+)$")),
    ("key-decisions", re.compile(r"(?i)^Decision:\s*(.+)$")),
    ("dependency-facts", re.compile(r"(?i)^Dependency:\s*(.+)$")),
    ("user-preferences", re.compile(r"(?i)^Preference:\s*(.+)$")),
    ("project-conventions", re.compile(r"^项目约定：\s*(.+)$")),
    ("key-decisions", re.compile(r"^决策：\s*(.+)$")),
    ("dependency-facts", re.compile(r"^依赖：\s*(.+)$")),
    ("user-preferences", re.compile(r"^偏好：\s*(.+)$")),
)
# 启发式：任何长得像 secret 的字符串都拒绝沉淀进长期记忆。
# 这条 pattern 是 "看起来含 KEY/TOKEN/SECRET/PASSWORD 字样" 或 "OpenAI sk- 开头的 key"。
SECRET_SHAPED_TEXT_PATTERN = re.compile(r"(?i)(\b(api[_ -]?key|token|secret|password)\b|sk-[A-Za-z0-9_-]{6,})")


@dataclass
class PromptPrefix:
    """稳定 prefix 的快照对象：除了文本本身还带签名信息，方便复用判断。

    字段含义：
    - text                    最终拼好的 prefix 字符串（含工具列表 + workspace 文本）
    - hash                    SHA256(text)，作为 prompt cache key
    - workspace_fingerprint   workspace 元信息的 SHA256（branch/status/docs 等）
                              workspace 一变，prefix 就需要重建
    - tool_signature          工具表的 SHA256；
                              工具变（例如 delegate 因深度上限被收回）也要重建
    - built_at                ISO8601 时间戳，纯诊断用

    runtime 用前三个字段判断："这一轮 prefix 还能不能复用？"
    """
    text: str
    hash: str
    workspace_fingerprint: str
    tool_signature: str
    built_at: str


class SessionStore:
    """会话文件的简单 KV 存储：每个 session id 对应一个 JSON 文件。

    设计动机：
    - session 体积一般在几十 KB 以内，单文件 IO 很快；
    - 文件名就是 session id，方便人工浏览和 grep；
    - 配合 `latest()` 支持 `--resume latest` 这种"接上一次"的体验。
    """

    def __init__(self, root):
        # 目录不存在则创建：第一次运行 cobot 时也能直接落盘
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, session_id):
        return self.root / f"{session_id}.json"

    def save(self, session):
        """整体重写文件：session 不大，全量重写比增量改更稳健。"""
        path = self.path(session["id"])
        path.write_text(json.dumps(session, indent=2), encoding="utf-8")
        return path

    def load(self, session_id):
        return json.loads(self.path(session_id).read_text(encoding="utf-8"))

    def latest(self):
        """返回最近修改的 session id（按 mtime），找不到返回 None。

        给 `--resume latest` 用。注意是按文件 mtime 而不是 session 创建时间，
        这样最近活跃的 session 就是 latest，符合直觉。
        """
        files = sorted(self.root.glob("*.json"), key=lambda path: path.stat().st_mtime)
        return files[-1].stem if files else None


class Cobot:
    """整个 agent 的运行时主类。

    一个 Cobot 实例代表「一次会话」：包含模型 client、workspace 快照、
    工具表、记忆、checkpoint 和与之相关的所有状态。CLI 只跟它打 `ask()` 一道交道，
    其余生命周期管理（session 持久化、trace 落盘、prefix 缓存）都在它内部处理。

    关键不变量：
    - `self.root` 永远指向仓库根；所有文件类工具都被锁在这棵树下；
    - `self.tools` 在 __init__ 时一次性构建；后续 prompt 重建时也只调
      `build_tools()`（而不是修改 tools dict 本身），避免引用泄漏；
    - `self.session` 是「磁盘上 session.json 的内存镜像」，每次 record/checkpoint
      都会立即同步落盘（通过 self.session_store.save）。
    """

    def __init__(
        self,
        model_client,
        workspace,
        session_store,
        session=None,
        run_store=None,
        approval_policy="ask",
        max_steps=DEFAULT_MAX_STEPS,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        depth=0,
        max_depth=1,
        read_only=False,
        shell_env_allowlist=None,
        secret_env_names=None,
        feature_flags=None,
    ):
        # ---- 模型/工作区/存储等基础引用 ----
        self.model_client = model_client
        self.workspace = workspace
        # 工作区的 repo_root 是所有路径解析的锚：任何文件类工具最终都要落在它下面
        self.root = Path(workspace.repo_root)
        self.session_store = session_store

        # ---- 行为参数（绝大多数来自 CLI args） ----
        self.approval_policy = approval_policy        # ask / auto / never
        self.max_steps = max_steps                    # 单次 ask 内最多调用多少步工具
        self.max_new_tokens = max_new_tokens          # 单次模型调用最多生成多少 token
        # depth/max_depth 用于子 agent 委派：子 agent 的 depth 比父 agent 大 1
        self.depth = depth
        self.max_depth = max_depth
        # read_only=True 时所有 risky 工具会被一律拒绝，子 agent 默认开启
        self.read_only = read_only

        # ---- 安全 / 脱敏配置 ----
        # 复制成 tuple 是为了不可变；外部即便改原 list 也不会污染 agent 状态
        self.shell_env_allowlist = tuple(shell_env_allowlist or DEFAULT_SHELL_ENV_ALLOWLIST)
        # 名字统一大写，便于环境变量名比对
        self.secret_env_names = {str(name).upper() for name in (secret_env_names or ())}

        # ---- feature flags：默认全开，外部可按 ablation 实验关掉 ----
        self.feature_flags = dict(DEFAULT_FEATURE_FLAGS)
        if feature_flags:
            self.feature_flags.update({str(key): bool(value) for key, value in feature_flags.items()})

        # ---- 持久化存储 ----
        # run_store 默认放在仓库根下的 .cobot/runs；外部可以注入测试用的 RunStore
        self.run_store = run_store or RunStore(Path(workspace.repo_root) / ".cobot" / "runs")

        # ---- session 默认值：第一次启动时构造一个空 session ----
        self.session = session or {
            # session id 用「时间戳 + 6 位 uuid」便于人眼浏览，又防同秒冲突
            "id": datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6],
            "created_at": now(),
            "workspace_root": workspace.repo_root,
            "history": [],
            "memory": memorylib.default_memory_state(),
        }
        # 老 session 升级保护：补齐 checkpoints/runtime_identity/resume_state 等字段
        self._ensure_session_shape()

        # ---- 记忆层 ----
        # LayeredMemory 内部会把 session["memory"] 规范化（字段补齐、超长截断），
        # 然后把规范化的结果再写回 session["memory"]，保持磁盘镜像一致。
        self.memory = memorylib.LayeredMemory(
            self.session.setdefault("memory", memorylib.default_memory_state()),
            workspace_root=self.root,
        )
        self.session["memory"] = self.memory.to_dict()

        # ---- 工具表 + prefix ----
        # 顺序很关键：build_prefix 要读 self.tools，所以工具必须先建好
        self.tools = self.build_tools()
        self.prefix_state = self.build_prefix()
        self.prefix = self.prefix_state.text

        # ---- 上下文管理器（每轮 prompt 装配工厂） ----
        self.context_manager = ContextManager(self)

        # ---- resume 状态评估：决定 checkpoint 是否仍然可用 ----
        # 这一步不光算 status，还顺便把"已经过期的 file_summary"清掉
        self.resume_state = self.evaluate_resume_state()

        # 第一次落盘：让 session 文件至少存在；ID 就此固定下来
        self.session_path = self.session_store.save(self.session)

        # ---- 单轮 ask 的"瞬时状态"，由 ask() 内部更新 ----
        self.current_task_state = None              # 本轮 ask 的 TaskState 对象
        self.current_run_dir = None                 # 本轮 .cobot/runs/<rid>/ 目录
        self.last_prompt_metadata = {}              # ContextManager 上次构造的 metadata
        self.last_completion_metadata = {}          # 模型 client 上次返回的 usage/cache 详情
        self.last_durable_promotions = []           # 本轮成功沉淀进长期记忆的条目
        self.last_durable_rejections = []           # 本轮被拒收的条目（含拒收原因）
        self.last_durable_superseded = []           # 本轮被同主语条目替换掉的旧条目
        self._last_tool_result_metadata = {}        # 上次 run_tool 的元数据（trace 用）
        self._last_prefix_refresh = {                # 上次 refresh_prefix 的结果
            "workspace_changed": False,
            "prefix_changed": False,
        }

    @classmethod
    def from_session(cls, model_client, workspace, session_store, session_id, **kwargs):
        """从已有 session 恢复一个 Cobot 实例。

        与直接 `Cobot(...)` 的差别：会从磁盘读 session JSON 注入构造函数。
        其它参数（model_client/workspace/...）必须重新提供，因为它们本来就不在 session 里
        （比如模型 client 持有连接，没法序列化）。
        """
        return cls(
            model_client=model_client,
            workspace=workspace,
            session_store=session_store,
            session=session_store.load(session_id),
            **kwargs,
        )

    def _ensure_session_shape(self):
        """老 session 升级保护：把缺失字段补成空骨架，不删任何已有字段。

        这是个防御性方法：随着 cobot 演进，session schema 会增加新顶层字段
        （例如 checkpoints、runtime_identity、resume_state）。
        老 session 加载时跑一遍这个函数就能在不破坏旧数据的前提下用新代码。

        注意 setdefault 的语义：只有 key 不存在或值为 falsy 时才赋值，
        但这里不会覆盖已有 dict（即使 dict 内字段不全也保留）。
        所以下面对 dict 类型字段还要再做一次 isinstance 判断 + 重置。
        """
        self.session.setdefault("history", [])
        self.session.setdefault("memory", memorylib.default_memory_state())

        # checkpoints 必须是 dict 且包含 current_id / items；
        # 老 session 里若是别的类型（比如错存成 list），就替换成空 dict 兜底
        checkpoints = self.session.setdefault("checkpoints", {})
        if not isinstance(checkpoints, dict):
            checkpoints = {}
            self.session["checkpoints"] = checkpoints
        checkpoints.setdefault("current_id", "")  # ""=未设置任何 checkpoint
        checkpoints.setdefault("items", {})        # checkpoint_id -> checkpoint dict

        # runtime_identity 与 resume_state 也要保证是 dict
        runtime_identity = self.session.setdefault("runtime_identity", {})
        if not isinstance(runtime_identity, dict):
            self.session["runtime_identity"] = {}
        resume_state = self.session.setdefault("resume_state", {})
        if not isinstance(resume_state, dict):
            self.session["resume_state"] = {}

    def current_runtime_identity(self):
        """生成"当前运行身份"快照，用于 resume 时的一致性比对。

        想象用户上次跑的是 ollama qwen3.5:4b，现在 --resume 时却换成了
        openai gpt-5.4：模型变了，原来的 checkpoint 显然不能盲目复用。
        这个方法把所有「会影响推理结果」的运行参数收齐成一份 dict，
        evaluate_resume_state 把新旧两份对比，发现有任意字段不同就标记 mismatch。

        为什么要把这么多字段都纳入：
        - approval_policy 变了：以前能跑的 risky 工具现在可能被拒；
        - feature_flags 变了：上次开了 memory，这次关了，模型行为会不同；
        - max_steps 变了：步数预算改变会影响停止条件；
        - workspace_fingerprint 变了：分支或文件 status 已变。
        """
        return {
            "session_id": self.session.get("id", ""),
            "cwd": str(self.root),
            "model": str(getattr(self.model_client, "model", "")),
            "model_client": self.model_client.__class__.__name__,
            "approval_policy": self.approval_policy,
            "read_only": bool(self.read_only),
            "max_steps": int(self.max_steps),
            "max_new_tokens": int(self.max_new_tokens),
            "feature_flags": dict(self.feature_flags),
            "shell_env_allowlist": list(self.shell_env_allowlist),
            # 注意 fallback：第一次构造时 prefix_state 还没建好，直接 fingerprint 一次
            "workspace_fingerprint": getattr(getattr(self, "prefix_state", None), "workspace_fingerprint", self.workspace.fingerprint()),
            "tool_signature": self.tool_signature(),
        }

    def checkpoint_state(self):
        """返回 session 中的 checkpoints 子结构（保证字段齐全）。"""
        self._ensure_session_shape()
        return self.session["checkpoints"]

    def current_checkpoint(self):
        """返回当前激活的 checkpoint dict；没有则返回 None。

        当前 checkpoint 由 `checkpoints.current_id` 指向。每次 create_checkpoint
        都会更新这个指针，因此它始终是「最近一次创建的 checkpoint」。
        """
        state = self.checkpoint_state()
        checkpoint_id = str(state.get("current_id", "")).strip()
        if not checkpoint_id:
            return None
        return state.get("items", {}).get(checkpoint_id)

    def invalidate_stale_memory(self):
        """让 file_summaries 中 freshness 失配的条目失效，并把变更写回 session。

        被 evaluate_resume_state 在每轮 prompt 前调用一次：
        即便外部世界（用户在另一个终端编辑了文件、git pull 等）改了文件，
        我们的"上次读到的内容"也不会被错误地继续使用。
        """
        invalidated = self.memory.invalidate_stale_file_summaries()
        self.session["memory"] = self.memory.to_dict()
        return invalidated

    def evaluate_resume_state(self):
        """评估当前 checkpoint 的健康度并写回 session.resume_state。

        判定流程：
        1. 先让 file_summaries 中 freshness 失配的条目失效；
        2. 没 checkpoint → status=no-checkpoint，结束；
        3. checkpoint schema_version 不匹配 → schema-mismatch（不可用）；
        4. 检查 checkpoint 中记录的 key_files freshness，把不一致的 path 收集起来；
        5. 与当前 runtime_identity 对比，把不一致的字段名收集起来；
        6. 优先级：有 stale_paths > 有 mismatch_fields > 全 OK = full-valid。

        返回的 dict 还会被 `_build_prompt_and_metadata` 上传到 metadata，
        并在 ask() 主循环里根据 status 触发新的 checkpoint。
        """
        # 上一次的 resume_state 用于"stale_summary_invalidations 单调增长"的统计逻辑
        previous_resume_state = dict(self.session.get("resume_state", {}) or {})
        invalidated = self.invalidate_stale_memory()
        checkpoint = self.current_checkpoint()
        status = CHECKPOINT_NONE_STATUS
        stale_paths = list(invalidated)
        mismatch_fields = []
        if checkpoint:
            if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                # 版本不一致：不再尝试理解 checkpoint 内部字段，直接放弃
                status = CHECKPOINT_SCHEMA_MISMATCH_STATUS
            else:
                # ---- 文件 freshness 检查 ----
                for item in checkpoint.get("key_files", []):
                    path = str(item.get("path", "")).strip()
                    if not path:
                        continue
                    expected = item.get("freshness")
                    current = memorylib.file_freshness(path, self.root)
                    # 同一 path 不要重复进 stale_paths
                    if expected != current and path not in stale_paths:
                        stale_paths.append(path)

                # ---- runtime_identity 一致性检查 ----
                # checkpoint 自带的 identity 优先；没有则退回到 session 顶层
                saved_identity = dict(checkpoint.get("runtime_identity", {}) or self.session.get("runtime_identity", {}) or {})
                current_identity = self.current_runtime_identity()
                # 比对的字段比 current_runtime_identity 返回的少几个：
                # session_id 永远不变；built_at 之类的诊断字段不参与比对
                identity_keys = (
                    "cwd",
                    "model",
                    "model_client",
                    "approval_policy",
                    "read_only",
                    "max_steps",
                    "max_new_tokens",
                    "feature_flags",
                    "shell_env_allowlist",
                    "workspace_fingerprint",
                    "tool_signature",
                )
                for key in identity_keys:
                    # 老 checkpoint 可能没有某些新字段，跳过即可（向后兼容）
                    if key not in saved_identity:
                        continue
                    if saved_identity.get(key) != current_identity.get(key):
                        mismatch_fields.append(key)
                mismatch_fields.sort()

                # 状态判定优先级：stale_paths（数据层失配）> mismatch_fields（运行参数失配）
                if stale_paths:
                    status = CHECKPOINT_PARTIAL_STALE_STATUS
                elif mismatch_fields:
                    status = CHECKPOINT_WORKSPACE_MISMATCH_STATUS
                else:
                    status = CHECKPOINT_FULL_VALID_STATUS

        resume_state = {
            "status": status,
            "stale_paths": stale_paths,
            "runtime_identity_mismatch_fields": mismatch_fields,
            # 这个值刻意做单调递增：当状态从 partial-stale 转走时仍保留之前的最高值，
            # 让 trace 里的"累计失效次数"总是趋势明显
            "stale_summary_invalidations": max(
                len(invalidated),
                int(previous_resume_state.get("stale_summary_invalidations", 0))
                if status == CHECKPOINT_PARTIAL_STALE_STATUS
                else 0,
            ),
        }
        self.session["resume_state"] = resume_state
        # 顺便把当前 identity 也记一份，方便下一次启动比对
        self.session["runtime_identity"] = self.current_runtime_identity()
        return resume_state

    def render_checkpoint_text(self):
        """把当前 checkpoint 渲染成一段紧凑的人类可读文字，供拼进 prompt。

        ContextManager 会把这段贴到 prefix 末尾，让模型在每轮都看到：
        - 上次目标是什么
        - 上次卡在哪
        - 接下来该干什么
        - 哪些文件已经变了（stale_paths）

        没有 checkpoint 时返回空串：让 ContextManager 知道"这段不渲染"。
        """
        checkpoint = self.current_checkpoint()
        if not checkpoint:
            return ""
        # `or '-'` 是为了避免 falsy 值（空串、None）导致 prompt 里出现 ": " 这种断行
        lines = [
            "Task checkpoint:",
            f"- Resume status: {self.resume_state.get('status', CHECKPOINT_NONE_STATUS)}",
            f"- Current goal: {checkpoint.get('current_goal', '-') or '-'}",
            f"- Current blocker: {checkpoint.get('current_blocker', '-') or '-'}",
            f"- Next step: {checkpoint.get('next_step', '-') or '-'}",
        ]
        key_files = [str(item.get("path", "")).strip() for item in checkpoint.get("key_files", []) if str(item.get("path", "")).strip()]
        lines.append(f"- Key files: {', '.join(key_files) or '-'}")
        # completed / excluded / stale_paths / summary 只在非空时才输出，避免噪声
        if checkpoint.get("completed"):
            lines.append("- Completed: " + " | ".join(str(item) for item in checkpoint.get("completed", [])))
        if checkpoint.get("excluded"):
            lines.append("- Excluded: " + " | ".join(str(item) for item in checkpoint.get("excluded", [])))
        if self.resume_state.get("stale_paths"):
            lines.append("- Stale paths: " + ", ".join(self.resume_state["stale_paths"]))
        summary = str(checkpoint.get("summary", "")).strip()
        if summary:
            lines.append(f"- Summary: {summary}")
        return "\n".join(lines)

    @staticmethod
    def remember(bucket, item, limit):
        """LRU 风格的"提到末尾"工具：已存在则移到尾部，再 trim 到 limit。

        当前未在主路径里使用，留作子模块通用 helper。
        """
        if not item:
            return
        if item in bucket:
            bucket.remove(item)
        bucket.append(item)
        # 只保留最后 limit 个：删除前面所有项
        del bucket[:-limit]

    def build_tools(self):
        """委托给 toolkit.build_tool_registry：保持 runtime 与工具实现解耦。"""
        return toolkit.build_tool_registry(self)

    def tool_signature(self):
        """对工具表结构做 SHA256，作为「工具是否变化」的单一指纹。

        变化场景包括：
        - delegate 工具因深度上限被收回 / 重新放出
        - 升级版本后 BASE_TOOL_SPECS 改了某个工具的 schema 或 description

        这个指纹会进 prefix_state，ContextManager 用它判断是否要重建 prefix。
        """
        payload = []
        # 注意按 name 排序：dict 迭代顺序在不同 Python 版本/实例间可能不同，
        # 排序后哈希才确定性
        for name in sorted(self.tools):
            tool = self.tools[name]
            # 不放 run（callable 不可序列化），只哈希纯元数据
            payload.append(
                {
                    "name": name,
                    "schema": tool["schema"],
                    "risky": tool["risky"],
                    "description": tool["description"],
                }
            )
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def build_prefix(self):
        """构造稳定 prefix（系统提示 + 工具列表 + 调用示例 + workspace 快照）。

        这段文本是 prompt 中最稳定、信息密度最高的一块：
        - 它定义了模型的"人设、规则、可用动作、输出格式"；
        - 它还把当前仓库的"概况快照"塞进来，让模型不用再去 list_files 探一次；
        - 整段文本的 SHA256 会作为 prompt cache key，工作区不变时即可复用。

        构造步骤：
        1. 把每个工具拼成一行 "- name(schema) [risky?] description"；
        2. 拼上若干 valid response 示例；
        3. 附上 workspace.text() 的快照；
        4. 计算指纹，打包成 PromptPrefix dataclass。
        """
        tool_lines = []
        for name, tool in self.tools.items():
            # 把 schema 字典转成 "path: str, start: int=1" 这种可读形式
            fields = ", ".join(f"{key}: {value}" for key, value in tool["schema"].items())
            risk = "approval required" if tool["risky"] else "safe"
            tool_lines.append(f"- {name}({fields}) [{risk}] {tool['description']}")
        tool_text = "\n".join(tool_lines)
        # 这些示例不光是给模型看的，也是「平台允许的 wire format 集合」声明：
        # 模型只要按其中任一格式返回，parse() 就能稳定识别
        examples = "\n".join(
            [
                '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
                '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
                '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
                '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
                '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
                "<final>Done.</final>",
            ]
        )
        # prefix 可以理解成 agent 的“工作手册”：
        # 它是谁、工具怎么调用、当前仓库是什么状态，都写在这里。
        text = textwrap.dedent(
            f"""\
            You are cobot, a small local coding agent working inside a local repository.

            Rules:
            - Use tools instead of guessing about the workspace.
            - Return exactly one <tool>...</tool> or one <final>...</final>.
            - Tool calls must look like:
              <tool>{{"name":"tool_name","args":{{...}}}}</tool>
            - For write_file and patch_file with multi-line text, prefer XML style:
              <tool name="write_file" path="file.py"><content>...</content></tool>
            - Final answers must look like:
              <final>your answer</final>
            - Never invent tool results.
            - Keep answers concise and concrete.
            - If the user asks you to create or update a specific file and the path is clear, use write_file or patch_file instead of repeatedly listing files.
            - Before writing tests for existing code, read the implementation first.
            - When writing tests, match the current implementation unless the user explicitly asked you to change the code.
            - New files should be complete and runnable, including obvious imports.
            - Do not repeat the same tool call with the same arguments if it did not help. Choose a different tool or return a final answer.
            - Required tool arguments must not be empty. Do not call read_file, write_file, patch_file, run_shell, or delegate with args={{}}.

            Tools:
            {tool_text}

            Valid response examples:
            {examples}

            {self.workspace.text()}
            """
        ).strip()
        return PromptPrefix(
            text=text,
            hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            workspace_fingerprint=self.workspace.fingerprint(),
            tool_signature=self.tool_signature(),
            built_at=now(),
        )

    def _apply_prefix_state(self, prefix_state):
        """把新的 prefix_state 同步到 self.prefix_state 和 self.prefix。

        分开成两个属性是出于历史兼容：很多老代码直接读 self.prefix 字符串，
        现在加了富信息 dataclass 也仍然保留字符串字段。
        """
        self.prefix_state = prefix_state
        self.prefix = prefix_state.text

    def refresh_prefix(self, force=False):
        """检查 workspace 是否变化；如果变了，就重建 prefix。

        每轮 prompt 装配前都会调一次。这是"稳定 prefix 缓存"机制的关键：
        - 工作区指纹（git status / branch / docs 等）稳定 → prefix 不变 → cache 命中；
        - 工作区指纹变了 → 重建 prefix → cache key 也跟着变。

        force=True 时无条件重建，主要用于测试。

        返回：{"workspace_changed": bool, "prefix_changed": bool}
        这俩 flag 会进 prompt metadata，让 trace 解释「这一轮 cache 为什么没命中」。
        """
        previous_hash = getattr(getattr(self, "prefix_state", None), "hash", None)
        previous_workspace_fingerprint = getattr(getattr(self, "prefix_state", None), "workspace_fingerprint", None)

        # 工作区事实相对稳定，所以这里按整体刷新；
        # 只有这些事实真的变化了，才重建完整 prefix。
        refreshed_workspace = WorkspaceContext.build(self.root)
        refreshed_workspace_fingerprint = refreshed_workspace.fingerprint()
        workspace_changed = force or refreshed_workspace_fingerprint != previous_workspace_fingerprint
        if workspace_changed:
            self.workspace = refreshed_workspace

        # 三种情况需要重建 prefix：(1) workspace 变了 (2) force=True (3) 第一次构建
        prefix_state = self.build_prefix() if workspace_changed or force or previous_hash is None else self.prefix_state
        prefix_changed = force or previous_hash != prefix_state.hash
        if prefix_changed:
            self._apply_prefix_state(prefix_state)

        self._last_prefix_refresh = {
            "workspace_changed": workspace_changed,
            "prefix_changed": prefix_changed,
        }
        return dict(self._last_prefix_refresh)

    def memory_text(self):
        """委托给 LayeredMemory：渲染 Memory 仪表盘。"""
        return self.memory.render_memory_text()

    def history_text(self):
        """生成「历史摘要文本」，主要用于 delegate 子 agent 的上下文注入。

        这是一个**独立**的渲染函数（与 ContextManager 的 history 处理是两条线）：
        - 它的目标是更便宜地把"刚刚发生过什么"塞进 prompt；
        - 同 path 的 read_file 旧条目折叠成第一次；
        - 旧条目的字符上限较小（180 / 220），最近的更宽松（900）。

        最后整体 clip 到 MAX_HISTORY 字符兜底。
        """
        history = self.session["history"]
        if not history:
            return "- empty"

        lines = []
        seen_reads = set()
        # 最近窗口设为 6 条：与 ContextManager 保持一致，行为更可预期
        recent_start = max(0, len(history) - 6)
        for index, item in enumerate(history):
            recent = index >= recent_start
            # 旧的 read_file 同 path 折叠：避免反复读同一文件占满历史
            if item["role"] == "tool" and item["name"] == "read_file" and not recent:
                path = str(item["args"].get("path", ""))
                if path in seen_reads:
                    continue
                seen_reads.add(path)

            if item["role"] == "tool":
                limit = 900 if recent else 180
                lines.append(f"[tool:{item['name']}] {json.dumps(item['args'], sort_keys=True)}")
                lines.append(clip(item["content"], limit))
            else:
                limit = 900 if recent else 220
                lines.append(f"[{item['role']}] {clip(item['content'], limit)}")

        return clip("\n".join(lines), MAX_HISTORY)

    def feature_enabled(self, name):
        """读 feature flag。不存在时返回 False，让消费者保守一点。"""
        return bool(self.feature_flags.get(str(name), False))

    def prompt(self, user_message):
        """便利方法：只要 prompt 字符串，不要 metadata。"""
        prompt, _ = self._build_prompt_and_metadata(user_message)
        return prompt

    def record(self, item):
        """把一条事件追加进 history 并立即落盘。

        每个 user/assistant/tool 消息都走这条路径，保证 session.json
        实时反映最新状态。哪怕进程被 SIGKILL，已经写进去的事件也不会丢。
        """
        self.session["history"].append(item)
        self.session_path = self.session_store.save(self.session)

    @staticmethod
    def looks_sensitive_env_name(name):
        """启发式：环境变量名是否「看起来像 secret」。

        命中规则（大小写不敏感）：
        - 名字本身就是某个 marker（如 SECRET 单独出现）
        - 以 marker 结尾（FOOBAR_API_KEY → 命中 API_KEY）
        - 以 _marker 结尾（同上）

        这是除显式 secret_env_names 名单之外的兜底：
        即便用户没把 XXX_TOKEN 加到名单里，也会被自动识别。
        """
        upper = str(name).upper()
        return any(upper == marker or upper.endswith(marker) or upper.endswith(f"_{marker}") for marker in SENSITIVE_ENV_NAME_MARKERS)

    def is_secret_env_name(self, name):
        """判断某个 env 名字是否需要脱敏：在显式名单里，或形态像 secret。"""
        upper = str(name).upper()
        return upper in self.secret_env_names or self.looks_sensitive_env_name(upper)

    def configured_secret_env_items(self):
        """返回「显式名单里」且当前 os.environ 中有值的 (name, value) 列表。

        这与 detected 的差别：configured 只看显式名单，不看启发式匹配。
        用于报告「用户配置了多少 secret」。
        """
        items = [
            (name, value)
            for name, value in os.environ.items()
            if str(name).upper() in self.secret_env_names and value
        ]
        items.sort(key=lambda item: item[0])
        return items

    def detected_secret_env_items(self):
        """返回「实际会被脱敏的」(name, value) 列表（含启发式命中）。

        redact_text 用这一份做替换：长度更长的值优先替换，避免出现
        部分覆盖问题（例如同时有 KEY_FULL 和 KEY，长的先替换才对）。
        """
        items = [
            (name, value)
            for name, value in os.environ.items()
            if self.is_secret_env_name(name) and value
        ]
        items.sort(key=lambda item: item[0])
        return items

    def secret_env_summary(self):
        """显式 secret 的简短统计（写到 report 里）。"""
        names = [name for name, _ in self.configured_secret_env_items()]
        return {
            "secret_env_count": len(names),
            "secret_env_names": names,
        }

    def detected_secret_env_summary(self):
        """实际被识别为 secret 的简短统计（含启发式命中，写到 report 里）。"""
        names = [name for name, _ in self.detected_secret_env_items()]
        return {
            "secret_env_count": len(names),
            "secret_env_names": names,
        }

    def redact_text(self, text):
        """把字符串中所有 secret 值替换成 <redacted>。

        关键细节：按值的长度倒序替换。原因：假设有两个 secret——
        "abcdef" 和 "abcdef_extra"。如果先替换短的，长的内部就会出现
        "<redacted>_extra" 的残骸；先替换长的就不会。
        """
        text = str(text)
        for _, value in sorted(self.detected_secret_env_items(), key=lambda item: len(item[1]), reverse=True):
            text = text.replace(value, REDACTED_VALUE)
        return text

    def redact_artifact(self, value, key=None):
        """递归脱敏：对字典/列表/字符串都做处理，让任意结构的 trace 数据都安全。

        两条规则：
        1. dict 的 key 是 secret 名字 → 整个 value 直接替换为 <redacted>；
        2. 字符串 value → 走 redact_text 做内容级替换。

        非字符串/容器类型（int/bool/None 等）原样返回，保持类型不变。
        """
        if key and self.is_secret_env_name(key):
            return REDACTED_VALUE
        if isinstance(value, dict):
            return {
                str(item_key): self.redact_artifact(item_value, key=item_key)
                for item_key, item_value in value.items()
            }
        if isinstance(value, list):
            return [self.redact_artifact(item, key=key) for item in value]
        if isinstance(value, tuple):
            # tuple 输出成 list：JSON 序列化时反正都是 array，统一更省心
            return [self.redact_artifact(item, key=key) for item in value]
        if isinstance(value, str):
            redacted = self.redact_text(value)
            return redacted
        return value

    def shell_env(self):
        """构造 run_shell 子进程要用的环境变量 dict（白名单过滤）。

        只把 `shell_env_allowlist` 里的变量原样保留下来，其余一律不传。
        然后强制把 PWD 设成仓库根，再兜底确保 PATH 一定存在
        （否则 shell 会找不到 ls/grep 等基础命令）。

        副作用：所有 secret 默认会被这层白名单挡掉，不会进子进程的环境。
        """
        env = {
            name: os.environ[name]
            for name in self.shell_env_allowlist
            if name in os.environ
        }
        # 强制 PWD = 仓库根，避免子进程依赖 cwd 时拿到一个奇怪的目录
        env["PWD"] = str(self.root)
        # PATH 必须有，否则连 sh 内部命令都跑不起来
        if "PATH" not in env and os.environ.get("PATH"):
            env["PATH"] = os.environ["PATH"]
        return env

    def prompt_metadata(self, user_message, prompt):
        _, metadata = self._build_prompt_and_metadata(user_message)
        return metadata

    def _build_prompt_and_metadata(self, user_message):
        """组装本轮 prompt + 富 metadata 的统一入口。

        三步：
        1) refresh_prefix      → 工作区变了就重建 prefix；
        2) evaluate_resume_state → 重新评估 checkpoint 健康度；
        3) context_manager.build → 真正按预算拼 prompt。

        然后把"prompt cache 状态、各段长度、resume 状态、检测到的 secret"
        统统打进 metadata dict，trace/report 都靠它解释这一轮 prompt 的来龙去脉。
        """
        refresh = self.refresh_prefix()
        self.resume_state = self.evaluate_resume_state()
        prompt, metadata = self.context_manager.build(user_message)
        # 这里把"这轮 prompt 是怎么拼出来的"连同缓存相关状态一起记下来，
        # 后面 trace/report 才能解释清楚：为什么这一轮 prefix 变了、缓存有没有命中。
        metadata.update(
            {
                "prefix_chars": len(self.prefix),
                "workspace_chars": len(self.workspace.text()),
                "memory_chars": len(self.memory_text()),
                "history_chars": len(self.history_text()),
                "request_chars": len(user_message),
                "tool_count": len(self.tools),
                "workspace_docs": len(self.workspace.project_docs),
                "recent_commits": len(self.workspace.recent_commits),
                "prefix_hash": self.prefix_state.hash,
                "prompt_cache_key": self.prefix_state.hash,
                "workspace_fingerprint": self.prefix_state.workspace_fingerprint,
                "tool_signature": self.prefix_state.tool_signature,
                "workspace_changed": refresh["workspace_changed"],
                "prefix_changed": refresh["prefix_changed"],
                "prompt_cache_supported": bool(getattr(self.model_client, "supports_prompt_cache", False)),
                "resume_status": self.resume_state.get("status", CHECKPOINT_NONE_STATUS),
                "stale_summary_invalidations": int(self.resume_state.get("stale_summary_invalidations", 0)),
                "stale_paths": list(self.resume_state.get("stale_paths", [])),
                "runtime_identity_mismatch_fields": list(self.resume_state.get("runtime_identity_mismatch_fields", [])),
            }
        )
        metadata.update(self.detected_secret_env_summary())
        return prompt, metadata

    def emit_trace(self, task_state, event, payload=None):
        """统一的事件落 trace 入口：先脱敏，再加事件名 + 时间戳，再追加写。

        所有写到 trace.jsonl 的事件都必须经过这里，这样 secret 才能被
        集中拦截。直接写 run_store 是不允许的（除非你确定 payload 已脱敏）。
        """
        payload = self.redact_artifact(payload or {})
        payload["event"] = event
        payload["created_at"] = now()
        # trace 是运行中的逐事件时间线，适合回答"这一轮 agent 到底做了什么"。
        self.run_store.append_trace(task_state, payload)
        return payload

    def capture_workspace_snapshot(self):
        """对仓库下所有文件做 SHA256，返回 {posix_path: sha256_hex} 字典。

        用途：run_tool 在执行 risky 工具前后各拍一份，diff 一下就知道
        这次工具调用到底改了哪些文件（即便工具文本结果没明确说明）。

        过滤规则与其他文件遍历一致：跳过 .git / .venv / .cobot / .pico / __pycache__
        等噪声目录，否则 .git 内 pack 文件随便就上 GB。
        """
        snapshot = {}
        for path in self.root.rglob("*"):
            try:
                relative_parts = path.relative_to(self.root).parts
            except ValueError:
                # 通常发生在符号链接指向仓库外：直接跳过
                continue
            if any(part in IGNORED_PATH_NAMES for part in relative_parts):
                continue
            if not path.is_file():
                continue
            try:
                snapshot[path.relative_to(self.root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            except Exception:
                # 单个文件读失败（权限、大小限制等）不影响整体快照
                continue
        return snapshot

    @staticmethod
    def diff_workspace_snapshots(before, after):
        """比较两份快照，返回 (changed_paths, summaries)。

        summaries 形如 ["created:foo.py", "modified:bar.py", "deleted:old.py"]，
        进 trace 后用于回答"这一步工具具体做了什么文件变更"。
        """
        changed_paths = []
        summaries = []
        all_paths = sorted(set(before) | set(after))
        for path in all_paths:
            if before.get(path) == after.get(path):
                continue
            changed_paths.append(path)
            if path not in before:
                summaries.append(f"created:{path}")
            elif path not in after:
                summaries.append(f"deleted:{path}")
            else:
                summaries.append(f"modified:{path}")
        return changed_paths, summaries

    def create_checkpoint(self, task_state, user_message, trigger):
        """打一个新 checkpoint：每次工具执行 / 异常 / 完成都会调一次。

        参数：
        - task_state: 当前 ask 的状态机对象，提供 final_answer/stop_reason/last_tool
        - user_message: 用户这一轮的输入，作为 checkpoint 的 current_goal
        - trigger: 字符串，标明这次打点的触发原因
                   （tool_executed / freshness_mismatch / workspace_mismatch
                    / context_reduction / run_finished 等）

        副作用：
        - 在 session.checkpoints.items 里新增一个 checkpoint
        - session.checkpoints.current_id 指向新的 checkpoint_id
        - task_state.checkpoint_id 也同步记录（report 里能查到）
        - 立即落盘 session

        关键字段：
        - key_files / freshness：当前最近接触的文件 + 它们的 SHA256，
          下次 resume 时用这两个判断"文件是否还新鲜"。
        - runtime_identity：当前的运行参数全集，用于 mismatch 检测。
        - parent_checkpoint_id：形成一条 checkpoint 链，便于"回溯一步"。
        """
        state = self.checkpoint_state()
        current = self.current_checkpoint()
        # 用 8 位 uuid 后缀，足够区分；前缀 "ckpt_" 让人眼好认
        checkpoint_id = "ckpt_" + uuid.uuid4().hex[:8]

        # 把"最近接触的文件 + 当前 SHA256"双份记下来：
        # - key_files 是结构化的列表（resume 时遍历检查）
        # - freshness 是 dict 形式（其它代码路径有时直接索引）
        key_files = []
        freshness = {}
        for path in self.memory.to_dict()["working"]["recent_files"]:
            file_freshness = memorylib.file_freshness(path, self.root)
            freshness[path] = file_freshness
            key_files.append({"path": path, "freshness": file_freshness})

        checkpoint = {
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": current.get("checkpoint_id", "") if current else "",
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "created_at": now(),
            "current_goal": str(user_message),
            # 只在已经有 final_answer 时才记 completed；中途 checkpoint 这一项是空
            "completed": [task_state.final_answer] if task_state.final_answer else [],
            "excluded": [],
            # blocker：完成态 / 空 stop_reason 都不算 blocker；其它原因（错误、超时等）当 blocker
            "current_blocker": "" if str(task_state.stop_reason or "") in ("", "final_answer_returned") else str(task_state.stop_reason),
            "next_step": self.infer_next_step(task_state),
            "key_files": key_files,
            "freshness": freshness,
            # summary 只截前 120 字，让 checkpoint 列表浏览时一眼能扫
            "summary": f"{trigger}: {clip(str(user_message), 120)}",
            "runtime_identity": self.current_runtime_identity(),
        }
        state["items"][checkpoint_id] = checkpoint
        state["current_id"] = checkpoint_id
        task_state.checkpoint_id = checkpoint_id
        # session 顶层 runtime_identity 同步，供下次启动直接读
        self.session["runtime_identity"] = checkpoint["runtime_identity"]
        self.session_path = self.session_store.save(self.session)
        return checkpoint

    def infer_next_step(self, task_state):
        """根据当前状态推断"下一步该做什么"，渲染进 checkpoint。

        这段文字会在 prompt 中以 "Next step: ..." 的形式出现，
        给模型一个继续推进的提示，避免它 resume 后无所适从。

        策略很朴素，刻意保持可解释：
        - 已完成 → "No next step recorded."
        - 步数耗尽 → 提示从 checkpoint 续作
        - 有上一步工具名 → 提示在它后面继续决策
        - 兜底 → 通用的"continue from checkpoint"
        """
        if task_state.status == "completed":
            return "No next step recorded."
        if task_state.stop_reason == "step_limit_reached":
            return "Resume from the latest checkpoint and continue the task."
        if task_state.last_tool:
            return f"Decide the next action after {task_state.last_tool}."
        return "Continue the task from the latest checkpoint."

    def update_memory_after_tool(self, name, args, result):
        """把少量高价值工具结果沉淀到 working memory。

        为什么存在：
        并不是每个工具结果都值得长期带进下一轮 prompt。完整结果已经进了
        `history`，这里只挑少量“下一轮大概率还会用到”的事实做提纯，
        例如最近读写过哪些文件、某个文件读出来的短摘要。

        输入 / 输出：
        - 输入：工具名 `name`、参数 `args`、执行结果 `result`
        - 输出：无显式返回值，副作用是更新 `self.memory`

        在 agent 链路里的位置：
        它发生在 `run_tool()` 真正执行完工具之后、下一轮 prompt 组装之前。
        也就是说：工具结果先进入完整历史，再由这个函数择优沉淀成轻量记忆。
        """
        if not self.feature_enabled("memory"):
            return
        path = args.get("path")
        if not path:
            return

        canonical_path = self.memory.canonical_path(path)
        # 不是所有工具结果都进入工作记忆。
        # 读文件会生成摘要；写文件/patch 会让旧摘要失效，因为它们可能过期了。
        if name in {"read_file", "write_file", "patch_file"}:
            self.memory.remember_file(canonical_path)
        if name == "read_file":
            summary = memorylib.summarize_read_result(result)
            self.memory.set_file_summary(canonical_path, summary)
            self.memory.append_note(summary, tags=(canonical_path,), source=canonical_path)
        elif name in {"write_file", "patch_file"}:
            self.memory.invalidate_file_summary(canonical_path)

    def note_tool(self, name, args, result):
        """update_memory_after_tool 的对外别名，保留更通俗的名字。"""
        self.update_memory_after_tool(name, args, result)

    def record_process_note_for_tool(self, name, metadata):
        """工具失败 / 部分成功 / 被拒时，往 episodic 笔记里写一条"流程提示"。

        这是给**下一轮的模型自己看**的复盘信息：
        - 让模型在下一轮 prompt 的 Memory 段看到 "上一步发生了什么坏事"；
        - 避免它在没意识到失败的情况下又重复同样的尝试；
        - tags 里带 "process" + 状态 + 路径，便于 retrieval 召回。

        只在三种"出问题"状态下产生笔记，"ok" 不写（避免噪声）。
        """
        status = str(metadata.get("tool_status", "")).strip()
        if status not in {"partial_success", "error", "rejected"}:
            return
        affected_paths = [str(path).strip() for path in metadata.get("affected_paths", []) if str(path).strip()]
        path_text = ", ".join(affected_paths) or "workspace"
        if status == "partial_success":
            text = f"{name} partial_success on {path_text}; inspect diff before retry"
        elif status == "error":
            text = f"{name} error on {path_text}; check the failure before retry"
        else:
            text = f"{name} rejected; choose a different action before retry"
        # tags 里把状态和路径都带上，方便 retrieval 召回时按 tag 精确命中
        tags = ["process", status, *affected_paths]
        # kind="process"：与普通的 "episodic" 区分开，未来可以做差异化展示
        self.memory.append_note(text, tags=tuple(tags), source=name, kind="process")
        self.session["memory"] = self.memory.to_dict()

    def reject_durable_reason(self, note_text):
        """判断「这一行是否应该被拒绝沉淀进长期记忆」，返回拒绝原因或空串。

        返回值非空就是拒绝。设计了四道拒绝闸：
        1. 空文本 → "empty"
        2. 含 <redacted> 或长得像 secret → "secret_shaped"（防泄漏）
        3. 看起来是 checkpoint 字段（current goal、关键文件、当前目标等） → "transient_task_state"
           （这些是任务过程态，不是"长期事实"，不该进 durable）
        4. 含 stdout/stderr/traceback/exit_code 这类工具输出关键词，
           或长度 > 220 → "noisy_output"
        """
        text = str(note_text or "").strip()
        lowered = text.lower()
        if not text:
            return "empty"
        # secret 防御：哪怕已经被 redact 过，也别让 <redacted> 字面残留进长期记忆
        if REDACTED_VALUE in text or SECRET_SHAPED_TEXT_PATTERN.search(text):
            return "secret_shaped"
        # 这些前缀看起来像"任务进度面板"的字段，不该当作长期事实
        checkpoint_like_prefixes = (
            "current goal",
            "current blocker",
            "next step",
            "current phase",
            "key files",
            "freshness",
            "当前目标",
            "当前卡点",
            "下一步",
            "当前阶段",
            "关键文件",
            "已完成",
            "已排除",
        )
        if any(lowered.startswith(prefix) for prefix in checkpoint_like_prefixes):
            return "transient_task_state"
        # 工具输出关键词或长尾文本：典型的 noise，不适合长期保留
        if re.search(r"(?i)\b(stdout|stderr|traceback|exit_code)\b", text) or len(text) > 220:
            return "noisy_output"
        return ""

    def extract_durable_promotions(self, user_message, final_answer):
        """从 (用户消息, 模型最终回答) 中抽出可以沉淀进长期记忆的条目。

        两道门：
        1. 用户消息必须包含「记住/保存/sustain/...」之类**意图词**
           （DURABLE_MEMORY_INTENT_*_PATTERN）。
           没有这个意图词就直接返回 ([], [])，杜绝模型私自把普通对话沉淀。
        2. final_answer 里的某一行必须匹配
           DURABLE_MEMORY_LINE_PATTERNS（"项目约定: xxx"、"Decision: xxx" 等）。
           匹配后还要过 reject_durable_reason 过滤一遍。

        返回 (promotions, rejections)：
        - promotions: [("project-conventions", "Build uses uv sync"), ...]
        - rejections: ["project-conventions:secret_shaped", ...]
          （主题:原因 的字符串，直接进 trace 里）
        """
        user_text = str(user_message or "")
        # 第一道门：用户没说"记住"之类意图词，直接拒绝
        if not (DURABLE_MEMORY_INTENT_PATTERN.search(user_text) or DURABLE_MEMORY_INTENT_ZH_PATTERN.search(user_text)):
            return [], []
        promotions = []
        rejections = []
        for line in str(final_answer or "").splitlines():
            text = line.strip()
            if not text or REDACTED_VALUE in text:
                continue
            for topic, pattern in DURABLE_MEMORY_LINE_PATTERNS:
                match = pattern.match(text)
                if not match:
                    continue
                note_text = match.group(1).strip()
                if note_text:
                    # 第二道门：内容自身是否安全 / 是否 noise
                    reason = self.reject_durable_reason(note_text)
                    if reason:
                        rejections.append(f"{topic}:{reason}")
                        break
                    promotions.append((topic, note_text))
                # 一行最多匹配一个主题（外层 break）
                break
        return promotions, rejections

    def promote_durable_memory(self, user_message, final_answer):
        """把这一轮的 final_answer 中可沉淀的条目落盘到长期记忆。

        被 ask() 在三个时刻调用：
        1. 模型给出 <final> 后；
        2. 触发 step_limit；
        3. 触发 retry_limit。

        三个返回项都会缓存到 self.last_durable_*，最终写进 report：
        - promoted   实际写入的条目
        - rejections 被拒收的条目（含原因）
        - superseded 被同主语条目顶掉的旧条目
        """
        promotions, rejections = self.extract_durable_promotions(user_message, final_answer)
        promoted, superseded = self.memory.promote_durable(promotions)
        self.session["memory"] = self.memory.to_dict()
        self.last_durable_promotions = promoted
        self.last_durable_rejections = rejections
        self.last_durable_superseded = superseded
        return promoted, rejections, superseded

    def ask(self, user_message):
        """执行一次完整的 agent 回合，直到产出最终答案或命中停止条件。

        为什么存在：
        `ask()` 是整个 runtime 的总调度器。它把“用户提一个请求”扩展成一条
        可持续推进的控制循环：记录会话、组 prompt、调用模型、执行工具、
        写 trace/report、更新状态，直到模型给出最终答案或系统主动停下。

        输入 / 输出：
        - 输入：`user_message`，即用户这一次的任务描述
        - 输出：字符串形式的最终回答；如果中途达到步数上限或重试上限，
          返回的是一条停止原因说明

        在 agent 链路里的位置：
        它是 CLI 和底层工具/模型之间的核心桥梁。CLI 收到用户输入后基本只做
        一件事：调用 `agent.ask()`。而 `ask()` 内部再去驱动 `ContextManager`
        组 prompt、`model_client.complete()` 调模型、`run_tool()` 执行动作。
        如果新人想理解 cobot 是怎么“从一句话跑成一个 agent 流程”的，
        这里就是最关键的入口。
        """
        run_started_at = time.monotonic()
        self.memory.set_task_summary(user_message)
        self.record({"role": "user", "content": user_message, "created_at": now()})

        task_state = TaskState.create(run_id=self.new_run_id(), task_id=self.new_task_id(), user_request=user_message)
        task_state.resume_status = self.resume_state.get("status", CHECKPOINT_NONE_STATUS)
        self.current_task_state = task_state
        self.current_run_dir = self.run_store.start_run(task_state)
        self.emit_trace(
            task_state,
            "run_started",
            {
                "task_id": task_state.task_id,
                "user_request": clip(user_message, 300),
            },
        )

        tool_steps = 0
        attempts = 0
        max_attempts = max(self.max_steps * 3, self.max_steps + 4)

        # 这是 agent 的主循环，可以按“感知 -> 决策 -> 行动 -> 记录”来理解：
        # 1. 感知：重新组 prompt，把当前状态整理给模型看
        # 2. 决策：让模型返回一个工具调用，或一个最终答案
        # 3. 行动：如果是工具调用，就执行工具
        # 4. 记录：把结果写回 history / task_state / trace / memory
        # 然后进入下一轮，直到停机条件满足
        while tool_steps < self.max_steps and attempts < max_attempts:
            attempts += 1
            task_state.record_attempt()
            self.run_store.write_task_state(task_state)
            prompt_started_at = time.monotonic()
            prompt, prompt_metadata = self._build_prompt_and_metadata(user_message)
            self.emit_trace(
                task_state,
                "prompt_built",
                {
                    "prompt_metadata": prompt_metadata,
                    "duration_ms": int((time.monotonic() - prompt_started_at) * 1000),
                },
            )
            #创建检查点，文件发生变化时触发
            if prompt_metadata.get("resume_status") == CHECKPOINT_PARTIAL_STALE_STATUS:
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="freshness_mismatch")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "freshness_mismatch",
                    },
                )
            #创建检查点，运行参数发生变化时触发
            elif prompt_metadata.get("resume_status") == CHECKPOINT_WORKSPACE_MISMATCH_STATUS:
                self.emit_trace(
                    task_state,
                    "runtime_identity_mismatch",
                    {
                        "fields": list(prompt_metadata.get("runtime_identity_mismatch_fields", [])),
                    },
                )
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="workspace_mismatch")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "workspace_mismatch",
                    },
                )
            #创建检查点，上下文减少时触发
            if prompt_metadata.get("budget_reductions"):
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="context_reduction")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "context_reduction",
                    },
                )
            self.emit_trace(
                task_state,
                "model_requested",
                {
                    "attempts": task_state.attempts,
                    "tool_steps": task_state.tool_steps,
                    "prompt_cache_key": prompt_metadata.get("prompt_cache_key"),
                },
            )
            prompt_cache_key = None
            prompt_cache_retention = None
            if getattr(self.model_client, "supports_prompt_cache", False):
                # 只有后端明确支持时，才把稳定前缀的 hash 作为 cache key 发出去。
                prompt_cache_key = prompt_metadata.get("prompt_cache_key")
                prompt_cache_retention = "in_memory"
            model_started_at = time.monotonic()
            #调用模型
            raw = self.model_client.complete(
                prompt,
                self.max_new_tokens,
                prompt_cache_key=prompt_cache_key,
                prompt_cache_retention=prompt_cache_retention,
            )
            completion_metadata = dict(getattr(self.model_client, "last_completion_metadata", {}) or {})
            if completion_metadata:
                # 把后端返回的 usage/cache 统计并回 prompt_metadata，
                # 方便统一写入 report 和 trace。
                prompt_metadata.update(completion_metadata)
            self.last_completion_metadata = completion_metadata
            self.last_prompt_metadata = prompt_metadata
            #解析模型输出
            kind, payload = self.parse(raw)
            self.emit_trace(
                task_state,
                "model_parsed",
                {
                    "kind": kind,
                    "completion_metadata": completion_metadata,
                    "duration_ms": int((time.monotonic() - model_started_at) * 1000),
                },
            )
            #执行工具
            if kind == "tool":
                tool_steps += 1
                name = payload.get("name", "")
                args = payload.get("args", {})
                task_state.record_tool(name)
                tool_started_at = time.monotonic()
                result = self.run_tool(name, args)
                self.record(
                    {
                        "role": "tool",
                        "name": name,
                        "args": args,
                        "content": result,
                        "created_at": now(),
                    }
                )
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "tool_executed",
                    {
                        "name": name,
                        "args": args,
                        "result": clip(result, 500),
                        "duration_ms": int((time.monotonic() - tool_started_at) * 1000),
                        **dict(self._last_tool_result_metadata or {}),
                    },
                )
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="tool_executed")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "tool_executed",
                    },
                )
                continue
            #模型意识到说错了，重试
            if kind == "retry":
                self.record({"role": "assistant", "content": payload, "created_at": now()})
                self.run_store.write_task_state(task_state)
                continue

            final = (payload or raw).strip()
            self.record({"role": "assistant", "content": final, "created_at": now()})
            task_state.finish_success(final)
            self.promote_durable_memory(user_message, final)
            checkpoint = self.create_checkpoint(task_state, user_message, trigger="run_finished")
            self.run_store.write_task_state(task_state)
            self.emit_trace(
                task_state,
                "checkpoint_created",
                {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "run_finished",
                },
            )
            self.emit_trace(
                task_state,
                "run_finished",
                {
                    "status": task_state.status,
                    "stop_reason": task_state.stop_reason,
                    "final_answer": final,
                    "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
                },
            )
            self.run_store.write_report(task_state, self.redact_artifact(self.build_report(task_state)))
            return final

        #达到最大尝试次数，停止
        if attempts >= max_attempts and tool_steps < self.max_steps:
            final = "Stopped after too many malformed model responses without a valid tool call or final answer."
            task_state.stop_retry_limit(final)
        else:
            final = "Stopped after reaching the step limit without a final answer."
            task_state.stop_step_limit(final)
        self.record({"role": "assistant", "content": final, "created_at": now()})
        self.promote_durable_memory(user_message, final)
        self.run_store.write_task_state(task_state)
        checkpoint = self.create_checkpoint(task_state, user_message, trigger=task_state.stop_reason or "run_stopped")
        self.emit_trace(
            task_state,
            "checkpoint_created",
            {
                "checkpoint_id": checkpoint["checkpoint_id"],
                "trigger": task_state.stop_reason or "run_stopped",
            },
        )
        self.emit_trace(
            task_state,
            "run_finished",
            {
                "status": task_state.status,
                "stop_reason": task_state.stop_reason,
                "final_answer": final,
                "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
            },
        )
        self.run_store.write_report(task_state, self.redact_artifact(self.build_report(task_state)))
        return final

    def run_tool(self, name, args):
        """执行一次工具调用，并在执行前后套上完整护栏。

        为什么存在：
        在 agent 系统里，真正危险的不是“模型会不会想调用工具”，而是
        “平台有没有在执行前把边界守住”。这个函数就是工具层的总闸口：
        所有工具调用都必须先经过它，不能让模型直接碰到底层函数。

        输入 / 输出：
        - 输入：工具名 `name`，参数字典 `args`
        - 输出：字符串结果。无论是成功结果还是错误信息，都会统一返回文本，
          这样模型下一轮都能继续消费这份反馈。

        在 agent 链路里的位置：
        它位于 `ask()` 的“模型决定要调用工具”之后，是控制循环里真正把模型
        意图落到外部世界的一步。因此这里串起了几乎所有安全与可控设计：
        工具是否存在、参数是否合法、是否重复、是否需要审批、执行结果是否裁剪、
        是否需要回写记忆。
        """
        # 工具执行不是“直接调函数”，而是一条带护栏的流水线：
        # 工具是否存在 -> 参数是否合法 -> 是否重复调用 -> 是否通过审批
        # -> 真正执行 -> 更新记忆。
        tool = self.tools.get(name)
        if tool is None:
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "unknown_tool",
                "security_event_type": "",
                "risk_level": "high",
                "read_only": False,
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: unknown tool '{name}'"
        try:
            self.validate_tool(name, args)
        except Exception as exc:
            example = self.tool_example(name)
            message = f"error: invalid arguments for {name}: {exc}"
            if example:
                message += f"\nexample: {example}"
            security_event_type = "path_escape" if "path escapes workspace" in str(exc) else ""
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "invalid_arguments",
                "security_event_type": security_event_type,
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return message
        if self.repeated_tool_call(name, args):
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "repeated_identical_call",
                "security_event_type": "",
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: repeated identical tool call for {name}; choose a different tool or return a final answer"
        if tool["risky"] and not self.approve(name, args):
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "approval_denied",
                "security_event_type": "read_only_block" if self.read_only else "approval_denied",
                "risk_level": "high",
                "read_only": False,
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: approval denied for {name}"
        before_snapshot = self.capture_workspace_snapshot() if tool["risky"] else {}
        after_snapshot = before_snapshot
        try:
            result = clip(tool["run"](args))
            after_snapshot = self.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = self.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)
            tool_status = "ok"
            tool_error_code = ""
            if name == "run_shell":
                match = re.search(r"exit_code:\s*(-?\d+)", result)
                exit_code = int(match.group(1)) if match else 0
                if exit_code != 0 and workspace_changed:
                    tool_status = "partial_success"
                    tool_error_code = "tool_partial_success"
                elif exit_code != 0:
                    tool_status = "error"
                    tool_error_code = "tool_failed"
            self.update_memory_after_tool(name, args, result)
            self._last_tool_result_metadata = {
                "tool_status": tool_status,
                "tool_error_code": tool_error_code,
                "security_event_type": "",
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": affected_paths,
                "workspace_changed": workspace_changed,
                "workspace_fingerprint": self.workspace.fingerprint(),
                "diff_summary": diff_summary,
            }
            self.record_process_note_for_tool(name, self._last_tool_result_metadata)
            return result
        except Exception as exc:
            after_snapshot = self.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = self.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)
            security_event_type = "path_escape" if "path escapes workspace" in str(exc) else ""
            self._last_tool_result_metadata = {
                "tool_status": "partial_success" if workspace_changed else "error",
                "tool_error_code": "tool_partial_success" if workspace_changed else "tool_failed",
                "security_event_type": security_event_type,
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": affected_paths,
                "workspace_changed": workspace_changed,
                "workspace_fingerprint": self.workspace.fingerprint(),
                "diff_summary": diff_summary,
            }
            self.record_process_note_for_tool(name, self._last_tool_result_metadata)
            return f"error: tool {name} failed: {exc}"

    def repeated_tool_call(self, name, args):
        # agent 很常见的一种坏循环，是在没有新信息的情况下反复发起同一调用。
        # 这里提前挡掉最简单的这种循环。
        tool_events = [item for item in self.session["history"] if item["role"] == "tool"]
        if len(tool_events) < 2:
            return False
        recent = tool_events[-2:]
        return all(item["name"] == name and item["args"] == args for item in recent)

    @staticmethod
    def new_task_id():
        return "task_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    @staticmethod
    def new_run_id():
        return "run_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    def build_report(self, task_state):
        # report 是一次运行的最终摘要；
        # 和 trace 的区别在于，trace 关注过程，report 关注结果与关键指标。
        return {
            "run_id": task_state.run_id,
            "task_id": task_state.task_id,
            "status": task_state.status,
            "stop_reason": task_state.stop_reason,
            "final_answer": task_state.final_answer,
            "tool_steps": task_state.tool_steps,
            "attempts": task_state.attempts,
            "checkpoint_id": task_state.checkpoint_id,
            "resume_status": task_state.resume_status,
            "task_state": task_state.to_dict(),
            "prompt_metadata": self.last_prompt_metadata,
            "durable_promotions": list(self.last_durable_promotions),
            "durable_rejections": list(self.last_durable_rejections),
            "durable_superseded": list(self.last_durable_superseded),
            "redacted_env": self.detected_secret_env_summary(),
        }

    def tool_example(self, name):
        return toolkit.tool_example(name)

    def validate_tool(self, name, args):
        """把通用工具校验和 runtime 级额外约束串起来。

        toolkit.validate_tool 是「工具自身参数语义」的检查；
        这里再额外加 runtime 级别的全局约束：
        - delegate 必须满足 depth < max_depth（虽然 build_tool_registry 已经判断过，
          但这里是双保险，防止外部直接调到这条路径）。
        """
        toolkit.validate_tool(self, name, args)
        if name == "delegate":
            if self.depth >= self.max_depth:
                raise ValueError("delegate depth exceeded")

    # ---- 一组单方法 thin wrapper：把 toolkit 函数挂到 self 上，让外部代码
    # 可以写 `agent.tool_read_file(args)` 而不是 `toolkit.tool_read_file(agent, args)`。
    # 主要是给单元测试 / 快速调试用，主路径走 self.tools[name]["run"]。
    def tool_list_files(self, args):
        return toolkit.tool_list_files(self, args)

    def tool_read_file(self, args):
        return toolkit.tool_read_file(self, args)

    def tool_search(self, args):
        return toolkit.tool_search(self, args)

    def tool_run_shell(self, args):
        return toolkit.tool_run_shell(self, args)

    def tool_write_file(self, args):
        return toolkit.tool_write_file(self, args)

    def tool_patch_file(self, args):
        return toolkit.tool_patch_file(self, args)

    def tool_delegate(self, args):
        return toolkit.tool_delegate(self, args)

    def approve(self, name, args):
        """根据 approval_policy 决定是否放行一个 risky 工具调用。

        策略矩阵：
        - read_only=True              → 一律拒绝（即使是 ask 模式）
        - approval_policy="auto"      → 一律放行
        - approval_policy="never"     → 一律拒绝
        - approval_policy="ask"（默认）→ 通过 stdin 询问 y/N

        非交互场景（pipe/stdin 关闭）下 input() 会抛 EOFError，
        这种情况按"拒绝"处理，避免 agent 一直挂着等不到回答。

        注意：safe 工具不会走到这里（run_tool 里只对 risky 工具调 approve）。
        """
        if self.read_only:
            return False
        if self.approval_policy == "auto":
            return True
        if self.approval_policy == "never":
            return False
        try:
            answer = input(f"approve {name} {json.dumps(args, ensure_ascii=True)}? [y/N] ")
        except EOFError:
            # stdin 关闭时按"拒绝"语义返回，避免子进程僵死
            return False
        return answer.strip().lower() in {"y", "yes"}

    @staticmethod
    def parse(raw):
        """把模型原始输出解析成 runtime 可执行的动作或最终答案。

        为什么存在：
        模型输出首先是自然语言文本，而 runtime 需要的是结构化决策：
        “这是工具调用”还是“这是最终答案”。如果没有这层解析，后面的工具校验、
        审批和执行链路就没法可靠工作。

        输入 / 输出：
        - 输入：模型返回的原始文本 `raw`
        - 输出：`(kind, payload)`，其中 `kind` 可能是 `tool`、`final`、`retry`

        在 agent 链路里的位置：
        它位于 `model_client.complete()` 之后、`run_tool()` 之前，是模型输出
        进入平台控制流的第一道结构化关口。
        """
        raw = str(raw)
        # 这里支持两种工具格式：
        # 1. <tool>...</tool> 里包 JSON，适合简短调用
        # 2. XML 风格属性/子标签，适合写文件这类多行内容
        if "<tool>" in raw and ("<final>" not in raw or raw.find("<tool>") < raw.find("<final>")):
            body = Cobot.extract(raw, "tool")
            try:
                payload = json.loads(body)
            except Exception:
                return "retry", Cobot.retry_notice("model returned malformed tool JSON")
            if not isinstance(payload, dict):
                return "retry", Cobot.retry_notice("tool payload must be a JSON object")
            if not str(payload.get("name", "")).strip():
                return "retry", Cobot.retry_notice("tool payload is missing a tool name")
            args = payload.get("args", {})
            if args is None:
                payload["args"] = {}
            elif not isinstance(args, dict):
                return "retry", Cobot.retry_notice()
            return "tool", payload
        if "<tool" in raw and ("<final>" not in raw or raw.find("<tool") < raw.find("<final>")):
            payload = Cobot.parse_xml_tool(raw)
            if payload is not None:
                return "tool", payload
            return "retry", Cobot.retry_notice()
        if "<final>" in raw:
            final = Cobot.extract(raw, "final").strip()
            if final:
                return "final", final
            return "retry", Cobot.retry_notice("model returned an empty <final> answer")
        raw = raw.strip()
        if raw:
            return "final", raw
        return "retry", Cobot.retry_notice("model returned an empty response")

    @staticmethod
    def retry_notice(problem=None):
        """生成「请重新规整输出格式」的提示文本，当作 user role 喂回模型。

        关键设计：
        - 文本里明确告诉模型期待的两种合法格式（`<tool>`/`<final>`）；
        - 顺便给出多行 `write_file` 的标准用法，避免模型把 JSON 里塞多行字符串
          时反复转义 `\n` 导致解析失败。

        runtime 在 parse() 解析失败、模型空回复、JSON 解析异常时都会返回这条文本。
        """
        prefix = "Runtime notice"
        if problem:
            prefix += f": {problem}"
        else:
            prefix += ": model returned malformed tool output"
        return (
            f"{prefix}. Reply with a valid <tool> call or a non-empty <final> answer. "
            'For multi-line files, prefer <tool name="write_file" path="file.py"><content>...</content></tool>.'
        )

    @staticmethod
    def parse_xml_tool(raw):
        """解析 XML 风格的工具调用。

        支持两种参数来源：
        1) 标签属性  `<tool name="write_file" path="x.py">...</tool>`
        2) 子标签    `<tool ...><content>多行...</content></tool>`

        多行文本（write_file 的 content / patch_file 的 old/new_text 等）放进
        子标签里更省心，因为不用转义换行符。

        额外的便利：
        - `<tool name="write_file" path="x.py">直接是文件内容</tool>`
          也兼容（body 整体当作 content）；
        - delegate 的 task 同样兼容这种"裸 body"形式。

        返回 {"name": ..., "args": ...} 或 None。
        """
        # re.S 让 . 匹配换行；非贪婪 .*? 避免吞掉后面的 </tool>
        match = re.search(r"<tool(?P<attrs>[^>]*)>(?P<body>.*?)</tool>", raw, re.S)
        if not match:
            return None
        attrs = Cobot.parse_attrs(match.group("attrs"))
        name = str(attrs.pop("name", "")).strip()
        if not name:
            return None

        body = match.group("body")
        args = dict(attrs)
        # 已知的多行字段：从子标签里抽
        for key in ("content", "old_text", "new_text", "command", "task", "pattern", "path"):
            if f"<{key}>" in body:
                args[key] = Cobot.extract_raw(body, key)

        body_text = body.strip("\n")
        # 兜底：write_file 没显式写 <content> 子标签，直接把 body 当 content
        if name == "write_file" and "content" not in args and body_text:
            args["content"] = body_text
        if name == "delegate" and "task" not in args and body_text:
            args["task"] = body_text.strip()
        return {"name": name, "args": args}

    @staticmethod
    def parse_attrs(text):
        """从 `<tool ...>` 的属性字符串里抽出 key="value" 列表。

        同时支持单引号和双引号；仅识别 ASCII identifier 名字。
        不支持转义（"\\""），但模型几乎不会写出需要转义的属性值。
        """
        attrs = {}
        for match in re.finditer(r"""([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""", text):
            attrs[match.group(1)] = match.group(2) if match.group(2) is not None else match.group(3)
        return attrs

    @staticmethod
    def extract(text, tag):
        """从 `text` 中抽取 `<tag>...</tag>` 之间的内容（已 strip）。

        鲁棒处理：
        - 找不到开标签 → 直接返回原文（让上层自己决定怎么办）；
        - 找不到关闭标签 → 返回从开标签之后到末尾的所有内容（容忍模型遗漏闭合）。

        注意 strip：用于 <final>...</final> 之类需要"干净文本"的场合。
        """
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:].strip()
        return text[start:end].strip()

    @staticmethod
    def extract_raw(text, tag):
        """与 extract 同语义，但**不 strip**：保留原始空白/换行。

        多行文本（文件内容、patch old/new_text）必须用这个版本，
        否则末尾换行会被吃掉，导致写出的文件结尾无换行。
        """
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:]
        return text[start:end]

    def reset(self):
        """清空 history 和 memory，但保留 session id。

        用于 "/reset" 这类交互式命令：让用户在不换 session id 的前提下
        擦掉这一段对话，重新开始。注意：
        - checkpoints / runtime_identity / resume_state 没动，
          因为它们和"运行身份"绑定，不应该被对话级 reset 影响。
        """
        self.session["history"] = []
        self.session["memory"].clear()
        self.session["memory"].update(memorylib.default_memory_state())
        self.memory = memorylib.LayeredMemory(self.session["memory"], workspace_root=self.root)
        self.session_store.save(self.session)

    def path(self, raw_path):
        """把任意输入路径解析成绝对路径，并强制要求落在仓库根之下。

        这是所有文件类工具的"硬护栏"：
        - 接受相对路径（相对仓库根）和绝对路径；
        - resolve() 解析符号链接，避免 `link → /etc/passwd` 这种逃逸；
        - commonpath 比 startswith 更严谨：能正确处理 "/repo" vs "/repo-sibling"
          这种"前缀字符串相同但目录不同"的边界情况。

        逃逸时直接抛 ValueError，让 run_tool 把这次工具调用标记为 error，
        模型在下一轮就能看到原因并自我修正。
        """
        path = Path(raw_path)
        path = path if path.is_absolute() else self.root / path
        resolved = path.resolve()
        # 所有文件类工具都被锚定在 workspace root 之下。
        # 这样既能防住 "../" 逃逸，也能防住符号链接解析后跳出仓库。
        if os.path.commonpath([str(self.root), str(resolved)]) != str(self.root):
            raise ValueError(f"path escapes workspace: {raw_path}")
        return resolved


MiniAgent = Cobot
