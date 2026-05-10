"""一次 ask() 运行过程中的状态机快照。

它回答的是：这次用户请求当前进行到哪了、调了多少次工具、最后为什么停下。
这个对象会被不断写入 task_state.json，供运行中观察和运行后复盘。

设计要点：
- **轻量 dataclass**：方便序列化到 JSON，也方便 ablation 脚本直接当 namedtuple 用。
- **stop_reason 与 status 分开**：status 表示"现在跑到哪一步"（running/completed/...），
  stop_reason 表示"怎么停的"。一个 status=stopped 的 task 可以是被 step_limit 截掉的，
  也可以是 approval_denied，靠 stop_reason 区分。
- **attempts vs tool_steps**：
  attempts 统计模型被调用次数（含解析失败重试），tool_steps 统计真正进入执行的工具次数。
  二者一起看能判断模型在 self-correct 还是单纯卡在工具失败。
"""

from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

# 运行状态枚举：与 stop_reason 配合形成 (status, stop_reason) 二维分类
STATUS_RUNNING = "running"     # 还在循环里
STATUS_COMPLETED = "completed" # 正常给出 final answer
STATUS_STOPPED = "stopped"     # 被预算/审批等"非错误"原因截停
STATUS_FAILED = "failed"       # 出错（模型异常 / 持久化错误 / resume load 失败等）

# 停止原因枚举：覆盖 ask() 主循环里所有可能的 break 点
STOP_REASON_FINAL_ANSWER_RETURNED = "final_answer_returned"  # 模型给了 <final>...</final>
STOP_REASON_STEP_LIMIT_REACHED = "step_limit_reached"        # 工具步数超 max_steps
STOP_REASON_RETRY_LIMIT_REACHED = "retry_limit_reached"      # 解析失败重试用尽
STOP_REASON_MODEL_ERROR = "model_error"                      # ModelClient.complete 抛异常
STOP_REASON_TOOL_TIMEOUT = "tool_timeout"                    # 工具执行超时
STOP_REASON_APPROVAL_DENIED = "approval_denied"              # risky 工具被 audit hook 拒绝
STOP_REASON_DELEGATE_FAILED = "delegate_failed"              # 子 agent 执行失败
STOP_REASON_PERSISTENCE_ERROR = "persistence_error"          # session/run 落盘失败
STOP_REASON_RESUME_LOAD_ERROR = "resume_load_error"          # --resume 加载 checkpoint 失败


@dataclass
class TaskState:
    """单次 ask 的运行轨迹概要。

    所有字段都设计成可 JSON 序列化的 plain 类型，避免存储循环引用。
    特殊字段：
    - run_id：每次 ask 唯一，按 timestamp + 6 位 hex 命名，跨进程也基本不撞
    - checkpoint_id / resume_status：仅在用 --resume 启动 ask 时有非空值
    """

    run_id: str
    task_id: str
    user_request: str
    status: str = STATUS_RUNNING
    tool_steps: int = 0
    attempts: int = 0
    last_tool: str = ""
    stop_reason: str = ""
    final_answer: str = ""
    checkpoint_id: str = ""
    resume_status: str = ""

    @classmethod
    def create(cls, task_id, user_request, run_id=""):
        """构造一个新的 TaskState。run_id 留空时自动生成。

        run_id 包含本地时间戳是为了"在 .cobot/runs 里按时间序排序时直接 sorted() 就好"，
        附带 6 位 uuid 后缀确保同秒内多次启动不撞 ID。
        """
        if not run_id:
            run_id = "run_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
        return cls(run_id=run_id, task_id=task_id, user_request=user_request)

    @classmethod
    def from_dict(cls, data):
        """从 JSON dict 还原 TaskState。

        所有字段都强转为目标类型，避免 schema 演进时遗留 None / 旧类型字段引发崩溃。
        缺字段时回落默认值，保证 task_state.json 即使是上个版本写出的也能读。
        """
        return cls(
            run_id=str(data.get("run_id", "")),
            task_id=str(data.get("task_id", "")),
            user_request=str(data.get("user_request", "")),
            status=str(data.get("status", STATUS_RUNNING)),
            tool_steps=int(data.get("tool_steps", 0)),
            attempts=int(data.get("attempts", 0)),
            last_tool=str(data.get("last_tool", "")),
            stop_reason=str(data.get("stop_reason", "")),
            final_answer=str(data.get("final_answer", "")),
            checkpoint_id=str(data.get("checkpoint_id", "")),
            resume_status=str(data.get("resume_status", "")),
        )

    def record_attempt(self):
        """每次模型被调用时计数。返回 self 方便链式调用。

        attempt 统计的是"模型被调用了几轮"，不等于 tool_steps：
        模型解析失败被重新发回模型也会 +1，但只要没真正进入工具执行就不会动 tool_steps。
        """
        self.attempts += 1
        return self

    def record_tool(self, name):
        """每次工具进入执行时计数并记录 last_tool 名字。

        tool_steps 只统计真正进入执行阶段的工具调用次数：
        参数校验失败、被 approval_denied 等情况都不算（避免把"被拦截"也算进步数预算）。
        """
        self.tool_steps += 1
        self.last_tool = str(name or "")
        return self

    def stop(self, stop_reason, status=STATUS_STOPPED, final_answer=""):
        """通用停止入口：调用方自己决定 status 与 stop_reason 是否一致。

        final_answer 留 "" 时不覆盖：让上层有"先把已知答案保住、再单独 stop"的两步语义。
        """
        self.status = status
        self.stop_reason = stop_reason
        if final_answer != "":
            self.final_answer = final_answer
        return self

    def stop_step_limit(self, final_answer=""):
        """工具步数超限：status 仍是 STOPPED（非 FAILED），让上层统计区分。"""
        return self.stop(STOP_REASON_STEP_LIMIT_REACHED, final_answer=final_answer)

    def stop_retry_limit(self, final_answer=""):
        """解析重试超限：通常是模型一直输出无法解析的内容。"""
        return self.stop(STOP_REASON_RETRY_LIMIT_REACHED, final_answer=final_answer)

    def stop_model_error(self, final_answer=""):
        """模型 RPC 异常：升级到 FAILED，让 CI 等场景能根据 status 直接判失败。"""
        return self.stop(STOP_REASON_MODEL_ERROR, status=STATUS_FAILED, final_answer=final_answer)

    def finish_success(self, final_answer):
        """正常 final_answer 返回：唯一会把 status 写成 COMPLETED 的入口。"""
        self.status = STATUS_COMPLETED
        self.stop_reason = STOP_REASON_FINAL_ANSWER_RETURNED
        self.final_answer = str(final_answer)
        return self

    def to_dict(self):
        """序列化为 JSON 友好的 dict：与 from_dict 的字段一一对应。"""
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "user_request": self.user_request,
            "status": self.status,
            "tool_steps": self.tool_steps,
            "attempts": self.attempts,
            "last_tool": self.last_tool,
            "stop_reason": self.stop_reason,
            "final_answer": self.final_answer,
            "checkpoint_id": self.checkpoint_id,
            "resume_status": self.resume_status,
        }
