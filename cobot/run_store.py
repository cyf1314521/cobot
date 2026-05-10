"""运行工件落盘。

session.json 负责保存"可恢复的会话状态"；RunStore 负责保存"单次运行的审计工件"，
例如 task_state、trace 和 report。两者分开后，恢复现场和复盘证据不会混在一起。

目录布局（每个 run 一个独立目录，互不干扰）：

    .cobot/runs/
      run_20260427-200500-ab12cd/
        task_state.json   ← 实时更新的状态机快照（每次 record 都覆写）
        trace.jsonl       ← 事件流（追加写）
        report.json       ← run_finished 时一次性落盘的最终报告

为什么用 task_state.json + trace.jsonl + report.json 三件套：
- task_state.json：随时反映当前进度，给"运行中观察"用，例如 watch 文件 / 监控面板；
- trace.jsonl：append-only 流式日志，崩了也不会损坏前面的事件，调试最有用；
- report.json：跑完之后的"汇总快照"，给 evaluator / 离线分析用，不用再扫 trace。

write 全部走 _write_json_atomic（先写 tmp 再 replace），读不会读到半截文件。
"""

import json
import tempfile
from pathlib import Path


def _run_id(value):
    """允许调用方传 run_id 字符串或带 .run_id 属性的对象（典型是 TaskState）。

    把这层兼容封进一个 helper 之后，外层接口签名都写 "run_id"，但实际调用时
    可以直接 store.run_dir(task_state)，少一次 .run_id 取值。
    """
    if hasattr(value, "run_id"):
        return value.run_id
    return str(value)


class RunStore:
    """`.cobot/runs` 下的"每次 ask 一个目录"持久层。

    设计上只做"按 run_id 寻址 / 原子写 / 追加 trace"这三件事，
    不和 SessionStore 共享路径，避免 session 与 run 工件互相覆盖。
    """

    def __init__(self, root):
        # mkdir(exist_ok=True)：第一次启动时自动创建目录，无需 CLI 显式 init
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id):
        """返回单个 run 的目录路径（不保证存在；start_run 时才物理创建）。"""
        return self.root / _run_id(run_id)

    def task_state_path(self, run_id):
        """状态文件 task_state.json 的路径。"""
        return self.run_dir(run_id) / "task_state.json"

    def trace_path(self, run_id):
        """事件流文件 trace.jsonl 的路径（追加写，逐行 JSON）。"""
        return self.run_dir(run_id) / "trace.jsonl"

    def report_path(self, run_id):
        """最终报告 report.json 的路径（仅在 ask 结束时写一次）。"""
        return self.run_dir(run_id) / "report.json"

    def start_run(self, task_state):
        """开启一个新 run：创建目录 + 落首份 task_state.json。

        每次 ask() 都会生成一个 run 目录，一次用户请求对应一组独立工件，
        后续排查更容易：grep 一个 run_id 就能拉出所有相关产物。
        """
        run_dir = self.run_dir(task_state)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.write_task_state(task_state)
        return run_dir

    def write_task_state(self, task_state):
        """覆写 task_state.json（原子）。每次状态变化都会调用一次。"""
        path = self.task_state_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(path, task_state.to_dict())
        return path

    def append_trace(self, task_state, event):
        """往 trace.jsonl 追加一行 JSON 事件。

        trace 采用 jsonl 追加写入，原因是 agent 运行过程是流式事件序列：
        - 逐条落盘比"最后一次性写整份 trace"更稳：进程被 kill 也保留前面的事件；
        - 一行一个事件让 grep / tail -f 直接可用，不需要专门的 viewer；
        - ensure_ascii=True 保证 trace 在任意系统下都是可拷贝/邮件粘贴的纯 ASCII。
        """
        path = self.trace_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, ensure_ascii=True))
            handle.write("\n")
        return path

    def write_report(self, task_state, report):
        """落 report.json：原子写。run_finished 之后调用一次。"""
        path = self.report_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(path, report)
        return path

    def load_task_state(self, task_id):
        """读取 task_state.json 并解析为 dict（不还原成 TaskState 对象，留给调用方）。"""
        return json.loads(self.task_state_path(task_id).read_text(encoding="utf-8"))

    def load_report(self, task_id):
        """读取 report.json。给 evaluator / metrics 等离线分析用。"""
        return json.loads(self.report_path(task_id).read_text(encoding="utf-8"))

    def _write_json_atomic(self, path, payload):
        """原子写 JSON：先写同目录临时文件，再 os.replace 到目标路径。

        关键点：
        - 临时文件**必须放在和目标文件同一目录**：跨设备/卷的 replace 在某些 OS 下不是原子的。
        - 用 NamedTemporaryFile 确保即使中途异常临时文件也能由 OS 清理。
        - sort_keys=True：让相邻两次写入的 diff 仅反映真实变化，不被字段顺序影响。
        - 末尾加换行：让 git diff / 文本编辑器观感更友好。
        """
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            delete=False,
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temp_name = handle.name
        Path(temp_name).replace(path)
