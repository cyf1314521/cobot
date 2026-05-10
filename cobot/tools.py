"""工具定义与执行辅助逻辑。

把这个文件看作 agent 的「能力白名单」：
- 模型可以申请哪些动作（每个工具的 schema、是否危险、描述）
- 这些动作如何做参数校验
- 最终如何被真正执行（落到子进程、文件 IO、或一个子 agent）

为什么单独拆一个文件：
- runtime 关心的是「控制循环」与「安全护栏」，不关心具体一个工具内部细节；
- 把工具放在这里，模型 prompt 中暴露出去的能力集合也就一目了然；
- 想新增一个工具，几乎只需要：
    1) 在 `BASE_TOOL_SPECS` 里登记 schema/risky/description；
    2) 写一个 `tool_xxx(agent, args)` 函数；
    3) 在 `_TOOL_RUNNERS` 里挂上；
    4) 在 `validate_tool` 里加参数校验；
    5) 可选：在 `TOOL_EXAMPLES` 里加一行调用示例。

`agent` 参数是同一个 `Cobot` 实例，工具借它拿到 `root`、`shell_env`、
`memory`、`session` 等运行时状态。
"""

import shutil
import subprocess
import textwrap
from functools import partial

from .workspace import IGNORED_PATH_NAMES, clip


# ---------------------------------------------------------------------------
# 工具元数据：模型在 prompt 里看到的「能用什么、有什么参数、危不危险」
# ---------------------------------------------------------------------------
# 字段含义：
#   schema      工具参数的可读签名（不是严格 JSON Schema，仅人类可读）。
#               形如 "int=200" 表示有默认值 200，不带 "=" 则是必填。
#   risky       是否危险：True 的工具必须经过审批（ask/auto/never），
#               并且在 read_only 子 agent 里会被一律拒绝。
#   description 简短英文描述，会原样进入 prompt 的 Tools 列表。
BASE_TOOL_SPECS = {
    "list_files": {
        "schema": {"path": "str='.'"},
        "risky": False,
        "description": "List files in the workspace.",
    },
    "read_file": {
        # 默认读 1~200 行，避免一次性把整个大文件灌进上下文。
        "schema": {"path": "str", "start": "int=1", "end": "int=200"},
        "risky": False,
        "description": "Read a UTF-8 file by line range.",
    },
    "search": {
        "schema": {"pattern": "str", "path": "str='.'"},
        "risky": False,
        "description": "Search the workspace with rg or a simple fallback.",
    },
    "run_shell": {
        # 给一个比较短的默认 timeout：agent 频繁卡住会拖垮主循环节奏。
        "schema": {"command": "str", "timeout": "int=20"},
        "risky": True,
        "description": "Run a shell command in the repo root.",
    },
    "write_file": {
        "schema": {"path": "str", "content": "str"},
        "risky": True,
        "description": "Write a text file.",
    },
    "patch_file": {
        # 故意要求 old_text 必须命中且只命中一次（在 validate 阶段强制），
        # 这是 patch 的不可变约束，让修改是确定性的。
        "schema": {"path": "str", "old_text": "str", "new_text": "str"},
        "risky": True,
        "description": "Replace one exact text block in a file.",
    },
}

# 子 agent 委派工具的 spec：单独存放是因为它只在「未达深度上限」时才注册，
# 不能放进 BASE_TOOL_SPECS 一并暴露。
DELEGATE_TOOL_SPEC = {
    "schema": {"task": "str", "max_steps": "int=3"},
    "risky": False,
    "description": "Ask a bounded read-only child agent to investigate.",
}

# 出错时回灌给模型看的「正确调用范例」。出现 `error: invalid arguments...`
# 这种返回时，runtime 会顺手把对应工具的示例附上，等于给模型一份对照样本。
TOOL_EXAMPLES = {
    "list_files": '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
    "read_file": '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
    "search": '<tool>{"name":"search","args":{"pattern":"binary_search","path":"."}}</tool>',
    "run_shell": '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
    # 写文件 / 改文件刻意用 XML 子标签：多行内容塞 JSON 转义太痛苦。
    "write_file": '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
    "patch_file": '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
    "delegate": '<tool>{"name":"delegate","args":{"task":"inspect README.md","max_steps":3}}</tool>',
}


def build_tool_registry(agent):
    """根据 `agent` 的当前状态，构造一份本轮可用的工具表。

    工具不是「动态发现」的，而是显式注册：
    - 模型只能看到这里返回的 dict 中的工具，看不到 Python 模块里其他函数；
    - 这样模型可申请的能力是有边界、可审计的；
    - delegate 是唯一一个会按运行时条件被「按需注册」的工具：
      只有 `agent.depth < agent.max_depth` 时才允许，避免无限递归调起子 agent。

    返回字典结构：
        { tool_name: { "schema": ..., "risky": ..., "description": ..., "run": callable } }
    `run` 是一个已经把 `agent` 绑定好的偏函数，调用时只需要传 `args` 就行。
    """
    tools = {
        name: {**spec, "run": partial(_TOOL_RUNNERS[name], agent)}
        for name, spec in BASE_TOOL_SPECS.items()
    }
    # 子 agent 是刻意做成受限能力的：一旦深度耗尽，
    # 就连 delegate 这个工具都不再暴露给模型，于是它在 prompt 的 Tools 列表
    # 里也不出现，模型不会被「诱导」去申请一个最终一定会被拒的工具。
    if agent.depth < agent.max_depth:
        tools["delegate"] = {**DELEGATE_TOOL_SPEC, "run": partial(tool_delegate, agent)}
    return tools


def tool_example(name):
    """按工具名返回示例字符串；找不到则返回空串（runtime 会自行处理）。"""
    return TOOL_EXAMPLES.get(name, "")


def validate_tool(agent, name, args):
    """对工具调用做「执行前」校验。

    为什么和 `tool_xxx` 函数里的检查重复一遍：
    - validate_tool 是早期闸口：在还没有任何副作用前就拒绝非法输入；
    - 真正的 `tool_xxx` 内部仍会再做一遍最低限度的防御性检查，
      因为它们也可能被外部直接调用（例如测试），不能假设一定先过 validate。

    抛出 `ValueError` 表示参数非法；runtime 会把异常文本与工具示例
    一起回灌给模型，让它在下一轮自我修正。
    """
    args = args or {}

    if name == "list_files":
        # 注意 `agent.path` 内部会做「不能逃出仓库」的检查，
        # 所以这里只需要确认它最终落在一个目录上。
        path = agent.path(args.get("path", "."))
        if not path.is_dir():
            raise ValueError("path is not a directory")
        return

    if name == "read_file":
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        # 行号语义：1-based、闭区间。end < start 当作非法。
        start = int(args.get("start", 1))
        end = int(args.get("end", 200))
        if start < 1 or end < start:
            raise ValueError("invalid line range")
        return

    if name == "search":
        # 空 pattern 会让 rg 报错或匹配所有内容，提前拒绝更友好。
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            raise ValueError("pattern must not be empty")
        agent.path(args.get("path", "."))
        return

    if name == "run_shell":
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("command must not be empty")
        # timeout 卡在 [1, 120] 区间：太短没用，太长会拖死控制循环。
        timeout = int(args.get("timeout", 20))
        if timeout < 1 or timeout > 120:
            raise ValueError("timeout must be in [1, 120]")
        return

    if name == "write_file":
        path = agent.path(args["path"])
        # 若 path 已经是目录，不允许 write_file 把它当文件覆盖。
        if path.exists() and path.is_dir():
            raise ValueError("path is a directory")
        if "content" not in args:
            raise ValueError("missing content")
        return

    if name == "patch_file":
        # patch_file 故意做得很严格：
        # - 文件必须存在
        # - old_text 必须非空
        # - 必须包含 new_text 字段
        # - old_text 在文件中必须「精确出现且仅出现一次」
        # 这样模型的修改行为是确定性的，失败原因也容易解释。
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        old_text = str(args.get("old_text", ""))
        if not old_text:
            raise ValueError("old_text must not be empty")
        if "new_text" not in args:
            raise ValueError("missing new_text")
        text = path.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count != 1:
            raise ValueError(f"old_text must occur exactly once, found {count}")
        return

    if name == "delegate":
        task = str(args.get("task", "")).strip()
        if not task:
            raise ValueError("task must not be empty")
        return


def tool_list_files(agent, args):
    """列出某目录下的可见条目，供模型「认路」。

    与 `os.listdir` 的关键差别：
    - 跳过 `IGNORED_PATH_NAMES` 中的噪声目录（.git/.venv/__pycache__ 等）；
    - 输出固定排序：先按「是否文件」，再按文件名小写；
    - 截断到前 200 项，避免巨型仓库一次喂爆 prompt；
    - 路径显示成相对仓库根的形式，便于后续工具引用。
    """
    path = agent.path(args.get("path", "."))
    if not path.is_dir():
        raise ValueError("path is not a directory")
    # 排序键 (item.is_file(), name)：先列目录后列文件，是给模型读起来更顺手。
    entries = [
        item for item in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
        if item.name not in IGNORED_PATH_NAMES
    ]
    lines = []
    for entry in entries[:200]:
        # 标记 [D] / [F]：让模型直观分辨目录和文件，不需要再去 list_files 探一次。
        kind = "[D]" if entry.is_dir() else "[F]"
        lines.append(f"{kind} {entry.relative_to(agent.root)}")
    return "\n".join(lines) or "(empty)"


def tool_read_file(agent, args):
    """按行号范围读 UTF-8 文件，并在每行前面加 "  N: "。

    为什么带行号：
    - patch_file/编辑器跳转通常以行号为锚点，模型看到行号后引用更精准；
    - 与 `# {relative_path}` 标题一起组成「这段是哪个文件、从哪行起」的稳定头。

    `errors="replace"` 是为了避免一份文件里夹杂坏字节就让整次工具调用失败：
    把异常字节用替换符兜住，模型仍能继续工作。
    """
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    start = int(args.get("start", 1))
    end = int(args.get("end", 200))
    if start < 1 or end < start:
        raise ValueError("invalid line range")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    # enumerate 起点设为 start，让显示行号与文件实际行号对齐。
    body = "\n".join(f"{number:>4}: {line}" for number, line in enumerate(lines[start - 1:end], start=start))
    return f"# {path.relative_to(agent.root)}\n{body}"


def tool_search(agent, args):
    """全局搜索：优先调 `rg`，找不到则用 Python 退化实现。

    设计取舍：
    - 搜索是 agent 控制循环里调用最频繁的工具之一，搜索延迟会直接放大到
      整个回合的耗时，所以优先 rg（速度比 fallback 快两个量级）。
    - rg 的 `--smart-case` 是惯例：全小写时不区分大小写，含大写时严格匹配，
      省去了模型自己决定 case-sensitive 的负担。
    - `--max-count 200` 限制每个文件的命中条数，避免某个文件里 pattern
      高频命中把输出撑爆。

    fallback 路径同样会过 `IGNORED_PATH_NAMES`，避免下到 .venv 等大目录里。
    """
    pattern = str(args.get("pattern", "")).strip()
    if not pattern:
        raise ValueError("pattern must not be empty")
    path = agent.path(args.get("path", "."))

    if shutil.which("rg"):
        # 注意这里 cwd 设为 agent.root，让 rg 输出的相对路径稳定可复用。
        result = subprocess.run(
            ["rg", "-n", "--smart-case", "--max-count", "200", pattern, str(path)],
            cwd=agent.root,
            capture_output=True,
            text=True,
        )
        # 没有命中时 rg 的退出码非 0、stdout 为空。这里用 stdout || stderr || 占位
        # 的顺序兜底，让模型能稳定看到「有匹配 / 没匹配 / 出错原因」。
        return result.stdout.strip() or result.stderr.strip() or "(no matches)"

    matches = []
    files = [path] if path.is_file() else [
        item for item in path.rglob("*")
        if item.is_file() and not any(part in IGNORED_PATH_NAMES for part in item.relative_to(agent.root).parts)
    ]
    for file_path in files:
        for number, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            # 这里 fallback 用 lower contains 实现「smart case」效果的简化版。
            if pattern.lower() in line.lower():
                matches.append(f"{file_path.relative_to(agent.root)}:{number}:{line}")
                if len(matches) >= 200:
                    return "\n".join(matches)
    return "\n".join(matches) or "(no matches)"


def tool_run_shell(agent, args):
    """在仓库根执行一条 shell 命令，并把 stdout/stderr/exit_code 一并回传。

    几个安全设计：
    - `cwd=agent.root`：永远在仓库根跑，不允许工具临时切到别处去执行。
    - `shell=True`：保留管道、重定向等 shell 特性，否则模型用着不顺。
    - `timeout` 来自参数（已在 validate 中限制 1~120 秒）。
    - `env=agent.shell_env()`：注入「过滤过」的环境变量字典，而不是直接继承
      整套父进程环境，避免 secret 被无意识地传到子命令里。
    """
    command = str(args.get("command", "")).strip()
    if not command:
        raise ValueError("command must not be empty")
    timeout = int(args.get("timeout", 20))
    if timeout < 1 or timeout > 120:
        raise ValueError("timeout must be in [1, 120]")
    result = subprocess.run(
        command,
        cwd=agent.root,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,
        # 这里传入的是过滤后的环境变量，而不是直接继承整个父 shell 环境，
        # 目的是减少敏感信息被意外带进命令执行环境的风险。
        env=agent.shell_env(),
    )
    # 输出统一三段式：模型在历史里看习惯后，解析非常稳定。
    # runtime 还会用正则从这里抽出 exit_code 来判断 partial_success。
    return textwrap.dedent(
        f"""\
        exit_code: {result.returncode}
        stdout:
        {result.stdout.strip() or "(empty)"}
        stderr:
        {result.stderr.strip() or "(empty)"}
        """
    ).strip()


def tool_write_file(agent, args):
    """整体写入一个文本文件（不存在则创建，存在则覆盖）。

    `mkdir(parents=True, exist_ok=True)` 让模型可以一次性创建嵌套目录里的新文件，
    避免它要先调一次 list_files、再去手动 mkdir 之类的多余步骤。

    返回值附上字符数，是给模型与 trace 的一个「写了多大」的快速线索。
    """
    path = agent.path(args["path"])
    content = str(args["content"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"wrote {path.relative_to(agent.root)} ({len(content)} chars)"


def tool_patch_file(agent, args):
    """精确替换文件中的一段文本，必须命中且仅命中一次。

    与 `write_file` 的差别：
    - write_file 是「整体覆盖」，适合新文件或大改；
    - patch_file 是「定点替换」，适合小修小补，更安全也更确定。

    实现细节：
    - 这里再次做一遍「count != 1」检查，确保即使被外部直接调用也不会
      意外做出宽泛替换。
    - `replace(..., 1)` 限制最多替换一次，是和 count==1 的双重保险。
    """
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    old_text = str(args.get("old_text", ""))
    if not old_text:
        raise ValueError("old_text must not be empty")
    if "new_text" not in args:
        raise ValueError("missing new_text")
    text = path.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count != 1:
        raise ValueError(f"old_text must occur exactly once, found {count}")
    path.write_text(text.replace(old_text, str(args["new_text"]), 1), encoding="utf-8")
    return f"patched {path.relative_to(agent.root)}"


def tool_delegate(agent, args):
    """派一个「只读、低额度」的子 agent 去做调研型任务，仅返回结论。

    设计目的：
    - 主 agent 想分流一些「不影响主线决策」的探索（比如调研一个文件、
      梳理一段 git log），但又不想用主线步数；
    - 子 agent 做成 read_only=True、approval=never，杜绝写盘/跑命令；
    - 步数额度由 `max_steps` 控制（默认 3 步），避免子任务自我膨胀；
    - 深度由 `max_depth` 控制：父 agent 在 build_tool_registry 里
      已经判断过 depth < max_depth；这里再做一次防御，确保即便单元测试
      绕过 registry 调进来也安全。

    返回值统一带 `delegate_result:\\n` 前缀，方便模型在 history 里识别
    「这段是子 agent 的结论」。
    """
    if agent.depth >= agent.max_depth:
        raise ValueError("delegate depth exceeded")
    task = str(args.get("task", "")).strip()
    if not task:
        raise ValueError("task must not be empty")

    # 延迟导入：避免 tools <-> runtime 形成模块级循环 import。
    from .runtime import Cobot

    child = Cobot(
        model_client=agent.model_client,
        workspace=agent.workspace,
        session_store=agent.session_store,
        # 复用父 agent 的 run_store，这样子任务工件落在同一仓库，
        # 排查时能在同一个 .cobot/runs 目录里看到完整调研链路。
        run_store=agent.run_store,
        approval_policy="never",
        max_steps=int(args.get("max_steps", 3)),
        max_new_tokens=agent.max_new_tokens,
        depth=agent.depth + 1,
        max_depth=agent.max_depth,
        read_only=True,
        # 把脱敏白名单一并传下去，子 agent 写出去的 trace 也享受同样规则。
        secret_env_names=agent.secret_env_names,
        shell_env_allowlist=agent.shell_env_allowlist,
    )
    # 委派的目标是「调查」，不是「放权执行」。
    # 子 agent 以只读方式运行、步数更少，最后只把结论文本返回给父 agent。
    child.session["memory"]["task"] = task
    # 给子 agent 注入父 agent 的近期上下文（裁剪到 300 字以内），
    # 让它有最低限度的背景，但又不会把整段父 history 拖进子 prompt。
    child.session["memory"]["notes"] = [clip(agent.history_text(), 300)]
    return "delegate_result:\n" + child.ask(task)


# ---------------------------------------------------------------------------
# 工具名 -> 执行函数 的分发表
# ---------------------------------------------------------------------------
# 注意：delegate 不在这里注册，它由 build_tool_registry 在运行时按深度判断后
# 单独挂载（见上方 `if agent.depth < agent.max_depth`）。
_TOOL_RUNNERS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "search": tool_search,
    "run_shell": tool_run_shell,
    "write_file": tool_write_file,
    "patch_file": tool_patch_file,
}
