"""工作区快照工具。

这个模块负责在 agent 按需读文件之前，先给它一份便宜的“仓库第一印象”。
这份快照刻意保持小而稳定：主要包含 Git 事实和少量白名单项目文档。

**与其它模块的关系**
- `WorkspaceContext.build` 在 CLI / runtime 启动时调用一次，产出的 `text()` 常作为系统
  提示前缀，让模型知道 cwd、分支、工作区是否干净、最近提交与几份“导航文档”摘要。
- `fingerprint` 对应当前快照的 SHA256，用于检测仓库状态变化后是否应刷新缓存的前缀内容。
- `clip` / `middle` / `now` 为通用小工具，也被 CLI、runtime、tools 等复用。
- `IGNORED_PATH_NAMES` 在本文件未直接使用，但由 `tools` / `runtime` 在列目录、过滤工具结果时
  引用，与「工作区」概念同处一模块以便统一维护。
"""

import subprocess
import textwrap
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

# 工具返回与通用截断的默认上限（字符数）；过长则追加截断说明，避免撑爆模型上下文。
MAX_TOOL_OUTPUT = 4000
# 与对话历史/摘要相关的全局上限，由 `runtime` 等在裁剪轨迹时使用，与本模块 `text()` 体量配合。
MAX_HISTORY = 12000
# 这些文件名最可能直接影响 agent 的约定、依赖与项目类型；不会整仓扫描，只读这些白名单。
# 每份读入后仍经 `clip(..., 1200)` 再进入 `project_docs`。
DOC_NAMES = ("AGENTS.md", "README.md", "pyproject.toml", "package.json")
# 路径**片段**集合：列目录、过滤工具可见文件时，若任一层目录名为其中任一值则忽略。
# 本文件内未使用，由 `tools` / `runtime` 引用，集中定义便于与「工作区」概念同步修改。
IGNORED_PATH_NAMES = {".git", ".cobot", ".pico", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv"}


def now():
    """返回当前 UTC 时间的 ISO 8601 字符串，供日志、run 元数据、trace 等统一时间格式。"""
    return datetime.now(timezone.utc).isoformat()


def clip(text, limit=MAX_TOOL_OUTPUT):
    """将 `text` 截断到至多 `limit` 个字符；超出则在末尾附「被截去多少字」的说明。"""
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def middle(text, limit):
    """将文本压成单行（换行变空格），若仍长于 `limit` 则头尾各保留一段、中间以 `...` 连接。

    与 CLI 欢迎条等展示一致：在窄列宽下展示长路径/长句。`limit` 很小时不插入 `...`，直接切前缀。
    """
    text = str(text).replace("\n", " ")
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    left = (limit - 3) // 2
    right = limit - 3 - left
    return text[:left] + "..." + text[-right:]


class WorkspaceContext:
    """已解析的「工作区一次快照」：只读数据，由 `build` 工厂填充；不做 IO。

    字段：
    - `cwd`：用户启动时的工作目录（已 resolve），可与 `repo_root` 不同（如在子包目录下运行）。
    - `repo_root`：Git 顶；会话目录、部分工具以它为仓库根锚点。
    - `branch`：当前 `HEAD` 分支名，裸仓库/异常时可能为 "-" 等占位。
    - `default_branch`：从 `refs/remotes/origin/HEAD` 解析的默认跟踪分支，去掉 `origin/` 前缀。
    - `status`：短 `git status --short` 截断，表脏工作区与暂存区概况。
    - `recent_commits`：最近 5 条 oneline 提交列表。
    - `project_docs`：相对 `repo_root` 的路径到文档片段的映射。
    """

    def __init__(self, cwd, repo_root, branch, default_branch, status, recent_commits, project_docs):
        self.cwd = cwd
        self.repo_root = repo_root
        self.branch = branch
        self.default_branch = default_branch
        self.status = status
        self.recent_commits = recent_commits
        self.project_docs = project_docs

    @classmethod
    def build(cls, cwd, repo_root_override=None):
        """在 `cwd` 下用有限次 `git` 子进程与极少量读文件，构造一份 `WorkspaceContext`。

        - `repo_root_override` 非空时**强制**使用该路径为仓库根（测试或特殊布局）；
          否则用 `git rev-parse --show-toplevel`，失败时退化为将 `cwd` 当作根（`git` 的 fallback 实参保证 Path 有值）。
        - 内嵌的 `git()` 任何失败（无 Git、非仓库、超时 5s）都吞掉并回退到 `fallback`，
          因此非 Git 目录也能启动 agent，仅快照里 Git 相关字段为占位或空。
        """
        cwd = Path(cwd).resolve()

        def git(args, fallback=""):
            """在 `cwd` 下执行 `git *args`；成功返回 stdout 去首尾空白，失败/非零/超时则返回 `fallback`。"""
            try:
                result = subprocess.run(
                    ["git", *args],
                    cwd=cwd,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                )
                return result.stdout.strip() or fallback
            except Exception:
                return fallback

        repo_root = (
            Path(repo_root_override).resolve()
            if repo_root_override is not None
            else Path(git(["rev-parse", "--show-toplevel"], str(cwd))).resolve()
        )
        docs = {}
        # 同时扫描 repo_root 与 cwd：在子目录启动时，若子目录有独立的 README 等，也能被收进来；
        # 用「相对 repo_root 的路径」作 key，同一路径只保留第一次出现的内容，避免重复。
        for base in (repo_root, cwd):
            for name in DOC_NAMES:
                path = base / name
                if not path.exists():
                    continue
                key = str(path.relative_to(repo_root))
                if key in docs:
                    continue
                # 非法 UTF-8 时替换，避免单份文档整段失败。
                docs[key] = clip(path.read_text(encoding="utf-8", errors="replace"), 1200)

        return cls(
            cwd=str(cwd),
            repo_root=str(repo_root),
            branch=git(["branch", "--show-current"], "-") or "-",
            # 解析 `origin/HEAD` 所指的远程默认分支，用于提示「相对主干的偏离」等；解析失败时回落到 "origin/main" 再剥前缀。
            default_branch=(
                lambda branch: branch[len("origin/") :] if branch.startswith("origin/") else branch
            )(git(["symbolic-ref", "--short", "refs/remotes/origin/HEAD"], "origin/main") or "origin/main"),
            # `or "clean"` 处理 stdout 全空时仍给模型一个可读占位。
            status=clip(git(["status", "--short"], "clean") or "clean", 1500),
            recent_commits=[line for line in git(["log", "--oneline", "-5"]).splitlines() if line],
            project_docs=docs,
        )

    def text(self):
        """拼成多行英文块，由 runtime 拼进 system / 前置提示，让模型在调用工具前就有仓库概况。

        无提交或无文档时分别用行 "- none" 占位，避免空块被误解为故障。
        """
        # 这段文本会被塞进 prompt prefix，作为相对稳定的基线上下文。
        commits = "\n".join(f"- {line}" for line in self.recent_commits) or "- none"
        docs = "\n".join(f"- {path}\n{snippet}" for path, snippet in self.project_docs.items()) or "- none"
        return textwrap.dedent(
            f"""\
            Workspace:
            - cwd: {self.cwd}
            - repo_root: {self.repo_root}
            - branch: {self.branch}
            - default_branch: {self.default_branch}
            - status:
            {self.status}
            - recent_commits:
            {commits}
            - project_docs:
            {docs}
            """
        ).strip()

    def fingerprint(self):
        """对当前快照做确定性 SHA256；`json.dumps(..., sort_keys=True)` 保证同内容同哈希。

        用途：在 runtime 里对比前后指纹，若已缓存了基于旧快照拼好的前缀文本，
        而指纹已变，则需重建缓存，使分支切换、新提交、文档或 status 变化能反映到提示里。
        """
        # 与 `__init__` 各字段一一对应；list/dict 拷贝避免外部可变性影响指纹稳定性。
        payload = {
            "cwd": self.cwd,
            "repo_root": self.repo_root,
            "branch": self.branch,
            "default_branch": self.default_branch,
            "status": self.status,
            "recent_commits": list(self.recent_commits),
            "project_docs": dict(self.project_docs),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
