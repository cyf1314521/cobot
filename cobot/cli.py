"""命令行入口。

把用户如何启动（参数、环境变量、工作目录）翻译成可运行的 `Cobot`：
解析参数 → 加载 `cwd/.env` → 选模型后端 → 构建 `WorkspaceContext` 与 `SessionStore`
→ 新建或 `--resume` 会话 → **one-shot**（命令行带 prompt）或 **REPL**（交互循环）。

**怎么读代码**
- `_build_model_client`：provider 到具体 client 的分发。
- `build_agent`：装配 `Cobot` 的单一入口。
- `main`：打印欢迎页后分支到 `ask()` 或 REPL 内置命令（`/memory` 等）。

**敏感信息**：`DEFAULT_SECRET_ENV_NAMES` 与 `COBOT_SECRET_ENV_NAMES`（及历史兼容名 `PICO_SECRET_ENV_NAMES`）用于告诉 runtime
哪些环境变量名需要在 trace 里脱敏（非“自动从环境读密钥列表”的业务逻辑）。

**常量与入口**：欢迎 ASCII、`argparse` 定义、`main` 的 REPL/one-shot 分支见文件后半部分。
"""

import argparse
import os
import shutil
import sys
import textwrap

from .models import AnthropicCompatibleModelClient, OllamaModelClient, OpenAICompatibleModelClient
from .runtime import DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_STEPS, Cobot, SessionStore
from .workspace import WorkspaceContext, middle

# 默认参与脱敏的「环境变量名」列表：仅作名字，不读取其值；用于 trace/报告里替换为占位符。
# 与业务「从哪读 key」无直接关系；可再通过 CLI --secret-env-name 与 COBOT_SECRET_ENV_NAMES 追加。
DEFAULT_SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "OPENAI_API_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "RIGHT_CODES_API_KEY",
    "GITHUB_PAT",
    "GH_PAT",
)

# 启动时打印的 ASCII 横幅多行图；与「本地小猫」类吉祥物风格一致。
WELCOME_ART = (
    "        /\\___/\\\\",
    "       (  o o  )",
    "       /   ^   \\\\",
    "      /|       |\\\\",
)
WELCOME_NAME = "cobot"
WELCOME_SUBTITLE = "local coding agent"
WELCOME_STATUS = "calm shell, ready for work"
# REPL 内 /help 展示的英文说明；与下方 parser 的 help 相互独立，改文案需两处都考虑。
HELP_DETAILS = textwrap.dedent(
    """\
    Commands:
    /help    Show this help message.
    /memory  Show the agent's distilled working memory.
    /session Show the path to the saved session file.
    /reset   Clear the current session history and memory.
    /exit    Exit the agent.
    """
).strip()

# 各 provider 的默认模型 / 服务地址；可被 --model、--base-url、--host 或对应 *_*_MODEL / *_API_BASE 环境变量覆盖。
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OPENAI_MODEL = "gpt-5.4"
DEFAULT_OPENAI_BASE_URL = "https://www.right.codes/codex/v1"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"
DEFAULT_ANTHROPIC_BASE_URL = "https://www.right.codes/claude/v1"
# 历史兼容：更早的变量名，仍可读入。
LEGACY_SECRET_ENV_NAMES_VAR = "MINI_CODING_AGENT_SECRET_ENV_NAMES"
LEGACY_PICO_SECRET_ENV_NAMES_VAR = "PICO_SECRET_ENV_NAMES"
# 逗号分隔的「额外脱敏环境变量名」，会并入 runtime 的 secret 名单（仍是大写名比对）。
SECRET_ENV_NAMES_VAR = "COBOT_SECRET_ENV_NAMES"


def _load_dotenv(path):
    """从 `path` 指向的 .env 文件读取 `KEY=VALUE` 行，合并进当前进程环境。

    合并规则：**已存在**的 `os.environ` 项不被覆盖，便于用系统/容器里的密钥覆盖项目 .env。
    支持以 `#` 开头的注释行、`export KEY=...` 形式，以及值两侧成对的单/双引号。
    读盘失败时静默返回，不阻断启动（避免权限或路径问题导致整进程退出）。
    """
    if not path or not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                if not key:
                    continue
                # 与常见 shell 行为一致：去掉成对引号
                value = value.strip().strip('"').strip("'")
                if key not in os.environ:
                    os.environ[key] = value
    except OSError:
        # 无法读 .env 时仍继续启动，避免本机或 CI 上偶发盘错误。
        return


def _effective_model(args, provider):
    """解析「最终使用的模型名」供 `_build_model_client` 使用。

    优先级：① CLI --model；② 与 provider 对应的环境变量
   （openai: OPENAI_MODEL，anthropic: ANTHROPIC_MODEL）；③ 本文件 DEFAULT_*_MODEL。
    ollama 无独立 env 名，未指定 --model 时永远落在 DEFAULT_OLLAMA_MODEL。
    """
    # 模型选择优先级：
    # 1. 用户显式传入 --model
    # 2. provider 对应的环境变量
    # 3. 代码里的默认值
    explicit_model = getattr(args, "model", None)
    if explicit_model:
        return explicit_model
    if provider == "openai":
        model = os.environ.get("OPENAI_MODEL")
        if model:
            return model
        return DEFAULT_OPENAI_MODEL
    if provider == "anthropic":
        model = os.environ.get("ANTHROPIC_MODEL")
        if model:
            return model
        return DEFAULT_ANTHROPIC_MODEL
    return DEFAULT_OLLAMA_MODEL


def _first_env(*names):
    """在多个环境变量名中按顺序取第一个**非空**值；用于 API key 等「多路兼容」配置。"""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return ""


def _configured_secret_names(args):
    """合并默认、CLI 多次 `--secret-env-name`、以及环境变量中的逗号列表，得到完整脱敏名列表。

    所有名字会规范为大写、排序后返回，供 `Cobot` 在写 trace 时做键名级脱敏（值仍来自运行时环境）。
    """
    configured_secret_names = set(DEFAULT_SECRET_ENV_NAMES)
    # `--secret-env-name` 可重复出现，append 到 `args.secret_env_names`。
    configured_secret_names.update(str(name).upper() for name in args.secret_env_names)
    # 优先 COBOT_SECRET_ENV_NAMES，其次 PICO_SECRET_ENV_NAMES，再次 MINI_CODING_AGENT_SECRET_ENV_NAMES。
    extra_names = os.environ.get(SECRET_ENV_NAMES_VAR, "")
    if not extra_names.strip():
        extra_names = os.environ.get(LEGACY_PICO_SECRET_ENV_NAMES_VAR, "")
    if not extra_names.strip():
        extra_names = os.environ.get(LEGACY_SECRET_ENV_NAMES_VAR, "")
    if extra_names.strip():
        configured_secret_names.update(
            item.strip().upper()
            for item in extra_names.split(",")
            if item.strip()
        )
    return sorted(configured_secret_names)


def _build_model_client(args):
    """按 `args.provider` 构造 `models` 中对应的 *ModelClient* 实例。

    OpenAI/Anthropic 分支：从 `--base-url` 或 `*_API_BASE` 取基址，超时优先 `openai_timeout`。
    Ollama 分支：用 `--host` 与 `ollama_timeout`、`top_p`；未列出的其它 provider 默认走 ollama。
    """
    provider = getattr(args, "provider", "openai")
    # CLI 只负责把 provider 选择翻译成具体 client。
    # 真正的提示词格式、缓存支持、HTTP 协议差异，都封装在 models.py 里。
    if provider == "openai":
        model = _effective_model(args, provider)
        # 与多数 OpenAI 兼容端一致：显式 base_url > 环境 > 内建默认（如 Right Codes gateway）。
        base_url = getattr(args, "base_url", None) or os.environ.get("OPENAI_API_BASE") or DEFAULT_OPENAI_BASE_URL
        api_key = os.environ.get("OPENAI_API_KEY", "")
        return OpenAICompatibleModelClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout=getattr(args, "openai_timeout", getattr(args, "ollama_timeout", 300)),
        )
    if provider == "anthropic":
        model = _effective_model(args, provider)
        base_url = getattr(args, "base_url", None) or os.environ.get("ANTHROPIC_API_BASE") or DEFAULT_ANTHROPIC_BASE_URL
        # 网关或本地代理场景下可能只配 RIGHT_CODES/OPENAI 的 key，故做多键回退。
        api_key = _first_env("ANTHROPIC_API_KEY", "RIGHT_CODES_API_KEY", "OPENAI_API_KEY")
        return AnthropicCompatibleModelClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout=getattr(args, "openai_timeout", getattr(args, "ollama_timeout", 300)),
        )

    # 此处含 provider == "ollama" 及任何未在上方列出的值，统一切本地 Ollama。
    model = _effective_model(args, provider)
    host = getattr(args, "host", DEFAULT_OLLAMA_HOST)
    return OllamaModelClient(
        model=model,
        host=host,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout=args.ollama_timeout,
    )


def build_welcome(agent, model, host):
    """用终端宽度（夹在 68～84 列）拼 ASCII 画 + 元信息表；`host` 由 `main` 传入，当前未参与排版，供扩展用。

    `agent` 提供工作目录、分支、审批策略、session id；`model` 为实际选用的模型名展示字符串。
    """
    # 在窄/宽终端上保持可读性：不窄于 68、不宽于 84 列外框。
    width = max(68, min(shutil.get_terminal_size((80, 20)).columns, 84))
    inner = width - 4
    gap = 3
    left_width = (inner - gap) // 2
    right_width = inner - gap - left_width

    def row(text):
        # 整行以 middle 做视觉居中后再左填充到定宽，避免多字节字符时错位时仍对齐边框。
        body = middle(text, width - 4)
        return f"| {body.ljust(width - 4)} |"

    def divider(char="-"):
        return "+" + char * (width - 2) + "+"

    def center(text):
        body = middle(text, inner)
        return f"| {body.center(inner)} |"

    def cell(label, value, size):
        body = middle(f"{label:<9} {value}", size)
        return body.ljust(size)

    def pair(left_label, left_value, right_label, right_value):
        # 两列元信息行：左列标签固定宽度，中间 `gap` 个空格，右列同宽理念。
        left = cell(left_label, left_value, left_width)
        right = cell(right_label, right_value, right_width)
        return f"| {left}{' ' * gap}{right} |"

    line = divider("=")
    rows = [center(text) for text in WELCOME_ART]
    # 标题、副标题、状态行后接分隔线，再列工作区路径与两列成对的运行信息（模型/分支/审批/session）。
    rows.extend(
        [
            center(WELCOME_NAME),
            center(WELCOME_SUBTITLE),
            center(WELCOME_STATUS),
            divider("-"),
            row(""),
            row("WORKSPACE  " + middle(agent.workspace.cwd, inner - 11)),
            pair("MODEL", model, "BRANCH", agent.workspace.branch),
            pair("APPROVAL", agent.approval_policy, "SESSION", agent.session["id"]),
            row(""),
        ]
    )
    return "\n".join([line, *rows, line])


def build_agent(args):
    """根据 CLI 参数装配出一个可运行的 Cobot 实例。

    为什么存在：
    命令行参数只是字符串和开关，runtime 需要的是已经装配好的对象图：
    model client、workspace snapshot、session store、secret 配置等。
    这个函数负责把“启动参数”翻译成“agent 运行现场”。

    输入 / 输出：
    - 输入：`argparse` 解析后的 `args`
    - 输出：一个新的 `Cobot`，或一个从旧 session 恢复出来的 `Cobot`

    在 agent 链路里的位置：
    它是整个程序启动链路里最靠近 runtime 的装配点。`main()` 先调它，
    得到 agent 后，后面无论是 one-shot 还是 REPL 模式，都会落到 `ask()`。
    """
    # 这里是 CLI 到 runtime 的装配点：
    # 先整理 secret 名单，再采集工作区快照，随后决定是恢复旧 session
    # 还是创建一个新的 Cobot 实例。
    configured_secret_names = _configured_secret_names(args)
    workspace = WorkspaceContext.build(args.cwd)
    # 会话文件落在仓库根下固定目录，与「当前工作区」解耦又便于 gitignore。
    store = SessionStore(workspace.repo_root + "/.cobot/sessions")
    model = _build_model_client(args)
    session_id = args.resume
    # 魔法值 `latest` 解析为时间序上最近一次的 session id，找不到则 `latest` 可能为 None（视 SessionStore 实现）。
    if session_id == "latest":
        session_id = store.latest()
    if session_id:
        return Cobot.from_session(
            model_client=model,
            workspace=workspace,
            session_store=store,
            session_id=session_id,
            approval_policy=args.approval,
            max_steps=args.max_steps,
            max_new_tokens=args.max_new_tokens,
            secret_env_names=configured_secret_names,
        )
    return Cobot(
        model_client=model,
        workspace=workspace,
        session_store=store,
        approval_policy=args.approval,
        max_steps=args.max_steps,
        max_new_tokens=args.max_new_tokens,
        secret_env_names=configured_secret_names,
    )


def build_arg_parser():
    """定义全部 CLI 标志位与位置参数；`main` 在解析后还会按 `--cwd` 读 `.env` 再 `build_agent`。"""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Minimal coding agent for Ollama, OpenAI-compatible, or Anthropic-compatible models.",
    )
    # 无其它子命令时，所有剩余词组成「单条 one-shot 提示」；空则进 REPL。
    parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt.")
    parser.add_argument("--cwd", default=".", help="Workspace directory.")
    parser.add_argument("--provider", choices=("ollama", "openai", "anthropic"), default="openai", help="Model backend to use.")
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override. Defaults to qwen3.5:4b for Ollama, OPENAI_MODEL for openai, and ANTHROPIC_MODEL for anthropic when set.",
    )
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST, help="Ollama server URL.")
    parser.add_argument("--base-url", default=None, help="Provider API base URL for openai or anthropic.")
    parser.add_argument("--ollama-timeout", type=int, default=300, help="Ollama request timeout in seconds.")
    parser.add_argument("--openai-timeout", type=int, default=300, help="OpenAI-compatible request timeout in seconds.")
    # 指定已有 session 的 id，或 `latest` 恢复最近一次；不设则开新 session。
    parser.add_argument("--resume", default=None, help="Session id to resume or 'latest'.")
    # ask：危险工具前询问；auto：不询问；never：不执行需审批类工具（依 runtime 实现为准）。
    parser.add_argument("--approval", choices=("ask", "auto", "never"), default="ask", help="Approval policy for risky tools.")
    parser.add_argument(
        "--secret-env-name",
        dest="secret_env_names",
        action="append",
        default=[],
        help="Extra environment variable names to treat as secrets for trace/report redaction.",
    )
    # 每轮用户消息内，模型与工具之间最多循环多少步，防止死循环或超长任务。
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum tool/model iterations per request.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum model output tokens per step.",
    )
    # 以下两点主要传给 Ollama；OpenAI/Anthropic 可能忽略 temperature 或另有映射，见各 ModelClient。
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature sent to Ollama.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling value sent to Ollama.")
    return parser


def main(argv=None):
    """程序入口：解析参数 → 加载 `.env` → 装配并打印欢迎页 → 单条或 REPL 循环。

    `argv` 缺省时等同 `sys.argv[1:]` 行为由 `argparse` 处理；可传入列表做测试。
    one-shot 下 `ask` 抛 `RuntimeError` 时向 stderr 打印并 `exit 1`；REPL 下同类异常只打印不退出，便于连试。

    注意：`.env` 在 `build_agent` 之前加载，这样装配阶段即可读到 `OPENAI_API_KEY` 等。
    """
    args = build_arg_parser().parse_args(argv)
    # 以解析后的工作目录为锚点，避免相对路径依赖 shell 的 cwd。
    dotenv_path = os.path.join(os.path.abspath(args.cwd), ".env")
    _load_dotenv(dotenv_path)
    agent = build_agent(args)

    # 欢迎页要展示「当前模型名」与「连接点」；client 有 `host` 或 `base_url` 时都能作为 host 传入。
    model = getattr(agent.model_client, "model", getattr(args, "model", DEFAULT_OLLAMA_MODEL))
    host = getattr(agent.model_client, "host", getattr(agent.model_client, "base_url", getattr(args, "host", DEFAULT_OLLAMA_HOST)))
    print(build_welcome(agent, model=model, host=host))

    if args.prompt:
        # one-shot 模式：只跑一次 ask，不进入 REPL 循环。
        prompt = " ".join(args.prompt).strip()
        if prompt:
            print()
            try:
                print(agent.ask(prompt))
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                return 1
        return 0

    while True:
        # 交互模式：每次读取一条用户输入，交给同一个 agent，
        # 因此 session history 和 working memory 会跨轮延续。
        try:
            user_input = input("\ncobot> ").strip()
        except (EOFError, KeyboardInterrupt):
            # EOF：管道关闭或 Ctrl+D；KeyboardInterrupt：Ctrl+C
            print("")
            return 0

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            return 0
        if user_input == "/help":
            print(HELP_DETAILS)
            continue
        if user_input == "/memory":
            print(agent.memory_text())
            continue
        if user_input == "/session":
            print(agent.session_path)
            continue
        if user_input == "/reset":
            # 清空当前会话语境与 distillation memory，session id 行为由 `Cobot.reset` 定义。
            agent.reset()
            print("session reset")
            continue

        print()
        try:
            print(agent.ask(user_input))
        except RuntimeError as exc:
            # 与 one-shot 不同：REPL 里不 `return 1`，用户可改提示或配置后继续聊。
            print(str(exc), file=sys.stderr)
