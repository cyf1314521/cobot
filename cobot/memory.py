"""多步 agent 运行时使用的轻量「工作记忆」。

为什么要单独做一层记忆，而不是直接复用 `session.history`：
- session history 负责保存**完整事件流**（所有用户输入、所有工具结果），
  它体量大、噪声多，不适合每轮直接塞进 prompt。
- 这个模块只保留更小的一层「下一轮大概率还要用」的浓缩信息：
    * 当前任务摘要（task_summary）：模型容易在长链路里跑偏，
      一句话提醒它「我们到底在干什么」很重要。
    * 最近接触的文件（recent_files）
    * 文件短摘要（file_summaries）：避免把整段 read_file 结果再塞一遍。
    * 跨轮短笔记（episodic_notes）
- 此外还有一层落盘的**长期记忆**（durable）：
  按主题分类的 markdown 文件，跨 session、跨进程都保留下来，
  典型用途是「项目约定」「关键决策」「依赖事实」「用户偏好」。

三层关系一句话总结：
    history（全量、流式） → working/episodic（紧凑、单 session）→ durable（长期、跨 session）

这一层的状态结构在磁盘上长这样（见 `default_memory_state`）：
    {
        "working": {"task_summary": "...", "recent_files": [...]},
        "episodic_notes": [...],
        "file_summaries": {path: {summary, created_at, freshness}},
        # 下面三个是历史兼容字段，与 working 字段保持冗余镜像：
        "task": "...", "files": [...], "notes": [...],
        "next_note_index": 0,
        "durable_topics": [...],   # 由 normalize 时从磁盘 index 反推
    }
"""

import hashlib
from datetime import datetime
import re
from pathlib import Path

from .workspace import clip, now

# 三个上限：刻意保持小，让记忆始终是「精炼仪表盘」而不是「第二份历史」。
WORKING_FILE_LIMIT = 8
EPISODIC_NOTE_LIMIT = 12
FILE_SUMMARY_LIMIT = 6

# durable memory 的可选主题白名单：
# - 不允许模型自创主题，避免长期记忆变成自由文本垃圾桶；
# - 每个主题有固定的标题、概要、tag，落盘时统一 schema 写入 markdown。
DURABLE_TOPIC_DEFAULTS = {
    "project-conventions": {
        "title": "Project Conventions",
        "summary": "Stable repository conventions.",
        "tags": ["convention"],
    },
    "key-decisions": {
        "title": "Key Decisions",
        "summary": "Long-lived decisions and rationale anchors.",
        "tags": ["decision"],
    },
    "dependency-facts": {
        "title": "Dependency Facts",
        "summary": "Stable dependency and environment facts.",
        "tags": ["dependency"],
    },
    "user-preferences": {
        "title": "User Preferences",
        "summary": "Stable user preferences.",
        "tags": ["preference"],
    },
}


def default_memory_state():
    """返回一份「初次创建会话」时的空状态。

    设计上故意用结构化 dict，而不是一段自由文本摘要，原因：
    - 各字段独立维护、独立裁剪，方便预算控制；
    - 旧 session 升级时可以按字段补齐，而不用整体重算；
    - working/files/notes 三对字段是历史兼容残留：
      老版本只用 `task / files / notes`，后来才引入嵌套的 `working`，
      `normalize_memory_state` 会把两套字段保持互相镜像，向后兼容。
    """
    return {
        "working": {
            "task_summary": "",
            "recent_files": [],
        },
        "episodic_notes": [],
        "file_summaries": {},
        # 历史兼容镜像字段：与 working/episodic_notes 保持同步。
        "task": "",
        "files": [],
        "notes": [],
        # 下一条 episodic 笔记的自增 id，跨轮单调递增。
        "next_note_index": 0,
    }


class DurableMemoryStore:
    """长期记忆的磁盘读写层。

    存储布局：
        <workspace_root>/.cobot/memory/
            ├── MEMORY.md            ← 主题索引（人也看得懂，模型也能解析）
            └── topics/
                ├── project-conventions.md
                ├── key-decisions.md
                ├── dependency-facts.md
                └── user-preferences.md

    刻意选 markdown 而不是 JSON：
    - 这些条目用户也会去看、甚至手动编辑；
    - markdown 在 git diff 里更可读；
    - 解析靠固定格式的正则，不需要重型 schema。
    """

    def __init__(self, root):
        self.root = Path(root)
        self.index_path = self.root / "MEMORY.md"
        self.topics_dir = self.root / "topics"

    def topic_slugs(self):
        """读出当前已经存在的主题 id 列表（按 index 文件里的顺序）。"""
        return [topic["topic"] for topic in self.load_index()]

    def load_index(self):
        """解析 `MEMORY.md`，把每个主题块还原成结构化 dict。

        期望的 markdown 格式（每个主题三行）：
            - [topic-slug](topics/topic-slug.md): 标题文字
              - summary: 主题概要
              - tags: tag1, tag2
        其它行直接忽略。文件不存在视作「无主题」。
        """
        if not self.index_path.exists():
            return []
        lines = self.index_path.read_text(encoding="utf-8").splitlines()
        topics = []
        current = None
        for raw in lines:
            line = raw.strip()
            # 主题头行：抓到方括号 slug + 标题
            match = re.match(r"- \[([^\]]+)\]\([^)]+\):\s*(.+)", line)
            if match:
                current = {
                    "topic": match.group(1).strip(),
                    "title": match.group(2).strip(),
                    "summary": "",
                    "tags": [],
                }
                topics.append(current)
                continue
            # summary/tags 行必须挂在某个主题下，否则直接忽略
            if current is None:
                continue
            summary_match = re.match(r"- summary:\s*(.+)", line)
            if summary_match:
                current["summary"] = summary_match.group(1).strip()
                continue
            tags_match = re.match(r"- tags:\s*(.+)", line)
            if tags_match:
                current["tags"] = [tag.strip() for tag in tags_match.group(1).split(",") if tag.strip()]
        return topics

    def load_topic_notes(self, topic):
        """读单一主题的笔记文件（topics/<topic>.md），转成笔记 dict 列表。

        每条笔记会带上：
        - tags：来自文件头的 `- tags:` 行，所有笔记共用；
        - source：固定为主题 slug，便于召回时区分 durable vs episodic；
        - kind: "durable"，让 retrieval 上层能以不同权重处理。
        """
        path = self.topics_dir / f"{topic}.md"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        notes = []
        capture = False  # 进入 "## Notes" 段后才开始收集
        updated_at = ""
        tags = []
        for raw in lines:
            line = raw.strip()
            if line.startswith("- tags:"):
                tags = [tag.strip() for tag in line.split(":", 1)[1].split(",") if tag.strip()]
            elif line.startswith("- updated_at:"):
                updated_at = line.split(":", 1)[1].strip()
            elif line == "## Notes":
                capture = True
            elif capture and line.startswith("- "):
                notes.append(
                    {
                        "text": line[2:].strip(),
                        "tags": tags,
                        "source": topic,
                        # 没有 updated_at 时退化为当前时间，让排序仍可工作
                        "created_at": updated_at or now(),
                        "kind": "durable",
                    }
                )
        return notes

    @staticmethod
    def _subject_key(text):
        """从一条笔记里提取「主语」，用于「同主语条目互相覆盖」。

        例：
            "Build is uv sync"   → "build"
            "We use ruff"        → "we"  （注意小写 token 化）
            "项目使用 ruff"      → "项目"
        若没有命中任何模板，返回 None：调用方就不会做覆盖，仅追加。

        这样做是想避免长期记忆里同一件事被反复写多条，例如：
            "Build is uv sync"
            "Build uses uv sync"   ← 后者会覆盖前者
        """
        text = str(text).strip()
        patterns = (
            r"^(.+?)\s+is\s+.+$",
            r"^(.+?)\s+are\s+.+$",
            r"^(.+?)\s+uses?\s+.+$",
            r"^(.+?)\s+should\s+.+$",
            r"^(.+?)是.+$",
            r"^(.+?)使用.+$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, re.I)
            if match:
                subject = " ".join(_tokenize(match.group(1)))
                return subject or None
        return None

    def retrieval_candidates(self, query, limit=3):
        """根据 query 召回若干长期记忆条目。

        排序键依次为：
        1) tag 是否被精确命中（命中即 1，未命中即 0）
        2) keyword 重叠数（query token 与 note token 的交集大小）
        3) 创建时间（越新越优先）

        刻意不引入 embedding 之类的重武器：
        - 长期记忆体量小、主题有限，关键词重叠已经够好；
        - 透明可解释，方便调试；
        - 跨平台无依赖，不绑死任何向量库。
        """
        query_tokens = _tokenize(query)
        ranked = []
        for topic in self.load_index():
            notes = self.load_topic_notes(topic["topic"])
            for note in notes:
                note_tags = {tag.lower() for tag in note.get("tags", [])}
                # token 池来自 note 文本 + 主题标题 + tag，三处合并提高召回率
                note_tokens = _tokenize(note.get("text", "")) | _tokenize(topic.get("title", "")) | note_tags
                exact_tag_match = int(bool(query_tokens & note_tags))
                keyword_overlap = len(query_tokens & note_tokens)
                # 完全无重叠：不要进候选池，避免噪声
                if exact_tag_match == 0 and keyword_overlap == 0:
                    continue
                recency = _parse_timestamp(note.get("created_at"))
                ranked.append(((exact_tag_match, keyword_overlap, recency), note))
        # tuple 比较天然按从前到后逐项比较，刚好对应我们的优先级顺序
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [note for _, note in ranked[:limit]]

    def _write_index(self, topics):
        """重写整个 MEMORY.md 索引文件。

        采用「全量重写」而不是「增量改」是因为：
        - 文件体量很小（最多 4 个主题×3 行）；
        - 全量重写让格式总是规范，避免增量编辑导致的脏行；
        - 配合 `_write_topic` 一起调用时能保证 index 与 topic 文件一致。
        """
        self.root.mkdir(parents=True, exist_ok=True)
        self.topics_dir.mkdir(parents=True, exist_ok=True)
        lines = ["# Durable Memory Index", ""]
        for topic in topics:
            lines.append(f"- [{topic['topic']}](topics/{topic['topic']}.md): {topic['title']}")
            lines.append(f"  - summary: {topic['summary']}")
            lines.append(f"  - tags: {', '.join(topic['tags'])}")
        self.index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    def _write_topic(self, topic, notes):
        """重写单个主题文件 topics/<topic>.md。

        注意 `meta = DURABLE_TOPIC_DEFAULTS[topic]`：
        - 主题必须在白名单里，否则会 KeyError；
        - 标题/概要/tag 都用白名单里的固定值，模型不能自定义这些，
          只能往里加具体笔记（- 列表项）。
        """
        self.topics_dir.mkdir(parents=True, exist_ok=True)
        meta = DURABLE_TOPIC_DEFAULTS[topic]
        lines = [
            f"# {meta['title']}",
            "",
            f"- topic: {topic}",
            f"- summary: {meta['summary']}",
            f"- tags: {', '.join(meta['tags'])}",
            f"- updated_at: {now()}",
            "",
            "## Notes",
        ]
        for note in notes:
            lines.append(f"- {note}")
        (self.topics_dir / f"{topic}.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    def promote(self, promotions):
        """把若干 (topic, note_text) 提升进长期记忆，返回 (新增, 被替换)。

        参数：
            promotions: 形如 [("project-conventions", "Build uses uv sync"), ...]
                        的列表，由 runtime 在 `<final>` 解析阶段提取出来。

        返回：
            results    本次实际写入磁盘的条目（已经去重）
            superseded 被同主语覆盖掉的旧条目（"topic: old -> new" 字符串）

        关键行为：
        - 重复内容直接跳过（同主题同文本不会重复写）；
        - 同主语条目会替换旧的（见 `_subject_key`）；
        - 索引文件按 slug 字典序重写，保证可重现。
        """
        if not promotions:
            return [], []
        topics = {topic["topic"]: topic for topic in self.load_index()}
        topic_notes = {slug: [note["text"] for note in self.load_topic_notes(slug)] for slug in topics}
        results = []
        superseded = []
        for topic, note_text in promotions:
            meta = DURABLE_TOPIC_DEFAULTS[topic]
            # 主题不存在时按白名单默认值现场创建
            topics.setdefault(
                topic,
                {
                    "topic": topic,
                    "title": meta["title"],
                    "summary": meta["summary"],
                    "tags": list(meta["tags"]),
                },
            )
            existing = topic_notes.setdefault(topic, [])
            if note_text in existing:
                # 完全相同的笔记不写第二遍
                continue
            new_subject = self._subject_key(note_text)
            replaced = False
            if new_subject:
                # 同主语就地替换：保留位置不变，旧文本进 superseded 列表
                for index, old_text in enumerate(list(existing)):
                    if self._subject_key(old_text) == new_subject:
                        superseded.append(f"{topic}: {old_text} -> {note_text}")
                        existing[index] = note_text
                        replaced = True
                        break
            if not replaced:
                existing.append(note_text)
            results.append(f"{topic}: {note_text}")
        # 按 slug 排序后整体落盘，让索引文件 diff 友好。
        self._write_index([topics[slug] for slug in sorted(topics)])
        for topic, notes in topic_notes.items():
            self._write_topic(topic, notes)
        return results, superseded


# ---------------------------------------------------------------------------
# 一组小工具：值规范化、token 化、时间戳解析等
# ---------------------------------------------------------------------------

def _ensure_list(value):
    """把任意「单值或多值」输入统一成 list；None/空串视作空列表。

    用途：旧 session 反序列化时字段类型不稳定，例如：
        files: "a.py"     # 字符串
        files: ["a.py"]   # 列表
        files: ("a.py",)  # tuple
    用这个函数兜住，避免后续逻辑里到处写 isinstance 判断。
    """
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if value in (None, ""):
        return []
    return [value]


def _dedupe_preserve_order(items):
    """有序去重：保留第一次出现的位置，后续重复项跳过。"""
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def resolve_workspace_path(raw_path, workspace_root=None):
    """把 raw_path 解析成绝对路径，并保证它仍在 workspace_root 内。

    返回值有三种：
    - workspace_root 为 None：原样把 raw_path 包成 Path 返回（不做约束）。
    - 路径在 root 内：返回 resolve 后的绝对 Path。
    - 路径逃出 root（比如 ../../etc/passwd）：返回 None。

    与 `Cobot.path()` 的区别：那个是 runtime 调用工具时的硬护栏，会抛异常；
    这里更温和，只是返回 None，让上层决定怎么兜底。
    """
    path = Path(str(raw_path))
    if workspace_root is None:
        return path

    root = Path(workspace_root).resolve()
    candidate = path if path.is_absolute() else root / path
    resolved = candidate.resolve()
    try:
        # relative_to 抛异常说明 resolved 不在 root 树下，记忆系统就不去碰它
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved


def canonicalize_path(raw_path, workspace_root=None):
    """把任意输入路径统一成「相对仓库根的 posix 路径字符串」。

    举例（root=/repo）：
        /repo/src/x.py    → "src/x.py"
        src\\x.py          → "src/x.py"
        ./src/x.py        → "src/x.py"
        ../escape.py      → "../escape.py"  （逃逸时按原样字符串返回）

    用统一形式做 dict key 后，相同文件不会因为路径写法不同而被记两次。
    """
    resolved = resolve_workspace_path(raw_path, workspace_root)
    if resolved is None:
        # 逃逸路径：保留原文本（posix 化），让上层至少能定位到这条记忆
        return Path(str(raw_path)).as_posix()
    if workspace_root is None:
        return Path(str(raw_path)).as_posix()
    root = Path(workspace_root).resolve()
    return resolved.relative_to(root).as_posix()


def file_freshness(raw_path, workspace_root=None):
    """计算文件内容指纹（SHA256）；文件不存在或不可读返回 None。

    这是一切「记忆是否过期」判断的源头：
    - file_summaries 在写入时记录 freshness；
    - 下一轮 evaluate_resume_state 时再算一次，
      不一致就把对应 summary 失效掉。
    """
    resolved = resolve_workspace_path(raw_path, workspace_root)
    if resolved is None or not resolved.exists() or not resolved.is_file():
        return None
    return hashlib.sha256(resolved.read_bytes()).hexdigest()


def _tokenize(text):
    """切成「字母数字下划线」token 集合，统一小写。

    用 set 是因为后续做的是交集 / 并集运算（关键词重叠），不关心顺序与重复。
    """
    return {token.lower() for token in re.findall(r"[A-Za-z0-9_]+", str(text))}


def _parse_timestamp(value):
    """把 ISO8601 字符串转成 unix timestamp（用于排序）。

    解析失败返回 0：让无时间戳/坏时间戳的记忆始终排到最后，不影响优先级排序。
    """
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except Exception:
        return 0.0


def _normalize_note(note, index):
    """把一条原始笔记规范成统一结构：字符串、字典、其它都接住。

    - 字符串 → 包一层成 dict，自动补 tags/source/created_at；
    - dict   → 字段缺啥补啥；
    - 其它   → 强转字符串再走字符串分支。

    `index` 是这条笔记在数组中的下标，作为 fallback 的 note_index。
    """
    if isinstance(note, str):
        # 字符串笔记：截断到 500 字（和后续一致），避免一条 note 撑爆记忆
        text = clip(note.strip(), 500)
        return {
            "text": text,
            "tags": [],
            "source": "",
            "created_at": now(),
            "note_index": index,
            "kind": "episodic",
        }

    if not isinstance(note, dict):
        # 非 dict 非 str：兜底为字符串笔记
        text = clip(str(note).strip(), 500)
        return {
            "text": text,
            "tags": [],
            "source": "",
            "created_at": now(),
            "note_index": index,
            "kind": "episodic",
        }

    text = clip(str(note.get("text", "")).strip(), 500)
    tags = [str(tag).strip() for tag in _ensure_list(note.get("tags", [])) if str(tag).strip()]
    source = str(note.get("source", "")).strip()
    created_at = str(note.get("created_at", "")).strip() or now()
    note_index = int(note.get("note_index", index))
    kind = str(note.get("kind", "episodic")).strip() or "episodic"
    return {
        "text": text,
        "tags": _dedupe_preserve_order(tags),
        "source": source,
        "created_at": created_at,
        "note_index": note_index,
        "kind": kind,
    }


def normalize_memory_state(state, workspace_root=None):
    """把任意「磁盘里读出来的 state」规范化成当前 runtime 期望的结构。

    为什么需要这一层：
    - session.json 是 JSON，类型并不严格；
    - 不同版本的 cobot 可能写入了不同字段（例如老版本只有 task/files/notes，
      新版本嵌入了 working/episodic_notes/file_summaries）；
    - 读 session 时如果直接用，逻辑里到处都要处理「字段不存在 / 类型不对」。

    所以这个函数把 state 改成：
    - working / episodic_notes / file_summaries 三大块结构齐全
    - task / files / notes 三个老字段保持镜像，向后兼容
    - durable_topics 按当前 .cobot/memory 目录现场反查得到

    它会**就地修改并返回** state。
    """
    if state is None:
        state = default_memory_state()
    elif not isinstance(state, dict):
        raise TypeError("memory state must be a mapping")

    # ---------- working 字段 ----------
    # working 块用嵌套 dict 是因为字段未来还会扩展（如增加 next_step 等），
    # 嵌一层比扁平字段更易演进。
    working = state.get("working")
    if not isinstance(working, dict):
        working = {}
    working.setdefault("task_summary", "")
    working.setdefault("recent_files", [])
    # 任务摘要做硬截断：模型有时候会把摘要写得很长，影响 prompt 预算
    working["task_summary"] = clip(str(working.get("task_summary", "")).strip(), 300)
    # 文件列表：路径规范化 + 去重 + 仅保留最近 N 个
    working["recent_files"] = _dedupe_preserve_order(
        [
            canonicalize_path(path, workspace_root)
            for path in _ensure_list(working.get("recent_files", []))
            if str(path).strip()
        ]
    )[-WORKING_FILE_LIMIT:]
    state["working"] = working

    # 老字段兜底：working 为空但旧字段有值时，向上迁移一次
    if not str(working["task_summary"]).strip() and state.get("task"):
        working["task_summary"] = clip(str(state.get("task", "")).strip(), 300)
    if not working["recent_files"] and state.get("files"):
        working["recent_files"] = _dedupe_preserve_order(
            [
                canonicalize_path(path, workspace_root)
                for path in _ensure_list(state.get("files", []))
                if str(path).strip()
            ]
        )[-WORKING_FILE_LIMIT:]

    # ---------- episodic_notes 字段 ----------
    episodic_notes = state.get("episodic_notes")
    if not isinstance(episodic_notes, list):
        episodic_notes = []

    if not episodic_notes and state.get("notes"):
        # 老格式：notes 是字符串数组，逐条 normalize
        episodic_notes = [
            _normalize_note(note, index)
            for index, note in enumerate(_ensure_list(state.get("notes", [])))
            if str(note).strip()
        ]
    else:
        normalized_notes = []
        for index, note in enumerate(episodic_notes):
            # 跳过空白字符串 note，避免在记忆里留一堆没意义的占位
            if isinstance(note, str) and not str(note).strip():
                continue
            normalized_notes.append(_normalize_note(note, index))
        episodic_notes = normalized_notes
    # 末尾保留最近 N 条；旧条目自动「滚出」记忆
    episodic_notes = episodic_notes[-EPISODIC_NOTE_LIMIT:]
    state["episodic_notes"] = episodic_notes

    # ---------- file_summaries 字段 ----------
    # 结构是 path -> {summary, created_at, freshness}
    file_summaries = state.get("file_summaries")
    if not isinstance(file_summaries, dict):
        file_summaries = {}
    normalized_file_summaries = {}
    for path, summary in file_summaries.items():
        path = canonicalize_path(path, workspace_root)
        if isinstance(summary, dict):
            text = clip(str(summary.get("summary", "")).strip(), 500)
            created_at = str(summary.get("created_at", "")).strip() or now()
            freshness = summary.get("freshness")
            # freshness 允许为 None（文件已不存在时）；空串视作 None
            freshness = None if freshness in (None, "") else str(freshness).strip() or None
        else:
            # 兼容旧格式：summary 直接是字符串
            text = clip(str(summary).strip(), 500)
            created_at = now()
            freshness = None
        if not path or not text:
            # 路径或摘要为空都不写入，避免无效条目
            continue
        normalized_file_summaries[path] = {
            "summary": text,
            "created_at": created_at,
            "freshness": freshness,
        }
    state["file_summaries"] = normalized_file_summaries

    # ---------- next_note_index 字段 ----------
    # 必须严格大于现有最大 note_index，保证新加的笔记 id 不冲突
    next_note_index = state.get("next_note_index")
    if not isinstance(next_note_index, int) or next_note_index < 0:
        next_note_index = 0
    max_index = max([note["note_index"] for note in episodic_notes], default=-1)
    state["next_note_index"] = max(next_note_index, max_index + 1)

    # ---------- 老字段镜像 ----------
    # 这三个字段是历史遗留，保持与 working/episodic 的同步，让旧消费者不出错
    state["task"] = working["task_summary"]
    state["files"] = list(working["recent_files"])
    state["notes"] = [note["text"] for note in episodic_notes]

    # ---------- durable_topics ----------
    # 不存 durable 内容到 session，只把「主题列表」反推一遍，
    # 实际笔记永远以磁盘为准
    durable_root = Path(workspace_root) / ".cobot" / "memory" if workspace_root is not None else None
    durable_store = DurableMemoryStore(durable_root) if durable_root is not None else None
    state["durable_topics"] = durable_store.topic_slugs() if durable_store is not None else []
    return state


# ---------------------------------------------------------------------------
# 一组「函数式」的 setter：每次调用都会先 normalize 再修改，便于幂等
# ---------------------------------------------------------------------------

def set_task_summary(state, summary, workspace_root=None):
    """更新当前任务摘要（限长 300 字）。"""
    state = normalize_memory_state(state, workspace_root)
    state["working"]["task_summary"] = clip(str(summary).strip(), 300)
    state["task"] = state["working"]["task_summary"]
    return state


def remember_file(state, path, workspace_root=None):
    """把某文件登记为「最近接触」，已存在则提到末尾（LRU 风格）。"""
    state = normalize_memory_state(state, workspace_root)
    path = canonicalize_path(path, workspace_root).strip()
    if not path:
        return state
    # 先把同名条目剔出，再追加到末尾，等价于把它提为最近访问
    files = [item for item in state["working"]["recent_files"] if item != path]
    files.append(path)
    state["working"]["recent_files"] = files[-WORKING_FILE_LIMIT:]
    state["files"] = list(state["working"]["recent_files"])
    return state


def append_note(state, text, tags=(), source="", created_at=None, workspace_root=None, kind="episodic"):
    """新增一条 episodic 笔记。

    特性：
    - 同文本笔记不会重复（命中即先剔掉再追加，达到「move to recent」效果）；
    - 严格控制每条 500 字、整体 EPISODIC_NOTE_LIMIT 条；
    - note_index 单调递增，可作为「这是第几条 note」的稳定 id。
    """
    state = normalize_memory_state(state, workspace_root)
    text = clip(str(text).strip(), 500)
    if not text:
        return state

    normalized_tags = _dedupe_preserve_order(
        [str(tag).strip() for tag in _ensure_list(tags) if str(tag).strip()]
    )
    note = {
        "text": text,
        "tags": normalized_tags,
        "source": str(source).strip(),
        "created_at": str(created_at).strip() if created_at else now(),
        "note_index": int(state.get("next_note_index", 0)),
        "kind": str(kind).strip() or "episodic",
    }
    state["next_note_index"] = note["note_index"] + 1

    # 同文本去重：先过滤掉旧的同文本 note，再把新的（更新了 created_at/tags）追加到末尾
    notes = [item for item in state["episodic_notes"] if item["text"] != note["text"]]
    notes.append(note)
    state["episodic_notes"] = notes[-EPISODIC_NOTE_LIMIT:]
    state["notes"] = [item["text"] for item in state["episodic_notes"]]
    return state


def set_file_summary(state, path, summary, workspace_root=None):
    """为某文件登记一条短摘要（同时记录 freshness）。

    被 runtime 在 read_file 工具结束后调用。下一轮组 prompt 时，
    `render_memory_text` 会把还「新鲜」的摘要展示在 Memory 仪表盘里。
    """
    state = normalize_memory_state(state, workspace_root)
    path = canonicalize_path(path, workspace_root).strip()
    summary = clip(str(summary).strip(), 500)
    if not path or not summary:
        return state
    state["file_summaries"][path] = {
        "summary": summary,
        "created_at": now(),
        "freshness": file_freshness(path, workspace_root),
    }
    return state


def invalidate_file_summary(state, path, workspace_root=None):
    """显式删掉某文件的摘要：write_file/patch_file 之后会触发。

    与「freshness 失配自动失效」是两条独立路径：
    - 这条用于 agent 知道「我刚改过」，主动作废；
    - 那条用于 resume 时检测「外部世界改过」，被动作废。
    """
    state = normalize_memory_state(state, workspace_root)
    path = canonicalize_path(path, workspace_root).strip()
    if not path:
        return state
    state["file_summaries"].pop(path, None)
    return state


def invalidate_stale_file_summaries(state, workspace_root=None):
    """扫一遍所有 file_summary，把 freshness 已经变化的全部丢掉。

    返回 (state, invalidated_paths)。被 `Cobot.evaluate_resume_state` 调用，
    任何外部对仓库的改动（拉新代码、其它工具改文件等）都能在 resume 时
    自动让旧摘要失效。
    """
    state = normalize_memory_state(state, workspace_root)
    invalidated = []
    for path, summary in list(state["file_summaries"].items()):
        current_freshness = file_freshness(path, workspace_root)
        if summary.get("freshness") == current_freshness:
            continue
        invalidated.append(path)
        state["file_summaries"].pop(path, None)
    return state, invalidated


def summarize_read_result(result, limit=180):
    """把 `tool_read_file` 的输出压成一条短摘要，写进记忆。

    我们不会把完整文件内容塞进记忆层（那是 history 的事），
    这里只保留「足够提醒下一轮刚刚读到了什么」的 180 字摘要。

    具体做法：
    - 跳过开头的 `# <path>` 标题行
    - 取剩余前 3 个非空行，用 ` | ` 连成一条
    - 再 clip 到 limit 字
    """
    lines = [line.strip() for line in str(result).splitlines() if line.strip()]
    if not lines:
        return "(empty)"
    if lines[0].startswith("# "):
        lines = lines[1:]
    if not lines:
        return "(empty)"
    summary = " | ".join(lines[:3])
    return clip(summary, limit)


def retrieval_candidates(state, query, limit=3, workspace_root=None):
    """按 query 召回最多 limit 条「相关笔记」（episodic + durable 合并）。

    排序策略与 DurableMemoryStore 保持一致：
        (tag 精确命中, 关键词重叠数, 创建时间, note_index)
    note_index 用于 episodic 的 tie-breaker；durable 没有 index，统一填 -1，
    意味着 episodic 和 durable 完全平分（在前三项相同的情况下）也会按一定顺序稳定。
    """
    state = normalize_memory_state(state, workspace_root)
    query_tokens = _tokenize(query)
    ranked = []
    for note in state["episodic_notes"]:
        # 召回逻辑故意保持简单透明：先看 tag 精确命中，
        # 再看关键词重叠，最后看新旧程度。这里不引入 embedding。
        note_tags = {tag.lower() for tag in note.get("tags", [])}
        note_tokens = _tokenize(note.get("text", "")) | _tokenize(note.get("source", "")) | note_tags
        exact_tag_match = int(bool(query_tokens & note_tags))
        keyword_overlap = len(query_tokens & note_tokens)
        if exact_tag_match == 0 and keyword_overlap == 0:
            continue
        recency = _parse_timestamp(note.get("created_at"))
        note_index = int(note.get("note_index", 0))
        ranked.append(((exact_tag_match, keyword_overlap, recency, note_index), note))

    # 长期记忆也参与召回，并入同一份排序队列
    if workspace_root is not None:
        durable_store = DurableMemoryStore(Path(workspace_root) / ".cobot" / "memory")
        for note in durable_store.retrieval_candidates(query, limit=limit):
            note_tags = {tag.lower() for tag in note.get("tags", [])}
            note_tokens = _tokenize(note.get("text", "")) | _tokenize(note.get("source", "")) | note_tags
            exact_tag_match = int(bool(query_tokens & note_tags))
            keyword_overlap = len(query_tokens & note_tokens)
            recency = _parse_timestamp(note.get("created_at"))
            ranked.append(((exact_tag_match, keyword_overlap, recency, -1), note))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [note for _, note in ranked[:limit]]


def retrieval_view(state, query, limit=3, workspace_root=None):
    """把召回结果格式化成可直接拼进 prompt 的一段 markdown。

    无候选时输出 `- none`，避免空 section 让模型误以为是故障。
    """
    candidates = retrieval_candidates(state, query, limit=limit, workspace_root=workspace_root)
    lines = ["Relevant memory:"]
    if not candidates:
        lines.append("- none")
        return "\n".join(lines)
    for note in candidates:
        lines.append(f"- {note['text']}")
    return "\n".join(lines)


def render_memory_text(state, workspace_root=None):
    """渲染给模型看的「Memory 仪表盘」。

    只展示元信息：
    - 当前任务摘要
    - 最近文件路径列表
    - 仍新鲜的文件摘要（按 freshness 校验）
    - episodic 笔记**条数**（笔记正文不展开，留给 retrieval_view 按需提供）
    - durable 主题列表（仅 slug）

    设计意图：让模型在每轮看到一个稳定、紧凑的「现状速览」，
    需要更深入信息时再去 history 或 retrieval_view 拿。
    """
    state = normalize_memory_state(state, workspace_root)
    lines = [
        "Memory:",
        f"- task: {state['working']['task_summary'] or '-'}",
        f"- recent_files: {', '.join(state['working']['recent_files']) or '-'}",
    ]

    summaries = []
    # 只展示前 FILE_SUMMARY_LIMIT 个文件的摘要，且 freshness 必须仍匹配
    for path in state["working"]["recent_files"][:FILE_SUMMARY_LIMIT]:
        summary = state["file_summaries"].get(path, {})
        current_freshness = file_freshness(path, workspace_root)
        if summary.get("summary", "") and summary.get("freshness") == current_freshness:
            summaries.append(f"- {path}: {summary['summary']}")
    if summaries:
        lines.append("- file_summaries:")
        lines.extend(f"  {line}" for line in summaries)
    else:
        lines.append("- file_summaries: -")

    lines.append(f"- episodic_notes: {len(state['episodic_notes'])}")
    durable_topics = state.get("durable_topics", [])
    lines.append(f"- durable_topics: {', '.join(durable_topics) or '-'}")
    return "\n".join(lines)


def is_effectively_empty(state, workspace_root=None):
    """判断记忆是否「事实上是空的」：四大块全空才算。

    用于 runtime 决定是否需要在 prompt 里展示 Memory 段。
    """
    state = normalize_memory_state(state, workspace_root)
    return (
        not str(state["working"]["task_summary"]).strip()
        and not state["working"]["recent_files"]
        and not state["episodic_notes"]
        and not state["file_summaries"]
    )


class LayeredMemory:
    """三层记忆的对外门面：runtime 与 ContextManager 只跟它打交道。

    它本身不持有重型状态，所有真状态都在 `self.state`（dict）里，
    所有方法实质上是「调上面那些函数式 setter / getter，再把结果写回 self.state」。

    为什么要再包一层 class：
    - 调用方只想写 `agent.memory.remember_file(path)`，不想关心 state 在哪；
    - 把 workspace_root 缓存为实例字段，免得每次都传；
    - durable_store 也按 workspace_root 一次性构造，复用磁盘 IO。
    """

    def __init__(self, state=None, workspace_root=None):
        self.workspace_root = workspace_root
        self.state = normalize_memory_state(state, workspace_root)
        # 没有 workspace_root（例如纯内存测试）时不构造 durable store，
        # 这样调用 promote_durable 会安全地直接返回空结果。
        self.durable_store = DurableMemoryStore(Path(workspace_root) / ".cobot" / "memory") if workspace_root is not None else None

    def to_dict(self):
        """导出当前状态字典：每次都先 normalize，确保给外部的是规范数据。"""
        self.state = normalize_memory_state(self.state, self.workspace_root)
        return self.state

    def canonical_path(self, path):
        """对外暴露的路径规范化入口（与 runtime 共享同一份语义）。"""
        return canonicalize_path(path, self.workspace_root)

    def set_task_summary(self, summary):
        self.state = set_task_summary(self.state, summary, self.workspace_root)
        return self

    def remember_file(self, path):
        self.state = remember_file(self.state, path, self.workspace_root)
        return self

    def append_note(self, text, tags=(), source="", created_at=None, kind="episodic"):
        self.state = append_note(
            self.state,
            text,
            tags=tags,
            source=source,
            created_at=created_at,
            workspace_root=self.workspace_root,
            kind=kind,
        )
        return self

    def set_file_summary(self, path, summary):
        self.state = set_file_summary(self.state, path, summary, self.workspace_root)
        return self

    def invalidate_file_summary(self, path):
        self.state = invalidate_file_summary(self.state, path, self.workspace_root)
        return self

    def invalidate_stale_file_summaries(self):
        """批量失效 + 返回失效路径列表（runtime 会据此触发 checkpoint）。"""
        self.state, invalidated = invalidate_stale_file_summaries(self.state, self.workspace_root)
        return invalidated

    def retrieval_candidates(self, query, limit=3):
        return retrieval_candidates(self.state, query, limit=limit, workspace_root=self.workspace_root)

    def retrieval_view(self, query, limit=3):
        return retrieval_view(self.state, query, limit=limit, workspace_root=self.workspace_root)

    def render_memory_text(self):
        return render_memory_text(self.state, self.workspace_root)

    def promote_durable(self, promotions):
        """把若干 (topic, note) 提升进长期记忆；没有 durable_store 时直接返回空。

        runtime 在 `<final>` 之后调用：从模型的最终回答里抽出
        `项目约定：xxx` 这种格式行 → 这里落盘。
        """
        if self.durable_store is None:
            return [], []
        # 落盘前后都 normalize：保持 state 中 durable_topics 镜像与磁盘一致
        self.state = normalize_memory_state(self.state, self.workspace_root)
        promoted, superseded = self.durable_store.promote(promotions)
        self.state = normalize_memory_state(self.state, self.workspace_root)
        return promoted, superseded
