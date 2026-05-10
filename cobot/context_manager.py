"""Prompt 组装与上下文预算控制。

这个模块回答一个核心问题：
    每一轮到底把多少 prefix、memory、相关笔记、历史
    以及当前用户请求送进模型？

整个 prompt 被划分成 5 个 section，按下面的顺序拼装：

    ┌─ prefix ──────────────────────────────────┐
    │  系统人设 + 工具列表 + 调用语法示例 +        │
    │  workspace 快照（cwd/branch/status 等）    │
    │  + 可选的 checkpoint 提示                   │
    ├─ memory ──────────────────────────────────┤
    │  当前任务摘要 / 最近文件 / 文件短摘要         │
    ├─ relevant_memory ─────────────────────────┤
    │  按当前 user_message 召回的少量相关 note    │
    ├─ history ─────────────────────────────────┤
    │  之前轮次的 [user]/[assistant]/[tool] 事件  │
    │  非最近窗口外的旧事件会被压缩或合并          │
    ├─ current_request ─────────────────────────┤
    │  用户这一轮的输入（永不裁剪）                │
    └───────────────────────────────────────────┘

预算策略：
- 每个 section 都有「目标预算」（DEFAULT_SECTION_BUDGETS）和「下限」
  （默认是预算的 1/4，至少 20 字）。
- 如果整体超过 total_budget，按 DEFAULT_REDUCTION_ORDER 顺序逐段压缩，
  优先牺牲信息密度低、可恢复性强的段（relevant_memory > history > memory > prefix）。
- current_request 永远保留全文。

返回的 metadata 包含每段原始/裁剪长度、缓存 key、压缩日志等，
runtime 写到 trace/report 里供事后解释「这一轮 prompt 是怎么拼出来的」。
"""

from __future__ import annotations

import json
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 常量与默认配置
# ---------------------------------------------------------------------------
# 整体 prompt 上限（字符数）。当前没用 token 计数器是为了：
# (1) 跨 provider 通用，token 计算依赖具体 tokenizer；
# (2) 字符级控制对中文/代码也算稳妥的近似。
DEFAULT_TOTAL_BUDGET = 12000

# 各 section 的目标预算：4 个数字加起来 ≈ 11600，留约 400 给空行和 current_request。
DEFAULT_SECTION_BUDGETS = {
    "prefix": 3600,
    "memory": 1600,
    "relevant_memory": 1200,
    "history": 5200,
}

# 各 section 的「最低下限」：超预算压缩时不可降到这个值以下，
# 避免某段被压成 0 字让模型失去关键信号（例如把 prefix 全砍掉就没工具规则了）。
DEFAULT_SECTION_FLOORS = {
    "prefix": 1200,
    "memory": 400,
    "relevant_memory": 300,
    "history": 1500,
}

# 当 prompt 超预算时，压缩顺序：
# 1. relevant_memory：本轮相关性最弱，先压
# 2. history：可以靠摘要/旧条目折叠保留语义
# 3. memory：是仪表盘性质，再压
# 4. prefix：最稳定也最重要，最后才动
DEFAULT_REDUCTION_ORDER = ("relevant_memory", "history", "memory", "prefix")

# 渲染顺序：决定段在最终 prompt 字符串中出现的位置
SECTION_ORDER = ("prefix", "memory", "relevant_memory", "history", "current_request")
CURRENT_REQUEST_SECTION = "current_request"

# 召回笔记的硬上限：超过这个数量再相关也不要，避免长尾噪声
RELEVANT_MEMORY_LIMIT = 3


def _tail_clip(text, limit):
    """把 text 裁到至多 limit 字符；若超长，从前面切，保留**末尾**。

    用于历史/笔记之类「越靠近末尾越重要」的内容：
        "这是一段很长的笔..."  →  长度 > limit 时切成  "...的笔记尾部"

    特殊情况：
    - limit <= 0：返回空串
    - limit <= 3：连 "..." 都放不下，直接前缀切
    """
    text = str(text)
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


@dataclass
class SectionRender:
    """一个 section 的渲染结果，连同元数据一起带回去。

    字段含义：
    - raw       原始未裁剪文本
    - budget    本轮分配给这段的预算
    - rendered  最终拼进 prompt 的文本（可能是 raw 的截断/压缩版本）
    - details   段特有的细节（例如 history 里压缩了多少条目）
    """
    raw: str
    budget: int
    rendered: str
    details: dict | None = None

    @property
    def raw_chars(self):
        return len(self.raw)

    @property
    def rendered_chars(self):
        return len(self.rendered)


class ContextManager:
    """每轮 prompt 的「装配车间」。

    职责：
    1. 从 agent 拿到稳定 prefix、memory、history 等原料；
    2. 按预算组装；
    3. 必要时按顺序压缩；
    4. 输出最终 prompt 字符串 + 一份富 metadata。
    """

    def __init__(
        self,
        agent,
        total_budget=DEFAULT_TOTAL_BUDGET,
        section_budgets=None,
        section_floors=None,
        reduction_order=None,
    ):
        self.agent = agent
        self.total_budget = int(total_budget)
        # 复制一份默认值再 update：避免外部传入 dict 与默认 dict 共享引用
        self.section_budgets = dict(DEFAULT_SECTION_BUDGETS)
        if section_budgets:
            self.section_budgets.update({str(key): int(value) for key, value in section_budgets.items()})
        # floor 支持「外部覆盖 + 自动按预算 1/4 推导」两种来源
        self._section_floor_overrides = {str(key): int(value) for key, value in (section_floors or {}).items()}
        self.section_floors = self._compute_section_floors()
        self.reduction_order = tuple(reduction_order or DEFAULT_REDUCTION_ORDER)

    def build(self, user_message):
        """按预算组装一轮完整 prompt。

        为什么存在：
        仅靠用户这一轮输入，模型并不知道当前仓库状态、会话里已经读过什么、
        哪些旧信息还值得继续参考。这个函数负责把"稳定基线 + 工作记忆 +
        相关笔记 + 历史 + 当前请求"拼成真正发给模型的 prompt。

        输入 / 输出：
        - 输入：`user_message`，也就是用户当前这一轮的新请求。
        - 输出：`(prompt, metadata)`。
          `prompt` 是最终发送给模型的文本；
          `metadata` 记录了每个 section 的原始长度、裁剪后的长度、是否触发了
          预算收缩等信息，后续会进入 trace/report，便于解释这轮 prompt
          是怎么被拼出来的。

        在 agent 链路里的位置：
        它位于 `Cobot.ask()` 的每轮模型调用之前，是"真正发请求给模型"
        的最后一道组装工序。`WorkspaceContext` 提供稳定前缀，`LayeredMemory`
        提供工作记忆，这个函数则把它们和当前请求合成一份可控大小的 prompt。
        """
        user_message = str(user_message)
        # floor 与 budget 是关联的，重新计算确保 budget 调整后 floor 也跟上
        self.section_floors = self._compute_section_floors()

        # ---- 读 feature flags：runtime 允许实验性地关闭 memory / relevant_memory / 压缩 ----
        memory_enabled = True
        relevant_memory_enabled = True
        context_reduction_enabled = True
        if hasattr(self.agent, "feature_enabled"):
            memory_enabled = self.agent.feature_enabled("memory")
            relevant_memory_enabled = self.agent.feature_enabled("relevant_memory")
            context_reduction_enabled = self.agent.feature_enabled("context_reduction")

        # ---- 各段的「原料文本」 ----
        section_texts = {
            "prefix": str(getattr(self.agent, "prefix", "")),
            # 关闭 memory feature 时塞一个明确的占位符，比静默删掉更易调试
            "memory": "Memory:\n- disabled" if not memory_enabled else str(self.agent.memory_text()),
            "history": "",  # 历史在渲染阶段单独处理，不经过 _tail_clip
            CURRENT_REQUEST_SECTION: f"Current user request:\n{user_message}",
        }
        # checkpoint 信息附在 prefix 末尾：让模型一眼看见 "上次走到哪了"
        checkpoint_text = ""
        if hasattr(self.agent, "render_checkpoint_text"):
            checkpoint_text = str(self.agent.render_checkpoint_text() or "").strip()
        if checkpoint_text:
            section_texts["prefix"] = section_texts["prefix"] + "\n\n" + checkpoint_text

        # ---- 召回相关笔记（episodic + durable） ----
        selected_notes = []
        if memory_enabled and relevant_memory_enabled and hasattr(self.agent, "memory") and hasattr(self.agent.memory, "retrieval_candidates"):
            selected_notes = self.agent.memory.retrieval_candidates(user_message, limit=RELEVANT_MEMORY_LIMIT)

        # ---- 关闭压缩 feature 时走「不裁剪」路径 ----
        # 这是一个 ablation switch：测试想看「没有预算控制时 prompt 长成什么样」时启用
        if not context_reduction_enabled:
            rendered = self._render_sections_without_reduction(section_texts, selected_notes=selected_notes)
            prompt = self._assemble_prompt(rendered)
            metadata = self._metadata(
                prompt=prompt,
                rendered=rendered,
                budgets={section: render.budget for section, render in rendered.items() if section != CURRENT_REQUEST_SECTION},
                reduction_log=[],
                selected_notes=selected_notes,
                user_message=user_message,
                section_texts=section_texts,
            )
            return prompt, metadata

        # ---- 主路径：按预算渲染，超额时再压缩 ----
        budgets = dict(self.section_budgets)
        rendered = self._render_sections(section_texts, budgets, selected_notes=selected_notes)
        prompt = self._assemble_prompt(rendered)
        reduction_log = []

        # 如果 prompt 超预算，就按固定顺序不断压缩。
        # 这里的顺序体现了平台偏好：
        # 先牺牲 relevant_memory，再牺牲 history，然后才动 memory 和 prefix。
        # 最新用户请求永远不裁剪，因为那是本轮最重要的输入。
        while len(prompt) > self.total_budget:
            overflow = len(prompt) - self.total_budget
            reduced = False
            for section in self.reduction_order:
                floor = int(self.section_floors.get(section, 0))
                current_budget = int(budgets.get(section, 0))
                # 已经压到 floor 了，这一段就不再动了
                if current_budget <= floor:
                    continue
                # 一次最多压掉 overflow 字符，但不能跌破 floor
                new_budget = max(floor, current_budget - overflow)
                if new_budget >= current_budget:
                    continue
                reduction_log.append(
                    {
                        "section": section,
                        "before_chars": current_budget,
                        "after_chars": new_budget,
                        "overflow_chars": overflow,
                    }
                )
                budgets[section] = new_budget
                # 重新渲染并跳出 for 循环，让外层 while 用更新后的 prompt 重新判断
                rendered = self._render_sections(section_texts, budgets, selected_notes=selected_notes)
                prompt = self._assemble_prompt(rendered)
                reduced = True
                break
            if not reduced:
                # 所有 section 都已经压到 floor，但仍超预算：放弃继续压，保留现状
                # 这种情况只有当 user_message 本身就超长时才会出现
                break

        metadata = self._metadata(
            prompt=prompt,
            rendered=rendered,
            budgets=budgets,
            reduction_log=reduction_log,
            selected_notes=selected_notes,
            user_message=user_message,
            section_texts=section_texts,
        )
        return prompt, metadata

    def _render_sections_without_reduction(self, section_texts, selected_notes=None):
        """「不压缩」路径下的渲染：每段都用原文长度作 budget，等于不裁剪。

        仅在 ablation 测试时使用：让我们能直观看到预算策略到底节省了多少 token。
        """
        selected_notes = selected_notes or []
        relevant_lines = ["Relevant memory:"]
        if selected_notes:
            relevant_lines.extend(f"- {note['text']}" for note in selected_notes)
        else:
            relevant_lines.append("- none")
        relevant_raw = "\n".join(relevant_lines)
        history = list(getattr(self.agent, "session", {}).get("history", []))
        history_raw = self._raw_history_text(history)
        return {
            "prefix": SectionRender(raw=section_texts["prefix"], budget=len(section_texts["prefix"]), rendered=section_texts["prefix"], details={}),
            "memory": SectionRender(raw=section_texts["memory"], budget=len(section_texts["memory"]), rendered=section_texts["memory"], details={}),
            "relevant_memory": SectionRender(
                raw=relevant_raw,
                budget=len(relevant_raw),
                rendered=relevant_raw,
                details={
                    "selected_notes": [note["text"] for note in selected_notes],
                    "rendered_notes": [note["text"] for note in selected_notes],
                    "selected_count": len(selected_notes),
                    "rendered_count": len(selected_notes),
                    "note_budget": 0,
                },
            ),
            "history": SectionRender(raw=history_raw, budget=len(history_raw), rendered=history_raw, details={"rendered_entries": []}),
            CURRENT_REQUEST_SECTION: SectionRender(
                raw=section_texts[CURRENT_REQUEST_SECTION],
                budget=0,
                rendered=section_texts[CURRENT_REQUEST_SECTION],
                details={},
            ),
        }

    def _compute_section_floors(self):
        """推导每段的最低下限：默认是预算的 1/4，至少 20 字；外部 override 优先。"""
        floors = {
            section: max(20, int(budget) // 4)
            for section, budget in self.section_budgets.items()
        }
        floors.update(self._section_floor_overrides)
        return floors

    def _render_sections(self, section_texts, budgets, selected_notes=None):
        """对每段执行各自的「按预算渲染」逻辑，返回 dict[section -> SectionRender]。"""
        rendered = {}
        for section in SECTION_ORDER:
            budget = budgets.get(section)
            if section == CURRENT_REQUEST_SECTION:
                # current_request 不参与预算控制，永远完整保留
                raw = section_texts[section]
                rendered[section] = SectionRender(raw=raw, budget=0, rendered=raw, details={})
            elif section == "relevant_memory":
                # relevant_memory 有自己的"分笔记预算"逻辑，单独处理
                rendered[section] = self._render_relevant_memory(selected_notes or [], int(budget or 0))
            elif section == "history":
                # history 需要「最近窗口保全 + 远端折叠」逻辑，单独处理
                rendered[section] = self._render_history_section(int(budget or 0))
            else:
                # prefix / memory：直接 _tail_clip 即可，重要内容在末尾的概率更高
                raw = section_texts[section]
                rendered_text = _tail_clip(raw, int(budget)) if budget is not None else raw
                rendered[section] = SectionRender(raw=raw, budget=int(budget) if budget is not None else 0, rendered=rendered_text, details={})
        return rendered

    def _render_relevant_memory(self, selected_notes, budget):
        """让每条 note 平分预算，避免一条长 note 把其他全挤没。

        步骤：
        1. 算每条 note 的 per_note_budget（扣掉 header / 列表标记的固定开销后均分）；
        2. 用这个预算 _tail_clip 每条；
        3. 如果整体仍超预算，就把 per_note_budget -= 1 再来一次（很少发生，
           主要是为了防止预算特别紧时陷入边界情况）；
        4. 最坏情况退化为对 raw 整体 _tail_clip。
        """
        header = "Relevant memory:"
        note_texts = [str(note.get("text", "")) for note in selected_notes if str(note.get("text", "")).strip()]
        raw_lines = [header] + [f"- {text}" for text in note_texts]
        raw = "\n".join(raw_lines) if note_texts else "\n".join([header, "- none"])
        if not note_texts:
            # 没有相关笔记：仍然输出一个 header 和占位符，让模型知道"召回过但没找到"
            rendered = raw
            return SectionRender(
                raw=raw,
                budget=budget,
                rendered=rendered,
                details={
                    "selected_notes": [],
                    "rendered_notes": [],
                    "selected_count": 0,
                    "rendered_count": 0,
                    "note_budget": 0,
                },
            )

        per_note_budget = self._per_note_budget(budget, len(note_texts), header)
        rendered_notes = []
        while True:
            # 让每条 note 平分这一段的预算，避免一条超长笔记把其他笔记都挤掉。
            rendered_notes = [_tail_clip(text, per_note_budget) for text in note_texts]
            rendered = "\n".join([header] + [f"- {text}" for text in rendered_notes])
            # 多数情况一次就够：长度 OK 或者 per_note_budget 已经到下限就退出
            if len(rendered) <= budget or per_note_budget <= 1:
                break
            per_note_budget -= 1

        if len(rendered) > budget and budget > 0:
            # 兜底：仍超预算就直接对整段 raw 做尾部截断
            rendered = _tail_clip(raw, budget)
            rendered_notes = [rendered]

        return SectionRender(
            raw=raw,
            budget=budget,
            rendered=rendered,
            details={
                "selected_notes": note_texts,
                "rendered_notes": rendered_notes,
                "selected_count": len(note_texts),
                "rendered_count": len(rendered_notes),
                "note_budget": per_note_budget,
            },
        )

    def _per_note_budget(self, budget, note_count, header):
        """估算每条 note 的可用字符数。

        固定开销：
        - header 字符数；
        - 每条 note 的 "- " 前缀和换行，按 3 字符估算（够用即可）。
        剩余字符均分；至少给 1 字符（避免除零或空 note）。
        """
        if note_count <= 0:
            return 0
        overhead = len(header) + 3 * note_count
        usable = max(0, budget - overhead)
        return max(1, usable // note_count)

    def _render_history_section(self, budget):
        """渲染 history：最近 N 条保全 + 旧条目折叠 + 总长卡到 budget 之内。

        策略：
        1. 取出 session.history，分成「最近窗口（recent_window=6）」和「更早部分」；
        2. 旧的 read_file 同 path 重复访问只保留第一次（折叠）；
        3. 旧 tool 结果用 `_summarize_old_tool_item` 压成一行；
        4. 从最新往最老逐条往结果里塞，塞满 budget 就停下；
        5. 最近条目允许更长的字符预算（line_limit=900）。
        """
        history = list(getattr(self.agent, "session", {}).get("history", []))
        raw = self._raw_history_text(history)
        if not history:
            rendered = "Transcript:\n- empty"
            return SectionRender(
                raw=raw,
                budget=budget,
                rendered=rendered,
                details={
                    "rendered_entries": [],
                    "older_entries_count": 0,
                    "collapsed_duplicate_reads": 0,
                    "reused_file_summary_count": 0,
                    "summarized_tool_count": 0,
                },
            )

        # 优先保留最近的历史，因为下一步决策通常最依赖刚刚发生的工具结果。
        recent_window = 6
        recent_start = max(0, len(history) - recent_window)
        history_entries, history_details = self._compressed_history_entries(history, recent_start)
        rendered_entries = []
        # 反向迭代：从最新往最老，让最新的优先入选
        for entry in reversed(history_entries):
            recent = bool(entry.get("recent", False))
            candidate_lines = list(entry.get("lines", []))
            candidate_entries = candidate_lines + rendered_entries
            candidate_rendered = "\n".join(["Transcript:", *candidate_entries])
            if len(candidate_rendered) <= budget:
                # 直接放得下：全文加入
                rendered_entries = candidate_entries
                continue
            if recent:
                # 最近窗口：宁可对内容做尾部截断，也要保留这一条
                available = budget - len("Transcript:")
                if rendered_entries:
                    available -= sum(len(line) + 1 for line in rendered_entries)
                available = max(20, available - 1)
                candidate_lines = [_tail_clip(line, available) for line in candidate_lines]
                candidate_entries = candidate_lines + rendered_entries
                candidate_rendered = "\n".join(["Transcript:", *candidate_entries])
                if len(candidate_rendered) <= budget:
                    rendered_entries = candidate_entries
            else:
                # 远端条目：尝试压成 20 字超短行；放不下就直接放弃这条
                smaller_lines = [_tail_clip(line, 20) for line in candidate_lines]
                smaller_entries = smaller_lines + rendered_entries
                smaller_rendered = "\n".join(["Transcript:", *smaller_entries])
                if len(smaller_rendered) <= budget:
                    rendered_entries = smaller_entries
        rendered = "\n".join(["Transcript:", *rendered_entries])

        if len(rendered) > budget and budget > 0:
            # 兜底：万一上面所有策略都没控住总长，对 raw 整体做尾部截断
            rendered = _tail_clip(raw, budget)

        return SectionRender(
            raw=raw,
            budget=budget,
            rendered=rendered,
            details={
                "recent_window": recent_window,
                "recent_start": recent_start,
                "rendered_entries": rendered_entries,
                **history_details,
            },
        )

    def _compressed_history_entries(self, history, recent_start):
        """对 history 做一遍预处理，把旧条目压成更紧凑的形态。

        三种压缩动作（仅作用于 recent_start 之前的旧条目）：
        1. read_file 去重：同一 path 只保留第一次访问（这是 agent 最常见的 token 浪费源）；
        2. 文件摘要替代：如果 memory.file_summaries 里有该 path 的摘要，
           直接用摘要替代原始 read_file 输出；
        3. 其它工具：用 `_summarize_old_tool_item` 压成一行（例如 run_shell
           只保留命令 + stdout 前 3 行）。

        返回 (entries, details)：
        - entries 是 [{recent, lines}, ...]，供 _render_history_section 按 budget 装填；
        - details 是统计信息（折叠了多少条等），最终进 metadata。
        """
        entries = []
        seen_older_reads = set()
        details = {
            "older_entries_count": 0,
            "collapsed_duplicate_reads": 0,
            "reused_file_summary_count": 0,
            "summarized_tool_count": 0,
        }

        for index, item in enumerate(history):
            recent = index >= recent_start
            if recent:
                # 最近条目：保持原貌，行长上限放宽到 900
                line_limit = 900
                entries.append(
                    {
                        "recent": True,
                        "lines": self._render_history_item(item, line_limit),
                    }
                )
                continue

            # ---- 旧条目压缩 ----

            # 1) read_file 同 path 去重
            if item["role"] == "tool" and item["name"] == "read_file":
                path = str(item["args"].get("path", "")).strip()
                if path in seen_older_reads:
                    details["collapsed_duplicate_reads"] += 1
                    continue
                seen_older_reads.add(path)
                # 2) 用 file_summary 替代原文（更紧凑、信息密度更高）
                summary = self._reusable_file_summary(path)
                if summary:
                    entries.append({"recent": False, "lines": [f"{path} -> {summary}"]})
                    details["older_entries_count"] += 1
                    details["reused_file_summary_count"] += 1
                    continue

            # 3) 其它旧 tool：压成一行摘要
            if item["role"] == "tool":
                summary_line = self._summarize_old_tool_item(item)
                entries.append({"recent": False, "lines": [summary_line]})
                details["older_entries_count"] += 1
                details["summarized_tool_count"] += 1
                continue

            # 旧的 user/assistant 文本：行长压到 60 字
            entries.append({"recent": False, "lines": self._render_history_item(item, 60)})

        return entries, details

    def _reusable_file_summary(self, path):
        """从 memory.file_summaries 里找该 path 的摘要；找不到返回空串。"""
        memory = getattr(self.agent, "memory", None)
        if memory is None or not hasattr(memory, "to_dict"):
            return ""
        snapshot = memory.to_dict()
        summary = snapshot.get("file_summaries", {}).get(str(path), {})
        if not summary:
            return ""
        return str(summary.get("summary", "")).strip()

    def _summarize_old_tool_item(self, item):
        """旧 tool 条目的「一行摘要」格式。

        对 run_shell 单独优化：保留 command + stdout 前 3 行，因为
        命令本身比 args dump 更有信息量。
        其它工具退回到通用渲染。
        """
        if item["name"] == "run_shell":
            command = str(item["args"].get("command", "")).strip() or "shell"
            lines = [line.strip() for line in str(item.get("content", "")).splitlines() if line.strip()]
            summary = " | ".join(lines[:3]) if lines else "(empty)"
            return f"{command} -> {summary}"
        # 通用 fallback：取 _render_history_item 的第一行
        return self._render_history_item(item, 60)[0]

    def _raw_history_text(self, history):
        """生成「未压缩」的完整 history 文本，仅用于 metadata 计算 raw_chars。

        和 `_render_history_section` 不同，这个不做任何压缩 —— 它的存在
        主要是为了在 trace 里告诉用户「如果不压缩会有多大」。
        """
        if not history:
            return "Transcript:\n- empty"
        lines = []
        for item in history:
            if item["role"] == "tool":
                lines.append(f"[tool:{item['name']}] {json.dumps(item['args'], sort_keys=True)}")
                lines.append(str(item["content"]))
            else:
                lines.append(f"[{item['role']}] {item['content']}")
        return "\n".join(["Transcript:", *lines])

    def _render_history_item(self, item, line_limit):
        """把单条 history 条目渲染成 1~2 行字符串。

        - tool 条目：第一行是 `[tool:name] {args_json}`，第二行是被截断的 content；
        - user/assistant：单行 `[role] content`。

        line_limit 控制 content 的最大长度（最少给 20，避免出现 0 字符 line）。
        """
        if item["role"] == "tool":
            prefix = f"[tool:{item['name']}] {json.dumps(item['args'], sort_keys=True)}"
            content = _tail_clip(item["content"], max(20, line_limit))
            return [prefix, content]
        return [f"[{item['role']}] {_tail_clip(item['content'], line_limit)}"]

    def _assemble_prompt(self, rendered):
        """把五个 section 的 rendered 文本用空行隔开拼成最终 prompt。

        顺序是刻意设计的：
        - 稳定规则放前面（prefix），让 prompt cache 更容易命中；
        - 最新请求放最后（current_request），符合"最重要的放最后"的常规直觉。
        """
        return "\n\n".join(
            [
                rendered["prefix"].rendered,
                rendered["memory"].rendered,
                rendered["relevant_memory"].rendered,
                rendered["history"].rendered,
                rendered[CURRENT_REQUEST_SECTION].rendered,
            ]
        ).strip()

    def _metadata(self, prompt, rendered, budgets, reduction_log, selected_notes, user_message, section_texts):
        """生成本轮 prompt 的 metadata，runtime 会原样写进 trace/report。

        分三层：
        - 顶层：总长度、是否超预算、压缩日志、各 section budget；
        - sections 字典：每段的 raw/budget/rendered 字符数；
        - relevant_memory / history / current_request 三个块：携带各自的特化指标
          （比如召回了多少条、其中多少条来自 durable、history 折叠了多少次）。

        这些 metadata 是事后解释「这一轮 prompt 长这样」的关键证据。
        """
        section_metadata = {}
        for section in SECTION_ORDER[:-1]:
            section_metadata[section] = {
                "raw_chars": rendered[section].raw_chars,
                "budget_chars": int(budgets.get(section, 0)),
                "rendered_chars": rendered[section].rendered_chars,
            }
        section_metadata[CURRENT_REQUEST_SECTION] = {
            "raw_chars": len(section_texts[CURRENT_REQUEST_SECTION]),
            # current_request 没有 budget 概念，写 None 让消费者一目了然
            "budget_chars": None,
            "rendered_chars": len(rendered[CURRENT_REQUEST_SECTION].rendered),
        }
        return {
            "prompt_chars": len(prompt),
            "prompt_budget_chars": self.total_budget,
            "prompt_over_budget": len(prompt) > self.total_budget,
            "section_order": list(SECTION_ORDER),
            "section_budgets": {
                section: (None if section == CURRENT_REQUEST_SECTION else int(budgets.get(section, 0)))
                for section in SECTION_ORDER
            },
            "sections": section_metadata,
            # 压缩日志：每个元素 {section, before_chars, after_chars, overflow_chars}
            # 完整记录某轮 prompt 是怎么一步步被压下来的
            "budget_reductions": reduction_log,
            "reduction_order": list(self.reduction_order),
            "relevant_memory": {
                "limit": RELEVANT_MEMORY_LIMIT,
                "selected_count": len(selected_notes),
                "selected_notes": [note["text"] for note in selected_notes],
                "selected_sources": [str(note.get("source", "")).strip() for note in selected_notes],
                "selected_kinds": [str(note.get("kind", "episodic")).strip() or "episodic" for note in selected_notes],
                # durable 占比是观察"长期记忆是否真的被用到"的核心指标
                "selected_durable_count": sum(
                    1 for note in selected_notes if (str(note.get("kind", "episodic")).strip() or "episodic") == "durable"
                ),
                "raw_chars": rendered["relevant_memory"].raw_chars,
                "rendered_chars": rendered["relevant_memory"].rendered_chars,
                "rendered_notes": list(rendered["relevant_memory"].details.get("rendered_notes", [])),
                "rendered_count": int(rendered["relevant_memory"].details.get("rendered_count", 0)),
            },
            "history": {
                "raw_chars": rendered["history"].raw_chars,
                "rendered_chars": rendered["history"].rendered_chars,
                # 这四个指标用来回答「history 这一段究竟节省了多少 token」
                "older_entries_count": int(rendered["history"].details.get("older_entries_count", 0)),
                "collapsed_duplicate_reads": int(rendered["history"].details.get("collapsed_duplicate_reads", 0)),
                "reused_file_summary_count": int(rendered["history"].details.get("reused_file_summary_count", 0)),
                "summarized_tool_count": int(rendered["history"].details.get("summarized_tool_count", 0)),
            },
            "current_request": {
                "text": user_message,
                "raw_chars": len(user_message),
                "rendered_chars": len(user_message),
                "section_chars": len(rendered[CURRENT_REQUEST_SECTION].rendered),
            },
        }
