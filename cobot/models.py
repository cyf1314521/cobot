"""模型后端适配层。

runtime 只关心一件事：给我一个 prompt，我拿回一段文本。
不同 provider 在 HTTP 接口、响应结构、是否支持 prompt cache 上都有差异，
这些差异都在这里被抹平成统一的 complete() 接口。

每个 client 都至少实现：
- `complete(prompt, max_new_tokens, **kwargs) -> str`：核心阻塞调用
- `supports_prompt_cache: bool`：是否支持 prefix 缓存
- `last_completion_metadata: dict`：上次调用的 usage / cache 详情

不暴露任何流式接口：runtime 当前用同步逐轮循环，流式收益不大。
"""

import json
import time
from http.client import RemoteDisconnected
import urllib.error
import urllib.request


class FakeModelClient:
    """脚本化的"假模型"：按序吐出预先准备好的输出，单元测试和 benchmark 都靠它。

    使用方法：
        client = FakeModelClient([
            '<tool>{"name":"read_file","args":{"path":"x.py"}}</tool>',
            '<final>done</final>',
        ])

    每次 complete() 顺序消费一条；超出预备数量会抛错，方便测试发现"模型多走了一步"。
    """

    def __init__(self, outputs):
        # list(outputs)：拷贝一份，避免外部修改原列表影响吐出顺序
        self.outputs = list(outputs)
        # 把每次接到的 prompt 存下来：测试时常用来断言"prompt 里有 / 没有某段文本"
        self.prompts = []
        self.supports_prompt_cache = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, **kwargs):
        """按序吐出 outputs 中的下一条；耗尽时抛错（测试期望"刚好用完"）。"""
        self.prompts.append(prompt)
        # 兜底：第一次访问时若已被外部清空也确保是 dict，避免 None 导致后续下标失败
        if not getattr(self, "last_completion_metadata", None):
            self.last_completion_metadata = {}
        if not self.outputs:
            raise RuntimeError("fake model ran out of outputs")
        return self.outputs.pop(0)


class OllamaModelClient:
    """Ollama 本地推理服务的客户端。

    优势：完全离线、无 API key；劣势：当前没有官方 prompt cache 语义。
    所以 supports_prompt_cache=False，runtime 不会把 cache key 传过来
    （即便传了我们也只是显式忽略）。
    """

    def __init__(self, model, host, temperature, top_p, timeout):
        self.model = model
        # strip：避免 env/配置里的尾随空白；rstrip("/")：避免双斜杠
        self.host = host.strip().rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self.supports_prompt_cache = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, **kwargs):
        """调用 Ollama 的 /api/generate 端点拿一段文本。

        关键 payload 字段：
        - stream=False：用阻塞响应，省去拼接 stream chunk 的逻辑；
        - raw=False：让 Ollama 走 chat template，不要把 prompt 当裸字符串；
        - think=False：默认关闭"思考"模式，输出更直接。
        """
        # Ollama 当前不支持我们这里接入的 prompt cache 语义，
        # 所以 runtime 传下来的缓存参数会被忽略。
        self.last_completion_metadata = {}
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "raw": False,
            "think": False,
            "options": {
                "num_predict": max_new_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
        }
        request = urllib.request.Request(
            self.host + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed with HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Could not reach Ollama.\n"
                "Make sure `ollama serve` is running and the model is available.\n"
                f"Host: {self.host}\n"
                f"Model: {self.model}"
            ) from exc

        if data.get("error"):
            raise RuntimeError(f"Ollama error: {data['error']}")
        return data.get("response", "")


def _normalize_versioned_base_url(base_url):
    """把任意 base_url 规整成 `.../v1` 形式，避免"加了 / 没加"两边都翻车。

    例：
        "https://api.openai.com"        → "https://api.openai.com/v1"
        "https://api.openai.com/"       → "https://api.openai.com/v1"
        "https://api.openai.com/v1"     → "https://api.openai.com/v1"
        "https://api.openai.com/v1/"    → "https://api.openai.com/v1"
    """
    # 环境变量里常见的尾随空格/换行会让 endswith("/v1") 失败，进而拼出 ".../v1 /v1"。
    base = str(base_url).strip().rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base


def _extract_openai_text(data):
    """从 OpenAI 兼容响应字典里抽出最终文本。

    历史上 OpenAI 改过两版接口，加上各种自家"几乎兼容"的厂商，
    实际可能出现在以下几个位置（按优先级尝试）：
    1. data["output_text"]     —— /responses 的快捷字段
    2. data["output"][i]["content"][j]["text"] —— /responses 的长格式
    3. data["choices"][0]["message"]["content"] —— 老的 /chat/completions
       (content 既可能是字符串，也可能是 [{"text": ...}] 列表)

    都没找到时返回空串，让上层用更精准的错误信息处理。
    """
    if data.get("output_text"):
        return data["output_text"]

    for item in data.get("output", []):
        for content in item.get("content", []):
            if isinstance(content, dict):
                text = content.get("text")
                if text:
                    return text

    choices = data.get("choices", [])
    if choices:
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        return text

    return ""


def _extract_openai_text_from_sse(body_text):
    """从 SSE 流里把所有 `response.output_text.delta` 拼起来当最终文本。

    SSE 格式：每行 `data: {...json...}`，`data: [DONE]` 表示流结束。
    这里**不**做真正的流式渲染（runtime 只关心最终全文），所以走"全文读完
    再 split 行"的简化实现。

    优先级：
    1. 中途出现完整的 `response.output_text.done` 事件，直接拿那条
    2. 各种 `part.text`、`item.content[].text`、`response.output[]...` 字段
    3. 最后才退化为 delta 拼接
    """
    last_response = None
    deltas = []
    for line in body_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        event_type = event.get("type", "")
        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
            continue
        if event_type == "response.output_text.done":
            text = event.get("text")
            if isinstance(text, str) and text:
                return text
        part = event.get("part")
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str) and text:
                return text
        item = event.get("item")
        if isinstance(item, dict):
            text = _extract_openai_text({"output": [item]})
            if text:
                return text
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
            text = _extract_openai_text(response)
            if text:
                return text
        text = _extract_openai_text(event)
        if text:
            return text
    if deltas:
        return "".join(deltas)
    if isinstance(last_response, dict):
        return _extract_openai_text(last_response)
    return ""


def _extract_openai_response_from_sse(body_text):
    """与 _extract_openai_text_from_sse 的差别：同时把 response 字典也带回去。

    response 字典里有 usage 字段（包含 cached_tokens 等），是 prompt cache
    命中观测的唯一信号源。runtime 拿到后会写进 trace/report。

    返回 (text, response_dict)；前者是模型文本，后者可能是 {} 或最近一次的
    response 事件 payload。
    """
    last_response = None
    deltas = []
    for line in body_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
            if event.get("type") == "response.completed":
                text = _extract_openai_text(response)
                if text:
                    return text, response
        event_type = event.get("type", "")
        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
        elif event_type == "response.output_text.done":
            text = event.get("text")
            if isinstance(text, str) and text:
                return text, last_response or {}
        else:
            text = _extract_openai_text(event)
            if text:
                return text, event
    if deltas:
        return "".join(deltas), last_response or {}
    if isinstance(last_response, dict):
        return _extract_openai_text(last_response), last_response
    return "", {}


def _extract_usage_cache_details(data):
    """把不同 OpenAI 风格响应里的 usage 字段整理成统一结构。

    历史不一致：
    - /responses    使用 input_tokens / output_tokens / input_tokens_details
    - /chat/completions 使用 prompt_tokens / completion_tokens / prompt_tokens_details

    这里两套都接住，再附加一个 `cache_hit` 布尔值，让 runtime/trace/report
    不需要关心具体 provider 字段长什么样。

    cached_tokens 默认为 0：缺字段或值为 None 时不要让下游崩。
    """
    usage = data.get("usage") or {}
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    cached_tokens = int(input_details.get("cached_tokens") or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": cached_tokens,
        # cache_hit=True 即"prompt cache 真的省到了 token"
        "cache_hit": cached_tokens > 0,
    }


class OpenAICompatibleModelClient:
    """OpenAI / 国内类似厂商 API 的客户端（走 /v1/responses 端点）。

    与 Ollama 的本质差别：
    - 真正的远程调用，需要 api_key；
    - 部分后端支持 prompt cache，可以传 cache key；
    - 响应可能是普通 JSON，也可能是 SSE，两套都要兼容。
    """

    def __init__(self, model, base_url, api_key, temperature, timeout):
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        # 当前只在明确支持 prompt cache 语义的后端上启用这条链路，
        # 避免对不支持的后端传一个"看起来统一、其实没意义"的伪参数。
        # 用 host 名而不是 model 名做判断：同一个 model 也可能挂在不同 host。
        self.supports_prompt_cache = any(host in self.base_url for host in ("openai.com", "right.codes"))
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None):
        """向 OpenAI-compatible `/responses` 接口发起一次模型调用。

        为什么存在：
        runtime 不应该知道 HTTP 细节、SSE 细节、usage 字段长什么样，
        更不应该自己去判断 prompt cache 参数要不要带。这个函数把这些后端
        细节都包起来，对上层暴露统一的 `complete()` 行为。

        输入 / 输出：
        - 输入：完整 prompt、最大输出 token，以及可选的 prompt cache 参数
        - 输出：模型最终文本；同时把 usage / cached_tokens 等元数据写进
          `self.last_completion_metadata`

        在 agent 链路里的位置：
        它位于 `Cobot.ask()` 的模型调用阶段，是稳定前缀缓存复用链路真正
        落到 provider API 的地方。
        """
        self.last_completion_metadata = {}
        payload = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "max_output_tokens": max_new_tokens,
            "stream": False,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        # runtime 传入的是“稳定前缀”的签名，而不是整段 prompt 的签名。
        # 这样缓存复用针对的是稳定段，不会因为动态 history 每轮变化而失效。
        if self.supports_prompt_cache and prompt_cache_key:
            payload["prompt_cache_key"] = prompt_cache_key
        if self.supports_prompt_cache and prompt_cache_retention:
            payload["prompt_cache_retention"] = prompt_cache_retention

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            self.base_url + "/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        attempts = 3
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body_text = response.read().decode("utf-8")
                    headers = getattr(response, "headers", {}) or {}
                    content_type = headers.get("Content-Type", "")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"OpenAI-compatible request failed with HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, RemoteDisconnected) as exc:
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    "Could not reach the OpenAI-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        # 有些兼容后端返回普通 JSON，有些返回 SSE。
        # 这里两种都接住，并尽量统一抽取文本和 usage/cache 元数据。
        if content_type.startswith("text/event-stream") or body_text.lstrip().startswith("data:"):
            text, response_data = _extract_openai_response_from_sse(body_text)
            if isinstance(response_data, dict) and response_data:
                # 这些元数据会一路传回 runtime，进入 trace 和 report，
                # 用来观察 prompt cache 是否真的命中。
                self.last_completion_metadata = {
                    "prompt_cache_supported": self.supports_prompt_cache,
                    "prompt_cache_key": prompt_cache_key,
                    "prompt_cache_retention": prompt_cache_retention,
                    **_extract_usage_cache_details(response_data),
                }
            if text:
                return text
            raise RuntimeError("OpenAI-compatible error: could not extract text from event stream response")

        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "OpenAI-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"OpenAI-compatible error: {data['error']}")
        self.last_completion_metadata = {
            "prompt_cache_supported": self.supports_prompt_cache,
            "prompt_cache_key": prompt_cache_key,
            "prompt_cache_retention": prompt_cache_retention,
            **_extract_usage_cache_details(data),
        }
        return _extract_openai_text(data)


def _extract_anthropic_text(data):
    """从 Anthropic /messages 响应里抽出文本。

    Anthropic 的响应结构相对简单：`content` 是个数组，每项有 `type` 和 `text`。
    我们只关心 type=="text" 的项；遇到 tool_use / image 等其它类型就跳过。
    """
    for item in data.get("content", []):
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str) and text:
                return text
    return ""


class AnthropicCompatibleModelClient:
    """Anthropic / 类 Anthropic 协议后端的客户端（走 /v1/messages 端点）。

    当前没有打通 prompt cache，所以 supports_prompt_cache=False。
    runtime 仍会按统一接口把 cache 参数传过来，complete() 内部 `del` 即可。
    """

    def __init__(self, model, base_url, api_key, temperature, timeout):
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.supports_prompt_cache = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None):
        """调用 /v1/messages 拿一段文本。带重试与统一错误兜底。"""
        # 为了保持统一接口，runtime 仍然会传缓存参数进来；
        # 这里只是显式丢弃，因为当前 Anthropic-compatible 路径没有接缓存复用。
        # 用 `del` 而不是 `_ = ...` 是为了让代码读起来更"我故意忽略它"。
        del prompt_cache_key, prompt_cache_retention
        self.last_completion_metadata = {}
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "max_tokens": max_new_tokens,
            "stream": False,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        request = urllib.request.Request(
            self.base_url + "/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        attempts = 3
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body_text = response.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"Anthropic-compatible request failed with HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, RemoteDisconnected) as exc:
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    "Could not reach the Anthropic-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Anthropic-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"Anthropic-compatible error: {data['error']}")
        text = _extract_anthropic_text(data)
        if text:
            return text
        raise RuntimeError("Anthropic-compatible error: could not extract text from response")
