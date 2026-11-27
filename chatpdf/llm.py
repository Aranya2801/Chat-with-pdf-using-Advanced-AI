"""Thin wrappers around the two backends I actually use: OpenAI and a local Ollama.

Both stream real tokens. (The old version generated the full answer and then
"streamed" it by splitting on spaces with a sleep in between.)
"""

from __future__ import annotations

import json
from typing import Iterator


class LLM:
    name = "base"
    real = True  # False for the offline stand-in

    def stream(self, messages: list[dict], **kw) -> Iterator[str]:
        raise NotImplementedError

    def complete(self, messages: list[dict], **kw) -> str:
        return "".join(self.stream(messages, **kw))


class OpenAIChat(LLM):
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1):
        from openai import OpenAI

        self.client = OpenAI()
        self.model, self.temperature = model, temperature
        self.name = f"openai:{model}"

    def stream(self, messages, temperature=None, max_tokens=None, json_mode=False):
        kw = dict(model=self.model, messages=messages, stream=True,
                  temperature=self.temperature if temperature is None else temperature)
        if max_tokens:
            kw["max_tokens"] = max_tokens
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        for ev in self.client.chat.completions.create(**kw):
            if ev.choices and ev.choices[0].delta.content:
                yield ev.choices[0].delta.content


class OllamaChat(LLM):
    def __init__(self, model: str = "llama3.1:8b", url: str = "http://localhost:11434", temperature: float = 0.1):
        self.model, self.url, self.temperature = model, url.rstrip("/"), temperature
        self.name = f"ollama:{model}"

    def stream(self, messages, temperature=None, max_tokens=None, json_mode=False):
        import requests

        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": self.temperature if temperature is None else temperature},
        }
        if max_tokens:
            body["options"]["num_predict"] = max_tokens
        if json_mode:
            body["format"] = "json"
        with requests.post(f"{self.url}/api/chat", json=body, stream=True, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                ev = json.loads(line)
                if ev.get("message", {}).get("content"):
                    yield ev["message"]["content"]
                if ev.get("done"):
                    break


class EchoLLM(LLM):
    """Offline stand-in used by the tests and by the app when no backend is reachable:
    returns the top source sentence so the rest of the pipeline can be exercised."""

    name = "echo"
    real = False

    def stream(self, messages, **kw):
        user = messages[-1]["content"]
        start = user.find("[1]")
        snippet = user[start : start + 400].split("\n", 1)[-1] if start >= 0 else "No sources."
        yield f"(no LLM configured - showing the best matching passage) {snippet.strip()} [1]"


def make_llm(provider: str, model: str, temperature: float = 0.1, ollama_url: str = "http://localhost:11434") -> LLM:
    if provider == "openai":
        return OpenAIChat(model, temperature)
    if provider == "ollama":
        return OllamaChat(model, ollama_url, temperature)
    if provider == "echo":
        return EchoLLM()
    raise ValueError(f"unknown LLM provider {provider!r}")


def parse_json(text: str):
    """Models love wrapping JSON in ```json fences even when told not to."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        t = t.rsplit("```", 1)[0]
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start > 0:
        t = t[start:]
    return json.loads(t)
