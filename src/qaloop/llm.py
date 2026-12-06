"""Model backends and the per-question budget.

The challenge allows ONE generative model (≤ 3B parameters) with at most 15 model calls and 12,000 generated tokens
per question — thinking, retries and self-checks included. `Budget` enforces both and records what was used;
every call to the model goes through `LLM.chat(..., budget=...)`.

Backends
- OllamaLLM   : local Ollama server (default model `qwen3.5:2b`), thinking disabled, temperature 0, fixed seed,
                optional JSON-schema constrained output and images (for map crops).
- ScriptedLLM : deterministic stand-in for tests (replays scripted replies).
"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

MAX_CALLS = 15
MAX_GEN_TOKENS = 12_000


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    max_calls: int = MAX_CALLS
    max_tokens: int = MAX_GEN_TOKENS
    calls: int = 0
    gen_tokens: int = 0
    prompt_tokens: int = 0
    log: list = field(default_factory=list)

    @property
    def calls_left(self) -> int:
        return self.max_calls - self.calls

    @property
    def tokens_left(self) -> int:
        return self.max_tokens - self.gen_tokens

    def check(self):
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"call limit reached ({self.max_calls})")
        if self.gen_tokens >= self.max_tokens:
            raise BudgetExceeded(f"generated-token limit reached ({self.max_tokens})")

    def charge(self, gen: int, prompt: int, purpose: str, seconds: float):
        self.calls += 1
        self.gen_tokens += int(gen)
        self.prompt_tokens += int(prompt)
        self.log.append({"call": self.calls, "purpose": purpose, "gen_tokens": int(gen), "prompt_tokens": int(prompt),
                         "seconds": round(seconds, 2)})

    def summary(self) -> dict:
        return {"calls": self.calls, "gen_tokens": self.gen_tokens, "prompt_tokens": self.prompt_tokens,
                "within_limits": self.calls <= self.max_calls and self.gen_tokens <= self.max_tokens}


class OllamaLLM:
    def __init__(self, model: str = "qwen3.5:2b", host: str = "http://localhost:11434", temperature: float = 0.0,
                 seed: int = 7, num_ctx: int = 16384, timeout: int = 120):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}

    # -------------------------------------------------------------- http
    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.host + path, timeout=30) as r:
            return json.loads(r.read())

    def available(self) -> bool:
        try:
            names = [m["name"] for m in self._get("/api/tags").get("models", [])]
            return any(n == self.model or n.split(":")[0] == self.model for n in names) or self.model in names
        except Exception:
            return False

    def info(self) -> dict:
        """Model provenance for the run record: digest, parameter count, quantisation, family."""
        tags = {m["name"]: m for m in self._get("/api/tags").get("models", [])}
        t = tags.get(self.model) or next((v for k, v in tags.items() if k.startswith(self.model)), {})
        show = self._post("/api/show", {"model": self.model})
        d = show.get("details", {})
        mi = show.get("model_info", {})
        params = next((v for k, v in mi.items() if k.endswith("parameter_count")), None)
        return {"model": self.model, "digest": t.get("digest"), "size_bytes": t.get("size"),
                "parameter_size": d.get("parameter_size"), "parameter_count": params,
                "quantization": d.get("quantization_level"), "family": d.get("family"), "format": d.get("format"),
                "options": self.options}

    # -------------------------------------------------------------- chat
    def chat(self, messages: list[dict], budget: Budget, purpose: str = "step", schema: dict | None = None,
             max_tokens: int = 700, images: list | None = None, temperature: float | None = None, seed: int | None = None,
             think: bool = False) -> str:
        """One model call (charged to the budget). images: list of file paths or bytes, attached to the last message.
        temperature / seed override the defaults for this call only (used by best-of-k drafting)."""
        budget.check()
        msgs = [dict(m) for m in messages]
        if images:
            enc = []
            for im in images:
                b = Path(im).read_bytes() if not isinstance(im, (bytes, bytearray)) else im
                enc.append(base64.b64encode(b).decode())
            msgs[-1]["images"] = enc
        opts = dict(self.options, num_predict=max(16, min(max_tokens, budget.tokens_left)))
        if temperature is not None:
            opts["temperature"] = temperature
        if seed is not None:
            opts["seed"] = seed
        payload = {"model": self.model, "messages": msgs, "stream": False, "think": bool(think), "options": opts}
        if schema is not None:
            payload["format"] = schema
        t = time.time()
        try:
            r = self._post("/api/chat", payload)
        except urllib.error.HTTPError as e:
            # some server versions reject "think" for models without a thinking mode: retry once without it
            if e.code == 400 and "think" in payload:
                payload.pop("think")
                r = self._post("/api/chat", payload)
            else:
                raise
        budget.charge(r.get("eval_count", 0), r.get("prompt_eval_count", 0), purpose, time.time() - t)
        return r.get("message", {}).get("content", "")


class ScriptedLLM:
    """Test double: returns scripted replies in order (strings or callables(messages) -> str)."""

    def __init__(self, replies: list, model: str = "scripted"):
        self.replies, self.model, self.i = list(replies), model, 0

    def available(self) -> bool:
        return True

    def info(self) -> dict:
        return {"model": self.model, "digest": None, "parameter_size": "n/a (test double)"}

    def chat(self, messages, budget: Budget, purpose="step", schema=None, max_tokens=700, images=None, temperature=None, seed=None, think=False) -> str:
        budget.check()
        if purpose == "plan":                        # sheet-selection call: tests script only the action loop
            budget.charge(1, sum(len(m["content"]) for m in messages) // 4, purpose, 0.0)
            return "{}"
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        out = r(messages) if callable(r) else r
        budget.charge(max(1, len(out) // 4), sum(len(m["content"]) for m in messages) // 4, purpose, 0.0)
        return out
