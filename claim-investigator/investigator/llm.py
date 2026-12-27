"""A small client for any OpenAI-compatible chat API, with a token limit per minute."""
import time
from dataclasses import dataclass

import requests

from . import config


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


class LLM:
    def __init__(self, model: str, post=requests.post, sleep=time.sleep, clock=time.monotonic):
        self.model = model
        self.post, self.sleep, self.clock = post, sleep, clock
        self.recent: list[tuple[float, int]] = []   # (time sent, input tokens)

    def _wait_for_budget(self, tokens: int) -> None:
        """Wait until this request fits in the last 60 seconds' token limit."""
        if tokens > config.TOKENS_PER_MINUTE:
            raise ValueError(f"Prompt is about {tokens} tokens, over the per-minute limit")
        while True:
            now = self.clock()
            self.recent = [(t, n) for t, n in self.recent if now - t < 60]
            if sum(n for _, n in self.recent) + tokens <= config.TOKENS_PER_MINUTE:
                return
            self.sleep(60 - (now - self.recent[0][0]) + 0.1)

    def ask(self, system: str, user: str, attempts: int = 3) -> Reply:
        guess = (len(system) + len(user)) // 4   # about 4 characters per token
        for attempt in range(1, attempts + 1):
            self._wait_for_budget(guess)
            started = self.clock()
            self.recent.append((started, guess))
            response = self.post(
                f"{config.LLM_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=180,
            )
            if response.status_code in (429, 500, 502, 503) and attempt < attempts:
                self.sleep(20 * attempt)
                continue
            response.raise_for_status()
            body = response.json()
            used = body.get("usage", {})
            self.recent[-1] = (started, used.get("prompt_tokens", guess))
            return Reply(
                body["choices"][0]["message"]["content"] or "",
                used.get("prompt_tokens", guess),
                used.get("completion_tokens", 0),
                self.clock() - started,
            )
