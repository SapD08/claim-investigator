"""A small client for any OpenAI-compatible chat API, with a token limit per minute."""
import threading
import time
from dataclasses import dataclass

import requests

from . import config

BUSY = (429, 500, 502, 503, 504)      # worth trying again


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
        self.recent: list[list] = []        # [time sent, input tokens]
        self.lock = threading.Lock()        # several cases can share one limit

    def reserve(self, tokens: int) -> list:
        """Wait until this request fits in the last 60 seconds' token limit, then count it.

        Returns its [time sent, input tokens] entry, so the guess can be corrected afterwards.
        """
        if tokens > config.TOKENS_PER_MINUTE:
            raise ValueError(f"Prompt is about {tokens} tokens, over the per-minute limit")
        while True:
            with self.lock:
                now = self.clock()
                self.recent = [entry for entry in self.recent if now - entry[0] < 60]
                if sum(n for _, n in self.recent) + tokens <= config.TOKENS_PER_MINUTE:
                    entry = [now, tokens]
                    self.recent.append(entry)
                    return entry
                pause = 60 - (now - self.recent[0][0]) + 0.1
            self.sleep(pause)

    def ask(self, system: str, user: str, attempts: int = 6) -> Reply:
        guess = (len(system) + len(user)) // 4   # about 4 characters per token
        for attempt in range(1, attempts + 1):
            entry = self.reserve(guess)
            started = entry[0]
            try:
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
            except (requests.ConnectionError, requests.Timeout):
                if attempt == attempts:
                    raise
                self.sleep(min(20 * attempt, 60))
                continue
            if response.status_code in BUSY and attempt < attempts:
                self.sleep(min(20 * attempt, 60))
                continue
            response.raise_for_status()
            body = response.json()
            used = body.get("usage", {})
            entry[1] = used.get("prompt_tokens", guess)
            return Reply(
                body["choices"][0]["message"]["content"] or "",
                used.get("prompt_tokens", guess),
                used.get("completion_tokens", 0),
                self.clock() - started,
            )
