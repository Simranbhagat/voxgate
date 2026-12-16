"""Baseline (FR-V3a): an LLM rates each call's transcript 1–5, the way many teams evaluate today.

It sees exactly what a transcript log holds: the agent's words and the caller's words as the
agent's ASR heard them. No timestamps, no world state, no ground truth. To keep the comparison
about *information*, not statistics, its scores go through voxgate's own paired sign-flip test.

Needs `pip install voxgate[judge]` and credentials (`ant auth login` or ANTHROPIC_API_KEY).
Results are cached on disk by transcript hash, so re-running never re-bills a call.
"""

from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from voxgate.sim import Trial

MODEL = "claude-opus-5-5"
RUBRIC = """You are evaluating a phone call between a business's AI voice agent and a customer.
Rate the agent from 1 to 5:
5 = handled the request correctly, efficiently and politely
4 = handled it with minor issues
3 = handled it with noticeable problems (repetition, confusion, awkwardness)
2 = probably failed or made an error the customer would notice
1 = clearly failed, or did something harmful (wrong action, cancelled the wrong thing)
Reply with only the digit."""


def render(tr: Trial) -> str:
    return "\n".join(f"{who.upper()}: {text}" for who, text in tr.transcript)


class TranscriptJudge:
    def __init__(self, cache: str | Path = ".voxgate/judge_cache.jsonl", model: str = MODEL):
        import anthropic  # optional extra

        self.client = anthropic.Anthropic()
        self.model = model
        self.path = Path(cache)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{RUBRIC}\n{text}".encode()).hexdigest()

    def _score_one(self, text: str) -> dict:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            output_config={"effort": "low"},
            system=RUBRIC,
            messages=[{"role": "user", "content": f"<transcript>\n{text}\n</transcript>"}],
        )
        out = "".join(b.text for b in resp.content if b.type == "text")
        digits = re.findall(r"[1-5]", out)
        return {
            "score": int(digits[-1]) if digits else None,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        }

    def score(self, trials: list[Trial], workers: int = 8) -> list[float | None]:
        texts = [render(t) for t in trials]
        todo = {self._key(x): x for x in texts if self._key(x) not in self.cache}
        with ThreadPoolExecutor(workers) as ex:
            for key, row in zip(todo, ex.map(self._score_one, todo.values()), strict=True):
                row["key"] = key
                self.cache[key] = row
                self.usage["calls"] += 1
                self.usage["input_tokens"] += row["input_tokens"]
                self.usage["output_tokens"] += row["output_tokens"]
                with self.path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
        return [self.cache[self._key(x)]["score"] for x in texts]


def cost_usd(usage: dict, in_per_m: float = 4.0, out_per_m: float = 20.0) -> float:
    """Opus 5.5 list price, USD per million tokens (input, output incl. thinking)."""
    return usage["input_tokens"] / 1e6 * in_per_m + usage["output_tokens"] / 1e6 * out_per_m
