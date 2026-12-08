"""Token accounting and cost estimates.

Every model call reports its usage here. A pilot run on a small, spread-out sample gives the cost per item;
`estimate()` turns that into a forecast for the whole job, live and at batch price, before any money is spent on it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# USD per million tokens (input, output incl. thinking). Edit to your provider's current price list.
# Batch APIs (Gemini, Anthropic, OpenAI) charge half of these.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-flash": (0.5, 4.0),
    "gemini-pro": (2.0, 10.0),
}
BATCH_DISCOUNT = 0.5


def price_of(model: str) -> tuple[float, float]:
    if model in PRICES:
        return PRICES[model]
    for k, v in PRICES.items():          # "gemini-3.8-flash" matches "gemini-flash"
        a, _, b = k.partition("-")
        if a in model and b in model:
            return v
    raise KeyError(f"no price for {model!r}: add it to pagewise.ledger.PRICES")


@dataclass
class Ledger:
    """Tokens per model. Call add() after every response; save()/load() to keep the count across runs."""
    usage: dict[str, list[int]] = field(default_factory=dict)
    items: int = 0

    def add(self, model: str, usage_metadata: dict | None = None, *, tokens_in: int = 0, tokens_out: int = 0) -> None:
        u = usage_metadata or {}
        tin = tokens_in or u.get("promptTokenCount", 0) or u.get("input_tokens", 0)
        tout = tokens_out or (u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)) or u.get("output_tokens", 0)
        a = self.usage.setdefault(model, [0, 0])
        a[0] += tin
        a[1] += tout

    def cost(self, batch: bool = False) -> float:
        tot = 0.0
        for m, (i, o) in self.usage.items():
            pi, po = price_of(m)
            tot += i / 1e6 * pi + o / 1e6 * po
        return tot * (BATCH_DISCOUNT if batch else 1.0)

    def report(self) -> str:
        rows = []
        for m, (i, o) in self.usage.items():
            pi, po = price_of(m)
            c = i / 1e6 * pi + o / 1e6 * po
            rows.append(f"{m}: {i:,} in / {o:,} out = ${c:.3f} live, ${c * BATCH_DISCOUNT:.3f} batch")
        return "\n".join(rows) or "(no calls)"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"usage": self.usage, "items": self.items}, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Ledger":
        p = Path(path)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(usage=d.get("usage", {}), items=d.get("items", 0))


@dataclass
class Estimate:
    done: int
    total: int
    spent_live: float
    per_item: float
    full_live: float
    full_batch: float

    def __str__(self) -> str:
        return (f"pilot: {self.done} items, ${self.spent_live:.3f} (${self.per_item:.5f} per item)\n"
                f"all {self.total:,} items: ${self.full_live:.2f} live, ${self.full_batch:.2f} batch")


def estimate(ledger: Ledger, done: int, total: int) -> Estimate:
    """Extrapolate a pilot's spend to the whole job."""
    if done <= 0:
        raise ValueError("run the pilot first: done must be > 0")
    spent = ledger.cost()
    per = spent / done
    return Estimate(done, total, spent, per, per * total, per * total * BATCH_DISCOUNT)


def spread(items: list, n: int) -> list:
    """n items spread evenly over the list (first, last and in between), so a pilot sees the whole range:
    dense pages, sparse pages, the index at the back."""
    if n >= len(items):
        return list(items)
    if n <= 1:
        return items[:1]
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]
