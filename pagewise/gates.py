"""Quality gates: decide automatically whether a new machine reading may replace the old one.

None of these need a human or a model. They encode one rule that held up across a 1,062-page dictionary, 500 radio bulletins
and 20,000 synthetic voice clips: a new version only replaces the old one if an independent check says it is better.

* coverage(): share of the words of a reference text (e.g. the PDF's own text layer, however noisy) that appear in a transcription.
  A page transcription that dropped half the entries has low coverage; a re-read is accepted only if coverage rises.
* letters_changed(): how far two strings are apart, in letters, for regression checks and "did the fix change anything".
* Gate: one place to record accept/reject decisions with their reason, so a run can be audited afterwards.
"""
from __future__ import annotations

import re
import unicodedata as ud
from collections import Counter
from dataclasses import dataclass, field

_WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)


def fold(s: str) -> str:
    """lowercase, accents and dots off: 'Ṭăbo' -> 'tabo'. Use it so a noisy reference layer still counts."""
    return "".join(c for c in ud.normalize("NFKD", s or "").lower() if not ud.combining(c))


def words(s: str, folded: bool = True) -> Counter:
    return Counter(_WORD.findall(fold(s) if folded else (s or "").lower()))


def coverage(reference: str, candidate: str, folded: bool = True) -> float:
    """Share of the reference's words (with multiplicity) found in the candidate. 1.0 = nothing missing."""
    ref, got = words(reference, folded), words(candidate, folded)
    total = sum(ref.values())
    if not total:
        return 1.0
    return sum(min(n, got[w]) for w, n in ref.items()) / total


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def letters_changed(a: str, b: str, folded: bool = False) -> float:
    """character error rate of b against a (0 = identical)"""
    if folded:
        a, b = fold(a), fold(b)
    return levenshtein(a, b) / max(1, len(a))


@dataclass
class Gate:
    """Accept a candidate only if its score beats the current one by `margin` and reaches `floor`.

        g = Gate(floor=0.85)
        if g.check("page 45", old=coverage(ref, old), new=coverage(ref, new)):
            save(new)
        print(g.report())
    """
    floor: float = 0.0
    margin: float = 0.0
    higher_is_better: bool = True
    log: list[tuple[str, bool, float, float, str]] = field(default_factory=list)

    def check(self, item: str, old: float, new: float) -> bool:
        better = new > old + self.margin if self.higher_is_better else new < old - self.margin
        meets = new >= self.floor if self.higher_is_better else new <= self.floor
        ok = better and meets
        why = "accepted" if ok else ("no gain" if not better else "below floor")
        self.log.append((item, ok, old, new, why))
        return ok

    def report(self) -> str:
        acc = sum(1 for r in self.log if r[1])
        reasons = Counter(r[4] for r in self.log if not r[1])
        return f"{acc} of {len(self.log)} accepted" + "".join(f"; {n} {r}" for r, n in reasons.items())
