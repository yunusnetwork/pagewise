"""pagewise command line.

  pagewise estimate LEDGER.json --done N --total M     cost forecast from a pilot's ledger
  pagewise doubtful BOOK_hocr.html [--mean 80] [--word 50] [--out lines.json]
  pagewise coverage REFERENCE.txt CANDIDATE.txt        share of reference words present
  pagewise compare "reading a" "reading b"             per-word agreement flags
  pagewise spread N ITEM...                            pilot sample spread over the list
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import gates, hocr, ledger, settle


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="pagewise", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate"); e.add_argument("ledger"); e.add_argument("--done", type=int, required=True); e.add_argument("--total", type=int, required=True)
    d = sub.add_parser("doubtful"); d.add_argument("hocr"); d.add_argument("--mean", type=float, default=80); d.add_argument("--word", type=int, default=50); d.add_argument("--out")
    c = sub.add_parser("coverage"); c.add_argument("reference"); c.add_argument("candidate")
    m = sub.add_parser("compare"); m.add_argument("a"); m.add_argument("b")
    s = sub.add_parser("spread"); s.add_argument("n", type=int); s.add_argument("items", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "estimate":
        L = ledger.Ledger.load(a.ledger)
        print(L.report())
        print(ledger.estimate(L, a.done, a.total))
    elif a.cmd == "doubtful":
        lines = hocr.parse(Path(a.hocr).read_text(encoding="utf-8"))
        bad = hocr.doubtful(lines, a.mean, a.word)
        print(json.dumps(hocr.summary(lines)))
        print(f"{len(bad)} of {len(lines)} lines need a second look")
        if a.out:
            Path(a.out).write_text(json.dumps([{"page": l.page, "box": l.box, "text": l.text, "conf": round(l.conf, 1)} for l in bad],
                                              ensure_ascii=False, indent=0), encoding="utf-8")
    elif a.cmd == "coverage":
        print(f"{gates.coverage(Path(a.reference).read_text(encoding='utf-8'), Path(a.candidate).read_text(encoding='utf-8')):.3f}")
    elif a.cmd == "compare":
        for f in settle.compare(a.a, a.b):
            print(f"{f.flag}  {f.word:20} {f.other}")
        print(f"agreement {settle.agreement(a.a, a.b):.3f}")
    elif a.cmd == "spread":
        print(" ".join(ledger.spread(a.items, a.n)))


if __name__ == "__main__":
    main()
