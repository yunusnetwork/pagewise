"""Read Tesseract hOCR (Internet Archive's *_hocr.html) into lines with boxes and word confidences, and pick the doubtful ones.

Re-reading only the lines the OCR is unsure of is the cheapest repair: on a 1,456-page dictionary, 78% of words were already
>= 80% confident, so a vision model only had to look at the rest.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

_BBOX = re.compile(r"bbox (\d+) (\d+) (\d+) (\d+)")
_CONF = re.compile(r"x_wconf (\d+)")
_TAG = re.compile(r"<(/?)(\w+)([^>]*)>")


@dataclass
class Word:
    text: str
    box: tuple[int, int, int, int]
    conf: int


@dataclass
class Line:
    page: int
    box: tuple[int, int, int, int]
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def conf(self) -> float:
        return sum(w.conf for w in self.words) / len(self.words) if self.words else 0.0

    @property
    def min_conf(self) -> int:
        return min((w.conf for w in self.words), default=0)


def parse(hocr: str) -> list[Line]:
    """All ocr_line / ocrx_line spans with their ocrx_word children, page numbers from ocr_page order (0-based)."""
    lines: list[Line] = []
    page = -1
    stack: list[tuple[str, str]] = []
    cur: Line | None = None
    word: dict | None = None
    pos = 0
    for m in _TAG.finditer(hocr):
        text_between = hocr[pos:m.start()]
        pos = m.end()
        if word is not None and text_between:
            word["t"] += text_between
        closing, tag, attrs = m.group(1), m.group(2), m.group(3)
        if not closing:
            cls = re.search(r"class=['\"]([^'\"]+)", attrs)
            cls = cls.group(1) if cls else ""
            title = re.search(r"title=['\"]([^'\"]+)", attrs)
            title = title.group(1) if title else ""
            if attrs.rstrip().endswith("/"):
                continue
            stack.append((tag, cls))
            if "ocr_page" in cls:
                page += 1
            elif cls in ("ocr_line", "ocrx_line", "ocr_caption", "ocr_header", "ocr_textfloat"):
                b = _BBOX.search(title)
                cur = Line(page, tuple(map(int, b.groups())) if b else (0, 0, 0, 0))
                lines.append(cur)
            elif cls == "ocrx_word" and cur is not None:
                b = _BBOX.search(title)
                c = _CONF.search(title)
                word = {"t": "", "box": tuple(map(int, b.groups())) if b else cur.box, "conf": int(c.group(1)) if c else 0}
        else:
            while stack:
                t, cls = stack.pop()
                if cls == "ocrx_word" and word is not None and cur is not None:
                    t_ = html.unescape(word["t"]).strip()
                    if t_:
                        cur.words.append(Word(t_, word["box"], word["conf"]))
                    word = None
                if t == tag:
                    break
    return [l for l in lines if l.words]


def doubtful(lines: list[Line], mean_below: float = 80, any_word_below: int | None = 50) -> list[Line]:
    """Lines worth a second look: mean word confidence below `mean_below`, or any single word below `any_word_below`."""
    out = []
    for l in lines:
        if l.conf < mean_below or (any_word_below is not None and l.min_conf < any_word_below):
            out.append(l)
    return out


def summary(lines: list[Line]) -> dict:
    words = [w.conf for l in lines for w in l.words]
    if not words:
        return {"lines": 0, "words": 0}
    return {"lines": len(lines), "words": len(words), "mean_conf": round(sum(words) / len(words), 1),
            "share_ge_80": round(sum(c >= 80 for c in words) / len(words), 3),
            "share_lt_50": round(sum(c < 50 for c in words) / len(words), 3)}
