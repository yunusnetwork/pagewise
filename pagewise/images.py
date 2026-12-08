"""Image preparation for vision models.

Two tricks that made the difference on real scans:

* halves(): a full page shrinks small print below what the model resolves (dots under letters, accents). Two overlapping halves,
  enlarged, cost about the same tokens per page and read diacritics far better. join_text() removes the overlap afterwards.
* stack(): when only some lines need a second look, cut just those lines out and stack 20-40 of them, numbered, on one image.
  One request re-reads 30 lines, at a fraction of the price of 30 page requests.
"""
from __future__ import annotations

import difflib
import io
import re
import unicodedata as ud

from PIL import Image, ImageDraw, ImageFont

Box = tuple[int, int, int, int]


def to_bytes(im: Image.Image, fmt: str = "JPEG", quality: int = 90) -> bytes:
    b = io.BytesIO()
    im.convert("RGB" if fmt == "JPEG" else im.mode).save(b, fmt, quality=quality)
    return b.getvalue()


def halves(im: Image.Image, overlap: float = 0.06, zoom: float = 1.6) -> list[Image.Image]:
    """Top and bottom half of a page, overlapping by `overlap` of the height, enlarged by `zoom`."""
    h = im.height
    cut = h // 2
    pad = int(h * overlap)
    parts = [im.crop((0, 0, im.width, min(h, cut + pad))), im.crop((0, max(0, cut - pad), im.width, h))]
    return [p.resize((int(p.width * zoom), int(p.height * zoom)), Image.LANCZOS) for p in parts]


def halves_by_lines(im: Image.Image, boxes: list[Box], margin: int = 25, zoom: float = 1.6) -> list[tuple[list[int], Image.Image]]:
    """Split at the middle LINE rather than the middle pixel (no line is cut in two); the middle line is in both halves.
    Returns [(line indices, image)]."""
    idx = list(range(len(boxes)))
    mid = len(boxes) // 2
    out = []
    for part in (idx[:mid + 1], idx[mid:]):
        if not part:
            continue
        y0 = max(0, min(boxes[i][1] for i in part) - margin)
        y1 = min(im.height, max(boxes[i][3] for i in part) + margin)
        h = im.crop((0, y0, im.width, y1))
        out.append((part, h.resize((int(h.width * zoom), int(h.height * zoom)), Image.LANCZOS)))
    return out


def crop_line(im: Image.Image, box: Box, pad: tuple[int, int] = (12, 10), max_width: int = 1600) -> Image.Image:
    x0, y0, x1, y1 = box
    c = im.crop((max(0, x0 - pad[0]), max(0, y0 - pad[1]), min(im.width, x1 + pad[0]), min(im.height, y1 + pad[1])))
    if c.width > max_width:
        c = c.resize((max_width, int(c.height * max_width / c.width)), Image.LANCZOS)
    return c


def stack(crops: list[Image.Image], width: int = 1700, label_px: int = 30) -> Image.Image:
    """Stack line crops on one white sheet, each numbered 0..n-1 in red at the left, separated by a thin rule.
    Ask the model for {"lines": {"0": "...", "1": "..."}}."""
    gap = 14
    height = sum(c.height + gap for c in crops) + 10
    out = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", label_px)
    except OSError:
        font = ImageFont.load_default()
    y = 6
    for n, c in enumerate(crops):
        d.text((6, y + c.height // 2 - label_px // 2), str(n), fill=(220, 0, 0), font=font)
        out.paste(c.convert("RGB"), (90, y))
        y += c.height
        d.line((0, y + 6, width, y + 6), fill=(200, 200, 200), width=1)
        y += gap
    return out


def _k(x: str) -> str:
    return re.sub(r"[^\w]", "", ud.normalize("NFKD", x)).lower()


def join_text(a: str, b: str, ratio: float = 0.85) -> str:
    """Join the transcripts of two overlapping halves: find the longest run where the end of A and the start of B match line
    by line (ignoring punctuation, spaces and accents; long lines may differ a little) and keep it once."""
    A, B = a.splitlines(), b.splitlines()
    KA, KB = [_k(x) for x in A], [_k(x) for x in B]

    def same(x, y):
        return x == y or (len(x) > 8 and difflib.SequenceMatcher(None, x, y).ratio() > ratio)

    best = 0
    for k in range(1, min(len(A), len(B)) + 1):
        if all(same(KA[len(A) - k + i], KB[i]) for i in range(k) if KA[len(A) - k + i] or KB[i]):
            best = k
    if best == 0 and KB:                    # B's first line found in A's last half: cut A there
        for i in range(len(A) - 1, len(A) // 2 - 1, -1):
            if KB[0] and same(KA[i], KB[0]):
                return "\n".join(A[:i] + B)
    return "\n".join(A + B[best:])
