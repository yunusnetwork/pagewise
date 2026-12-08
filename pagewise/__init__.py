"""pagewise: pilot-first, budget-aware digitisation of scanned books with vision LLMs.

ledger  token accounting, pilot -> cost estimate (live vs batch)
gemini  live calls with retries, Batch API with a resumable state file
images  zoomed overlapping halves, stacked numbered line crops, overlap-aware joining
hocr    Tesseract hOCR -> lines with confidences, doubtful-line selection
gates   coverage against a reference text layer, accept-only-if-better gates
settle  compare two independent readings, guard a model that settles between them
"""
from . import gates, hocr, ledger, settle  # noqa: F401

__version__ = "0.1.0"
