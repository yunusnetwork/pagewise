# pagewise

Pilot-first, budget-aware digitisation of scanned books with vision LLMs.

This library comes out of the Awalăn project, a Tuareg dictionary built from 16 printed and handwritten sources.
Doing that meant reading about 7,000 scanned pages with vision models: dictionaries from 1893 to 2011, one of them
handwritten. The techniques that worked, and the checks that stopped bad readings from getting in, are collected here
as small, tested, dependency-light modules.

```
pip install git+https://github.com/yunusnetwork/pagewise
```

## The method

1. **Pilot on a spread sample, then forecast.** `ledger.spread()` picks pages from the front, the middle and the back
   (index pages and dense pages cost differently). Every call is logged in a `Ledger`. `estimate()` then gives the price
   of the full job, live and at batch price, before any real money is spent.
2. **Read only what needs reading.** `hocr.doubtful()` takes the existing OCR (Internet Archive ships Tesseract hOCR for
   every book) and keeps only the lines with low word confidence.
3. **Give the model resolution, not pages.** `images.halves()` cuts a page into two overlapping halves enlarged 1.6 to
   2.6x; `images.join_text()` removes the overlap afterwards. `images.stack()` puts 30 numbered line crops on one sheet,
   so one request re-reads 30 lines.
4. **Run the bulk through the Batch API.** `gemini.Batch` uploads JSONL, starts the jobs and records each one in a state
   file before starting the next. Run `submit` and `collect` as often as you like: no key is submitted twice and no
   finished job is downloaded twice.
5. **Replace only when a check says the new reading is better.** `gates.coverage()` measures a transcription against
   the PDF's own text layer, however noisy that layer is. `gates.Gate` accepts a new version only if it scores higher and
   clears a floor.
6. **Trust agreement, guard arbitration.** `settle.compare()` aligns two independent readings letter by letter, so word
   breaks may differ, and flags each word as same, close, different or missing. `settle.guard()` refuses any word that a
   settling model invented: a word is kept only if its letters appear in one of the two readings or in a list of known forms.

## What it cost on real books

| Source | Pages | Technique | Cost | Result |
|---|---|---|---|---|
| Foucauld, handwritten Ahaggar dictionary (c. 1910) | 2,027 | whole page, strong model, batch | $14.76 | 15,673 entries |
| Foucauld, printed abridged dictionary (1918) | 1,456 | 14,273 entry lines stacked 30 per sheet | $3.79 | unsure headwords 5,547 → 20 |
| Heath, Mali Tamashek dictionary (2006) | 824 | two zoomed halves, every OCR line returned | ≈ $9.50 | 8,471 entries |
| Cid Kaoui, Tamahaq dictionary (1900) | 882 | whole page, batch | $11.91 | 14,233 entries |
| Prasse, Tahaggart course (2009) | 223 | halves ×2.6 + overlap join | $1.62 | ɣ restored in 146 headwords that the text layer had lost |
| 500 radio transcripts, settled against a speech recogniser | 51 h audio | compare + guarded arbitration, batch | ≈ $26 | 40,685 changes kept, 2,259 refused |

Lessons that changed the method:

* **A cheap double read is not a check.** Two flash-model readings of the same page agreed on only 25% of lines,
  because both missed the dots under letters. One strong-model reading of zoomed halves beat both.
* **Per-line crops are 6x the price of halves** for the same accuracy. Save them for stacked sheets of doubtful lines only.
* **Batch halves the bill** and suits jobs that are only needed tomorrow. Every price above is at batch rates.
* **A coverage gate catches failures.** Of 113 pages re-transcribed, 73 went in automatically and 38 were rejected
  because they were no better than what was already there.

## Modules

| Module | What it does |
|---|---|
| `ledger` | `Ledger` (tokens per model, save/load), `estimate()`, `spread()`, editable `PRICES` |
| `gemini` | `ask()` with retries (429/5xx back-off; 402 stops with `CreditExhausted`), `Batch` (resumable submit/status/collect), `image_part()`, `request()`, `parse_json()` |
| `images` | `halves()`, `halves_by_lines()`, `crop_line()`, `stack()`, `join_text()` |
| `hocr` | `parse()` hOCR → lines with boxes and confidences, `doubtful()`, `summary()` |
| `gates` | `coverage()`, `levenshtein()`, `letters_changed()`, `fold()`, `Gate` |
| `settle` | `compare()` per-word flags, `agreement()`, `guard()` |

CLI: `pagewise estimate | doubtful | coverage | compare | spread` (run `pagewise -h`).
A full pilot → batch → collect script is in [`examples/reread_doubtful_lines.py`](examples/reread_doubtful_lines.py).

The Gemini client uses only the standard library and reads `GEMINI_API_KEY` from the environment. It never writes
the key to disk. Prices in `ledger.PRICES` are placeholders: set them to your provider's current rates.

MIT licence.
