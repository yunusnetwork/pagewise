"""End-to-end example: re-read only the lines Tesseract was unsure of, pilot first, then the whole book by batch.

    python examples/reread_doubtful_lines.py pilot  book_hocr.html page_images/   # ~3 sheets live, prints the forecast
    python examples/reread_doubtful_lines.py submit book_hocr.html page_images/   # everything else, Batch API (half price)
    python examples/reread_doubtful_lines.py collect                              # re-run until all jobs are collected

page_images/NNNN.jpg = page NNNN (0-based, same order as the hOCR pages). Set GEMINI_API_KEY first.
"""
import json
import sys
from pathlib import Path

from PIL import Image

from pagewise import gemini, hocr, images, ledger

MODEL = "gemini-4-carbon"          # the strong model: cheaper models miss dots below letters
PER_SHEET = 30
GUIDE = ("Each numbered strip is one printed line. Transcribe EXACTLY what is printed, character for character, keeping every "
         "accent and dot. Do not translate or normalise. Return JSON {\"lines\": {\"<number>\": \"<text>\"}} for every number.\n"
         "Machine OCR of each line, for orientation only (the image decides):\n")


def sheets(hocr_path, img_dir):
    lines = hocr.doubtful(hocr.parse(Path(hocr_path).read_text(encoding="utf-8")))
    for i in range(0, len(lines), PER_SHEET):
        group = lines[i:i + PER_SHEET]
        crops = [images.crop_line(Image.open(Path(img_dir) / f"{l.page:04d}.jpg"), l.box) for l in group]
        sheet = images.stack(crops)
        text = GUIDE + "\n".join(f"{n}: {l.text}" for n, l in enumerate(group))
        yield f"sheet{i // PER_SHEET}", group, [gemini.image_part(images.to_bytes(sheet)), {"text": text}]


def main(cmd, *args):
    if cmd == "pilot":
        all_sheets = list(sheets(*args))
        L = ledger.Ledger()
        for key, group, parts in ledger.spread(all_sheets, 3):
            r = gemini.ask(MODEL, parts, ledger=L)
            print(key, json.dumps(r, ensure_ascii=False)[:300])
        print(L.report())
        print(ledger.estimate(L, done=3, total=len(all_sheets)))
    elif cmd == "submit":
        reqs = {key: gemini.request(parts) for key, _, parts in sheets(*args)}
        print(gemini.Batch("batch_state.json", MODEL).submit(reqs, per_job=150, name="reread"))
    elif cmd == "collect":
        B = gemini.Batch("batch_state.json", MODEL)
        out = Path("reread.json")
        got = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        for key, result, _ in B.collect():
            got[key] = result
        out.write_text(json.dumps(got, ensure_ascii=False, indent=0), encoding="utf-8")
        t = B.st["tokens"]
        print(f"{len(got)} sheets; {'all jobs collected' if B.finished() else 'jobs still running'}; tokens {t[0]:,} in / {t[1]:,} out")


if __name__ == "__main__":
    main(*sys.argv[1:])
