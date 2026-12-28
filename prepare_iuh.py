"""Prepare a small public UniSage IUH corpus and separate evaluation data."""
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from pypdf import PdfReader


REV = "3059f0b6ed2df3d5eef5bb95108804f0e0eb78d2"
BASE = f"https://huggingface.co/datasets/hgjyhm/unisage-iuh-dataset/resolve/{REV}/"
OUT = Path(__file__).resolve().parent / "data" / "iuh"
# Fixed student-facing sample for reproducibility. Exclude exam rosters and results.
SAMPLE = """
cb5a5008f30f d201792653eb 34c1884ee7b3 f97447915227 4d71b12f6e99
fab67bad0a04 5299afec2e9a 930827a7d146 f20a32c6df3d 3864c51a30e0
bb2f7b78f4c0 00a4e2fbf476 55df0dd76d43 fa654409799b c07f3426071e
1c87e1bb4334 bc0962c377a7 3b393125812f f22eeb395678 26257f701710
ad22132fee71 faba80179b4e 258192435053 3c2ab4abf26b 232dacb7a8f1
a566d0b4acf8 d9786fd96a98 88b922e890a2 718b2ea51aa0 b507e654eb57
9367922fc29d 3f6e5b6dc9b8 fdd6511551e9 197925fcf0aa 7e735808112b
6c65d0162904 c02ede6611c8 5a4d341128ee 20e1750624a1 3199cf8d42ec
""".split()


def fetch(name):
    with urlopen(BASE + quote(name), timeout=40) as response:
        return response.read()


def get_sample():
    manifest = fetch("official/manifest.csv").decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(manifest)))
    docs = {
        r["file_id"]: r for r in rows
        if r["is_public"].lower() == "true" and r["quality"] == "ok"
        and r["local_path"].startswith("files/") and int(r["pages"]) <= 50
    }
    raw = fetch("official/questions.jsonl").decode("utf-8-sig").splitlines()
    questions = {}
    for line in raw:
        q = json.loads(line)
        ids = q.get("expected_doc_ids") or []
        if (q.get("doc_is_public") is True and q.get("expect_visible") is not False
                and q.get("evidence") and q.get("expected_answer") and len(ids) == 1
                and ids[0] in docs and not q.get("expect_web_search")):
            questions.setdefault(q["question"].strip(), q)
    print(f"Source: {len(rows)} records, {len(raw)} questions. Eligible: "
          f"{len(docs)} documents, {len(questions)} unique questions.")
    return docs, list(questions.values())


def pdf_pages(doc):
    path = OUT / "pdf" / (doc["file_id"] + ".pdf")
    content = path.read_bytes() if path.exists() else fetch("official/" + doc["local_path"])
    if hashlib.sha256(content).hexdigest() != doc["sha256"].lower():
        raise ValueError(f"Checksum mismatch: {path}")
    reader = PdfReader(io.BytesIO(content))
    pages = []
    for number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"file_id": doc["file_id"], "page": number, "text": text})
    if not pages:
        raise ValueError(f"No text: {path}")
    if not path.exists():
        path.write_bytes(content)
    return pages


def write_jsonl(name, rows):
    with (OUT / name).open("w", encoding="utf-8") as fp:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=fp)


def main():
    docs, questions = get_sample()
    selected = SAMPLE
    if not set(selected).issubset(docs):
        raise ValueError(f"Missing public files: {set(selected) - docs.keys()}")
    (OUT / "pdf").mkdir(parents=True, exist_ok=True)
    pages = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for group in pool.map(pdf_pages, [docs[key] for key in selected]):
            pages.extend(group)
    sample = [q for q in questions if q["expected_doc_ids"][0] in selected]
    write_jsonl("documents.jsonl", [docs[key] for key in selected])
    write_jsonl("pages.jsonl", pages)
    write_jsonl("questions.jsonl", sample)
    print(f"Saved {len(selected)} PDFs, {len(pages)} text pages, {len(sample)} questions.")


if __name__ == "__main__":
    main()
