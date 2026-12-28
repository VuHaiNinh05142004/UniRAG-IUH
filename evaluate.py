"""Evaluate at page rank k, checking whether the expected PDF occurs."""
from retrieval import Index, MODES, rows


def main():
    index = Index()
    items = rows("questions.jsonl")
    print(f"{len(index.docs)} PDFs | {len(index.chunks)} chunks | {len(items)} queries", flush=True)
    assert all(len(q["expected_doc_ids"]) == 1 and
               q["expected_doc_ids"][0] in index.docs for q in items)
    index.prepare_dense()
    vectors = index.encoder.encode([q["question"] for q in items])
    for mode in MODES:
        ranks = []
        for q, vec in zip(items, vectors):
            hits = index.search(q["question"], mode, 5, vec)
            ranks.append(next((i for i, h in enumerate(hits, 1)
                               if h["file_id"] in q["expected_doc_ids"]), 0))
        print(mode, "Hit@1", ranks.count(1), "Hit@5", sum(bool(x) for x in ranks),
              "MRR@5", round(sum(1 / x for x in ranks if x) / len(items), 3))


if __name__ == "__main__":
    main()
