"""Page-aware retrieval. Only PDF text and titles enter the index."""
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from prepare_iuh import OUT

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_TF"] = "0"
EMBED = "BAAI/bge-m3"
MODES = ("bm25", "dense", "hybrid")


def rows(name):
    with (OUT / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def words(text):
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return re.findall("[a-z0-9]+", "".join(c for c in plain if not unicodedata.combining(c)))


def chunks(pages, docs):
    for page in pages:
        key = page["file_id"]
        if key not in docs:
            continue
        parts = page["text"].split()
        for start in range(0, len(parts), 140):
            yield dict(file_id=key, title=docs[key]["title"] or docs[key]["file_name"],
                       page=page["page"], text=" ".join(parts[start:start + 180]))
            if start + 180 >= len(parts):
                break


class BM25:
    def __init__(self, texts):
        counts = [Counter(words(t)) for t in texts]
        lengths = np.array([c.total() for c in counts])
        norm = 1.5 * (0.25 + 0.75 * lengths / max(1, lengths.mean()))
        self.size = len(counts)
        df = Counter(term for c in counts for term in c)
        self.postings = defaultdict(list)
        for i, c in enumerate(counts):
            for term, freq in c.items():
                idf = math.log((self.size + 1) / (df[term] + 0.5))
                self.postings[term].append((i, idf * freq * 2.5 / (freq + norm[i])))

    def score(self, query):
        scores = np.zeros(self.size)
        for term in set(words(query)):
            for i, value in self.postings.get(term, ()):
                scores[i] += value
        return scores


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModel

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(EMBED, local_files_only=True)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            EMBED, local_files_only=True, dtype=dtype
        ).to(self.device).eval()

    def encode(self, texts):
        import torch
        vectors = []
        with torch.inference_mode():
            for i in range(0, len(texts), 8):
                inputs = self.tokenizer(texts[i:i + 8], padding=True, truncation=True,
                                        max_length=512, return_tensors="pt").to(self.device)
                cls = self.model(**inputs).last_hidden_state[:, 0].float()
                vectors.append(torch.nn.functional.normalize(cls).cpu().numpy())
        return np.concatenate(vectors)


def rank(scores):
    return np.argsort(-scores, kind="stable")


def fuse(*scores):
    """Reciprocal rank fusion of up to 40 results per method."""
    result = np.zeros_like(scores[0], dtype=float)
    for values in scores:
        for position, idx in enumerate(rank(values)[:40], 1):
            if values[idx] > 0:
                result[idx] += 1 / (20 + position)
    return result


class Index:
    def __init__(self):
        self.docs = {r["file_id"]: r for r in rows("documents.jsonl")
                     if r["is_public"].lower() == "true"}
        self.chunks = list(chunks(rows("pages.jsonl"), self.docs))
        if not self.chunks:
            raise ValueError("No public pages. Run prepare_iuh.py first.")
        self.texts = [c["title"] + "\n" + c["text"] for c in self.chunks]
        self.lexical = BM25(self.texts)
        self.encoder = None
        self.matrix = None

    def prepare_dense(self):
        if self.matrix is not None:
            return
        self.encoder = Encoder()
        fingerprint = hashlib.sha256(json.dumps([EMBED, self.texts]).encode()).hexdigest()
        path = OUT / f"embeddings-{fingerprint[:16]}.npy"
        if path.exists():
            self.matrix = np.load(path, allow_pickle=False)
        else:
            self.matrix = self.encoder.encode(self.texts)
            np.save(path, self.matrix)

    def search(self, query, mode="hybrid", limit=4, vector=None):
        if mode not in MODES:
            raise ValueError(mode)
        bm = self.lexical.score(query)
        scores = bm
        if mode != "bm25":
            self.prepare_dense()
            if vector is None:
                vector = self.encoder.encode([query])[0]
            cos = self.matrix @ vector
            scores = cos if mode == "dense" else fuse(bm, cos)
        hits, seen = [], set()
        for i in rank(scores):
            if scores[i] <= 0:
                break
            chunk = self.chunks[i]
            location = (chunk["file_id"], chunk["page"])
            if location in seen:
                continue
            seen.add(location)
            hits.append(chunk)
            if len(hits) >= limit:
                break
        return hits
