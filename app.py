"""Local-only UniRAG server."""
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field

from retrieval import Index, OUT, words
from answer import Generator, UNKNOWN, form_recipients

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="UniRAG IUH")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
index = Index()
generator = None
lock = Lock()


class Query(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    generate: bool = True


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


@app.get("/api/library")
def library():
    return [{"file_id": key, "title": doc["title"], "pages": int(doc["pages"])}
            for key, doc in index.docs.items()]


@app.get("/pdf/{key}")
def pdf(key: str):
    if key not in index.docs:
        raise HTTPException(404, "Không có tài liệu này.")
    return FileResponse(OUT / "pdf" / f"{key}.pdf", media_type="application/pdf")


@app.post("/api/ask")
def ask(query: Query):
    global generator
    question = query.question.strip()
    if not words(question) or len(question) < 2:
        raise HTTPException(422, "Câu hỏi chưa có nội dung.")
    with lock:
        start = perf_counter()
        mode = query.mode
        notes = []
        try:
            hits = index.search(question, mode)
        except (OSError, RuntimeError, ImportError, ValueError):
            if mode == "bm25":
                raise
            logging.exception("Encoder error")
            notes.append("BGE-M3 chưa sẵn sàng. Đã chuyển sang BM25.")
            mode = "bm25"
            hits = index.search(question, mode)
        response = None
        if query.generate and hits:
            try:
                if generator is None:
                    generator = Generator()
                response = generator.answer(question, hits)
                if response == UNKNOWN:
                    recipients = form_recipients(question, hits[0])
                    if recipients:
                        response = "Mục “Kính gửi” ghi như sau [1]\n" + recipients
                        notes.append("Trích trực tiếp từ biểu mẫu.")
            except (OSError, RuntimeError, ImportError, ValueError):
                logging.exception("Generator error")
                notes.append("Qwen chưa sẵn sàng. Bạn có thể đọc trích đoạn bên dưới.")
        if not hits:
            response = UNKNOWN
        return dict(answer=response, hits=hits, mode=mode, notes=notes,
                    seconds=round(perf_counter() - start, 2))


app.mount("/static", StaticFiles(directory=WEB), name="static")
