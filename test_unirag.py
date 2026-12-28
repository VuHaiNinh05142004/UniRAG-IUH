import hashlib
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from answer import UNKNOWN, checked_answer, form_recipients
from app import app, index
from prepare_iuh import OUT, SAMPLE
from retrieval import chunks, rows, words


class UniRAGTests(unittest.TestCase):
    client = TestClient(app)

    def test_public_pdfs(self):
        self.assertEqual(set(SAMPLE), set(index.docs))
        for key, doc in index.docs.items():
            content = (OUT / "pdf" / (key + ".pdf")).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), doc["sha256"])
            self.assertEqual(doc["is_public"], "true")
        for q in rows("questions.jsonl"):
            self.assertTrue(set(q["expected_doc_ids"]) <= set(index.docs))

    def test_pages_and_filtering(self):
        for c in index.chunks:
            self.assertTrue(1 <= c["page"] <= int(index.docs[c["file_id"]]["pages"]))
        self.assertFalse(list(chunks([{"file_id": "unlisted"}], index.docs)))
        self.assertEqual(words("Đăng ký ở KTX"), words("dang ky o ktx"))

    def test_routes(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(len(self.client.get("/api/library").json()), len(SAMPLE))
        self.assertEqual(self.client.get("/pdf/invalid").status_code, 404)
        pdf = self.client.get("/pdf/" + SAMPLE[0])
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertEqual(self.client.post("/api/ask", json={"question": "   "}).status_code, 422)

    def test_keyword(self):
        payload = dict(question="Mẫu đơn xin phúc khảo bài thi", mode="bm25", generate=False)
        result = self.client.post("/api/ask", json=payload).json()
        self.assertIsNone(result["answer"])
        self.assertEqual(result["hits"][0]["file_id"], "26257f701710")

    def test_offline_fallback(self):
        with patch.object(index, "prepare_dense", side_effect=OSError("offline")):
            with self.assertLogs(level="ERROR"):
                data = self.client.post("/api/ask", json={
                    "question": "Phúc khảo", "generate": False
                }).json()
        self.assertEqual(data["mode"], "bm25")
        self.assertTrue(data["notes"])

    def test_form_extraction(self):
        hit = {"title": "Mẫu đơn xin chuyển điểm",
               "text": "Kính gửi: Phòng Đào tạo Họ và tên thí sinh: ..."}
        self.assertEqual(form_recipients("Đơn xin chuyển điểm gửi ai?", hit), "Phòng Đào tạo")
        self.assertEqual(form_recipients("Đơn xin chuyển điểm gửi đến những đơn vị nào?", hit),
                         "Phòng Đào tạo")
        self.assertIsNone(form_recipients("Đơn xin nghỉ học gửi ai?", hit))
        self.assertIsNone(form_recipients("Đơn xin chuyển điểm nộp lúc nào?", hit))

    def test_generation_checks(self):
        hits = [dict(title="Thông báo", text="Nộp tại phòng 41")]
        self.assertEqual(checked_answer("Phòng 41 [1]", hits), "Phòng 41 [1]")
        for raw in ["Phòng 41 [2]", "Phòng 42 [1]", "Phòng 41", "KHONG_DU_DU_LIEU"]:
            self.assertEqual(checked_answer(raw, hits), UNKNOWN)


if __name__ == "__main__":
    unittest.main()
