# UniRAG IUH

Ứng dụng hỏi đáp tiếng Việt trên 40 PDF công khai trong [UniSage IUH](https://huggingface.co/datasets/hgjyhm/unisage-iuh-dataset). Bản thực hành cá nhân, không phải kênh tư vấn của trường.

## Dùng trên máy đã thiết lập

Nhấp đúp `UniRAG.cmd`, giữ cửa sổ đó mở và truy cập [UniRAG](http://127.0.0.1:8765). Nếu máy chủ đang chạy, chỉ cần mở liên kết. Nhấn Ctrl+C trong cửa sổ máy chủ để dừng. Lần đầu tra cứu AI có thể cần khoảng một phút để nạp mô hình. Bạn có thể chọn BM25 và bỏ dấu chọn **Trả lời bằng AI** để chỉ tìm văn bản, không cần nạp mô hình.

- Thử hỏi “Tân sinh viên năm 2025 đăng ký ký túc xá online trong thời gian nào?” rồi bấm [1] để mở trang PDF.
- Đổi giữa BM25, BGE-M3 và Kết hợp để so sánh các trích đoạn.
- Bấm **Thư viện** để lọc tài liệu theo tên, có hỗ trợ tìm không dấu.
- Mỗi truy vấn độc lập. Nêu rõ năm, khóa và khoa khi hỏi. Kiểm tra bản gốc trước khi áp dụng thông tin.
- Có thể thử API tại [FastAPI docs](http://127.0.0.1:8765/docs). Máy chủ chỉ lắng nghe trên máy cục bộ.

## Cài mới với Python 3.12 trên Windows

Chạy trong PowerShell tại thư mục dự án. Nếu đã có PyTorch tương thích CUDA trên máy, có thể dùng `python -m venv --system-site-packages .venv` ở bước tạo môi trường. Bản trên máy này dùng cách đó với PyTorch 2.8.0+cu129.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -X utf8 -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 prepare_iuh.py
.\.venv\Scripts\python.exe -X utf8 setup_models.py
.\UniRAG.cmd
```

Cần mạng để tải dữ liệu và mô hình lần đầu. Các trọng số [BGE-M3](https://huggingface.co/BAAI/bge-m3) và [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) chiếm khoảng 6 GB nếu chưa có sẵn. Ứng dụng đọc bộ nhớ đệm Hugging Face khi chạy và không cần khóa API. CPU chạy chậm hơn GPU. Nếu mô hình không nạp được, xem cảnh báo trên giao diện và log trong cửa sổ máy chủ.

## Dữ liệu và luồng xử lý

1. `prepare_iuh.py` ghép `official/manifest.csv` với `official/questions.jsonl` ở bản `3059f0b6ed2df3d5eef5bb95108804f0e0eb78d2`. Danh sách SAMPLE cố định gồm 40 tài liệu có is_public=true, quality=ok, tối đa 50 trang. Script kiểm tra SHA-256 rồi trích văn bản từng trang bằng pypdf. Không có OCR.
2. `data/iuh/pdf/` chứa bản gốc. `documents.jsonl` giữ tên và URL nguồn. `pages.jsonl` giữ 157 trang có chữ, đánh số từ 1 theo PDF. `questions.jsonl` chỉ dùng khi đánh giá, không đưa đáp án vào chỉ mục.
3. `retrieval.py` chia trang thành 343 đoạn, tối đa 180 từ cách nhau bằng khoảng trắng, chồng lấn 40 từ. BM25 bỏ dấu khi so khớp. BGE-M3 dùng vector CLS đã chuẩn hóa, tìm kiếm trực tiếp với NumPy. Chế độ kết hợp dùng Reciprocal Rank Fusion. Mỗi trang chỉ xuất hiện một lần trong kết quả.
4. `app.py` gửi tối đa bốn đoạn cho Qwen. `answer.py` kiểm tra chỉ số nguồn và các nhóm chữ số. Nếu thiếu căn cứ, ứng dụng có thể từ chối hoặc trích trực tiếp mục “Kính gửi” của mẫu đơn khớp tên. Kiểm tra này không đảm bảo mọi phát biểu đều đúng và có thể từ chối phép tính có kết quả không in sẵn.
5. `web/` hiển thị câu trả lời, trích đoạn và đường dẫn đến từng trang. Các PDF không nằm trong danh mục được chọn không được phục vụ.

Theo [ghi chú của tác giả](https://huggingface.co/datasets/hgjyhm/unisage-iuh-dataset/blob/main/README.md), dữ liệu dành cho nghiên cứu và đánh giá nội bộ. Không đưa dữ liệu gốc vào Git hoặc công khai dịch vụ. Các quy định có thể đã thay đổi.

## Kiểm thử và kết quả trên tập mẫu

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest -v
.\.venv\Scripts\python.exe -X utf8 evaluate.py
```

Nên tắt máy chủ trước khi chạy đánh giá nếu bộ nhớ GPU hạn chế. Tập đánh giá có 61 câu duy nhất với một PDF tham chiếu cho mỗi câu.

| Truy xuất | Đúng PDF ở top 1 | Có PDF trong top 5 | MRR@5 |
|---|---:|---:|---:|
| BM25 | 54/61 | 61/61 | 0,930 |
| BGE-M3 | 56/61 | 61/61 | 0,954 |
| Kết hợp | 56/61 | 61/61 | 0,956 |

Mỗi kết quả xếp hạng là một trang. Một lượt tìm được tính đúng nếu mã PDF trùng với mã tham chiếu. MRR@5 lấy trung bình nghịch đảo vị trí khớp đầu tiên trong năm trang đầu, bằng 0 nếu không có. Đây là mẫu nhỏ được chọn có chủ đích, một số nhãn chưa được người kiểm tra. Điểm trên không đo độ đúng của trang, nội dung câu trả lời hay khả năng trả lời trên toàn bộ UniSage.
