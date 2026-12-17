# CHANGELOG — HOTVER MOTION CONTROL

Tất cả các lỗi thực tế trên Google Colab và cải tiến ổn định đã được khắc phục trong phiên bản này.

## [v2.1.2] — Tự động đồng bộ GitHub mới nhất trên Google Colab Notebook

- **CELL 3 (`Hotver_Motion_Control.ipynb`):**
  - Tự động `git clone` nếu chưa có source code; nếu đã có, tự động `git fetch` & `git pull --ff-only` từ nhánh `main` (tự động fallback sang `master` nếu remote chưa có nhánh `main`).
  - Hiển thị rõ phiên bản (`CHANGELOG.md`), nhánh Git và mã commit hiện tại.
  - Kiểm tra chặt chẽ mã thoát Git, không ghi đè thay đổi cục bộ chưa lưu, không xóa `models/`, `outputs/` hay cache.
  - Tự động theo dõi SHA-256 của `requirements.txt` (`.requirements.sha256`) và chỉ chạy lại `install.sh` khi `requirements.txt` thay đổi.
- **CELL 6 (`Hotver_Motion_Control.ipynb`):**
  - Luôn gọi `stop_server()` dừng sạch Gradio server cũ trước khi khởi chạy phiên bản mới.

## [v2.1.1] — Tự động lấy Hugging Face Token (Ưu tiên Google Colab Secrets)

- **Thứ tự ưu tiên lấy `HF_TOKEN` tự động (`core/model_loader.py`, `app.py`, `core/health_check.py`, `ui/interface.py`, `Hotver_Motion_Control.ipynb`):**
  1. Tự động đọc `HF_TOKEN` từ **Google Colab Secrets** (`google.colab.userdata.get("HF_TOKEN")`) và đồng bộ vào tiến trình hiện tại (chỉ trong RAM, không ghi file).
  2. Fallback sang biến môi trường `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`.
  3. Chỉ yêu cầu nhập thủ công khi cả 2 nguồn trên đều trống **và** model chưa đầy đủ trong cache.
- Không yêu cầu nhập lại Token trên giao diện Gradio; hiển thị trạng thái nguồn Token an toàn (ẩn hoàn toàn giá trị).
- Luôn đặt `HF_HUB_DISABLE_XET=1` trước khi import `huggingface_hub`.

## [v2.1.0] — Thời lượng Video tối thiểu 10s (10s–60s) & Tối ưu Sliding Window cho GPU T4 16GB

- **Thời lượng video chuẩn TikTok / Shorts / Reels / KOL Affiliate (`config.py`, `ui/interface.py`):**
  - Đặt thời lượng tối thiểu và mặc định là **10 giây**; các lựa chọn gồm `10s`, `15s`, `20s`, `30s`, `60s` và `Theo thời lượng video tham chiếu (>= 10s)`.
  - Cập nhật `FAST MODE` (T4 16GB): mặc định 10 giây, 480p, 12 FPS, 16 steps, tắt upscale và nội suy FPS mặc định.
  - Cập nhật `BALANCED MODE` (10–30s, 16 FPS, 24 steps) và `HIGH QUALITY MODE` (10–60s, nội suy 30 FPS, upscale 1080p, ưu tiên L4/A100).
- **Bảo vệ thời lượng & Xác minh FFprobe (`core/video_processor.py`, `core/motion_engine.py`):**
  - Thêm `resolve_target_duration()`: báo lỗi rõ ràng nếu video tham chiếu ngắn hơn thời lượng yêu cầu hoặc < 10 giây, **không tự động lặp chuyển động**.
  - Thêm `probe_video_duration_and_fps()` bằng **FFprobe** và tích hợp vào `verify_mp4_playable(min_expected_duration_sec=...)`: **không báo hoàn thành** nếu video MP4 đầu ra ngắn hơn thời lượng yêu cầu.
- **Temporal Context Window & Sliding Window cho GPU VRAM thấp (`core/gpu_manager.py`, `core/motion_engine.py`):**
  - Thêm `compute_optimal_window_params()` tự động tính `tile_size`, `tile_overlap` (chồng lấn ≥ 4 frames) và `decode_chunk_size` phù hợp VRAM thực tế (T4 15–16GB) trong một luồng inference liên tục — không tạo clip rời rồi ghép thô và không tự ý cắt ngắn thời lượng video.
  - Cập nhật hướng dẫn OOM ưu tiên giảm độ phân giải/FPS/kích thước cửa sổ thay vì giảm thời lượng video.

## [v2.0.0] — Bug Fixes & Google Colab T4 Optimization

### 1. Sửa lỗi Google Colab không tìm thấy source code (`ModuleNotFoundError: No module named 'core'`)
- Cập nhật `Hotver_Motion_Control.ipynb` sử dụng đúng repository chính thức: `https://github.com/maidinhphuc1010/MotionControl.git`.
- Tự động clone vào `/content/hotver-motion-control`, tự nhận diện cả trường hợp file nằm ở root hoặc thư mục con `hotver-motion-control/`, thiết lập `os.chdir()` và `sys.path`.
- Kiểm tra mã thoát Git, hỗ trợ Private repository qua `GITHUB_TOKEN` (ẩn không in ra màn hình), không ghi đè chỉnh sửa cục bộ, và dừng ngay nếu thiếu file bắt buộc (`app.py`, `requirements.txt`, `core/model_loader.py`).

### 2. Sửa lỗi Python 3.13 & xung đột Dependency
- Chuẩn hóa `requirements.txt` và `install.sh` ưu tiên môi trường đã kiểm chứng trên Colab (**Python 3.12**, **PyTorch CUDA 12.x**, **Gradio 5.x**, **Diffusers 0.32.2**, **Decord 0.6.0**, **ONNX Runtime GPU**, **NumPy 1.26.4–2.0.x**).
- Không tự động cài đè PyTorch CUDA nếu phiên bản hiện có đã tương thích.
- Dùng `--prefer-binary` để tránh biên dịch NumPy từ `.tar.gz`.
- Dừng sớm ở Cell 1 và `install.sh` với hướng dẫn chuyển sang Python 3.12 nếu phát hiện Python 3.13+.

### 3. Sửa lỗi Hugging Face Token (`AttributeError: 'NoneType' object has no attribute 'strip'`)
- Sửa `ui/interface.py` bằng hàm `sanitize_hf_token(raw_token)` xử lý an toàn `None`, chuỗi rỗng và khoảng trắng.
- Không yêu cầu nhập lại Token nếu toàn bộ model đã có đủ trong cache.
- Tách `hf_token` khỏi `TaskRecord.config` ngay khi submit, thêm bộ lọc `redact_secrets()` trong `utils/logger.py` để tuyệt đối không in Token ra console, file log hoặc báo cáo lỗi.

### 4. Sửa lỗi Hugging Face 403 & `xet-read-token`
- Thiết lập `HF_HUB_DISABLE_XET=1` và `HF_HUB_DOWNLOAD_TIMEOUT=120` trong `config.py`, `app.py`, `core/model_loader.py` và Colab Cell 1/4 **trước khi import `huggingface_hub`**.
- Thêm kiểm tra quyền truy cập gated model (`verify_gated_model_access`) bằng file nhỏ `model_index.json` trước khi tải checkpoint lớn.
- Phân biệt rõ lỗi 401 (Token sai), 403 Gated Repo (chưa Agree), 403 Xet và lỗi mạng tạm thời; không retry vô hạn với 401/403, retry có giới hạn (3 lần) cho lỗi mạng tạm thời.
- Kiểm tra dung lượng ổ đĩa trước khi tải và xác minh tính toàn vẹn toàn bộ file sau khi tải.

### 5. Sửa lỗi FFmpeg ở ~27% (`ValueError: flush of closed file`)
- Sửa `core/video_processor.py`: đặt `stdout=subprocess.DEVNULL` tránh deadlock pipe, đóng `proc.stdin` và gán `proc.stdin = None` trước khi gọi `proc.communicate(timeout=...)`.
- Xử lý đầy đủ `BrokenPipeError`, `TimeoutExpired`, hủy giữa chừng (`cancel_check`), đóng sạch file descriptor (`stdin`/`stdout`/`stderr`) trong `_terminate_process_safely`.
- Thêm hàm `verify_mp4_playable()` kiểm tra file MP4 thực sự tồn tại, có dung lượng hợp lệ và giải mã được frame trước khi báo hoàn thành.

### 6. Sửa lỗi Gradio HTTP 404 (`No interface is running right now`)
- Thêm quản lý vòng đời server trong `app.py` (`launch_app()`, `stop_server()`, tự động tìm cổng trống `_find_available_port()`).
- Bọc toàn bộ callback Gradio trong `ui/interface.py` để lỗi callback không bao giờ làm sập server.
- Hỗ trợ tương thích cả **Gradio 5.x** và **Gradio 6.x** (`Blocks` vs `launch` kwargs introspection) và hỗ trợ Basic Auth khi bật `--share`.

### 7. Lưu Model vĩnh viễn trên Google Drive
- Chuẩn hóa cấu trúc lưu trữ tại `HOTVER_MODELS_DIR` (`/content/drive/MyDrive/HOTVER_MOTION_CONTROL_MODELS/`): `dwpose/`, `mimicmotion/`, `svd_xt_1_1/`, `cache/`, `manifest.json` (tương thích ngược với thư mục legacy cũ).
- Hỗ trợ `HOTVER_OUTPUTS_DIR` để lưu trực tiếp video MP4 kết quả lên Google Drive.

### 8. Thêm Module System Health Check, Mã lỗi theo giai đoạn & Notebook 7 Cell
- Tạo `core/health_check.py` kiểm tra 24 hạng mục (`PASS` / `WARNING` / `FAIL`) và tích hợp nút kiểm tra trực tiếp trên giao diện Gradio lẫn Cell 5 Colab.
- Bổ sung mã lỗi theo giai đoạn (`E01_HEALTH_CHECK` → `E12_OUTPUT_VERIFY`), theo dõi VRAM thực tế và hộp **Báo cáo lỗi chi tiết (ẩn Token — có nút sao chép)**.
- Chuẩn hóa `Hotver_Motion_Control.ipynb` theo đúng quy trình 7 cell (có Cell 7 dừng server, giải phóng GPU và dọn file tạm an toàn).
