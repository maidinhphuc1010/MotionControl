# 🎬 HOTVER MOTION CONTROL

Ứng dụng AI **Motion Control** mã nguồn mở (tương tự Kling Motion Control), chạy trực tiếp trên **Google Colab GPU** (không dùng API trả phí của bên thứ ba).

- **Repository chính thức:** `https://github.com/maidinhphuc1010/MotionControl`
- **Engine chính (Colab T4 16GB):** `MimicMotion v1.1` + `DWPose ONNX` (133 keypoints toàn thân)
- **Engine GPU cao cấp (≥ 24GB VRAM):** `Wan2.2-Animate-14B` (BF16 + Group Offload)

---

## 1. Báo cáo tương thích GPU & Runtime (Google Colab)

| Thành phần | Môi trường khuyến nghị (Đã xác nhận ổn định) | Ghi chú quan trọng |
| :--- | :--- | :--- |
| **Python** | **Python 3.12** (hoặc 3.10–3.12) | Python 3.13 chưa tương thích đầy đủ wheel (`numpy<2.1`, `decord`, `onnxruntime-gpu`). Cell 1 tự động cảnh báo & dừng nếu gặp Python 3.13. |
| **PyTorch + CUDA** | PyTorch 2.11.0 + CUDA 12.8 (giữ nguyên bản Colab sẵn có) | `install.sh` không cài đè PyTorch nếu CUDA đã tương thích. |
| **Gradio** | Gradio 5.x (ví dụ `5.50.0`) | Code tương thích cả Gradio 5.x & 6.x. |
| **Diffusers** | `diffusers==0.32.2` | Phiên bản ổn định cho `Tencent/MimicMotion`. |
| **ONNX Runtime** | `onnxruntime-gpu>=1.19.0` (Linux) | Chạy DWPose bằng CUDAExecutionProvider. |
| **Hugging Face** | `HF_HUB_DISABLE_XET=1`, `HF_HUB_DOWNLOAD_TIMEOUT=120` | Tự động tắt Xet trước khi import `huggingface_hub` để tránh lỗi `403 xet-read-token`. |

### Bảng yêu cầu GPU & VRAM

| GPU (Google Colab) | VRAM | Engine khuyến nghị | Chế độ mặc định | Độ phân giải gốc (Native) | Thời lượng & Hậu kỳ |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **NVIDIA T4** *(Colab Free)* | 15–16 GB | MimicMotion v1.1 + DWPose | **FAST MODE** | `480p` (12–16 FPS, 15–20 steps, Sliding Window 16/4) | **Mặc định 10 giây** (10–60s, tắt upscale/nội suy mặc định) |
| **NVIDIA V100** | 16 GB | MimicMotion v1.1 + DWPose | **BALANCED MODE** | `480p` / `576p` (16–24 FPS, 20–30 steps) | 10–30 giây + hậu kỳ |
| **NVIDIA L4** *(Colab Pro)* | 24 GB | MimicMotion v1.1 / Wan2.2-Animate | **BALANCED** / **HIGH QUALITY** | `576p` / `720p` | 10–60 giây, 720p/1080p @ 24–30 FPS |
| **NVIDIA A100** *(Colab Pro+)* | 40–80 GB | **Wan2.2-Animate-14B** / MimicMotion | **HIGH QUALITY MODE** | `576p` / `720p` | 10–60 giây, 720p/1080p @ 24–30 FPS |

> **Chính sách thời lượng video ngắn (TikTok / YouTube Shorts / Reels / KOL Affiliate):**
> - Thời lượng tối thiểu & mặc định: **10 giây** (`10s`, `15s`, `20s`, `30s`, `60s` và **Theo thời lượng video tham chiếu ≥ 10s**).
> - Nếu video tham chiếu ngắn hơn thời lượng yêu cầu, hệ thống thông báo rõ cho người dùng **thay vì tự động lặp chuyển động**.
> - Không tự ý cắt ngắn thời lượng video khi VRAM thấp — hệ thống tự động tối ưu Temporal Context Window / Sliding Window (`tile_size`, `tile_overlap`, `decode_chunk_size`) và xác minh thời lượng/FPS thực tế bằng **FFprobe** trước khi báo hoàn thành.

---

## 2. Hướng dẫn chạy từ đầu trên Google Colab (7 bước tự động)

1. Mở [Hotver_Motion_Control.ipynb](Hotver_Motion_Control.ipynb) trên **Google Colab**.
2. Chọn **Runtime → Change runtime type → T4 GPU** và đảm bảo chọn **Python 3.12** (không dùng Python 3.13).
3. **Thiết lập `HF_TOKEN` một lần duy nhất trên Google Colab Secrets (tự động đăng nhập cho mọi phiên sau):**
   - Truy cập `https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1` và nhấn **Agree and access**.
   - Tạo Access Token (quyền *Read*) tại `https://huggingface.co/settings/tokens`.
   - Trên Google Colab, nhấn biểu tượng chìa khóa **🔑 (Secrets)** ở thanh bên trái → **Add new secret** → Name: `HF_TOKEN`, Value: `<token của bạn>` → bật **Notebook access**.
   - **Thứ tự ưu tiên lấy Token tự động của hệ thống:**
     1. **Google Colab Secrets (`HF_TOKEN`)** — ưu tiên cao nhất.
     2. **Biến môi trường (`HF_TOKEN`)** nếu chạy ngoài Colab.
     3. **Nhập thủ công** chỉ khi chưa có Token ở 2 nguồn trên **và** model chưa đầy đủ trong cache. Nếu model đã đầy đủ trong Google Drive/cache, không cần nhập Token. Không bắt buộc nhập lại Token trên giao diện Gradio.
4. Chạy tuần tự 7 cell trong notebook:
   - **CELL 1:** Kiểm tra Python, GPU, CUDA, RAM & VRAM.
   - **CELL 2:** *(Tùy chọn)* Kết nối Google Drive để lưu model vĩnh viễn tại `/content/drive/MyDrive/HOTVER_MOTION_CONTROL_MODELS/` (`dwpose/`, `mimicmotion/`, `svd_xt_1_1/`, `cache/`, `manifest.json`) và lưu video kết quả tại `HOTVER_MOTION_CONTROL_OUTPUTS/`.
   - **CELL 3:** Clone repository `https://github.com/maidinhphuc1010/MotionControl.git`, xác minh file và chạy `install.sh`.
   - **CELL 4:** Tắt Xet, xác thực `HF_TOKEN`, kiểm tra cache và chỉ tải file còn thiếu.
   - **CELL 5:** Chạy **System Health Check** (24 hạng mục) + kiểm tra encode video FFmpeg.
   - **CELL 6:** Khởi chạy giao diện Gradio (hỗ trợ đặt `AUTH_USERNAME` / `AUTH_PASSWORD` khi dùng link công khai).
   - **CELL 7:** Dừng server sạch sẽ, hủy tác vụ, giải phóng GPU VRAM và dọn file tạm (giữ nguyên model trên Google Drive).

---

## 3. Đưa source code lên GitHub

```bash
cd hotver-motion-control
git init
git add .
git commit -m "Fix Colab bugs, FFmpeg stdin, HF Xet/403, Drive cache, Health Check (v2.0.0)"
git branch -M main
git remote add origin https://github.com/maidinhphuc1010/MotionControl.git
git push -u origin main
```

---

## 4. Báo cáo kiểm thử (Đã kiểm thử & Chưa kiểm thử)

### ✅ Đã kiểm thử tự động trên máy cục bộ (`tests/test_pipeline.py` — 10/10 PASS)
- Biên dịch cú pháp toàn bộ source code (`python -m compileall -q hotver-motion-control`).
- **Regression test FFmpeg (`ValueError: flush of closed file`):** encode MP4 H.264, xác minh `verify_mp4_playable()`, hủy giữa chừng không rò rỉ file descriptor và báo `FFmpegEncodeError` khi frame rỗng.
- **Hugging Face Token & Security:** kiểm tra `None`/rỗng/khoảng trắng, phân loại 401/403 Gated/403 Xet (không retry vô hạn với 401/403), kiểm tra `redact_secrets()` ẩn token khỏi log & báo cáo lỗi, không lưu token trong `TaskRecord.config`.
- **Google Drive Cache & Integrity:** kiểm tra cấu trúc `dwpose/`, `mimicmotion/`, `svd_xt_1_1/`, `cache/`, `manifest.json`, và từ chối đánh dấu ready khi model tải dở.
- **Media & GPU/VRAM:** kiểm tra ảnh/video hỏng, chuẩn hóa FPS, ghép âm thanh fallback, chặn chạy khi thiếu GPU hoặc vượt VRAM T4, nhận diện CUDA OOM.
- **Pose & Post-processing:** kiểm tra căn chỉnh tỷ lệ pose (`align_poses_to_reference`), vẽ khung xương (`draw_pose_canvas`) và hậu kỳ upscale FFmpeg.
- **TaskManager & System Health Check:** kiểm tra báo lỗi kèm mã giai đoạn & báo cáo ẩn token, tạo nhiều video liên tiếp, dừng/hủy tác vụ, kiểm tra 24 hạng mục Health Check và cấu trúc 7 cell + URL repo trong `Hotver_Motion_Control.ipynb`.

### ⏳ Chưa kiểm thử trực tiếp (cần chạy trên Google Colab có GPU NVIDIA CUDA)
- **Inference AI thực tế trên GPU T4 / L4 / A100:** chưa chạy suy luận end-to-end với trọng số `MimicMotion_1-1.pth` + `SVD XT 1.1` + `DWPose ONNX` vì máy cục bộ không có GPU NVIDIA (`nvidia-smi` không khả dụng).
- **Smoke test tải trọng số thực tế từ Hugging Face & khởi chạy Gradio public URL:** cần thực hiện trực tiếp trên phiên Google Colab Python 3.12 + T4 GPU bằng [Hotver_Motion_Control.ipynb](Hotver_Motion_Control.ipynb).
