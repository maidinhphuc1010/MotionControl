# 🎬 HOTVER MOTION CONTROL

Ứng dụng AI **Motion Control** mã nguồn mở (tương tự Kling Motion Control), chạy trực tiếp trên **Google Colab GPU** (không dùng API trả phí của bên thứ ba). Cho phép tải lên **ảnh nhân vật** và **video chuyển động tham chiếu** để tạo video nhân vật thực hiện đúng chuyển động tương ứng.

---

## 1. So sánh & Lựa chọn Model AI mã nguồn mở

| Tiêu chí | **MimicMotion v1.1 + DWPose** *(Engine chính)* | **Wan2.2-Animate-14B** *(Engine GPU cao cấp)* | AnimateAnyone / Moore-AnimateAnyone |
| :--- | :--- | :--- | :--- |
| **Repository chính thức** | `Tencent/MimicMotion` + `tencent/MimicMotion` + `yzd-v/DWPose` | `Wan-AI/Wan2.2-Animate-14B` + `Wan-Video/Wan2.2` | Triển khai cộng đồng (không có trọng số chính thức từ tác giả) |
| **Chất lượng chuyển động** | Rất tốt (hỗ trợ thân, tay, chân, đầu, khuôn mặt & bàn tay qua DWPose 133 điểm) | Xuất sắc (DiT 14B, chất lượng điện ảnh) | Trung bình - Khá |
| **Giữ nhận diện nhân vật** | Tốt (SVD XT 1.1 + PoseNet + confidence-aware guidance) | Rất cao | Dễ biến dạng khuôn mặt & bàn tay |
| **Yêu cầu VRAM tối thiểu** | **12–16 GB** (chạy được trên **Colab T4 15GB miễn phí** với FP16 + Offload + VAE Tiling) | **24–40+ GB** (Colab L4/A100 với BF16 + Group Offload) | 12–16 GB |
| **Giấy phép** | Tencent MimicMotion License + Stability AI Community License (cần `HF_TOKEN`) | Apache 2.0 | Không đồng nhất |
| **Triển khai Colab** | **Tối ưu sẵn cho T4 16GB** | **Chế độ riêng cho GPU >= 24GB** | Khó bảo trì dependency |

**Kết luận kiến trúc:**
- **Mặc định (Colab T4 16GB miễn phí):** `MimicMotion v1.1` (`tencent/MimicMotion/MimicMotion_1-1.pth` trên nền `stabilityai/stable-video-diffusion-img2vid-xt-1-1`) kết hợp `DWPose` ONNX (`yzd-v/DWPose`: `yolox_l.onnx` + `dw-ll_ucoco_384.onnx`) không cần biên dịch MMCV.
- **Chế độ GPU cao cấp (>= 24GB VRAM):** `Wan2.2-Animate-14B` (`Wan-AI/Wan2.2-Animate-14B`) với BF16 + `enable_group_offload`.

---

## 2. Bảng yêu cầu GPU & VRAM

| GPU (Google Colab) | VRAM | Engine khuyến nghị | Chế độ khuyến nghị | Độ phân giải gốc (Native) | Post-Upscale & Nội suy FPS |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **NVIDIA T4** *(Colab Free)* | 15–16 GB | MimicMotion v1.1 + DWPose | **FAST MODE** / BALANCED | `480p` / `576p` | Có thể bật Upscale 720p/1080p & Nội suy 24/30 FPS hậu kỳ |
| **NVIDIA V100** | 16 GB | MimicMotion v1.1 + DWPose | **BALANCED MODE** | `480p` / `576p` | Hỗ trợ đầy đủ hậu kỳ |
| **NVIDIA L4** *(Colab Pro)* | 24 GB | MimicMotion v1.1 / Wan2.2-Animate-14B (Group Offload) | **BALANCED** / **HIGH QUALITY** | `576p` / `720p` | Hỗ trợ đầy đủ 1080p @ 30 FPS |
| **NVIDIA A100** *(Colab Pro+)* | 40–80 GB | MimicMotion v1.1 / **Wan2.2-Animate-14B** | **HIGH QUALITY MODE** | `576p` / `720p` | Hỗ trợ đầy đủ 1080p @ 30 FPS |

> **Phân biệt rõ độ phân giải:**
> - **Độ phân giải tạo video gốc (Native):** Độ phân giải model AI trực tiếp sinh ra (`480p` / `576p` trên MimicMotion; `480p` / `720p` trên Wan2.2-Animate). Ảnh hưởng trực tiếp đến VRAM.
> - **Độ phân giải sau Upscale (Post-Upscale):** Bước nâng cấp hậu kỳ sau khi tạo video xong (`720p` hoặc `1080p`) mà không tốn thêm VRAM diffusion.

---

## 3. Cấu trúc Source Code

```text
hotver-motion-control/
├── app.py                        # Điểm khởi chạy Gradio server
├── config.py                     # Cấu hình model, preset, độ phân giải, giới hạn VRAM
├── requirements.txt              # Danh sách thư viện Python tương thích Colab
├── install.sh                    # Script tự động cài đặt dependency & clone MimicMotion
├── Hotver_Motion_Control.ipynb   # Notebook chạy trực tiếp trên Google Colab GPU
├── README.md                     # Tài liệu hướng dẫn chi tiết
├── core/
│   ├── gpu_manager.py            # Tự động nhận diện GPU, FP16/BF16, Offload, VAE Tiling, OOM guard
│   ├── model_loader.py           # Tự động tải & quản lý cache Hugging Face / GitHub
│   ├── pose_extractor.py         # Trích xuất pose toàn thân DWPose ONNX + căn chỉnh tỷ lệ + Pose Preview
│   ├── video_processor.py        # Kiểm tra ảnh/video, chuẩn hóa FPS, ghép âm thanh & xuất MP4 H.264
│   ├── motion_engine.py          # Pipeline suy luận AI thực tế (13 bước)
│   ├── post_processing.py        # Nội suy FPS (FFmpeg MCI) & Post-Upscale (Lanczos+Sharpen)
│   └── task_manager.py           # Hàng đợi tác vụ, tiến trình thực tế, hủy tác vụ & lịch sử phiên
├── ui/
│   ├── interface.py              # Giao diện Gradio 100% tiếng Việt (Dark Mode)
│   └── style.css                 # Giao diện Dark Mode + điểm nhấn xanh tím gradient + Responsive
├── utils/
│   ├── logger.py                 # Ghi log thống nhất
│   └── system_info.py            # Giám sát GPU, VRAM, RAM, ổ đĩa theo thời gian thực
├── tests/
│   └── test_pipeline.py          # Bộ kiểm thử tự động
├── models/                       # Cache trọng số AI (có thể mount Google Drive)
├── inputs/
├── outputs/
└── temp/
```

---

## 4. Hướng dẫn đưa source code lên GitHub

Thực hiện từ thư mục `hotver-motion-control`:

```bash
cd hotver-motion-control
git init
git add .
git commit -m "Initial release: HOTVER MOTION CONTROL"
git branch -M main
git remote add origin https://github.com/<TEN_TAI_KHOAN_CUA_BAN>/hotver-motion-control.git
git push -u origin main
```

Sau khi push lên GitHub, cập nhật biến `GITHUB_REPO_URL` ở **Cell 3** của file `Hotver_Motion_Control.ipynb` thành đường dẫn repo của bạn.

---

## 5. Hướng dẫn chạy trên Google Colab

1. Mở file `Hotver_Motion_Control.ipynb` trên [Google Colab](https://colab.research.google.com/).
2. Chọn **Runtime → Change runtime type → Hardware accelerator: T4 GPU** (hoặc L4/A100).
3. Chấp nhận điều khoản model nền SVD XT 1.1 tại:
   `https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1`
   và tạo Access Token (quyền *Read*) tại `https://huggingface.co/settings/tokens`.
4. Chạy tuần tự 5 cell trong notebook:
   - **Cell 1:** Kiểm tra GPU & VRAM.
   - **Cell 2:** *(Tùy chọn)* Kết nối Google Drive để lưu cache model, tránh tải lại mỗi lần khởi động Colab.
   - **Cell 3:** Clone source code từ GitHub và chạy `./install.sh`.
   - **Cell 4:** Nhập `HF_TOKEN` (hoặc dùng Colab Secrets) và tải trước DWPose + MimicMotion v1.1.
   - **Cell 5:** Khởi chạy Gradio (`python3 app.py --share --port 7860`) và mở đường dẫn `https://xxxx.gradio.live`.

---

## 6. Báo cáo kiểm thử (Đã kiểm thử & Chưa kiểm thử)

### ✅ Đã kiểm thử tự động trên môi trường cục bộ (`tests/test_pipeline.py` — 8/8 PASS)
- Biên dịch cú pháp toàn bộ source code Python (`python -m compileall -q hotver-motion-control`).
- Kiểm tra cấu hình Engine (`MimicMotion v1.1`, `Wan2.2-Animate-14B`), 3 chế độ (`FAST`, `BALANCED`, `HIGH QUALITY`) và bảng độ phân giải theo tỷ lệ `9:16`, `16:9`, `1:1`.
- Kiểm thử xử lý lỗi ảnh đầu vào: không tồn tại, sai định dạng, file hỏng, ảnh quá nhỏ (< 128px) và tiền xử lý crop giữ tỷ lệ.
- Kiểm thử xử lý lỗi video đầu vào: sai định dạng, file hỏng, chuẩn hóa FPS/kích thước, xuất MP4 và fallback ghép âm thanh khi video gốc không có âm thanh.
- Kiểm thử kiểm soát GPU/VRAM: không có GPU CUDA, T4 15GB chọn Wan2.2-Animate (bị chặn an toàn + đề xuất hạ cấu hình), T4 15GB chọn MimicMotion 480p (hợp lệ), phát hiện và định dạng lỗi `CUDA Out of Memory`.
- Kiểm thử căn chỉnh tỷ lệ khung xương (`align_poses_to_reference`) và vẽ khung xương OpenPose (`draw_pose_canvas`).
- Kiểm thử hậu kỳ `PostProcessor.upscale_video` bằng FFmpeg.
- Kiểm thử `TaskManager`: thêm hàng đợi, thực thi nền, ghi nhận lỗi rõ ràng khi thiếu GPU và lưu lịch sử phiên.
- Kiểm thử tính hợp lệ cấu trúc JSON của `Hotver_Motion_Control.ipynb`.

### ⏳ Chưa kiểm thử trực tiếp (cần chạy trên Google Colab có GPU NVIDIA CUDA)
- Tải thực tế trọng số `yzd-v/DWPose`, `tencent/MimicMotion/MimicMotion_1-1.pth`, `stabilityai/stable-video-diffusion-img2vid-xt-1-1` (yêu cầu `HF_TOKEN`) và `Wan-AI/Wan2.2-Animate-14B`.
- Suy luận end-to-end trên GPU NVIDIA T4 15GB (FP16 + CPU/VAE Offload + VAE Tiling) và A100 40GB/80GB (BF16 + Group Offload), do máy cục bộ phát triển không có GPU NVIDIA (`nvidia-smi` không khả dụng).
- Khởi chạy thực tế máy chủ Gradio trên môi trường Colab (môi trường cục bộ Windows hiện gặp xung đột binary giữa `numpy 2.x` và `pandas` có sẵn của hệ thống; `requirements.txt` đã ghim `numpy>=1.24.0,<2.1.0` để tránh lỗi này trên Colab).
