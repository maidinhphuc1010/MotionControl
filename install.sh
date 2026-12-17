#!/usr/bin/env bash
# ==============================================================================
# HOTVER MOTION CONTROL — Automatic Setup Script (Google Colab / Linux GPU)
# ==============================================================================
set -euo pipefail

echo "================================================================"
echo "  HOTVER MOTION CONTROL — Cài đặt môi trường & Dependencies"
echo "================================================================"

# 1. Kiểm tra GPU & Python
python3 --version
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[CẢNH BÁO] Không tìm thấy nvidia-smi. Ứng dụng cần GPU CUDA để suy luận AI."
fi

# 2. Kiểm tra FFmpeg (cần thiết cho xuất MP4 H.264, ghép âm thanh, nội suy FPS & upscale)
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[INFO] Đang cài đặt FFmpeg..."
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq ffmpeg git
  else
    echo "[CẢNH BÁO] Vui lòng cài đặt ffmpeg thủ công trên hệ điều hành của bạn."
  fi
fi

# 3. Cài đặt Python dependencies (giữ nguyên PyTorch CUDA cài sẵn trên Colab nếu đã có)
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Cài xformers tùy chọn nếu tương thích (không làm dừng cài đặt nếu wheel không khớp)
pip install -q xformers || echo "[INFO] Bỏ qua xformers — sẽ dùng PyTorch SDPA mặc định."

# 4. Clone mã nguồn chính thức Tencent/MimicMotion nếu chưa có
mkdir -p third_party models inputs outputs temp
if [ ! -f "third_party/MimicMotion/mimicmotion/pipelines/pipeline_mimicmotion.py" ]; then
  echo "[INFO] Đang clone mã nguồn chính thức Tencent/MimicMotion..."
  rm -rf third_party/MimicMotion
  git clone --depth 1 https://github.com/Tencent/MimicMotion.git third_party/MimicMotion
else
  echo "[INFO] Mã nguồn Tencent/MimicMotion đã tồn tại trong cache."
fi

# 5. Kiểm tra tính tương thích các thư viện cốt lõi
python3 - <<'PY'
from utils.system_info import check_environment_compatibility
import json
print("[KIỂM TRA MÔI TRƯỜNG]", json.dumps(check_environment_compatibility(), ensure_ascii=False, indent=2))
PY

echo "================================================================"
echo "  CÀI ĐẶT HOÀN TẤT! Chạy: python3 app.py"
echo "================================================================"
