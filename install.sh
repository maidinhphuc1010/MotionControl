#!/usr/bin/env bash
# ==============================================================================
# HOTVER MOTION CONTROL — Verified Setup Script (Google Colab Python 3.12 / Linux GPU)
# - Không cài đè PyTorch CUDA đang tương thích
# - Ưu tiên binary wheel (không biên dịch NumPy từ tar.gz)
# - Kiểm tra import thực tế toàn bộ dependency cốt lõi
# ==============================================================================
set -euo pipefail

echo "================================================================"
echo "  HOTVER MOTION CONTROL — Cài đặt & Kiểm tra Dependencies"
echo "================================================================"

# 1. Kiểm tra phiên bản Python
PY_MM=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "[INFO] Python hiện tại: $(python3 --version)"
if [ "$PY_MM" = "3.13" ] || [ "$PY_MM" = "3.14" ]; then
  echo "[LỖI] Python $PY_MM chưa tương thích ổn định với bộ wheel (numpy<2.1, decord, onnxruntime-gpu)."
  echo "      Trên Google Colab: chọn Runtime -> Change runtime type -> Python 3.12 (hoặc Fallback runtime) rồi chạy lại."
  exit 1
fi

# 2. Kiểm tra GPU & PyTorch sẵn có (KHÔNG tự động cài lại nếu PyTorch CUDA đã tương thích)
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[CẢNH BÁO] Không tìm thấy nvidia-smi. Model AI yêu cầu GPU CUDA để suy luận."
fi

HAS_COMPAT_TORCH=$(python3 - <<'PY'
try:
    import torch, torchvision
    ok = torch.cuda.is_available() and tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 1)
    print("yes" if ok else "no")
except Exception:
    print("no")
PY
)

if [ "$HAS_COMPAT_TORCH" = "yes" ]; then
  echo "[INFO] PyTorch CUDA đã tương thích sẵn trên môi trường — giữ nguyên, không cài đè."
else
  echo "[INFO] Chưa có PyTorch CUDA tương thích, đang cài đặt torch & torchvision..."
  pip install -q --prefer-binary "torch>=2.1.0" "torchvision>=0.16.0"
fi

# 3. Kiểm tra & cài đặt FFmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[INFO] Đang cài đặt FFmpeg..."
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq ffmpeg git
  else
    echo "[LỖI] Không tìm thấy ffmpeg và không có apt-get. Vui lòng cài ffmpeg thủ công."
    exit 1
  fi
fi

# 4. Cài đặt dependencies bằng binary wheel (--prefer-binary), tránh biên dịch source tar.gz
if [ ! -f "requirements.txt" ]; then
  echo "[LỖI] Không tìm thấy requirements.txt tại thư mục hiện tại: $(pwd)"
  exit 1
fi

echo "[INFO] Đang cài đặt Python dependencies (ưu tiên binary wheel)..."
pip install -q --prefer-binary -r requirements.txt

# 5. Clone mã nguồn chính thức Tencent/MimicMotion nếu chưa có
mkdir -p third_party models inputs outputs temp
if [ ! -f "third_party/MimicMotion/mimicmotion/pipelines/pipeline_mimicmotion.py" ]; then
  echo "[INFO] Đang clone mã nguồn chính thức Tencent/MimicMotion..."
  rm -rf third_party/MimicMotion
  git clone --depth 1 https://github.com/Tencent/MimicMotion.git third_party/MimicMotion
else
  echo "[INFO] Mã nguồn Tencent/MimicMotion đã tồn tại trong cache."
fi

# 6. Kiểm tra import thực tế toàn bộ thư viện cốt lõi
echo "[INFO] Đang kiểm tra import thực tế..."
python3 - <<'PY'
import sys
required = [
    ("torch", "PyTorch"),
    ("torchvision", "TorchVision"),
    ("numpy", "NumPy"),
    ("cv2", "OpenCV"),
    ("diffusers", "Diffusers"),
    ("transformers", "Transformers"),
    ("accelerate", "Accelerate"),
    ("gradio", "Gradio"),
    ("onnxruntime", "ONNX Runtime"),
    ("omegaconf", "OmegaConf"),
    ("einops", "Einops"),
]
failed = []
for mod, label in required:
    try:
        m = __import__(mod)
        print(f"  [PASS] {label}: {getattr(m, '__version__', 'OK')}")
    except Exception as exc:
        print(f"  [FAIL] {label}: {exc}")
        failed.append(label)

if failed:
    print(f"\n[LỖI] Thiếu hoặc lỗi thư viện bắt buộc: {', '.join(failed)}")
    sys.exit(1)
PY

echo "================================================================"
echo "  CÀI ĐẶT HOÀN TẤT! Nếu Colab vừa cập nhật numpy/gradio,"
echo "  hãy chọn Runtime -> Restart session (nếu được nhắc) rồi chạy Cell 4."
echo "================================================================"
